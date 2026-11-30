"""
Programacion Genetica (GP) - Implementacion C (alternativa, no convencional), Julia 1.9+.

Idea: TODA la poblacion vive en UN SOLO GRAFO guardado en arreglos, con subarboles
compartidos y cache de resultados. Ambas cosas las aprobo el profesor ("compartir
subarboles en vez de copiarlos" y "toda la poblacion en un solo grafo con cache de
resultados"). El profesor aprobo evaluar con operaciones vectoriales: el arbol se traduce
a una lista postfija y cada instruccion de la lista opera sobre un vector de 64 filas.
Un solo hilo.

1. Un grafo en arreglos. Cada nodo es un registro de 24 bytes (`NodeRec`) dentro de un
   `Vector{NodeRec}`; sus hijos son INDICES de 32 bits, no punteros a objetos. Un arbol
   es (grafo, indice de su raiz). No hay un objeto de Julia por nodo, asi que el
   recolector de basura no tiene millones de objetos que revisar (antes, en profundidad
   12, la mitad del tiempo de la poblacion inicial era recoleccion de basura).
   Los nodos nunca se modifican despues de creados: compartirlos es seguro.

2. Arboles en preorden. Al generar un arbol, el registro del padre se reserva antes que
   los de sus hijos, asi que un arbol nuevo queda en memoria en el orden en que se
   recorre (raiz, izquierdo, derecho): el hijo izquierdo esta justo despues del padre.

3. Copia de camino. Un hijo de crossover o de mutacion crea solo los nodos del camino de
   la raiz al punto de corte (a lo mas uno por nivel); todo lo demas se comparte.

4. Evaluacion con cache. Los subarboles que se reusan guardan su resultado en cada fila
   en un bloque grande de memoria. Un hijo comparte casi todo con sus padres (ya
   evaluados): solo se calculan los nodos nuevos del camino y los subarboles pequenos que
   cuelgan de el. La evaluacion es siempre con la lista postfija y operaciones vectoriales.

5. Plegado de constantes (siempre activo). Un nodo cuyo subarbol no tiene variables guarda
   su valor al crearse (mismas operaciones protegidas): la evaluacion lo lee sin recorrerlo.

6. Corte temprano exacto. Solo sobrevive el mejor 50% de los hijos; un hijo cuyo MSE
   parcial ya supera al (N/2)-esimo mejor deja de evaluarse (nunca sobreviviria).

Todo esto da EXACTAMENTE el mismo resultado: mismas operaciones IEEE en el mismo orden.
C consume el generador aleatorio en el mismo orden que A y elige el punto de corte
uniforme en preorden como A, asi que con la misma semilla produce los mismos arboles,
los mismos hijos y la misma corrida del GP (ver tools/cross_check.jl).
"""
module GPC

using Random
using Printf

export Tree, Graph, Dataset,
       expression, parse_expression, format_number, node_count, tree_depth, clone,
       eval_row, fitness, read_csv, dataset_from_rows, nvariables, nrows,
       grow_random, grow_full, crossover, mutation,
       depth_protected_crossover, depth_protected_mutation, auto_cache_min_size,
       GPOptions, GPResult, full_gp, CrossoverTiming, benchmark_crossover, run_tests

const EPS = 1e-12
const PROTECTED_ATTEMPTS = 128   # igual que A y B
const CHILDREN_CHUNK = 16        # benchmark: hijos liberados cada 16 cruces
const DEFAULT_CACHE_MIN_SIZE = 16
const NO_CACHE = typemax(Int)    # cache_min_size que desactiva el cache
const BLOCK_VALUES = 1 << 20     # valores Float64 por bloque de cache (8 MB)

# Tipos de nodo. Los operadores tienen el mismo orden que A y B al sortearlos.
const K_CONST = 0x00
const K_VAR = 0x01
const OP_ADD = 0x02
const OP_SUB = 0x03
const OP_MUL = 0x04
const OP_DIV = 0x05
const OP_SQRT = 0x06
const RANDOM_OPS = (OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_SQRT)
const BINARY_BY_CHAR = Dict('+' => OP_ADD, '-' => OP_SUB, '*' => OP_MUL, '/' => OP_DIV)
const FOLDED = 0x01              # bandera: subarbol sin variables, valor ya calculado
# Hijo de un operador protegido que es copia exacta de un padre (mismo arbol => mismo MSE).
const COPY_NONE = 0x00           # hijo(s) nuevo(s)
const COPY_PARENTS = 0x01        # hijo1 = padre a, hijo2 = padre b (subarboles iguales)
const COPY_SWAPPED = 0x02        # hijo1 = padre b, hijo2 = padre a (intercambio de raices)

_symbol(op::UInt8) = op == OP_ADD ? "+" : op == OP_SUB ? "-" : op == OP_MUL ? "*" :
                     op == OP_DIV ? "/" : "sqrt"

@inline protected_div(a::Float64, b::Float64) = a / (abs(b) < EPS ? EPS : b)
@inline protected_sqrt(a::Float64) = sqrt(a < 0.0 ? 0.0 : a)

"Operador binario (plegado de constantes y eval_row)."
@inline function apply(op::UInt8, a::Float64, b::Float64)
    op == OP_ADD && return a + b
    op == OP_SUB && return a - b
    op == OP_MUL && return a * b
    return protected_div(a, b)
end

const FMT8 = Printf.Format("%.8g")
const FMT17 = Printf.Format("%.17g")

"Igual que `ostream << setprecision(p)` de C++ (formato %g). 17 digitos = sin perdida."
function format_number(value::Float64, precision::Integer=8)
    isnan(value) && return "nan"
    isinf(value) && return value > 0 ? "inf" : "-inf"
    format_spec = precision == 8 ? FMT8 : precision == 17 ? FMT17 : Printf.Format("%.$(precision)g")
    return Printf.format(format_spec, value)
end

# ---------------------------------------------------------------------------
# Representacion: un grafo en arreglos
# ---------------------------------------------------------------------------
"""
Registro de un nodo (24 bytes, sin punteros: `isbits`).

- `left`, `right`: indices de los hijos (0 = no hay). En una variable, `left` es su
  indice (1 -> x1).
- `size`: nodos del subarbol (incluido este). `height`: altura (hoja = 0).
- `kind`: K_CONST, K_VAR u operador. `flags`: FOLDED si el subarbol no tiene variables
  y su valor ya esta calculado.
- `value`: la constante; el valor plegado; o, en los demas nodos internos, el mayor
  indice de variable del subarbol (para validar el dataset una vez por arbol, en O(1)).
"""
struct NodeRec
    left::Int32
    right::Int32
    size::Int32
    height::Int16
    kind::UInt8
    flags::UInt8
    value::Float64
end

"""
Grafo que contiene muchos arboles que comparten nodos. Los nodos solo se agregan al
final y nunca cambian. El cache de resultados (opcional) vive en arreglos paralelos y en
bloques grandes de Float64, no en un objeto por nodo.
"""
mutable struct Graph
    nodes::Vector{NodeRec}
    vars::Vector{Int32}             # nodo compartido de cada variable (0 = aun no existe)
    track::Bool                     # hay arreglos de cache por nodo
    cache_id::Vector{Int32}         # dataset del cache: 0 = ninguno, -id = llenandose
    cache_off::Vector{Int64}        # (bloque << 32) | inicio dentro del bloque
    blocks::Vector{Vector{Float64}}
    block_used::Int
    cache_values::Int               # valores de cache reservados (para medir memoria)
    filling::Vector{Int32}          # nodos cuyo cache se llena en la evaluacion actual
end

Graph() = Graph(NodeRec[], Int32[], false, Int32[], Int64[], Vector{Float64}[], 0, 0, Int32[])

"Grafo por omision (arboles creados fuera de full_gp y benchmark_crossover)."
const DEFAULT_GRAPH = Graph()

"Un arbol: su grafo y el indice de su raiz. Copiarlo no copia nodos."
struct Tree
    graph::Graph
    root::Int32
end

@inline _isdirect(record::NodeRec) = record.kind <= K_VAR || (record.flags & FOLDED) != 0
@inline _isconst(record::NodeRec) = record.kind == K_CONST || (record.flags & FOLDED) != 0

"Mayor indice de variable del subarbol (0 = sin variables), en O(1)."
@inline function _maxvar(record::NodeRec)::Int
    record.kind == K_VAR && return Int(record.left)
    _isconst(record) && return 0
    return Int(record.value)
end

function _track!(graph::Graph)
    if !graph.track
        total_nodes = length(graph.nodes)
        graph.cache_id = zeros(Int32, total_nodes)
        graph.cache_off = zeros(Int64, total_nodes)
        graph.track = true
    end
    return graph
end

@inline function _push!(graph::Graph, record::NodeRec)::Int32
    push!(graph.nodes, record)
    if graph.track
        push!(graph.cache_id, Int32(0))
        push!(graph.cache_off, Int64(0))
    end
    return Int32(length(graph.nodes))
end

"Registro de un operador a partir de sus hijos: tamano, altura, plegado (siempre) y variables."
@inline function _op_record(graph::Graph, op::UInt8, left::Int32, right::Int32)::NodeRec
    nodes = graph.nodes
    left_record = @inbounds nodes[left]
    if right == 0
        folded = _isconst(left_record)
        value = folded ? protected_sqrt(left_record.value) : Float64(_maxvar(left_record))
        return NodeRec(left, Int32(0), left_record.size + Int32(1), left_record.height + Int16(1), op,
                       folded ? FOLDED : 0x00, value)
    end
    right_record = @inbounds nodes[right]
    folded = _isconst(left_record) && _isconst(right_record)
    value = folded ? apply(op, left_record.value, right_record.value) :
                     Float64(max(_maxvar(left_record), _maxvar(right_record)))
    return NodeRec(left, right, left_record.size + right_record.size + Int32(1),
                   max(left_record.height, right_record.height) + Int16(1), op,
                   folded ? FOLDED : 0x00, value)
end

const_node(graph::Graph, value::Float64) =
    _push!(graph, NodeRec(Int32(0), Int32(0), Int32(1), Int16(0), K_CONST, 0x00, value))

"Nodo de la variable x`index`: hay una sola instancia por grafo, compartida."
function var_node(graph::Graph, index::Integer)
    index >= 1 || throw(ArgumentError("las variables empiezan en x1 (indice >= 1)"))
    while length(graph.vars) < index
        push!(graph.vars, Int32(0))
    end
    node = @inbounds graph.vars[index]
    if node == 0
        node = _push!(graph, NodeRec(Int32(index), Int32(0), Int32(1), Int16(0), K_VAR, 0x00, 0.0))
        graph.vars[index] = node
    end
    return node
end

"Nodo operador validado (para el lector de texto y las pruebas)."
function op_node(graph::Graph, op::UInt8, left::Integer, right::Integer=0)
    (OP_ADD <= op <= OP_SQRT) || throw(ArgumentError("codigo de operacion invalido: $op"))
    (op == OP_SQRT) == (right == 0) ||
        throw(ArgumentError("'$(_symbol(op))' requiere $(op == OP_SQRT ? 1 : 2) hijo(s)"))
    total_nodes = length(graph.nodes)
    (1 <= left <= total_nodes && 0 <= right <= total_nodes) || throw(ArgumentError("hijo inexistente en el grafo"))
    return _push!(graph, _op_record(graph, op, Int32(left), Int32(right)))
end

"Suelta los nodos creados despues de `mark` (por ejemplo, los hijos del benchmark)."
function _truncate!(graph::Graph, mark::Int)
    resize!(graph.nodes, mark)
    if graph.track
        resize!(graph.cache_id, mark)
        resize!(graph.cache_off, mark)
    end
    for var_index in eachindex(graph.vars)
        graph.vars[var_index] > mark && (graph.vars[var_index] = 0)
    end
    return graph
end

@inline _rec(tree::Tree) = tree.graph.nodes[tree.root]
"Numero de nodos (O(1): se guarda en cada nodo)."
node_count(tree::Tree) = Int(_rec(tree).size)
"Profundidad del arbol, hoja sola = 0 (O(1): se guarda en cada nodo)."
tree_depth(tree::Tree) = Int(_rec(tree).height)

"""
Clonacion. Los nodos nunca cambian, asi que compartirlos es seguro: ningun operador
puede alterar a un padre. Por eso `clone` devuelve el mismo arbol (aprobado por el
profesor). `deep_copy_tree` hace una copia nodo por nodo, solo para pruebas.
"""
clone(tree::Tree) = tree
deep_copy_tree(tree::Tree) = Tree(tree.graph, _deep_copy!(tree.graph, tree.root))
function _deep_copy!(graph::Graph, node::Int32)::Int32
    record = graph.nodes[node]
    record.kind == K_CONST && return const_node(graph, record.value)
    record.kind == K_VAR && return node
    left_copy = _deep_copy!(graph, record.left)
    right_copy = record.right == 0 ? Int32(0) : _deep_copy!(graph, record.right)
    return _push!(graph, _op_record(graph, record.kind, left_copy, right_copy))
end

function _same_graph(tree_a::Tree, tree_b::Tree)
    tree_a.graph === tree_b.graph || throw(ArgumentError("los dos arboles deben estar en el mismo grafo"))
    return tree_a.graph
end

function expression(tree::Tree, precision::Integer=8)
    buffer = IOBuffer()
    _expression(buffer, tree.graph.nodes, tree.root, Int(precision))
    return String(take!(buffer))
end

function _expression(io::IO, nodes::Vector{NodeRec}, node::Int32, precision::Int)
    record = nodes[node]
    if record.kind == K_CONST
        print(io, format_number(record.value, precision))
    elseif record.kind == K_VAR
        print(io, 'x', record.left)
    elseif record.kind == OP_SQRT
        print(io, "sqrt(")
        _expression(io, nodes, record.left, precision)
        print(io, ')')
    else
        print(io, '(')
        _expression(io, nodes, record.left, precision)
        print(io, ' ', _symbol(record.kind), ' ')
        _expression(io, nodes, record.right, precision)
        print(io, ')')
    end
end

Base.show(io::IO, tree::Tree) = print(io, expression(tree))

# ---------------------------------------------------------------------------
# Lectura del formato de texto comun
# ---------------------------------------------------------------------------
mutable struct _Parser
    text::String
    pos::Int
    graph::Graph
end

_fail(parser::_Parser, reason) =
    throw(ArgumentError("Expresion invalida ($reason) en posicion $(parser.pos): $(parser.text)"))
_peek(parser::_Parser) = parser.pos <= ncodeunits(parser.text) ? Char(codeunit(parser.text, parser.pos)) : '\0'

function _skip!(parser::_Parser)
    while _peek(parser) == ' ' || _peek(parser) == '\t'
        parser.pos += 1
    end
end

function _expect!(parser::_Parser, expected::Char)
    _skip!(parser)
    _peek(parser) == expected || _fail(parser, "se esperaba '$expected'")
    parser.pos += 1
end

function _matches(parser::_Parser, word::String)
    word_length = ncodeunits(word)
    parser.pos + word_length - 1 <= ncodeunits(parser.text) || return false
    for offset in 1:word_length
        codeunit(parser.text, parser.pos + offset - 1) == codeunit(word, offset) || return false
    end
    return true
end

function _token!(parser::_Parser)
    start = parser.pos
    while parser.pos <= ncodeunits(parser.text) && !(_peek(parser) in (' ', '\t', '(', ')'))
        parser.pos += 1
    end
    return String(codeunits(parser.text)[start:parser.pos-1])
end

function _parse_node!(parser::_Parser)::Int32
    _skip!(parser)
    char = _peek(parser)
    char == '\0' && _fail(parser, "fin inesperado")
    if char == '('
        parser.pos += 1
        left = _parse_node!(parser)
        _skip!(parser)
        op = get(BINARY_BY_CHAR, _peek(parser), nothing)
        op === nothing && _fail(parser, "operador desconocido")
        parser.pos += 1
        right = _parse_node!(parser)
        _expect!(parser, ')')
        return op_node(parser.graph, op, left, right)
    elseif _matches(parser, "sqrt(")
        parser.pos += 5
        child = _parse_node!(parser)
        _expect!(parser, ')')
        return op_node(parser.graph, OP_SQRT, child)
    elseif char == 'x'
        parser.pos += 1
        index = tryparse(Int, _token!(parser))
        (index === nothing || index < 1) && _fail(parser, "variable invalida")
        return var_node(parser.graph, index)
    end
    value = tryparse(Float64, _token!(parser))
    value === nothing && _fail(parser, "numero invalido")
    return const_node(parser.graph, value)
end

"Lee el formato de expression(): \"((x1 + -0.25) * sqrt(x2))\"."
function parse_expression(text::AbstractString; graph::Graph=DEFAULT_GRAPH)::Tree
    parser = _Parser(String(text), 1, graph)
    root = _parse_node!(parser)
    _skip!(parser)
    parser.pos <= ncodeunits(parser.text) && _fail(parser, "texto sobrante")
    return Tree(graph, root)
end

# ---------------------------------------------------------------------------
# Dataset (por filas para eval_row y por columnas para las operaciones vectoriales)
# ---------------------------------------------------------------------------
const DATASET_COUNTER = Ref(0)

# Un Dataset NO debe modificarse despues de crearse: el cache de los nodos se identifica
# con `id`. El constructor copia los datos.
struct Dataset
    rows::Vector{Vector{Float64}}
    y::Vector{Float64}
    id::Int  # identifica el dataset en el cache de los nodos
    cols::Matrix{Float64}  # cols[i, j] = x_j de la fila i (para las operaciones vectoriales)
    function Dataset(rows::AbstractVector, y::AbstractVector)
        (isempty(rows) || length(rows) != length(y)) &&
            throw(ArgumentError("Dataset vacio o inconsistente"))
        width = length(rows[1])
        all(row -> length(row) == width, rows) ||
            throw(ArgumentError("Dimensiones inconsistentes del dataset"))
        cols = Matrix{Float64}(undef, length(rows), width)
        for (i, row) in enumerate(rows), j in 1:width
            cols[i, j] = row[j]
        end
        DATASET_COUNTER[] += 1
        return new([Vector{Float64}(row) for row in rows], Vector{Float64}(y), DATASET_COUNTER[],
                   cols)
    end
end

nvariables(data::Dataset) = length(data.rows[1])
nrows(data::Dataset) = length(data.y)
dataset_from_rows(rows::AbstractVector, y::AbstractVector) = Dataset(rows, y)

"Mismo formato que B: x1,...,xn,y; encabezado opcional en la primera linea."
function read_csv(path::AbstractString)
    rows = Vector{Vector{Float64}}()
    y = Float64[]
    columns = 0
    # readlines lee y CIERRA el archivo antes de procesarlo: si una linea es invalida y se
    # lanza un error, el archivo no queda abierto (en Windows impediria borrarlo).
    for (line_number, line) in enumerate(readlines(path))
        isempty(strip(line)) && continue
        fields = [strip(field) for field in split(line, ',')]
        parsed = [tryparse(Float64, field) for field in fields]
        # Encabezado solo si NINGUN campo es numerico (p. ej. x1,x2,y), igual que A y B.
        line_number == 1 && all(isnothing, parsed) && continue
        values = Float64[]
        problem = ""
        for (field, parsed_value) in zip(fields, parsed)
            if parsed_value === nothing || !isfinite(parsed_value)
                problem = isempty(field) ? "campo vacio" : "numero invalido: $field"
                break
            end
            push!(values, parsed_value)
        end
        if isempty(problem) && length(values) < 2
            problem = "faltan columnas"
        end
        if isempty(problem)
            columns == 0 && (columns = length(values))
            length(values) == columns || (problem = "columnas inconsistentes")
        end
        isempty(problem) || error("CSV linea $line_number: $problem")
        push!(y, pop!(values))
        push!(rows, values)
    end
    isempty(rows) && error("Dataset sin filas numericas")
    return Dataset(rows, y)
end

# ---------------------------------------------------------------------------
# Evaluacion de referencia (recursiva) y piezas comunes
# ---------------------------------------------------------------------------
"Referencia recursiva sin cache y sin leer el plegado: evalua el arbol en un vector."
eval_row(tree::Tree, row::AbstractVector{Float64})::Float64 = _eval_row(tree.graph.nodes, tree.root, row)

function _eval_row(nodes::Vector{NodeRec}, node::Int32, row::AbstractVector{Float64})::Float64
    record = nodes[node]
    record.kind == K_CONST && return record.value
    if record.kind == K_VAR
        1 <= record.left <= length(row) || throw(ArgumentError("Indice de variable fuera del vector"))
        return @inbounds row[record.left]
    end
    left_value = _eval_row(nodes, record.left, row)
    record.kind == OP_SQRT && return protected_sqrt(left_value)
    return apply(record.kind, left_value, _eval_row(nodes, record.right, row))
end

const ZERO_ROW = [0.0]  # fila de relleno para datasets sin variables

# Valor de un nodo que se lee directo (constante, variable o plegado), sin saltos: se
# leen las dos posibilidades y se elige una con `ifelse`. row tiene al menos un elemento.
# Se usa cuando la raiz misma se lee directo (fitness no arma lista para ella).
@inline function _direct(record::NodeRec, row::Vector{Float64})::Float64
    is_variable = record.kind == K_VAR
    variable_value = @inbounds row[ifelse(is_variable, record.left, Int32(1))]
    return ifelse(is_variable, variable_value, record.value)
end

@inline function _cache_ref(graph::Graph, node::Int32)
    cache_offset = @inbounds graph.cache_off[node]
    return @inbounds(graph.blocks[cache_offset >> 32]), Int(cache_offset & 0xffffffff)
end

function _new_slot!(graph::Graph, rows::Int)::Int64
    if isempty(graph.blocks) || graph.block_used + rows > length(graph.blocks[end])
        push!(graph.blocks, Vector{Float64}(undef, max(BLOCK_VALUES, rows)))
        graph.block_used = 0
    end
    start = graph.block_used
    graph.block_used += rows
    graph.cache_values += rows
    return (Int64(length(graph.blocks)) << 32) | Int64(start)
end

function _abandon_filling!(graph::Graph)
    for node in graph.filling
        @inbounds graph.cache_id[node] = Int32(0)
    end
    empty!(graph.filling)
end

# ---------------------------------------------------------------------------
# Evaluacion con lista postfija
# ---------------------------------------------------------------------------
# Antes de recorrer las filas, el arbol se traduce UNA vez a una lista lineal de
# instrucciones en postfijo, y luego esa lista se recorre con operaciones vectoriales
# (mas abajo). Se ahorran las revisiones que una recursion repetiria en cada nodo y en
# cada fila (cache, tipo de hijo). Mismas operaciones y en el mismo orden que la
# recursion (eval_row): el MSE es identico bit a bit.
const T_VAR = Int32(1)     # apila x[arg]
const T_CONST = Int32(2)   # apila value
const T_CACHE = Int32(3)   # apila el cache del nodo: blocks[arg][start + i]
const T_ADD = Int32(4)
const T_SUB = Int32(5)
const T_MUL = Int32(6)
const T_DIV = Int32(7)
const T_SQRT = Int32(8)
const T_STORE = Int32(9)   # guarda el tope en el cache del nodo: blocks[arg][start + i]

"Instruccion de la lista postfija (24 bytes, sin punteros)."
struct TapeOp
    code::Int32
    arg::Int32      # variable (T_VAR) o bloque del cache (T_CACHE, T_STORE)
    start::Int      # inicio dentro del bloque (T_CACHE, T_STORE)
    value::Float64  # constante (T_CONST)
end

# Nodo chico que ya se evaluo una vez sin guardar cache (ver reuse_min_size).
const SEEN = typemin(Int32)
# Una sola evaluacion a la vez (un hilo): la lista y su pila se reutilizan.
const TAPE = TapeOp[]
const TAPE_STACK = Float64[]

_tape_code(op::UInt8) = op == OP_ADD ? T_ADD : op == OP_SUB ? T_SUB : op == OP_MUL ? T_MUL :
                        op == OP_DIV ? T_DIV : T_SQRT

# Traduce el subarbol `node` a postfijo (hijo izquierdo, derecho y luego el operador):
# - nodo que se lee directo (variable, constante o plegado): T_VAR o T_CONST;
# - nodo con cache completo para este dataset: T_CACHE (no se recorre su subarbol);
# - nodo de tamano >= cache_min_size: guarda su cache desde la primera vez que se evalua;
# - nodo con reuse <= tamano < cache_min_size: guarda su cache la SEGUNDA vez que se evalua (la
#   primera solo se marca con SEEN). Asi solo guardan cache los subarboles chicos que de
#   verdad se reusan, sin el costo de memoria de bajar cache_min_size para toda la poblacion.
# T_STORE lleva el nodo en `arg`; su lugar en el cache se reserva despues
# (_resolve_stores!).
# `covered`: un ancestro chico ya va a guardar su cache en esta evaluacion. Entonces este
# nodo no guarda ni se marca: la proxima vez se lee el ancestro y no se baja hasta aqui.
# Sin esta regla, en profundidad 15 (S = 512) cada hijo guardaba cientos de subarboles
# anidados y la memoria se disparaba (modelo en C++: 5.9 GB contra 2.0 GB con 2,000 arboles).
function _compile!(tape::Vector{TapeOp}, graph::Graph, node::Int32, dataset_id::Int32,
                   cache_min_size::Int, reuse::Int,
                   covered::Bool=false)
    record = @inbounds graph.nodes[node]
    if _isdirect(record)
        push!(tape, record.kind == K_VAR ? TapeOp(T_VAR, record.left, 0, 0.0) :
                                           TapeOp(T_CONST, Int32(0), 0, record.value))
        return nothing
    end
    cache_state = @inbounds graph.cache_id[node]
    if cache_state == dataset_id
        cache_offset = @inbounds graph.cache_off[node]
        push!(tape, TapeOp(T_CACHE, Int32(cache_offset >> 32), Int(cache_offset & 0xffffffff), 0.0))
        return nothing
    end
    is_small = !covered && reuse > 0 && reuse <= record.size < cache_min_size
    children_covered = covered || (is_small && cache_state == SEEN)  # este nodo guardara: sus hijos no
    _compile!(tape, graph, record.left, dataset_id, cache_min_size, reuse, children_covered)
    record.kind == OP_SQRT ||
        _compile!(tape, graph, record.right, dataset_id, cache_min_size, reuse, children_covered)
    push!(tape, TapeOp(_tape_code(record.kind), Int32(0), 0, 0.0))
    must_store = record.size >= cache_min_size || cache_state == -dataset_id
    if !must_store && is_small
        if cache_state == SEEN
            must_store = true
        else
            @inbounds graph.cache_id[node] = SEEN
        end
    end
    must_store && push!(tape, TapeOp(T_STORE, node, 0, 0.0))
    return nothing
end

# Reserva el cache de los nodos que se van a guardar y pone su lugar en la lista.
function _resolve_stores!(tape::Vector{TapeOp}, graph::Graph, dataset_id::Int32, rows::Int)
    @inbounds for position in eachindex(tape)
        instruction = tape[position]
        instruction.code == T_STORE || continue
        node = instruction.arg
        if graph.cache_id[node] != -dataset_id   # un nodo repetido en el arbol se reserva una sola vez
            graph.cache_off[node] = _new_slot!(graph, rows)
            graph.cache_id[node] = -dataset_id
            push!(graph.filling, node)
        end
        cache_offset = graph.cache_off[node]
        tape[position] = TapeOp(T_STORE, Int32(cache_offset >> 32), Int(cache_offset & 0xffffffff), 0.0)
    end
    return nothing
end

# --- Lista postfija con operaciones vectoriales (aprobadas por el profesor) ---------
# Cada instruccion de la lista es una operacion vectorial sobre VECTOR_ROWS filas: apilar
# la columna de una variable, sumar dos columnas, etc. Cada lugar de la pila es un vector
# de VECTOR_ROWS valores (la pila es un solo Vector: el lugar p ocupa
# (p-1)*VECTOR_ROWS+1 .. p*VECTOR_ROWS). Son las mismas operaciones, y la suma del error se
# hace fila por fila en el mismo orden, con el mismo corte: el MSE es identico bit a bit.
# El costo de decidir cada instruccion se reparte entre las filas del vector, asi que la
# lista conviene tambien en los arboles largos.
const VECTOR_ROWS = 64

function _run_tape_vector!(tape::Vector{TapeOp}, stack::Vector{Float64},
                          blocks::Vector{Vector{Float64}}, cols::Matrix{Float64},
                          group_start::Int, group_rows::Int)
    slot_size = VECTOR_ROWS
    slots_used = 0
    @inbounds for instruction in tape
        code = instruction.code
        if code == T_VAR
            slot_start = slots_used * slot_size
            slots_used += 1
            variable = Int(instruction.arg)
            for row in 1:group_rows
                stack[slot_start + row] = cols[group_start + row, variable]
            end
        elseif code == T_CONST
            slot_start = slots_used * slot_size
            slots_used += 1
            constant = instruction.value
            for row in 1:group_rows
                stack[slot_start + row] = constant
            end
        elseif code == T_CACHE
            slot_start = slots_used * slot_size
            slots_used += 1
            block = blocks[instruction.arg]
            cache_start = instruction.start + group_start
            for row in 1:group_rows
                stack[slot_start + row] = block[cache_start + row]
            end
        elseif code == T_STORE
            slot_start = (slots_used - 1) * slot_size
            block = blocks[instruction.arg]
            cache_start = instruction.start + group_start
            for row in 1:group_rows
                block[cache_start + row] = stack[slot_start + row]
            end
        elseif code == T_SQRT
            slot_start = (slots_used - 1) * slot_size
            for row in 1:group_rows
                stack[slot_start + row] = protected_sqrt(stack[slot_start + row])
            end
        else
            right_slot = (slots_used - 1) * slot_size
            slots_used -= 1
            left_slot = (slots_used - 1) * slot_size
            if code == T_ADD
                for row in 1:group_rows
                    stack[left_slot + row] = stack[left_slot + row] + stack[right_slot + row]
                end
            elseif code == T_SUB
                for row in 1:group_rows
                    stack[left_slot + row] = stack[left_slot + row] - stack[right_slot + row]
                end
            elseif code == T_MUL
                for row in 1:group_rows
                    stack[left_slot + row] = stack[left_slot + row] * stack[right_slot + row]
                end
            else
                for row in 1:group_rows
                    stack[left_slot + row] = protected_div(stack[left_slot + row], stack[right_slot + row])
                end
            end
        end
    end
    return nothing
end

# Ciclo de filas de fitness, con las predicciones de VECTOR_ROWS filas a la vez.
function _fitness_tape_vector(graph::Graph, data::Dataset, dataset_id::Int32, rows::Int,
                             stack_slots::Int, cut::Float64)::Float64
    tape = TAPE
    _resolve_stores!(tape, graph, dataset_id, rows)
    stack = TAPE_STACK
    length(stack) < VECTOR_ROWS * stack_slots && resize!(stack, VECTOR_ROWS * stack_slots)
    blocks, cols, y = graph.blocks, data.cols, data.y
    total = 0.0
    for group_start in 0:VECTOR_ROWS:(rows - 1)
        group_rows = min(VECTOR_ROWS, rows - group_start)
        _run_tape_vector!(tape, stack, blocks, cols, group_start, group_rows)
        @inbounds for row in 1:group_rows  # stack[1:group_rows] = prediccion de las filas del vector
            difference = y[group_start + row] - stack[row]
            squared = difference * difference
            if !isfinite(squared)
                _abandon_filling!(graph)
                return Inf
            end
            total += squared
            if !isfinite(total) || total / rows > cut
                _abandon_filling!(graph)
                return Inf
            end
        end
    end
    for node in graph.filling
        @inbounds graph.cache_id[node] = dataset_id  # cache completo para todas las filas
    end
    empty!(graph.filling)
    return total / rows
end

"""
MSE (como el pseudocodigo del manual): el arbol se traduce a una lista postfija y se
evalua con operaciones vectoriales de VECTOR_ROWS filas; el error se suma fila por fila,
en orden. Mismas operaciones y mismo orden de suma que A y B: el MSE es identico bit a bit.

Cache de resultados: los subarboles de tamano >= cache_min_size guardan su resultado desde
la primera vez (NO_CACHE lo desactiva), y con `reuse_min_size = K > 0` los de K nodos o
mas (y menos de cache_min_size) lo guardan la segunda vez que se evaluan. No cambia el MSE.

Con `cut` finito, deja de evaluar en cuanto el MSE parcial (suma/n) supera `cut`: las
filas restantes solo pueden sumar, asi que el MSE final seria mayor; devuelve +Inf.
"""
function fitness(tree::Tree, data::Dataset, cache_min_size::Integer=DEFAULT_CACHE_MIN_SIZE;
                 cut::Float64=Inf, reuse_min_size::Integer=0)::Float64
    graph = _track!(tree.graph)
    root_record = graph.nodes[tree.root]
    width = nvariables(data)
    # Indices de variable validados UNA vez por arbol (el mayor esta en la raiz).
    _maxvar(root_record) <= width || throw(ArgumentError("Indice de variable fuera del vector"))
    _abandon_filling!(graph)  # por si una evaluacion anterior se interrumpio
    rows = nrows(data)
    dataset_id = Int32(data.id)
    if !_isdirect(root_record)
        clipped_min_size = Int(min(cache_min_size, typemax(Int32) + 1))
        reuse_size = cache_min_size >= NO_CACHE ? 0 : Int(reuse_min_size)
        empty!(TAPE)
        _compile!(TAPE, graph, tree.root, dataset_id, clipped_min_size, reuse_size)
        return _fitness_tape_vector(graph, data, dataset_id, rows, Int(root_record.height) + 2, cut)
    end
    # Raiz que se lee directo (constante, variable o plegada): no hace falta lista.
    total = 0.0
    @inbounds for i in 1:rows
        row = width == 0 ? ZERO_ROW : data.rows[i]
        difference = data.y[i] - _direct(root_record, row)
        squared = difference * difference
        isfinite(squared) || return Inf
        total += squared
        (!isfinite(total) || total / rows > cut) && return Inf
    end
    return total / rows
end

"""
Tamano minimo de subarbol que guarda cache desde que se crea. Con operaciones vectoriales
recalcular es tan barato que S = 2^(max_depth + 1): ningun arbol llega a ese tamano (tiene a
lo mas 2^(max_depth + 1) - 1 nodos), asi que solo guardan cache los subarboles que se reusan
(`reuse_min_size`). Da 256, 1024 y 8192 en profundidades 7, 9 y 12.
S crece si la estimacion del cache pasa de 4 veces `cache_mb` megabytes (estimacion muy
conservadora: poblacion + descendientes, arboles grow_full); la memoria real la acota la
compactacion del grafo (cache > 2 * cache_mb).
"""
function auto_cache_min_size(population::Integer, max_depth::Integer, rows::Integer,
                             cache_mb::Integer)
    cache_mb <= 0 && return NO_CACHE
    budget = cache_mb * 2.0^20
    expected_nodes = sum(1.8^level for level in 0:max_depth)
    min_size = 2^(max_depth + 1)
    while min_size < 2^20 && 2.0 * population * expected_nodes / min_size * rows * 8.0 > 4.0 * budget
        min_size *= 2
    end
    return min_size
end

# ---------------------------------------------------------------------------
# Generacion (mismas reglas y mismo consumo del generador que A)
# ---------------------------------------------------------------------------
@inline random_constant(rng::AbstractRNG) = 2.0 * rand(rng) - 1.0  # igual que A

# El padre se reserva ANTES que sus hijos: el arbol queda en memoria en preorden. El
# generador se consume igual que en A: operador, hijo izquierdo, hijo derecho.
function _grow!(graph::Graph, remaining::Int, nvars::Int, rng::AbstractRNG, full::Bool)::Int32
    if remaining == 0 || (!full && rand(rng, 0:3) == 0)
        if nvars == 0 || rand(rng, 0:1) == 0
            return const_node(graph, random_constant(rng))
        end
        return var_node(graph, rand(rng, 1:nvars))
    end
    operator = RANDOM_OPS[rand(rng, 1:5)]
    parent = _push!(graph, NodeRec(Int32(0), Int32(0), Int32(0), Int16(0), operator, 0x00, 0.0))
    left = _grow!(graph, remaining - 1, nvars, rng, full)
    right = operator == OP_SQRT ? Int32(0) : _grow!(graph, remaining - 1, nvars, rng, full)
    @inbounds graph.nodes[parent] = _op_record(graph, operator, left, right)
    return parent
end

_check_depth(depth::Integer) = depth >= 0 || throw(ArgumentError("La profundidad debe ser >= 0"))

"Arbol con profundidad de A LO MAS `depth`."
function grow_random(depth::Integer, no_variables::Integer, rng::AbstractRNG;
                     graph::Graph=DEFAULT_GRAPH)::Tree
    _check_depth(depth)
    return Tree(graph, _grow!(graph, Int(depth), Int(no_variables), rng, false))
end

"Arbol cuyas hojas estan TODAS exactamente a profundidad `depth`."
function grow_full(depth::Integer, no_variables::Integer, rng::AbstractRNG;
                   graph::Graph=DEFAULT_GRAPH)::Tree
    _check_depth(depth)
    return Tree(graph, _grow!(graph, Int(depth), Int(no_variables), rng, true))
end

"Nodos esperados de grow_full(depth): sum 1.8^k (operador binario 4/5, sqrt 1/5)."
_expected_full_size(depth::Integer) = sum(1.8^level for level in 0:depth)

# ---------------------------------------------------------------------------
# Navegacion y copia de camino
# ---------------------------------------------------------------------------
"k-esimo nodo en PREORDEN (1 = raiz; luego subarbol izquierdo y derecho, como A) y su profundidad."
function _node_at(nodes::Vector{NodeRec}, root::Int32, position::Int)
    node = root
    depth = 0
    while position > 1
        record = @inbounds nodes[node]
        position -= 1
        left_size = Int(@inbounds(nodes[record.left]).size)
        if position <= left_size
            node = record.left
        else
            position -= left_size
            node = record.right
        end
        depth += 1
    end
    return node, depth
end

"Arbol igual a `node` con el nodo numero `position` (preorden) cambiado por `replacement`. Solo crea el camino."
function _replace!(graph::Graph, node::Int32, position::Int, replacement::Int32)::Int32
    position == 1 && return replacement
    record = @inbounds graph.nodes[node]
    position -= 1
    left_size = Int(@inbounds(graph.nodes[record.left]).size)
    if position <= left_size
        new_left = _replace!(graph, record.left, position, replacement)
        return _push!(graph, _op_record(graph, record.kind, new_left, record.right))
    end
    new_right = _replace!(graph, record.right, position - left_size, replacement)
    return _push!(graph, _op_record(graph, record.kind, record.left, new_right))
end

# ---------------------------------------------------------------------------
# Operadores geneticos (mismo consumo del generador que A)
# ---------------------------------------------------------------------------
"Intercambia un subarbol de cada padre. Los padres no cambian (sus nodos son inmutables)."
function crossover(parent_a::Tree, parent_b::Tree, rng::AbstractRNG)
    graph = _same_graph(parent_a, parent_b)
    point_a = rand(rng, 1:node_count(parent_a))
    point_b = rand(rng, 1:node_count(parent_b))
    sub_a, _ = _node_at(graph.nodes, parent_a.root, point_a)
    sub_b, _ = _node_at(graph.nodes, parent_b.root, point_b)
    return Tree(graph, _replace!(graph, parent_a.root, point_a, sub_b)),
           Tree(graph, _replace!(graph, parent_b.root, point_b, sub_a))
end

"Reemplaza un subarbol por uno nuevo de grow_random."
function mutation(parent::Tree, no_variables::Integer, rng::AbstractRNG,
                  new_subtree_max_depth::Integer=3)
    _check_depth(new_subtree_max_depth)
    graph = parent.graph
    replacement = _grow!(graph, rand(rng, 0:Int(new_subtree_max_depth)), Int(no_variables), rng, false)
    point = rand(rng, 1:node_count(parent))
    return Tree(graph, _replace!(graph, parent.root, point, replacement))
end

"Dos subarboles son iguales: misma forma, mismos operadores, mismas variables y constantes con los mismos bits."
function _same_subtree(nodes::Vector{NodeRec}, node_x::Int32, node_y::Int32)::Bool
    node_x == node_y && return true
    record_x = @inbounds nodes[node_x]
    record_y = @inbounds nodes[node_y]
    (record_x.kind == record_y.kind && record_x.size == record_y.size) || return false
    record_x.kind == K_CONST && return reinterpret(UInt64, record_x.value) == reinterpret(UInt64, record_y.value)
    record_x.kind == K_VAR && return record_x.left == record_y.left
    _same_subtree(nodes, record_x.left, record_y.left) || return false
    return record_x.right == 0 || _same_subtree(nodes, record_x.right, record_y.right)
end

# Crossover protegido que ademas, con detect = true, avisa si un hijo es copia exacta de un
# padre (COPY_PARENTS o COPY_SWAPPED) y en ese caso devuelve los padres mismos, sin crear
# nodos. Solo compara: consume el generador igual y los hijos son los mismos arboles.
function _protected_crossover(parent_a::Tree, parent_b::Tree, max_depth::Integer, rng::AbstractRNG,
                              detect::Bool)
    _check_depth(max_depth)
    (tree_depth(parent_a) > max_depth || tree_depth(parent_b) > max_depth) &&
        throw(ArgumentError("Un padre supera max_depth"))
    graph = _same_graph(parent_a, parent_b)
    nodes = graph.nodes
    size_a, size_b = node_count(parent_a), node_count(parent_b)
    for _ in 1:PROTECTED_ATTEMPTS
        point_a = rand(rng, 1:size_a)
        point_b = rand(rng, 1:size_b)
        sub_a, depth_a = _node_at(nodes, parent_a.root, point_a)
        sub_b, depth_b = _node_at(nodes, parent_b.root, point_b)
        if depth_a + Int(@inbounds(nodes[sub_b]).height) <= max_depth &&
           depth_b + Int(@inbounds(nodes[sub_a]).height) <= max_depth
            if detect
                (point_a == 1 && point_b == 1) && return (parent_b, parent_a, COPY_SWAPPED)
                _same_subtree(nodes, sub_a, sub_b) && return (parent_a, parent_b, COPY_PARENTS)
            end
            return (Tree(graph, _replace!(graph, parent_a.root, point_a, sub_b)),
                    Tree(graph, _replace!(graph, parent_b.root, point_b, sub_a)), COPY_NONE)
        end
    end
    return (parent_b, parent_a, detect ? COPY_SWAPPED : COPY_NONE)
end

"""
Crossover cuyos hijos no superan max_depth: el intercambio i <-> j es valido si
prof_A(i) + altura_B(j) <= max y prof_B(j) + altura_A(i) <= max (misma regla que A
y B: 128 intentos y, si ninguno sirve, intercambio de raices).
"""
function depth_protected_crossover(parent_a::Tree, parent_b::Tree, max_depth::Integer, rng::AbstractRNG)
    child1, child2, _ = _protected_crossover(parent_a, parent_b, max_depth, rng, false)
    return child1, child2
end

# Mutacion protegida que, con detect = true, avisa si el subarbol nuevo es igual al que
# reemplaza; en ese caso devuelve el padre mismo (hijo identico, mismo MSE).
function _protected_mutation(parent::Tree, no_variables::Integer, max_depth::Integer,
                             rng::AbstractRNG, detect::Bool)
    _check_depth(max_depth)
    tree_depth(parent) > max_depth && throw(ArgumentError("El padre supera max_depth"))
    graph = parent.graph
    point = rand(rng, 1:node_count(parent))
    old_subtree, point_depth = _node_at(graph.nodes, parent.root, point)
    budget = Int(max_depth) - point_depth
    replacement = _grow!(graph, rand(rng, 0:budget), Int(no_variables), rng, false)
    (detect && _same_subtree(graph.nodes, old_subtree, replacement)) && return (parent, true)
    return (Tree(graph, _replace!(graph, parent.root, point, replacement)), false)
end

"Mutacion cuyo subarbol nuevo cabe en el presupuesto de profundidad restante."
function depth_protected_mutation(parent::Tree, no_variables::Integer, max_depth::Integer,
                                  rng::AbstractRNG)
    return first(_protected_mutation(parent, no_variables, max_depth, rng, false))
end

# ---------------------------------------------------------------------------
# GP completo (mismo algoritmo que A y B)
# ---------------------------------------------------------------------------
Base.@kwdef struct GPOptions
    population_size::Int = 40
    max_depth::Int = 5
    generations::Int = 5
    seed::Int = 42
    cache_mb::Int = 1024         # presupuesto aproximado del cache de resultados
    cache_min_size::Int = 0      # 0 = automatico segun cache_mb; NO_CACHE = sin cache
    early_cut::Bool = true       # corte temprano exacto (--no-cut lo apaga)
    order_by_parent::Bool = true # evaluar primero los hijos de mejores padres (--no-order lo apaga)
    skip_duplicates::Bool = true # un hijo identico a su padre recibe su MSE sin evaluarse (--no-dup)
    reuse_min_size::Int = 4      # subarboles de este tamano o mas guardan cache al reusarse (0 = no)
    # Funcion (generacion, mejor_mse) llamada al terminar cada generacion (0 = poblacion
    # inicial), para mostrar el avance en vivo. No toca el generador: el GP da lo mismo.
    on_generation::Any = nothing
end

struct GPResult
    best::Tree
    best_fitness::Float64
    best_fitness_per_generation::Vector{Float64}
end

struct Individual
    score::Float64
    tree::Int32  # raiz dentro del grafo de la corrida
end

_score(individual::Individual) = individual.score

# Monticulo de maximos con los `cap` mejores MSE de los hijos ya evaluados. heap[1] es el
# (cap)-esimo mejor: solo puede bajar conforme llegan hijos.
function _record_best!(heap::Vector{Float64}, score::Float64, cap::Int)
    if length(heap) < cap
        push!(heap, score)
        position = length(heap)
        @inbounds while position > 1
            parent = position >> 1
            heap[parent] >= heap[position] && break
            heap[parent], heap[position] = heap[position], heap[parent]
            position = parent
        end
    elseif score < heap[1]
        heap[1] = score
        heap_size = length(heap)
        position = 1
        @inbounds while true
            child = 2position
            child > heap_size && break
            (child < heap_size && heap[child + 1] > heap[child]) && (child += 1)
            heap[position] >= heap[child] && break
            heap[position], heap[child] = heap[child], heap[position]
            position = child
        end
    end
    return heap
end

function _score_child!(heap::Vector{Float64}, tree::Tree, data::Dataset, cache_min_size::Int, half::Int,
                       early_cut::Bool, reuse_min_size::Int)
    cut = (early_cut && length(heap) == half) ? @inbounds(heap[1]) : Inf
    score = fitness(tree, data, cache_min_size; cut=cut, reuse_min_size=reuse_min_size)
    _record_best!(heap, score, half)
    return score
end

# Hijo que es copia exacta de un padre: su MSE es el del padre, sin evaluar las filas. Se
# registra igual que si se hubiera evaluado: con el corte temprano, fitness habria devuelto
# +Inf justo cuando el MSE pasa del corte.
function _score_copy!(heap::Vector{Float64}, parent_mse::Float64, half::Int, early_cut::Bool)
    cut = (early_cut && length(heap) == half) ? @inbounds(heap[1]) : Inf
    score = parent_mse > cut ? Inf : parent_mse
    _record_best!(heap, score, half)
    return score
end

# Copia los arboles vivos (y su cache completo) a un grafo nuevo, conservando lo que
# comparten. Se usa en corridas largas para que la memoria no crezca sin limite.
function _compact(old_graph::Graph, population::Vector{Individual}, data::Dataset)
    new_graph = _track!(Graph())
    new_index_of = zeros(Int32, length(old_graph.nodes))
    rows = nrows(data)
    dataset_id = Int32(data.id)
    for position in eachindex(population)
        individual = population[position]
        new_root = _copy_into!(new_graph, old_graph, individual.tree, new_index_of, rows, dataset_id)
        population[position] = Individual(individual.score, new_root)
    end
    return new_graph
end

function _copy_into!(new_graph::Graph, old_graph::Graph, node::Int32, new_index_of::Vector{Int32},
                     rows::Int, dataset_id::Int32)::Int32
    new_node = new_index_of[node]
    new_node != 0 && return new_node
    record = old_graph.nodes[node]
    if record.kind == K_CONST
        new_node = const_node(new_graph, record.value)
    elseif record.kind == K_VAR
        new_node = var_node(new_graph, record.left)
    else
        new_node = _push!(new_graph, record)  # reservado en preorden; los hijos se corrigen abajo
        new_left = _copy_into!(new_graph, old_graph, record.left, new_index_of, rows, dataset_id)
        new_right = record.right == 0 ? Int32(0) :
                    _copy_into!(new_graph, old_graph, record.right, new_index_of, rows, dataset_id)
        new_graph.nodes[new_node] = NodeRec(new_left, new_right, record.size, record.height,
                                            record.kind, record.flags, record.value)
        if old_graph.cache_id[node] == dataset_id
            new_graph.cache_off[new_node] = _new_slot!(new_graph, rows)
            new_block, new_start = _cache_ref(new_graph, new_node)
            old_block, old_start = _cache_ref(old_graph, node)
            copyto!(new_block, new_start + 1, old_block, old_start + 1, rows)
            new_graph.cache_id[new_node] = dataset_id
        end
    end
    new_index_of[node] = new_node
    return new_node
end
##¡full_gp
function full_gp(data::Dataset, options::GPOptions)
    population_size = options.population_size
    nvariables(data) > 0 || throw(ArgumentError("Se necesita un dataset con variables"))
    (population_size >= 4 && population_size % 4 == 0) ||
        throw(ArgumentError("population_size debe ser multiplo de 4 y >= 4"))
    _check_depth(options.max_depth)
    options.generations >= 0 || throw(ArgumentError("generations debe ser >= 0"))
    rng = Xoshiro(options.seed)
    nvars, max_depth = nvariables(data), options.max_depth
    cache_min_size = options.cache_min_size > 0 ? options.cache_min_size :
        auto_cache_min_size(population_size, max_depth, nrows(data), options.cache_mb)
    half = population_size ÷ 2
    # Grafo propio de la corrida; se reserva memoria para que no se copie al crecer.
    graph = _track!(Graph())
    expected = ceil(Int, 1.1 * population_size * _expected_full_size(max_depth)) +
               options.generations * population_size * (2 * max_depth + 16) + 1024
    sizehint!(graph.nodes, expected)
    sizehint!(graph.cache_id, expected)
    sizehint!(graph.cache_off, expected)
    # Corridas largas: compactar cuando el cache ocupa el doble del presupuesto.
    compact_values = options.cache_mb > 0 ? 2 * options.cache_mb * 2^20 ÷ 8 : typemax(Int)

    population = Individual[]
    sizehint!(population, population_size)
    for _ in 1:population_size
        root = _grow!(graph, max_depth, nvars, rng, true)
        push!(population, Individual(fitness(Tree(graph, root), data, cache_min_size;
                                             reuse_min_size=options.reuse_min_size), root))
    end

    history = Float64[]
    pool = Vector{Int32}(undef, population_size)
    pool_score = Vector{Float64}(undef, population_size)  # MSE de cada ganador del torneo
    offspring = Individual[]
    sizehint!(offspring, population_size)
    heap = Float64[]
    sizehint!(heap, half)
    children = Vector{Int32}(undef, population_size)        # hijos en orden de creacion
    parent_score = Vector{Float64}(undef, population_size)  # MSE del padre del que hereda la raiz
    child_score = Vector{Float64}(undef, population_size)
    copy_score = Vector{Float64}(undef, population_size)    # MSE del padre si el hijo es su copia (NaN = evaluar)
    detect = options.skip_duplicates
    evaluation_order = Vector{Int}(undef, population_size)
    for generation in 0:options.generations
        push!(history, minimum(_score, population))
        options.on_generation === nothing || options.on_generation(generation, history[end])
        generation == options.generations && break

        for i in 1:population_size  # torneo binario repetido
            contender_a = population[rand(rng, 1:population_size)]
            contender_b = population[rand(rng, 1:population_size)]
            winner = contender_a.score <= contender_b.score ? contender_a : contender_b
            pool[i] = winner.tree
            pool_score[i] = winner.score
        end

        # Primero se CREAN todos los hijos (mismo orden y mismo consumo del generador que
        # antes) y despues se evaluan empezando por los de mejores padres: el umbral del
        # corte temprano baja antes y se corta mas. El orden de evaluacion no cambia el MSE
        # de ningun sobreviviente ni el orden de creacion (que decide los empates).
        empty!(offspring)
        empty!(heap)
        child_count = 0
        for _ in 1:(population_size ÷ 4)  # N/2 hijos por crossover
            parent_slot1 = rand(rng, 1:population_size)
            parent_slot2 = rand(rng, 1:population_size)
            child1, child2, copy_kind = _protected_crossover(Tree(graph, pool[parent_slot1]),
                                                             Tree(graph, pool[parent_slot2]), max_depth,
                                                             rng, detect)
            child_count += 1
            children[child_count] = child1.root
            parent_score[child_count] = pool_score[parent_slot1]  # child1 conserva la raiz de su primer padre
            copy_score[child_count] = copy_kind == COPY_PARENTS ? pool_score[parent_slot1] :
                                      copy_kind == COPY_SWAPPED ? pool_score[parent_slot2] : NaN
            child_count += 1
            children[child_count] = child2.root
            parent_score[child_count] = pool_score[parent_slot2]
            copy_score[child_count] = copy_kind == COPY_PARENTS ? pool_score[parent_slot2] :
                                      copy_kind == COPY_SWAPPED ? pool_score[parent_slot1] : NaN
        end
        for _ in 1:(population_size ÷ 2)  # N/2 hijos por mutacion
            parent_slot = rand(rng, 1:population_size)
            mutant, is_copy = _protected_mutation(Tree(graph, pool[parent_slot]), nvars, max_depth, rng, detect)
            child_count += 1
            children[child_count] = mutant.root
            parent_score[child_count] = pool_score[parent_slot]
            copy_score[child_count] = is_copy ? pool_score[parent_slot] : NaN
        end
        if options.order_by_parent
            sortperm!(evaluation_order, parent_score; alg=MergeSort)  # estable
        else
            evaluation_order .= 1:population_size  # orden de creacion
        end
        for i in evaluation_order
            child_score[i] = isnan(copy_score[i]) ?
                _score_child!(heap, Tree(graph, children[i]), data, cache_min_size, half, options.early_cut,
                              options.reuse_min_size) :
                _score_copy!(heap, copy_score[i], half, options.early_cut)
        end
        for i in 1:population_size
            push!(offspring, Individual(child_score[i], children[i]))
        end

        # Reemplazo 50/50 (orden estable: mismos empates que A).
        sort!(population; by=_score, alg=MergeSort)
        sort!(offspring; by=_score, alg=MergeSort)
        population = vcat(population[1:half], offspring[1:half])
        if graph.cache_values > compact_values
            graph = _compact(graph, population, data)
        end
    end
    best = population[argmin(map(_score, population))]
    return GPResult(Tree(graph, best.tree), best.score, history)
end

# ---------------------------------------------------------------------------
# Benchmark de crossover (mismo protocolo que A y B)
# ---------------------------------------------------------------------------
struct CrossoverTiming
    depth::Int
    trees::Int
    resident_trees::Int
    crossovers::Int
    seconds::Float64
    mean_seconds_per_crossover::Float64
    mean_nodes_per_tree::Float64
end

"""
Los `trees` padres (grow_full) estan en memoria AL MISMO TIEMPO (batch_pairs = 0;
con poca RAM, batch_pairs = 2500 deja 5000 a la vez). Se cronometra SOLO el
crossover; los hijos se sueltan cada 16 cruces, fuera del cronometro.
"""
function benchmark_crossover(trees::Integer, depth::Integer, no_variables::Integer;
                             seed::Integer=42, batch_pairs::Integer=0)
    (trees >= 2 && iseven(trees) && no_variables >= 1 && batch_pairs >= 0) ||
        throw(ArgumentError("trees debe ser par >= 2, variables >= 1 y batch_pairs >= 0"))
    _check_depth(depth)
    rng = Xoshiro(seed)
    pairs = trees ÷ 2
    per_batch = (batch_pairs == 0 || batch_pairs > pairs) ? pairs : Int(batch_pairs)
    measured = 0.0
    total_nodes = 0
    parents = Tuple{Int32, Int32}[]
    offset = 0
    while offset < pairs
        pairs_in_batch = min(per_batch, pairs - offset)
        empty!(parents)
        # Grafo nuevo por tanda: la tanda anterior se libera (fuera del cronometro).
        graph = Graph()
        sizehint!(graph.nodes, ceil(Int, 2.1 * pairs_in_batch * _expected_full_size(depth)) +
                           2 * CHILDREN_CHUNK * (depth + 2) + 1024)
        for _ in 1:pairs_in_batch
            parent1 = _grow!(graph, Int(depth), Int(no_variables), rng, true)
            parent2 = _grow!(graph, Int(depth), Int(no_variables), rng, true)
            total_nodes += Int(graph.nodes[parent1].size) + Int(graph.nodes[parent2].size)
            push!(parents, (parent1, parent2))
        end
        GC.gc()  # fuera del cronometro
        mark = length(graph.nodes)
        for chunk_start in 1:CHILDREN_CHUNK:pairs_in_batch
            chunk_stop = min(pairs_in_batch, chunk_start + CHILDREN_CHUNK - 1)
            start_ns = time_ns()
            for pair in chunk_start:chunk_stop
                parent1, parent2 = @inbounds parents[pair]
                crossover(Tree(graph, parent1), Tree(graph, parent2), rng)
            end
            measured += (time_ns() - start_ns) / 1e9
            _truncate!(graph, mark)  # hijos soltados fuera del cronometro
        end
        offset += pairs_in_batch
    end
    return CrossoverTiming(depth, trees, 2 * per_batch, pairs, measured, measured / pairs,
                           total_nodes / trees)
end

# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
function _throws(action)
    try
        action()
        return false
    catch caught
        return caught isa ArgumentError
    end
end

function _throws_any(action)
    try
        action()
        return false
    catch
        return true
    end
end

# Metadatos guardados == recalculados, en todo el subarbol.
function _metadata_ok(graph::Graph, node::Int32)
    record = graph.nodes[node]
    record.kind <= K_VAR && return record.size == 1 && record.height == 0
    left_record = graph.nodes[record.left]
    size = 1 + Int(left_record.size)
    height = Int(left_record.height)
    max_variable = _maxvar(left_record)
    is_constant = _isconst(left_record)
    if record.right != 0
        right_record = graph.nodes[record.right]
        size += Int(right_record.size)
        height = max(height, Int(right_record.height))
        max_variable = max(max_variable, _maxvar(right_record))
        is_constant &= _isconst(right_record)
    end
    folded = (record.flags & FOLDED) != 0
    ok = record.size == size && record.height == height + 1 && folded == is_constant &&
         (folded || _maxvar(record) == max_variable)
    return ok && _metadata_ok(graph, record.left) && (record.right == 0 || _metadata_ok(graph, record.right))
end
_metadata_ok(tree::Tree) = _metadata_ok(tree.graph, tree.root)

function _count_nodes(graph::Graph, node::Int32)
    record = graph.nodes[node]
    record.kind <= K_VAR && return 1
    return 1 + _count_nodes(graph, record.left) + (record.right == 0 ? 0 : _count_nodes(graph, record.right))
end

function _leaf_depths(graph::Graph, node::Int32, depth, out)
    record = graph.nodes[node]
    if record.kind <= K_VAR
        push!(out, depth)
    else
        _leaf_depths(graph, record.left, depth + 1, out)
        record.right == 0 || _leaf_depths(graph, record.right, depth + 1, out)
    end
    return out
end

function _reference_mse(tree, xs, ys)
    total = 0.0
    for row_index in eachindex(ys)
        difference = ys[row_index] - eval_row(tree, xs[row_index])
        total += difference * difference
        isfinite(total) || return Inf
    end
    return total / length(ys)
end

# Cada subarbol plegado vale, bit a bit, lo mismo que recorrerlo; y esta plegado si y
# solo si no tiene variables.
function _folding_ok(graph::Graph, node::Int32)
    record = graph.nodes[node]
    record.kind <= K_VAR && return true
    subtree = Tree(graph, node)
    folded = (record.flags & FOLDED) != 0
    folded == !occursin('x', expression(subtree)) || return false
    folded && !(record.value === eval_row(subtree, Float64[])) && return false
    return _folding_ok(graph, record.left) && (record.right == 0 || _folding_ok(graph, record.right))
end

# Los operadores de un arbol nuevo estan en preorden: cada operador va despues de su
# padre y su hijo izquierdo (si no es una variable compartida) va justo despues de el.
function _preorder_ok(graph::Graph, node::Int32)
    record = graph.nodes[node]
    record.kind <= K_VAR && return true
    left_record = graph.nodes[record.left]
    (left_record.kind == K_VAR || record.left == node + 1) || return false
    record.right == 0 || graph.nodes[record.right].kind == K_VAR || record.right > record.left || return false
    return _preorder_ok(graph, record.left) && (record.right == 0 || _preorder_ok(graph, record.right))
end

function run_tests(; verbose::Bool=false)
    passed = Ref(0)
    function check(condition::Bool, description::AbstractString)
        condition || error("Fallo en prueba: $description")
        passed[] += 1
        verbose && println("  ok  ", description)
    end
    rng = Xoshiro(42)
    g = DEFAULT_GRAPH

    # --- Parte 1: representacion, expression, eval, MSE ---------------------
    check(sizeof(NodeRec) == 24 && isbitstype(NodeRec), "registro de nodo de 24 bytes sin punteros")
    formula = Tree(g, op_node(g, OP_ADD, var_node(g, 1),
                              op_node(g, OP_MUL, var_node(g, 2), const_node(g, 0.5))))
    check(expression(formula) == "(x1 + (x2 * 0.5))", "expression")
    check(eval_row(formula, [2.0, 3.0]) == 3.5, "eval_row (x1 + x2*0.5) en [2, 3] = 3.5")
    check(node_count(formula) == 5 && tree_depth(formula) == 2, "tamano y profundidad")
    check(var_node(g, 2) == var_node(g, 2), "las variables se comparten")
    check(_throws(() -> op_node(g, OP_ADD, const_node(g, 1.0))), "binario sin hijo derecho es rechazado")
    check(_throws(() -> op_node(g, 0x07, const_node(g, 1.0), const_node(g, 2.0))),
          "codigo de operacion invalido")
    check(_throws(() -> var_node(g, 0)), "indice de variable 0 rechazado")

    exact = Dataset([[2.0, 3.0], [1.0, 2.0]], [3.5, 2.0])
    manual = Dataset([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [2.0, 0.5, 1.0]], [2.5, 1.0, 3.5])
    check(fitness(formula, exact) == 0.0, "MSE cero")
    expected = ((2.5 - 2.0)^2 + (1.0 - 0.5)^2 + (3.5 - 2.25)^2) / 3
    check(isapprox(fitness(formula, manual), expected), "MSE de la tabla del manual")
    check(eval_row(parse_expression("(1 / 0)"), Float64[]) == 1e12, "division protegida")
    check(eval_row(parse_expression("sqrt(-5)"), Float64[]) == 0.0, "sqrt protegida")
    check(fitness(parse_expression("((x1 * 1e300) * 1e300)"), exact) == Inf,
          "MSE no finito = +Inf")
    check(_throws(() -> fitness(parse_expression("(x3 + 1)"), exact, 1)), "variable fuera de rango")
    check(expression(parse_expression("sqrt((x3 / -0.25))")) == "sqrt((x3 / -0.25))",
          "parse con constante negativa")
    check(_throws(() -> Dataset([[1.0, 2.0], [1.0]], [1.0, 2.0])), "Dataset inconsistente")
    for (text, header_ok) in (("x1,x2,y\n1,2,3\n", true), ("1,abc,3\n4,5,6\n", false),
                              ("x1,x2,y\n1,2,\n", false))
        mktemp() do path, io
            write(io, text)
            close(io)
            check(header_ok ? nrows(read_csv(path)) == 1 : _throws_any(() -> read_csv(path)),
                  "lector CSV: $(repr(text))")
        end
    end

    # --- Parte 2: generacion -----------------------------------------------
    for depth in 0:8, nvars in (1, 2, 5)
        full = grow_full(depth, nvars, rng)
        rnd = grow_random(depth, nvars, rng)
        check(tree_depth(full) == depth && _metadata_ok(full), "grow_full profundidad exacta")
        check(tree_depth(rnd) <= depth && _metadata_ok(rnd), "grow_random profundidad maxima")
        check(node_count(full) == _count_nodes(g, full.root), "tamano guardado = tamano real")
        check(_preorder_ok(g, full.root) && _preorder_ok(g, rnd.root), "arboles nuevos en preorden")
        back = parse_expression(expression(full, 17))
        check(expression(back, 17) == expression(full, 17), "expression(17) -> parse sin perdida")
    end
    deep6 = grow_full(6, 3, rng)
    check(unique(_leaf_depths(g, deep6.root, 0, Int[])) == [6],
          "grow_full: TODAS las hojas a profundidad exacta")

    # --- Plegado de constantes ------------------------------------------------
    folded = parse_expression("((sqrt(0.25) + 0.1) * (x1 - (1 / 0)))")
    fr = g.nodes[folded.root]
    L, R = g.nodes[fr.left], g.nodes[fr.right]
    check((L.flags & FOLDED) != 0 && L.value === 0.6 && (fr.flags & FOLDED) == 0 &&
          (R.flags & FOLDED) == 0 && (g.nodes[R.right].flags & FOLDED) != 0 &&
          g.nodes[R.right].value === 1e12, "plegado de constantes: valores y marcas")
    check(expression(folded) == "((sqrt(0.25) + 0.1) * (x1 - (1 / 0)))" && node_count(folded) == 10,
          "el plegado no cambia expression ni tamano")
    folding_ok = true
    for t in 1:300
        tree = grow_random(1 + t % 10, t % 4, rng)  # 0 variables = arbol solo de constantes
        folding_ok &= _folding_ok(g, tree.root)
    end
    check(folding_ok, "cada subarbol constante vale lo mismo, bit a bit, que recorrerlo")
    big = parse_expression("((1e300 * 1e300) - (1e300 * 1e300))")  # Inf - Inf = NaN
    check((g.nodes[big.root].flags & FOLDED) != 0 && isnan(g.nodes[big.root].value) &&
          fitness(big, exact) == Inf, "constante no finita: MSE = +Inf como sin plegado")

    # --- Cache: mismo MSE bit a bit con y sin cache, en frio y en caliente ---
    r2 = Xoshiro(7)
    xs = [[(i % 17 == 0) ? 0.0 : (6.0 * rand(r2) - 3.0) * 10.0^rand(r2, (-8, 0, 0, 3))
           for _ in 1:3] for i in 1:150]
    ys = [6.0 * rand(r2) - 3.0 for _ in 1:150]
    hard = Dataset(xs, ys)
    other = Dataset(xs[1:40], ys[41:80])
    mismatches = 0
    let graph = g
        trees = [grow_random(1 + t % 9, 3, rng; graph=graph) for t in 1:200]
        for t in trees
            ref = _reference_mse(t, xs, ys)
            ref_other = _reference_mse(t, xs[1:40], ys[41:80])
            for S in (NO_CACHE, 1, 4, 16)
                fitness(t, hard, S) === ref || (mismatches += 1)   # frio o caliente
                fitness(t, hard, S) === ref || (mismatches += 1)   # caliente
                fitness(t, other, S) === ref_other || (mismatches += 1)  # otro dataset
            end
        end
        # Hijos evaluados con los padres ya en cache (se calienta el cache primero).
        foreach(t -> fitness(t, hard, 1), trees)
        for _ in 1:200
            a, b = trees[rand(rng, 1:200)], trees[rand(rng, 1:200)]
            c, d = crossover(a, b, rng)
            m = mutation(a, 3, rng)
            for t in (c, d, m)
                fitness(t, hard, 1) === _reference_mse(t, xs, ys) || (mismatches += 1)
            end
        end
    end
    check(mismatches == 0, "MSE con cache == sin cache == referencia, bit a bit")

    # --- Corte temprano: si devuelve un numero, es el MSE exacto ---------------
    cut_ok = true
    for t in 1:300
        tree = grow_random(1 + t % 8, 3, rng)
        exact_mse = _reference_mse(tree, xs, ys)
        cut = 10.0^rand(rng, -2:4)
        s = fitness(tree, hard, 4; cut=cut)
        cut_ok &= isinf(s) ? (exact_mse > cut || isinf(exact_mse)) : (s === exact_mse && s <= cut)
    end
    check(cut_ok, "corte temprano: MSE exacto o +Inf solo si el MSE real supera el corte")

    # --- Lista postfija vectorial y cache al reusarse: mismo MSE bit a bit -------
    # 150 filas (dos vectores llenos y uno de 22) y 40 (uno incompleto); en frio, la
    # segunda vez (cuando los subarboles chicos guardan cache) y en caliente; con otro
    # dataset; arboles grandes (grow_full de profundidad 9), corte temprano e hijos con los
    # padres en cache.
    vector_bad = 0
    let graph = Graph()
        trees = [grow_random(1 + t % 9, 3, rng; graph=graph) for t in 1:120]
        append!(trees, [grow_full(9, 3, rng; graph=graph) for _ in 1:4])
        for t in trees, S in (NO_CACHE, 1, 4, 16), reuse in (0, 2, 4)
            ref = _reference_mse(t, xs, ys)
            for _ in 1:3
                fitness(t, hard, S; reuse_min_size=reuse) === ref || (vector_bad += 1)
            end
            fitness(t, other, S; reuse_min_size=reuse) ===
                _reference_mse(t, xs[1:40], ys[41:80]) || (vector_bad += 1)
        end
        for t in trees
            exact_mse = _reference_mse(t, xs, ys)
            cut = 10.0^rand(rng, -2:4)
            s = fitness(t, hard, 4; cut=cut, reuse_min_size=2)
            (isinf(s) ? (exact_mse > cut || isinf(exact_mse)) : (s === exact_mse && s <= cut)) ||
                (vector_bad += 1)
        end
        for _ in 1:300
            a, b = trees[rand(rng, 1:length(trees))], trees[rand(rng, 1:length(trees))]
            c, d = crossover(a, b, rng)
            for t in (c, d, mutation(a, 3, rng)), _ in 1:2
                fitness(t, hard, 16; reuse_min_size=4) === _reference_mse(t, xs, ys) ||
                    (vector_bad += 1)
            end
        end
    end
    blowup = "(x1 / 0)"
    for _ in 1:6
        blowup = "($blowup * $blowup)"
    end
    for text in ("sqrt(($blowup - $blowup))", "($blowup - $blowup)", "sqrt((x1 * x2))")
        t = parse_expression(text; graph=_track!(Graph()))
        fitness(t, hard, 1) === _reference_mse(t, xs, ys) ||
            (vector_bad += 1)
    end
    check(vector_bad == 0, "lista postfija vectorial == referencia, bit a bit")
    nested = parse_expression("((x1 + x2) * (x2 - 0.5))"; graph=_track!(Graph()))
    fitness(nested, hard, 16; reuse_min_size=2)  # primera vez: solo se marcan
    empty!(TAPE)
    _compile!(TAPE, nested.graph, nested.root, Int32(hard.id), 16, 2)
    check(count(op -> op.code == T_STORE, TAPE) == 1,
          "cache al reusarse: solo guarda el subarbol chico mas externo")

    # --- Crossover y mutacion: copia de camino --------------------------------
    a, b = grow_full(4, 2, rng), grow_full(3, 2, rng)
    old_a, old_b = expression(a, 17), expression(b, 17)
    for _ in 1:200
        before = length(g.nodes)
        c, d = crossover(a, b, rng)
        check(node_count(c) + node_count(d) == node_count(a) + node_count(b),
              "crossover conserva el total de nodos")
        check(_metadata_ok(c) && _metadata_ok(d), "metadatos correctos en los hijos")
        check(length(g.nodes) - before <= tree_depth(a) + tree_depth(b),
              "copia de camino: solo se crean los nodos del camino")
        m = mutation(a, 2, rng)
        check(_metadata_ok(m), "mutacion con metadatos correctos")
        x, y = depth_protected_crossover(a, b, 4, rng)
        check(tree_depth(x) <= 4 && tree_depth(y) <= 4, "crossover protegido")
        check(tree_depth(depth_protected_mutation(a, 2, 4, rng)) <= 4, "mutacion protegida")
    end
    check(expression(a, 17) == old_a && expression(b, 17) == old_b,
          "los operadores no alteran a los padres")
    for _ in 1:100
        p1, p2 = grow_full(5, 2, rng), grow_full(5, 2, rng)
        c1, c2 = depth_protected_crossover(p1, p2, 5, rng)
        check(tree_depth(c1) <= 5 && tree_depth(c2) <= 5, "crossover protegido al limite")
        check(tree_depth(depth_protected_mutation(p1, 2, 5, rng)) <= 5,
              "mutacion protegida al limite")
    end
    deep = grow_full(6, 2, rng)
    check(_throws(() -> depth_protected_crossover(deep, b, 4, rng)),
          "padre que supera max_depth es rechazado")
    check(expression(deep_copy_tree(deep), 17) == expression(deep, 17), "copia profunda de prueba")
    check(_throws(() -> crossover(a, grow_full(3, 2, rng; graph=Graph()), rng)),
          "no se mezclan arboles de grafos distintos")

    # Deteccion de hijos que copian a un padre: mismos hijos (mismo texto), mismo consumo
    # del generador, y cuando se reporta una copia, el hijo es el padre que dice.
    let r1 = Xoshiro(11), r2 = Xoshiro(11), copies = 0, ok = true
        for t in 1:3000
            p1 = grow_random(1 + t % 4, 2, r1)
            p2 = grow_random(1 + (t ÷ 4) % 4, 2, r1)
            q1 = grow_random(1 + t % 4, 2, r2)
            q2 = grow_random(1 + (t ÷ 4) % 4, 2, r2)
            c1, c2, copied = _protected_crossover(p1, p2, 4, r1, true)
            d1, d2 = depth_protected_crossover(q1, q2, 4, r2)
            ok &= expression(c1, 17) == expression(d1, 17) && expression(c2, 17) == expression(d2, 17)
            if copied == COPY_PARENTS
                copies += 1
                ok &= c1.root == p1.root && c2.root == p2.root
            elseif copied == COPY_SWAPPED
                copies += 1
                ok &= c1.root == p2.root && c2.root == p1.root
            end
            m, same = _protected_mutation(p1, 2, 4, r1, true)
            n = depth_protected_mutation(q1, 2, 4, r2)
            ok &= expression(m, 17) == expression(n, 17)
            if same
                copies += 1
                ok &= m.root == p1.root
            end
        end
        ok &= rand(r1, UInt64) == rand(r2, UInt64)
        check(ok && copies > 0, "deteccion de hijos que copian a un padre")
    end
    check(!_same_subtree(g.nodes, parse_expression("(x1 + 0)").root, parse_expression("(x1 + -0)").root),
          "constantes iguales solo con los mismos bits")

    # --- GP completo --------------------------------------------------------
    check(_throws(() -> full_gp(exact, GPOptions(generations=-1))), "generaciones negativas rechazadas")
    run = full_gp(exact, GPOptions(population_size=24, max_depth=3, generations=3))
    h = run.best_fitness_per_generation
    check(length(h) == 4, "historial de fitness")
    check(all(h[i] <= h[i-1] for i in 2:length(h)), "elitismo: el mejor MSE no aumenta")
    same_run(r1, r2) = r1.best_fitness_per_generation == r2.best_fitness_per_generation &&
                       expression(r1.best, 17) == expression(r2.best, 17) &&
                       r1.best_fitness === r2.best_fitness
    seen = Tuple{Int,Float64}[]
    again = full_gp(exact, GPOptions(population_size=24, max_depth=3, generations=3,
                                     on_generation=(g, mse) -> push!(seen, (g, mse))))
    check(first.(seen) == 0:3 && last.(seen) == h, "on_generation da el historial en orden")
    check(same_run(run, again), "on_generation no cambia el GP")
    for seed in 1:3
        base = GPOptions(population_size=200, max_depth=6, generations=6, seed=seed)
        ref = full_gp(hard, base)
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, cache_min_size=NO_CACHE))),
              "el cache no altera el GP")
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, early_cut=false))),
              "el corte temprano no altera el GP")
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, order_by_parent=false))),
              "evaluar primero los hijos de mejores padres no altera el GP")
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, skip_duplicates=false))),
              "reutilizar el MSE de los hijos que copian a un padre no altera el GP")
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, reuse_min_size=0))),
              "el cache al reusarse no altera el GP")
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, reuse_min_size=0,
                                                    cache_min_size=4))),
              "sin cache al reusarse, con otro S: mismo GP")
        # cache_mb=1 con S=1 fuerza la compactacion del grafo en cada generacion.
        check(same_run(ref, full_gp(hard, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, cache_mb=1, cache_min_size=1))),
              "la compactacion del grafo no altera el GP")
    end
    check(auto_cache_min_size(5000, 12, 49, 1024) >= 16 &&
          auto_cache_min_size(5000, 12, 49, 0) == NO_CACHE, "tamano automatico del cache")
    # Con el dataset oficial (961 filas): S = 2^(profundidad + 1) (solo cache al reusarse).
    check(auto_cache_min_size(5000, 7, 961, 1024) == 256 &&
          auto_cache_min_size(5000, 9, 961, 1024) == 1024 &&
          auto_cache_min_size(5000, 12, 961, 1024) == 8192, "tamano automatico con 961 filas")

    t = benchmark_crossover(40, 4, 2; seed=1)
    check(t.crossovers == 20 && t.resident_trees == 40 && t.seconds > 0, "benchmark de crossover")
    t = benchmark_crossover(40, 4, 2; seed=1, batch_pairs=5)
    check(t.resident_trees == 10, "benchmark de crossover por lotes")
    return passed[]
end

end # module
