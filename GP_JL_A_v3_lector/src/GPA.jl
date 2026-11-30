"""
Programacion Genetica (GP) - Implementacion A (alto nivel, convencional), Julia 1.9+.

Jerarquia de tipos del manual:

    Node (abstracto)        expression(nodo), evaluate(nodo, x)  [eval del manual]
     |- NodeInternal        op, left, right      (sqrt usa solo left)
     |- NodeVariable        index                (1 -> x1)
     |- NodeConstant        value

`eval` es una funcion reservada de Julia (cada modulo tiene la suya), por eso el
metodo del manual se llama `evaluate`.

Reglas compartidas con B y C:
  * La raiz esta a profundidad 0; una hoja sola tiene profundidad 0.
  * Terminales: variables x1..xn (repetibles) y constantes uniformes en [-1, 1).
  * Operadores: +, -, *, division protegida y raiz protegida (eps = 1e-12).
  * Mismas probabilidades de generacion que B (operador 1/5 cada uno; hoja
    constante o variable 1/2; grow_random corta con probabilidad 1/4).
  * Crossover y mutacion clonan (copia profunda) y no alteran a los padres.
  * Versiones protegidas: hasta 128 intentos al azar y, si ninguno sirve,
    intercambio de raices (igual que B).
  * GP: 100% grow_full, torneo binario repetido, 50% crossover / 50% mutacion,
    reemplazo = mejor 50% actual + mejor 50% de descendientes.
  * MSE: menor es mejor; un resultado no finito vale +Inf.

Generador aleatorio: Random.Xoshiro. A y C (en Julia) consumen el generador
EXACTAMENTE en el mismo orden, asi que con la misma semilla producen los mismos
arboles y, con C en modo PREORDER, la misma corrida del GP (ver
GP_JL_C/tools/cross_check.jl). Con B (std::mt19937_64) la equivalencia se
verifica con el formato de texto comun: expression(arbol, 17) es sin perdida.
"""
module GPA

using Random
using Printf

export Node, NodeInternal, NodeVariable, NodeConstant, AnyNode, Op, ADD, SUB, MUL, DIV, SQRT,
       expression, evaluate, clone, node_count, tree_depth, parse_expression, format_number,
       Dataset, read_csv, nvariables, nrows, fitness,
       grow_random, grow_full, crossover, mutation,
       depth_protected_crossover, depth_protected_mutation,
       GPOptions, GPResult, full_gp, CrossoverTiming, benchmark_crossover, run_tests

# Defino una tolerancia para proteger la división. Si el denominador tiene magnitud menor que EPS,
# lo sustituyo por EPS positivo.
const EPS = 1e-12
const PROTECTED_ATTEMPTS = 128  # igual que B y C
const CHILDREN_CHUNK = 16       # benchmark: hijos liberados cada 16 cruces (igual que B y C)

# ---------------------------------------------------------------------------
# Operadores
# ---------------------------------------------------------------------------
# Represento los cinco operadores mediante una enumeración de un byte. Así no necesito guardar
# cadenas de texto en cada nodo.
@enum Op::UInt8 ADD SUB MUL DIV SQRT

# El orden importa: es el indice 1..5 que se sortea al elegir un operador (igual que B).
const OPERATORS = (ADD, SUB, MUL, DIV, SQRT)
const BINARY_BY_CHAR = Dict('+' => ADD, '-' => SUB, '*' => MUL, '/' => DIV)

# La aridad indica cuántos operandos necesita el operador: SQRT es unario y los demás son
# binarios.
arity(op::Op) = op == SQRT ? 1 : 2
# Convierto el operador a su símbolo únicamente cuando necesito representar el árbol como texto.
opsymbol(op::Op) = op == ADD ? "+" : op == SUB ? "-" : op == MUL ? "*" : op == DIV ? "/" : "sqrt"

"Division protegida: a / b, sustituyendo b por eps cuando |b| < eps."
# Uso el operador ternario para seleccionar el denominador protegido. @inline sugiere al
# compilador integrar esta función pequeña en la llamada.
@inline protected_div(a::Float64, b::Float64) = a / (abs(b) < EPS ? EPS : b)

"Raiz protegida: sqrt(max(a, 0)). Igual que std::max(a, 0.0): un NaN se conserva."
# Si el argumento es negativo lo sustituyo por cero antes de calcular la raíz; no elimino los NaN.
@inline protected_sqrt(a::Float64) = sqrt(a < 0.0 ? 0.0 : a)

# Centralizo las operaciones binarias para reutilizar exactamente la misma aritmética en evaluate
# y en el plegado de constantes. SQRT se atiende aparte.
@inline function apply(op::Op, a::Float64, b::Float64)
    op == ADD && return a + b
    op == SUB && return a - b
    op == MUL && return a * b
    return protected_div(a, b)
end

const FMT8 = Printf.Format("%.8g")
const FMT17 = Printf.Format("%.17g")

"Igual que `ostream << setprecision(p)` de C++ (formato %g). 17 digitos = sin perdida."
# La precisión corresponde a cifras significativas; el formato de salida no modifica el valor
# almacenado en el nodo.
function format_number(x::Float64, precision::Integer=8)
    isnan(x) && return "nan"
    isinf(x) && return x > 0 ? "inf" : "-inf"
    fmt = precision == 8 ? FMT8 : precision == 17 ? FMT17 : Printf.Format("%.$(precision)g")
    return Printf.format(fmt, x)
end

# ---------------------------------------------------------------------------
# Parte 1 A) Tipos del arbol
# ---------------------------------------------------------------------------
# Defino un tipo abstracto común para agrupar las tres clases de nodos y poder utilizar despacho
# múltiple.
abstract type Node end

# Una constante es una hoja inmutable: almacena un número y no necesita hijos.
struct NodeConstant <: Node
    value::Float64
end

# Una variable almacena el índice de la columna, no el valor de una observación particular.
struct NodeVariable <: Node
    index::Int  # 1 -> x1
    function NodeVariable(index::Integer)
        # Valido que la numeración comience en uno, como los índices de los vectores
        # convencionales de Julia.
        index >= 1 || throw(ArgumentError("las variables empiezan en x1 (indice >= 1)"))
        # Convierto el entero recibido a Int y construyo una instancia de NodeVariable con new.
        return new(Int(index))
    end
end

# Los hijos se declaran con una union concreta (y no con el tipo abstracto Node):
# asi Julia resuelve en compilacion a que metodo llamar y la recursion es rapida.
# Necesito que los nodos internos sean mutables para sustituir sus hijos durante crossover y
# mutación. La unión de tipos concretos facilita la especialización del compilador, sin
# garantizarla.
mutable struct NodeInternal <: Node
    op::Op
    left::Union{NodeInternal, NodeVariable, NodeConstant}
    right::Union{NodeInternal, NodeVariable, NodeConstant, Nothing}  # nothing en sqrt
    function NodeInternal(op::Op, left::Node, right::Union{Node, Nothing}=nothing)
        # Compruebo que la ausencia del hijo derecho coincida con la aridad unaria. Nothing es el
        # tipo y nothing es su único valor.
        (arity(op) == 1) == (right === nothing) ||
            throw(ArgumentError("'$(opsymbol(op))' requiere $(arity(op)) hijo(s)"))
        return new(op, left, right)
    end
end

# Uso este alias para expresar los tres tipos concretos de nodos sin repetir la unión en cada
# función.
const AnyNode = Union{NodeInternal, NodeVariable, NodeConstant}

# --- expression ---------------------------------------------------------------
# Los dos primeros métodos son casos base: una hoja devuelve su representación sin hacer llamadas
# recursivas.
expression(n::NodeConstant, precision::Integer=8) = format_number(n.value, precision)
expression(n::NodeVariable, precision::Integer=8) = "x$(n.index)"
# En un nodo interno construyo primero la representación del hijo izquierdo. Después distingo
# entre raíz cuadrada y operador binario.
function expression(n::NodeInternal, precision::Integer=8)
    left = expression(n.left, precision)
    n.op == SQRT && return "sqrt(" * left * ")"
    # El asterisco concatena cadenas. La aserción AnyNode comprueba que el hijo derecho sea un
    # nodo y no nothing.
    return "(" * left * " " * opsymbol(n.op) * " " * expression(n.right::AnyNode, precision) * ")"
end

# Personalizo la impresión de los nodos para mostrar su expresión matemática.
Base.show(io::IO, n::Node) = print(io, expression(n))

# --- evaluate (eval del manual): una llamada a la raiz recorre todo el arbol ---
# Una constante devuelve siempre su valor, independientemente de la fila de entrada.
evaluate(n::NodeConstant, x::AbstractVector{Float64})::Float64 = n.value

# Una variable consulta la posición que le corresponde en el vector de entrada. Compruebo el
# límite antes de usar @inbounds; trabajo con índices desde uno.
function evaluate(n::NodeVariable, x::AbstractVector{Float64})::Float64
    n.index <= length(x) || throw(ArgumentError("Indice de variable fuera del vector"))
    return @inbounds x[n.index]
end

# Evalúo primero el hijo izquierdo; si el operador es binario evalúo también el derecho. Cada
# llamada devuelve un número al nivel anterior.
function evaluate(n::NodeInternal, x::AbstractVector{Float64})::Float64
    a = evaluate(n.left, x)
    n.op == SQRT && return protected_sqrt(a)
    return apply(n.op, a, evaluate(n.right::AnyNode, x))
end

# El punto aplica la conversión a cada elemento del vector. Así reutilizo los métodos que reciben
# Float64.
evaluate(n::Node, x::AbstractVector{<:Real}) = evaluate(n, Float64.(x))

# --- clone: copia profunda, crea cada nodo de nuevo ------------------------------
# Para clonar una hoja constante construyo un valor con el mismo contenido. Como es inmutable no
# requiere identidad de objeto independiente.
clone(n::NodeConstant) = NodeConstant(n.value)
# Para una variable conservo su índice. No copio valores del dataset porque la hoja no los
# almacena.
clone(n::NodeVariable) = NodeVariable(n.index)
# La copia profunda reconstruye cada nodo interno y sus descendientes. No basta asignar el árbol a
# otra variable porque los nodos internos son mutables.
function clone(n::NodeInternal)
    right = n.right
    # Clono ambos hijos cuando existen. Si el nodo es unario conservo nothing y no intento
    # clonarlo.
    return NodeInternal(n.op, clone(n.left), right === nothing ? nothing : clone(right))
end

# --- tamano y profundidad --------------------------------------------------------
# Cada hoja cuenta como un nodo; no necesito nombrar el argumento porque solo me interesa su tipo.
node_count(::Union{NodeConstant, NodeVariable})::Int = 1
# Sumo uno por el nodo actual y el tamaño de los subárboles existentes.
function node_count(n::NodeInternal)::Int
    right = n.right
    return 1 + node_count(n.left) + (right === nothing ? 0 : node_count(right))
end

"Profundidad del arbol: una hoja sola = 0."
# Una hoja tiene altura cero: cuento aristas y no niveles de nodos.
tree_depth(::Union{NodeConstant, NodeVariable})::Int = 0
# Busco el camino más largo entre los hijos y agrego una arista para llegar al nodo actual.
function tree_depth(n::NodeInternal)::Int
    d = tree_depth(n.left)
    right = n.right
    right === nothing || (d = max(d, tree_depth(right)))
    return d + 1
end

# ---------------------------------------------------------------------------
# Lectura del formato de texto comun (el de expression() de A, B y C)
# ---------------------------------------------------------------------------
# El analizador guarda el texto y la posición de lectura; esta última cambia conforme consumo
# caracteres.
mutable struct _Parser
    s::String
    pos::Int
end

# Centralizo los mensajes de error para indicar en qué posición encontré una expresión inválida.
_fail(p::_Parser, why) = throw(ArgumentError("Expresion invalida ($why) en posicion $(p.pos): $(p.s)"))
# Consulto el carácter actual sin avanzar; uso el carácter nulo como señal de fin.
_peek(p::_Parser) = p.pos <= ncodeunits(p.s) ? Char(codeunit(p.s, p.pos)) : '\0'

# Avanzo sobre espacios y tabulaciones antes de interpretar el siguiente elemento.
function _skip!(p::_Parser)
    while _peek(p) == ' ' || _peek(p) == '\t'
        p.pos += 1
    end
end

# Exijo un carácter concreto y avanzo únicamente después de comprobarlo.
function _expect!(p::_Parser, c::Char)
    _skip!(p)
    _peek(p) == c || _fail(p, "se esperaba '$c'")
    p.pos += 1
end

# Comparo los bytes del texto con una palabra esperada sin modificar la posición.
function _matches(p::_Parser, word::String)
    n = ncodeunits(word)
    p.pos + n - 1 <= ncodeunits(p.s) || return false
    for k in 1:n
        codeunit(p.s, p.pos + k - 1) == codeunit(word, k) || return false
    end
    return true
end

# Extraigo un token hasta encontrar un separador o llegar al final del texto.
function _token!(p::_Parser)
    start = p.pos
    while p.pos <= ncodeunits(p.s) && !(_peek(p) in (' ', '\t', '(', ')'))
        p.pos += 1
    end
    return String(codeunits(p.s)[start:p.pos-1])
end

# Reconstruyo el árbol recursivamente según el primer carácter: paréntesis para binarios, sqrt
# para unarios, x para variables y números para constantes.
function _parse_node!(p::_Parser)::AnyNode
    _skip!(p)
    c = _peek(p)
    c == '\0' && _fail(p, "fin inesperado")
    if c == '('
        p.pos += 1
        left = _parse_node!(p)
        _skip!(p)
        op = get(BINARY_BY_CHAR, _peek(p), nothing)
        op === nothing && _fail(p, "operador desconocido")
        p.pos += 1
        right = _parse_node!(p)
        _expect!(p, ')')
        return NodeInternal(op, left, right)
    elseif _matches(p, "sqrt(")
        p.pos += 5
        child = _parse_node!(p)
        _expect!(p, ')')
        return NodeInternal(SQRT, child)
    elseif c == 'x'
        p.pos += 1
        index = tryparse(Int, _token!(p))
        (index === nothing || index < 1) && _fail(p, "variable invalida")
        return NodeVariable(index)
    end
    value = tryparse(Float64, _token!(p))
    value === nothing && _fail(p, "numero invalido")
    return NodeConstant(value)
end

"Convierte \"((x1 + -0.25) * sqrt(x2))\" en un arbol. Inverso de expression()."
# Inicio la lectura en la primera posición y rechazo cualquier texto sobrante después de construir
# el árbol.
function parse_expression(text::AbstractString)::AnyNode
    p = _Parser(String(text), 1)
    tree = _parse_node!(p)
    _skip!(p)
    p.pos <= ncodeunits(p.s) && _fail(p, "texto sobrante")
    return tree
end

# ---------------------------------------------------------------------------
# Parte 1 C) Dataset y fitness (MSE)
# ---------------------------------------------------------------------------
# Almaceno las entradas por filas y los objetivos en un vector separado. Cada fila corresponde a
# una observación.
struct Dataset
    rows::Vector{Vector{Float64}}  # X[i] = vector de entrada de la fila i
    y::Vector{Float64}
    function Dataset(rows::AbstractVector, y::AbstractVector)
        # Rechazo datasets vacíos o con distinta cantidad de entradas y objetivos.
        (isempty(rows) || length(rows) != length(y)) &&
            throw(ArgumentError("Dataset vacio o inconsistente"))
        width = length(rows[1])
        # Todas las filas deben tener el mismo número de variables. all aplica la función anónima
        # a cada fila.
        all(r -> length(r) == width, rows) ||
            throw(ArgumentError("Dimensiones inconsistentes del dataset"))
        # Convierto las filas y los objetivos a Float64 para usar los métodos específicos de
        # evaluación.
        return new([Vector{Float64}(r) for r in rows], Vector{Float64}(y))
    end
end

# Obtengo el número de variables a partir de la primera fila, cuya existencia valida el
# constructor.
nvariables(d::Dataset) = length(d.rows[1])
nrows(d::Dataset) = length(d.y)

"Mismo formato que B: x1,...,xn,y; encabezado opcional en la primera linea."
# Leo el CSV con la última columna como objetivo y las anteriores como variables de entrada.
function read_csv(path::AbstractString)
    rows = Vector{Vector{Float64}}()
    y = Float64[]
    columns = 0
    # readlines lee y CIERRA el archivo antes de procesarlo: si una linea es invalida y se
    # lanza un error, el archivo no queda abierto (en Windows impediria borrarlo).
    for (line_number, line) in enumerate(readlines(path))
        isempty(strip(line)) && continue
        # Separo por comas, elimino espacios y utilizo tryparse para detectar conversiones
        # inválidas sin lanzar una excepción inmediatamente.
        fields = [strip(f) for f in split(line, ',')]
        parsed = [tryparse(Float64, f) for f in fields]
        # Encabezado solo si NINGUN campo es numerico (p. ej. x1,x2,y), igual que B.
        # Una primera fila numerica mal formada es un error, no un encabezado.
        line_number == 1 && all(isnothing, parsed) && continue
        values = Float64[]
        why = ""
        for (field, v) in zip(fields, parsed)
            if v === nothing || !isfinite(v)
                why = isempty(field) ? "campo vacio" : "numero invalido: $field"
                break
            end
            push!(values, v)
        end
        if isempty(why) && length(values) < 2
            why = "faltan columnas"
        end
        if isempty(why)
            columns == 0 && (columns = length(values))
            length(values) == columns || (why = "columnas inconsistentes")
        end
        isempty(why) || error("CSV linea $line_number: $why")
        # Extraigo el último valor con pop! y lo guardo en y; los valores restantes constituyen la
        # fila de entrada.
        push!(y, pop!(values))
        push!(rows, values)
    end
    isempty(rows) && error("Dataset sin filas numericas")
    return Dataset(rows, y)
end

"MSE con el pseudocodigo del manual: evaluate(arbol, X[i]) fila por fila."
# Calculo el MSE evaluando el mismo árbol para todas las observaciones. Un error menor representa
# un individuo mejor.
function fitness(tree::Node, data::Dataset)::Float64
    # Inicializo el acumulador como Float64 para mantener el tipo numérico de las operaciones.
    total = 0.0
    @inbounds for i in eachindex(data.y)
        # Resto la predicción del valor objetivo correspondiente a la misma fila.
        difference = data.y[i] - evaluate(tree, data.rows[i])
        squared = difference * difference
        # Penalizo con infinito cualquier error cuadrático no finito, evitando propagar NaN al
        # proceso de selección.
        isfinite(squared) || return Inf
        total += squared
        # También compruebo la suma, porque puede desbordarse aunque cada término sea finito.
        isfinite(total) || return Inf
    end
    # Divido entre el número total de observaciones, no entre el número de variables.
    return total / length(data.y)
end

# --- A_v2: precalculo de subarboles constantes para el fitness -----------------
# El arbol genetico original nunca se modifica. La vista de evaluacion es temporal.
# Primera optimización: precalculo subárboles exclusivamente constantes. Las hojas ya están
# simplificadas y se pueden devolver directamente.
_fold_constants(n::NodeConstant)::AnyNode = n
_fold_constants(n::NodeVariable)::AnyNode = n
# Recorro los hijos antes de decidir si puedo sustituir el operador por una constante.
function _fold_constants(n::NodeInternal)::AnyNode
    left = _fold_constants(n.left)
    if n.op == SQRT
        # Si el hijo simplificado de SQRT es constante, calculo la raíz protegida una sola vez.
        left isa NodeConstant && return NodeConstant(protected_sqrt(left.value))
        # Si el hijo no cambió reutilizo el nodo; si cambió construyo un nodo nuevo sin alterar el
        # original.
        return left === n.left ? n : NodeInternal(n.op, left)
    end
    right = _fold_constants(n.right::AnyNode)
    # Solo pliego un operador binario si ambos hijos simplificados son constantes; uso la misma
    # función apply que evaluate.
    if left isa NodeConstant && right isa NodeConstant
        return NodeConstant(apply(n.op, left.value, right.value))
    end
    # Compartir ramas intactas solo durante la evaluacion de solo lectura.
    # Reutilizo las ramas intactas exclusivamente para lectura. La vista temporal puede compartir
    # nodos internos con el original y no debe mutarse.
    return left === n.left && right === n.right ? n : NodeInternal(n.op, left, right)
end

# Se usa exclusivamente con arboles validos generados por el GP.
# Conserva el orden de las operaciones y las comprobaciones de MSE originales.
# Simplifico una vez por evaluación de fitness, no una vez por fila. El árbol genético permanece
# intacto para las operaciones posteriores.
_fitness_folded(tree::AnyNode, data::Dataset)::Float64 =
    fitness(_fold_constants(tree), data)

# ---------------------------------------------------------------------------
# Parte 2 A) Creacion aleatoria de arboles
# ---------------------------------------------------------------------------
"Constante uniforme en [-1, 1). C la calcula con la misma expresion."
# Transformo un número uniforme de [0,1) al intervalo [-1,1) para generar constantes iniciales.
@inline random_constant(rng::AbstractRNG) = 2.0 * rand(rng) - 1.0

# Si no hay variables genero una constante. En caso contrario elijo entre constante y variable con
# probabilidad de un medio.
function _random_leaf(nvars::Int, rng::AbstractRNG)::AnyNode
    if nvars == 0 || rand(rng, 0:1) == 0
        return NodeConstant(random_constant(rng))
    end
    return NodeVariable(rand(rng, 1:nvars))
end

# remaining es el presupuesto de profundidad. En modo aleatorio puedo terminar antes con
# probabilidad 1/4; en modo full solo termino al agotar el presupuesto.
function _grow(remaining::Int, nvars::Int, rng::AbstractRNG, full::Bool)::AnyNode
    if remaining == 0 || (!full && rand(rng, 0:3) == 0)
        return _random_leaf(nvars, rng)
    end
    # Selecciono uno de los cinco operadores y reduzco el presupuesto al generar cada hijo.
    # Reutilizo el mismo RNG para toda la recursión.
    op = OPERATORS[rand(rng, 1:5)]
    left = _grow(remaining - 1, nvars, rng, full)
    op == SQRT && return NodeInternal(op, left)
    right = _grow(remaining - 1, nvars, rng, full)
    return NodeInternal(op, left, right)
end

_check_depth(depth::Integer) = depth >= 0 || throw(ArgumentError("La profundidad debe ser >= 0"))

"Arbol con profundidad de A LO MAS `depth`."
# Esta interfaz valida la profundidad y activa el modo que permite hojas antes del límite.
function grow_random(depth::Integer, no_variables::Integer, rng::AbstractRNG)::AnyNode
    _check_depth(depth)
    return _grow(Int(depth), Int(no_variables), rng, false)
end

"Arbol cuyas hojas estan TODAS exactamente a profundidad `depth`."
# En modo full todas las hojas quedan a la profundidad indicada, aunque SQRT impide que el árbol
# sea necesariamente binario completo.
function grow_full(depth::Integer, no_variables::Integer, rng::AbstractRNG)::AnyNode
    _check_depth(depth)
    return _grow(Int(depth), Int(no_variables), rng, true)
end

# ---------------------------------------------------------------------------
# Puntos de corte. Un Slot es (dueno, lado): el lugar donde cuelga un subarbol.
# La raiz cuelga de un contenedor Holder, asi que intercambiar dos subarboles
# (incluso dos raices) es intercambiar dos referencias.
# ---------------------------------------------------------------------------
# El contenedor mutable permite tratar la raíz como una posición reemplazable, igual que cualquier
# hijo interno.
mutable struct Holder
    left::AnyNode
end

# El propietario de una posición puede ser el contenedor de la raíz o un nodo interno.
const Owner = Union{Holder, NodeInternal}

# Cada Slot registra dónde está conectado un subárbol, de qué lado, a qué profundidad y cuál es su
# altura. No almacena una copia del subárbol.
struct Slot
    owner::Owner
    isleft::Bool
    depth::Int   # profundidad del nodo que cuelga aqui (raiz = 0)
    height::Int  # altura del subarbol que cuelga aqui (hoja = 0)
end

# Consulto el hijo mediante su propietario y el indicador de lado. El Holder solo utiliza el lado
# izquierdo.
@inline getchild(o::Owner, isleft::Bool)::AnyNode =
    isleft ? o.left : (o::NodeInternal).right::AnyNode

# Sustituyo la referencia al hijo en su propietario. El signo ! indica por convención que modifico
# un argumento.
@inline function setchild!(o::Owner, isleft::Bool, child::AnyNode)
    if isleft
        o.left = child
    else
        (o::NodeInternal).right = child
    end
    return nothing
end

# Slots en PREORDEN (raiz, subarbol izquierdo, derecho), como collect_slots de B.
# Recorrido de referencia: registro primero la posición actual para mantener preorden. La altura
# se completa al regresar de la recursión.
function _collect!(out::Vector{Slot}, owner::Owner, isleft::Bool, depth::Int)::Int
    push!(out, Slot(owner, isleft, depth, 0))
    index = length(out)
    node = getchild(owner, isleft)
    height = 0
    if node isa NodeInternal
        height = _collect!(out, node, true, depth + 1) + 1
        if node.right !== nothing
            height = max(height, _collect!(out, node, false, depth + 1) + 1)
        end
    end
    out[index] = Slot(owner, isleft, depth, height)
    return height
end

"Devuelve (slots en preorden, altura del arbol)."
# Creo un vector de posiciones y comienzo desde la raíz a profundidad cero.
function _slots(holder::Holder)
    out = Slot[]
    height = _collect!(out, holder, true, 0)
    return out, height
end

# --- A_v3: fusion de clonacion y recoleccion de posiciones ------------------
# Se conserva el preorden y se calcula la altura al regresar de la recursion.
# Los propietarios de los slots son exclusivamente los nodos del clon.
# Segunda optimización: combino la clonación y la recolección de posiciones en un recorrido.
# Mantengo el mismo preorden para no cambiar la selección aleatoria de posiciones.
function _clone_collect!(out::Vector{Slot}, owner::Owner, isleft::Bool,
                         depth::Int)::Int
    # Obtengo el nodo conectado a la posición actual antes de sustituirlo por una copia.
    node = getchild(owner, isleft)
    # Registro una posición provisional con altura cero y guardo su índice para actualizarla al
    # finalizar la rama.
    push!(out, Slot(owner, isleft, depth, 0))
    index = length(out)
    height = 0
    # Solo necesito reconstruir nodos internos porque son mutables. Las hojas inmutables pueden
    # reutilizarse.
    if node isa NodeInternal
        # Copia superficial inicial: cada hijo interno se clona al visitarlo.
        # La copia inicial conserva las referencias a los hijos; todavía no es una copia profunda
        # completa.
        copy_node = NodeInternal(node.op, node.left, node.right)
        # Conecto la copia al propietario del clon antes de descender. Nunca escribo en un nodo
        # interno del padre original.
        setchild!(owner, isleft, copy_node)
        # Clono el hijo izquierdo y calculo su contribución a la altura. Repito para el derecho si
        # existe.
        height = _clone_collect!(out, copy_node, true, depth + 1) + 1
        if copy_node.right !== nothing
            height = max(height, _clone_collect!(out, copy_node, false, depth + 1) + 1)
        end
        # Actualizo el Slot con la altura definitiva sin alterar su posición en el vector.
        out[index] = Slot(owner, isleft, depth, height)
    end
    # Las hojas son inmutables: compartir su valor no permite alterar al padre.
    return height
end

# Creo un Holder nuevo que inicialmente apunta al árbol original. El recorrido sustituye sus nodos
# internos por copias y devuelve posiciones y altura.
function _clone_slots(tree::Node)
    holder = Holder(tree)
    slots = Slot[]
    height = _clone_collect!(slots, holder, true, 0)
    return holder, slots, height
end

# Guardo el primer subárbol antes de sobrescribir su referencia, para poder conectarlo después en
# la segunda posición.
function _swap!(a::Slot, b::Slot)
    sub_a = getchild(a.owner, a.isleft)
    setchild!(a.owner, a.isleft, getchild(b.owner, b.isleft))
    setchild!(b.owner, b.isleft, sub_a)
    return nothing
end

# ---------------------------------------------------------------------------
# Parte 2 C) Crossover y Parte 3) mutacion y versiones protegidas
# ---------------------------------------------------------------------------
"Clona ambos padres, elige un nodo en cada clon e intercambia los subarboles."
# Clono ambos padres y selecciono uniformemente una posición de cada copia. Intercambio los
# subárboles sin modificar los originales.
function crossover(a::Node, b::Node, rng::AbstractRNG)
    holder_a, slots_a, _ = _clone_slots(a)
    holder_b, slots_b, _ = _clone_slots(b)
    i = rand(rng, 1:length(slots_a))
    j = rand(rng, 1:length(slots_b))
    _swap!(slots_a[i], slots_b[j])
    return holder_a.left, holder_b.left
end

"Clona el padre y reemplaza un subarbol por uno nuevo de grow_random."
# La mutación convencional genera un subárbol aleatorio y reemplaza una posición del clon. No
# garantiza la profundidad total del descendiente.
function mutation(parent::Node, no_variables::Integer, rng::AbstractRNG,
                  new_subtree_max_depth::Integer=3)
    _check_depth(new_subtree_max_depth)
    holder, slots, _ = _clone_slots(parent)
    replacement = grow_random(rand(rng, 0:Int(new_subtree_max_depth)), no_variables, rng)
    slot = slots[rand(rng, 1:length(slots))]
    setchild!(slot.owner, slot.isleft, replacement)
    return holder.left
end

"""
Crossover cuyos dos hijos no superan max_depth.

Al cambiar el subarbol i de A por el j de B, el hijo A mide
max(resto de A, prof_A(i) + altura_B(j)). El resto de A ya cabe (el padre
cabe), asi que basta comprobar prof_A(i) + altura_B(j) <= max y lo simetrico.
"""
# Valido que ambos padres respeten el límite y pruebo parejas de posiciones hasta encontrar un
# intercambio que mantenga las dos profundidades permitidas.
function depth_protected_crossover(a::Node, b::Node, max_depth::Integer, rng::AbstractRNG)
    _check_depth(max_depth)
    holder_a, slots_a, height_a = _clone_slots(a)
    holder_b, slots_b, height_b = _clone_slots(b)
    (height_a > max_depth || height_b > max_depth) &&
        throw(ArgumentError("Un padre supera max_depth"))
    for _ in 1:PROTECTED_ATTEMPTS
        x = slots_a[rand(rng, 1:length(slots_a))]
        y = slots_b[rand(rng, 1:length(slots_b))]
        # La profundidad de inserción más la altura del subárbol entrante debe caber en ambos
        # descendientes.
        if x.depth + y.height <= max_depth && y.depth + x.height <= max_depth
            _swap!(x, y)
            return holder_a.left, holder_b.left
        end
    end
    # Igual que B: intercambiar las raices siempre respeta el limite.
    return holder_b.left, holder_a.left
end

"Mutacion cuyo subarbol nuevo cabe en el presupuesto de profundidad restante."
# En la mutación protegida calculo el presupuesto restante a partir de la profundidad de la
# posición elegida.
function depth_protected_mutation(parent::Node, no_variables::Integer, max_depth::Integer,
                                  rng::AbstractRNG)
    _check_depth(max_depth)
    holder, slots, height = _clone_slots(parent)
    height > max_depth && throw(ArgumentError("El padre supera max_depth"))
    slot = slots[rand(rng, 1:length(slots))]
    # La altura máxima disponible es max_depth menos la profundidad de inserción. El nuevo
    # subárbol se genera dentro de ese presupuesto.
    budget = Int(max_depth) - slot.depth
    setchild!(slot.owner, slot.isleft, grow_random(rand(rng, 0:budget), no_variables, rng))
    return holder.left
end

# ---------------------------------------------------------------------------
# Parte 4 A) GP completo
# ---------------------------------------------------------------------------
Base.@kwdef struct GPOptions
    population_size::Int = 40  # para probar; el benchmark pide 5000
    max_depth::Int = 5
    generations::Int = 5       # el manual NO fija las generaciones
    seed::Int = 42
    # Funcion (generacion, mejor_mse) llamada al terminar cada generacion (0 = poblacion
    # inicial), para mostrar el avance en vivo. No toca el generador: el GP da lo mismo.
    on_generation::Any = nothing
end

# Devuelvo el mejor árbol, su fitness y el historial del mejor error de cada generación.
struct GPResult
    best::AnyNode
    best_fitness::Float64
    best_fitness_per_generation::Vector{Float64}
end

# Almaceno el fitness junto al árbol para no volver a calcularlo durante cada torneo u
# ordenamiento.
struct Individual
    score::Float64
    tree::AnyNode
end

_score(ind::Individual) = ind.score

"GP completo del manual (pagina 5). population_size debe ser multiplo de 4."
# Ejecuto el algoritmo completo. La población debe ser múltiplo de cuatro para obtener exactamente
# la mitad de hijos por crossover y la mitad por mutación.
function full_gp(data::Dataset, options::GPOptions)
    N = options.population_size
    nvariables(data) > 0 || throw(ArgumentError("Se necesita un dataset con variables"))
    (N >= 4 && N % 4 == 0) ||
        throw(ArgumentError("population_size debe ser multiplo de 4 y >= 4"))
    _check_depth(options.max_depth)
    options.generations >= 0 || throw(ArgumentError("generations debe ser >= 0"))
    rng = Xoshiro(options.seed)
    # Inicializo un único generador pseudoaleatorio con la semilla configurada para reproducir la
    # corrida.
    nvars, max_depth = nvariables(data), options.max_depth

    # 1-2) Poblacion inicial 100% grow_full y su fitness.
    population = Individual[]
    # Genero toda la población inicial con grow_full y evalúo cada individuo mediante constant
    # folding.
    for _ in 1:N
        tree = grow_full(max_depth, nvars, rng)
        push!(population, Individual(_fitness_folded(tree, data), tree))
    end

    history = Float64[]
    pool = Vector{AnyNode}(undef, N)
    offspring = Individual[]
    for generation in 0:options.generations
        # Registro el mejor fitness desde la generación cero. La función de avance es opcional.
        push!(history, minimum(_score, population))
        options.on_generation === nothing || options.on_generation(generation, history[end])
        generation == options.generations && break

        # 3) Torneo binario repetido: pool de N ganadores (empate -> el primero).
        for i in 1:N
            # En cada torneo selecciono dos individuos con reemplazo y guardo el de menor error;
            # en empate gana el primero.
            a = population[rand(rng, 1:N)]
            b = population[rand(rng, 1:N)]
            pool[i] = a.score <= b.score ? a.tree : b.tree
        end

        # 4-6) Parejas al azar del pool; 50% hijos por crossover, 50% por mutacion.
        empty!(offspring)
        # Cada cruce produce dos hijos, por lo que N/4 cruces generan N/2 descendientes.
        # Selecciono los padres del pool completo con reemplazo.
        for _ in 1:(N ÷ 4)
            p1 = pool[rand(rng, 1:N)]
            p2 = pool[rand(rng, 1:N)]
            c1, c2 = depth_protected_crossover(p1, p2, max_depth, rng)
            push!(offspring, Individual(_fitness_folded(c1, data), c1))
            push!(offspring, Individual(_fitness_folded(c2, data), c2))
        end
        # Genero los otros N/2 descendientes mediante mutación protegida y calculo sus fitness.
        for _ in 1:(N ÷ 2)
            child = depth_protected_mutation(pool[rand(rng, 1:N)], nvars, max_depth, rng)
            push!(offspring, Individual(_fitness_folded(child, data), child))
        end

        # 7) Reemplazo 50/50 de estado estable (orden estable: mismos empates que C).
        # Ordeno por fitness de forma estable y conservo la mejor mitad de los padres y la mejor
        # mitad de los hijos.
        sort!(population; by=_score, alg=MergeSort)
        sort!(offspring; by=_score, alg=MergeSort)
        population = vcat(population[1:N÷2], offspring[1:N÷2])
    end
    best = population[argmin(map(_score, population))]
    # Localizo el individuo de menor fitness y devuelvo una copia de su árbol junto con el
    # historial.
    return GPResult(clone(best.tree), best.score, history)
end

# ---------------------------------------------------------------------------
# Parte 4 B) Benchmark de crossover
# ---------------------------------------------------------------------------
# Agrupo las métricas del benchmark para devolverlas juntas sin depender de variables globales.
struct CrossoverTiming
    depth::Int
    trees::Int
    resident_trees::Int  # padres en memoria al mismo tiempo
    crossovers::Int
    seconds::Float64
    mean_seconds_per_crossover::Float64
    mean_nodes_per_tree::Float64
end

"""
Protocolo acordado con el profesor (igual que B y C): los `trees` padres
(grow_full) estan en memoria AL MISMO TIEMPO. batch_pairs = 0 -> todos
(trees/2 parejas); con poca RAM, batch_pairs = 2500 deja 5000 a la vez.
Se cronometra SOLO el crossover (clonacion + intercambio). Los hijos se
sueltan cada 16 cruces y la memoria se recolecta fuera del cronometro
(equivale a la destruccion de los hijos fuera del cronometro en B).
"""
# Mido el crossover convencional, incluyendo clonación y selección de posiciones. La generación de
# padres y las llamadas explícitas a GC quedan fuera de los intervalos medidos.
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
    parents = Tuple{AnyNode, AnyNode}[]
    children = Tuple{AnyNode, AnyNode}[]
    # Acumulo el tiempo y la cantidad de nodos de los padres para calcular los promedios finales.
    offset = 0
    while offset < pairs
        count = min(per_batch, pairs - offset)
        empty!(parents)
        for _ in 1:count
            # Genero las parejas de padres antes de iniciar el cronómetro de los cruces.
            p1 = grow_full(depth, no_variables, rng)
            p2 = grow_full(depth, no_variables, rng)
            total_nodes += node_count(p1) + node_count(p2)
            push!(parents, (p1, p2))
        end
        GC.gc()  # fuera del cronometro
        for start in 1:CHILDREN_CHUNK:count
            stop = min(count, start + CHILDREN_CHUNK - 1)
            # Proceso grupos pequeños de cruces y libero las referencias a los hijos después de
            # medirlos. El GC automático aún puede ocurrir durante la medición.
            t0 = time_ns()
            for i in start:stop
                push!(children, crossover(parents[i][1], parents[i][2], rng))
            end
            measured += (time_ns() - t0) / 1e9
            empty!(children)
            GC.gc(false)  # recoleccion rapida de los hijos, fuera del cronometro
        end
        offset += count
    end
    return CrossoverTiming(depth, trees, 2 * per_batch, pairs, measured, measured / pairs,
                           # Devuelvo el tiempo total medido, el promedio por cruce y el tamaño
                           # promedio de los árboles originales.
                           total_nodes / trees)
end

# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
_all_internal(n::Union{NodeConstant, NodeVariable}, out) = out
function _all_internal(n::NodeInternal, out)
    push!(out, n)
    _all_internal(n.left, out)
    n.right === nothing || _all_internal(n.right::AnyNode, out)
    return out
end

_leaves(n::Union{NodeConstant, NodeVariable}, out) = push!(out, n)
function _leaves(n::NodeInternal, out)
    _leaves(n.left, out)
    n.right === nothing || _leaves(n.right::AnyNode, out)
    return out
end

_leaf_depths(n::Union{NodeConstant, NodeVariable}, d, out) = push!(out, d)
function _leaf_depths(n::NodeInternal, d, out)
    _leaf_depths(n.left, d + 1, out)
    n.right === nothing || _leaf_depths(n.right::AnyNode, d + 1, out)
    return out
end

function _throws(f)
    try
        f()
        return false
    catch err
        return err isa ArgumentError
    end
end

function _throws_any(f)
    try
        f()
        return false
    catch
        return true
    end
end

"Pruebas deterministas de todas las piezas. Devuelve cuantas comprobaciones pasaron."
# Agrupo pruebas de construcción, evaluación, optimizaciones, operadores genéticos y benchmarks.
# Cada comprobación exitosa incrementa el contador.
function run_tests(; verbose::Bool=false)
    passed = Ref(0)
    function check(condition::Bool, description::AbstractString)
        condition || error("Fallo en prueba: $description")
        passed[] += 1
        verbose && println("  ok  ", description)
    end
    rng = Xoshiro(42)

    # --- Parte 1: tipos, expression, evaluate, MSE ---------------------------
    formula = NodeInternal(ADD, NodeVariable(1),
                           NodeInternal(MUL, NodeVariable(2), NodeConstant(0.5)))
    check(expression(formula) == "(x1 + (x2 * 0.5))", "expression")
    check(evaluate(formula, [2.0, 3.0]) == 3.5, "evaluate (x1 + x2*0.5) en [2, 3] = 3.5")
    check(node_count(formula) == 5, "node_count")
    check(tree_depth(formula) == 2, "profundidad con raiz = 0")
    check(tree_depth(NodeConstant(0.3)) == 0, "hoja sola = profundidad 0")

    exact = Dataset([[2.0, 3.0], [1.0, 2.0]], [3.5, 2.0])
    manual = Dataset([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [2.0, 0.5, 1.0]], [2.5, 1.0, 3.5])
    check(fitness(formula, exact) == 0.0, "MSE cero")
    # Modifico el clon para verificar que los nodos internos del árbol original no se alteran.
    # Tabla del manual: predicciones 2, 0.5 y 2.25.
    expected = ((2.5 - 2.0)^2 + (1.0 - 0.5)^2 + (3.5 - 2.25)^2) / 3
    check(isapprox(fitness(formula, manual), expected), "MSE de la tabla del manual")

    twin = clone(formula)
    twin.right.right = NodeConstant(0.7)
    twin.left = NodeVariable(2)
    check(expression(formula) == "(x1 + (x2 * 0.5))" && twin !== formula &&
          twin.right !== formula.right, "clone es copia profunda")

    check(evaluate(NodeInternal(DIV, NodeConstant(1.0), NodeConstant(0.0)), Float64[]) == 1e12,
          "division protegida 1/0 = 1/eps")
    check(evaluate(NodeInternal(DIV, NodeConstant(1.0), NodeConstant(-1e-13)), Float64[]) == 1e12,
          "division protegida |b| < eps")
    check(evaluate(NodeInternal(SQRT, NodeConstant(-5.0)), Float64[]) == 0.0, "sqrt protegida")
    check(fitness(parse_expression("((x1 * 1e300) * 1e300)"), exact) == Inf,
          "MSE no finito = +Inf")
    check(_throws(() -> NodeInternal(ADD, NodeConstant(1.0))),
          "operador binario sin hijo derecho es rechazado")

    check(expression(parse_expression("(x1 + (x2 * 0.5))")) == expression(formula),
          "parse_expression")
    check(expression(parse_expression("sqrt((x3 / -0.25))")) == "sqrt((x3 / -0.25))",
          "parse con constante negativa")
    # Uso un RNG independiente para comprobar el plegado sin modificar la secuencia de las pruebas
    # originales.
    check(expression(parse_expression("(x1 - -1e-05)")) == "(x1 - -1e-05)",
          "parse con exponente (formato %g de C++)")

    # --- A_v2: equivalencia del precalculo, con RNG independiente ------------
    fold_rng = Xoshiro(2026)
    fold_data = Dataset([[0.0, -1.0], [1.0, 2.0], [-2.0, 0.0]], [0.0, 1.0, -1.0])
    for depth in 0:7, _ in 1:20
        tree = grow_full(depth, 2, fold_rng)
        before = expression(tree, 17)
        folded = _fold_constants(tree)
        for row in fold_data.rows
            check(isequal(evaluate(tree, row), evaluate(folded, row)), "A_v2: evaluacion equivalente")
        end
        check(isequal(fitness(tree, fold_data), _fitness_folded(tree, fold_data)), "A_v2: MSE equivalente")
        check(expression(tree, 17) == before, "A_v2: arbol genetico intacto")
    end
    for tree in (parse_expression("sqrt(-5)"), parse_expression("(1 / 0)"),
                 parse_expression("((1e300 * 1e300) - (1e300 * 1e300))"),
                 parse_expression("sqrt(-0.0)"))
        check(isequal(evaluate(tree, Float64[]), evaluate(_fold_constants(tree), Float64[])),
              "A_v2: caso numerico especial")
    end
# Comparo la clonación fusionada con clone seguido de _slots: verifico altura, preorden,
# expresión, independencia de internos y conservación del padre.

    # --- A_v3: comparar recorrido fusionado con el original -----------------
    fusion_rng = Xoshiro(2027)
    for depth in 0:7, _ in 1:20
        tree = grow_full(depth, 2, fusion_rng)
        before = expression(tree, 17)
        reference = Holder(clone(tree))
        old_slots, old_height = _slots(reference)
        holder, slots, height = _clone_slots(tree)
        check(height == old_height && length(slots) == length(old_slots),
              "A_v3: altura y cantidad de slots")
        check([(s.depth, s.height, s.isleft) for s in slots] ==
              [(s.depth, s.height, s.isleft) for s in old_slots], "A_v3: preorden")
        check(expression(holder.left, 17) == before, "A_v3: clon equivalente")
        original_slots, _ = _slots(Holder(tree))
        check(all(!(getchild(a.owner, a.isleft) isa NodeInternal) ||
                  getchild(a.owner, a.isleft) !== getchild(b.owner, b.isleft)
                  for (a,b) in zip(original_slots, slots)), "A_v3: nodos internos independientes")
        cut = slots[rand(fusion_rng, 1:length(slots))]
        setchild!(cut.owner, cut.isleft, NodeConstant(0.123))
        check(expression(tree, 17) == before, "A_v3: padre intacto")
    end

    # --- Parte 2: generacion ------------------------------------------------
    for depth in 0:8, nvars in (1, 2, 5)
        full = grow_full(depth, nvars, rng)
        rnd = grow_random(depth, nvars, rng)
        check(tree_depth(full) == depth, "grow_full($depth) profundidad exacta")
        check(tree_depth(rnd) <= depth, "grow_random($depth) profundidad <= $depth")
        back = parse_expression(expression(full, 17))
        check(expression(back, 17) == expression(full, 17) &&
              node_count(back) == node_count(full), "expression(17) -> parse sin perdida")
    end
    check(unique(_leaf_depths(grow_full(6, 3, rng), 0, Int[])) == [6],
          "grow_full: TODAS las hojas a profundidad exacta")
    leaves = Node[]
    for _ in 1:50
        _leaves(grow_full(5, 4, rng), leaves)
    end
    consts = [l.value for l in leaves if l isa NodeConstant]
    check(all(v -> -1.0 <= v <= 1.0, consts), "constantes en [-1, 1]")
    check(Set(l.index for l in leaves if l isa NodeVariable) == Set(1:4),
          "variables x1..xn aparecen y respetan el rango")

    # Tamano promedio vs. valor teorico (operador binario 4/5, sqrt 1/5):
    #   grow_full(d): E = sum_{k<=d} 1.8^k;   grow_random: E(d) = 1 + 1.35 E(d-1)
    mean_size(grow, depth) = sum(node_count(grow(depth, 2, rng)) for _ in 1:4000) / 4000
    theory_full = sum(1.8^k for k in 0:5)
    theory_rand = 1.0
    for _ in 1:6
        theory_rand = 1 + 1.35 * theory_rand
    end
    check(abs(mean_size(grow_full, 5) / theory_full - 1) < 0.03,
          "grow_full: tamano promedio = teorico (mismas probabilidades que B)")
    check(abs(mean_size(grow_random, 6) / theory_rand - 1) < 0.05,
          "grow_random: tamano promedio = teorico (mismas probabilidades que B)")

    # --- Parte 2 C y Parte 3: crossover y mutacion ---------------------------
    a, b = grow_full(4, 2, rng), grow_full(3, 2, rng)
    old_a, old_b = expression(a, 17), expression(b, 17)
    for _ in 1:200
        c, d = crossover(a, b, rng)
        check(node_count(c) + node_count(d) == node_count(a) + node_count(b),
              "crossover conserva el total de nodos")
        m = mutation(a, 2, rng)
        check(m !== a, "mutacion devuelve un arbol nuevo")
        pc, pd = depth_protected_crossover(a, b, 4, rng)
        check(tree_depth(pc) <= 4 && tree_depth(pd) <= 4, "crossover protegido respeta max_depth")
        check(tree_depth(depth_protected_mutation(a, 2, 4, rng)) <= 4,
              "mutacion protegida respeta max_depth")
    end
    check(expression(a, 17) == old_a && expression(b, 17) == old_b,
          "los operadores no alteran a los padres")
    c, d = crossover(a, b, rng)
    parent_nodes = Set{UInt}(objectid(n) for n in vcat(_all_internal(a, Any[]), _all_internal(b, Any[])))
    child_nodes = Set{UInt}(objectid(n) for n in vcat(_all_internal(c, Any[]), _all_internal(d, Any[])))
    check(isempty(intersect(parent_nodes, child_nodes)),
          "los hijos no comparten nodos con los padres")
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

    # --- Parte 4: GP completo ---------------------------------------------------
    check(_throws(() -> full_gp(exact, GPOptions(generations=-1))), "generaciones negativas rechazadas")
    for (text, header_ok) in (("x1,x2,y\n1,2,3\n", true), ("1,abc,3\n4,5,6\n", false),
                              ("x1,x2,y\n1,2,\n", false))
        mktemp() do path, io
            write(io, text)
            close(io)
            check(header_ok ? nrows(read_csv(path)) == 1 : _throws_any(() -> read_csv(path)),
                  "lector CSV: $(repr(text))")
        end
    end
    run = full_gp(exact, GPOptions(population_size=24, max_depth=3, generations=3))
    h = run.best_fitness_per_generation
    check(length(h) == 4, "historial de fitness")
    check(all(h[i] <= h[i-1] for i in 2:length(h)), "elitismo: el mejor MSE nunca aumenta")
    check(tree_depth(run.best) <= 3, "el mejor arbol respeta max_depth")
    check(run.best_fitness === fitness(run.best, exact), "best_fitness coincide con el arbol")
    seen = Tuple{Int,Float64}[]
    again = full_gp(exact, GPOptions(population_size=24, max_depth=3, generations=3,
                                     on_generation=(g, mse) -> push!(seen, (g, mse))))
    check(first.(seen) == 0:3 && last.(seen) == h, "on_generation da el historial en orden")
    check(again.best_fitness_per_generation == h &&
          expression(again.best, 17) == expression(run.best, 17), "on_generation no cambia el GP")
    r1 = full_gp(exact, GPOptions(seed=11))
    r2 = full_gp(exact, GPOptions(seed=11))
    check(expression(r1.best, 17) == expression(r2.best, 17) &&
          r1.best_fitness_per_generation == r2.best_fitness_per_generation,
          "misma semilla = misma corrida")

    t = benchmark_crossover(40, 4, 2; seed=1)
    check(t.crossovers == 20 && t.resident_trees == 40 && t.seconds > 0, "benchmark de crossover")
    t = benchmark_crossover(40, 4, 2; seed=1, batch_pairs=5)
    check(t.resident_trees == 10, "benchmark de crossover por lotes")
    return passed[]
end

end # module
