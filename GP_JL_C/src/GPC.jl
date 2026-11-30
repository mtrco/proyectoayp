"""
Programacion Genetica (GP) - Implementacion C (alternativa, no convencional), Julia 1.9+.

Idea: TODA la poblacion vive en UN SOLO GRAFO guardado en arreglos, con subarboles
compartidos y cache de resultados. Ambas cosas las aprobo el profesor ("compartir
subarboles en vez de copiarlos" y "toda la poblacion en un solo grafo con cache de
resultados"). El profesor aprobo evaluar con operaciones vectoriales: el arbol se traduce
a una lista postfija y cada instruccion de la lista opera sobre un vector de 64 filas.
Un solo hilo.

1. Un grafo en arreglos. Cada nodo es un registro de 24 bytes (`RegistroNodo`) dentro de un
   `Vector{RegistroNodo}`; sus hijos son INDICES de 32 bits, no punteros a objetos. Un arbol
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

const EPSILON_DIVISION = 1e-12
const INTENTOS_CROSSOVER_PROTEGIDO = 128   # igual que A y B
const HIJOS_POR_TANDA_BENCHMARK = 16        # benchmark: hijos liberados cada 16 cruces
const TAMANO_MINIMO_CACHE_POR_OMISION = 16
const SIN_CACHE = typemax(Int)    # tamano_minimo_cache que desactiva el cache
const VALORES_POR_BLOQUE_CACHE = 1 << 20     # valores Float64 por bloque de cache (8 MB)

# Tipos de nodo. Los operadores tienen el mismo orden que A y B al sortearlos.
const TIPO_CONSTANTE = 0x00
const TIPO_VARIABLE = 0x01
const OP_SUMA = 0x02
const OP_RESTA = 0x03
const OP_MULTIPLICACION = 0x04
const OP_DIVISION = 0x05
const OP_RAIZ = 0x06
const OPERADORES_SORTEABLES = (OP_SUMA, OP_RESTA, OP_MULTIPLICACION, OP_DIVISION, OP_RAIZ)
const OPERADOR_BINARIO_POR_SIMBOLO = Dict('+' => OP_SUMA, '-' => OP_RESTA, '*' => OP_MULTIPLICACION, '/' => OP_DIVISION)
const BANDERA_PLEGADO = 0x01              # bandera: subarbol sin variables, valor ya calculado
# Hijo de un operador protegido que es copia exacta de un padre (mismo arbol => mismo MSE).
const HIJOS_NUEVOS = 0x00           # hijo(s) nuevo(s)
const HIJOS_COPIAN_PADRES = 0x01        # hijo1 = padre a, hijo2 = padre b (subarboles iguales)
const HIJOS_COPIAN_PADRES_INTERCAMBIADOS = 0x02        # hijo1 = padre b, hijo2 = padre a (intercambio de raices)

simbolo_operador(operador::UInt8) = operador == OP_SUMA ? "+" : operador == OP_RESTA ? "-" : operador == OP_MULTIPLICACION ? "*" :
                     operador == OP_DIVISION ? "/" : "sqrt"

@inline division_protegida(a::Float64, b::Float64) = a / (abs(b) < EPSILON_DIVISION ? EPSILON_DIVISION : b)
@inline raiz_protegida(a::Float64) = sqrt(a < 0.0 ? 0.0 : a)

"Operador binario (plegado de constantes y eval_row)."
@inline function aplicar_operador(operador::UInt8, a::Float64, b::Float64)
    operador == OP_SUMA && return a + b
    operador == OP_RESTA && return a - b
    operador == OP_MULTIPLICACION && return a * b
    return division_protegida(a, b)
end

const FORMATO_8_DIGITOS = Printf.Format("%.8g")
const FORMATO_17_DIGITOS = Printf.Format("%.17g")

"Igual que `ostream << setprecision(p)` de C++ (formato %g). 17 digitos = sin perdida."
function format_number(valor::Float64, precision::Integer=8)
    isnan(valor) && return "nan"
    isinf(valor) && return valor > 0 ? "inf" : "-inf"
    formato = precision == 8 ? FORMATO_8_DIGITOS : precision == 17 ? FORMATO_17_DIGITOS : Printf.Format("%.$(precision)g")
    return Printf.format(formato, valor)
end

# ---------------------------------------------------------------------------
# Representacion: un grafo en arreglos
# ---------------------------------------------------------------------------
"""
Registro de un nodo (24 bytes, sin punteros: `isbits`).

- `hijo_izquierdo`, `hijo_derecho`: indices de los hijos (0 = no hay). En una variable, `hijo_izquierdo` es su
  indice (1 -> x1).
- `tamano_subarbol`: nodos del subarbol (incluido este). `altura`: altura (hoja = 0).
- `tipo`: TIPO_CONSTANTE, TIPO_VARIABLE u operador. `banderas`: BANDERA_PLEGADO si el subarbol no tiene variables
  y su valor ya esta calculado.
- `valor`: la constante; el valor plegado; o, en los demas nodos internos, el mayor
  indice de variable del subarbol (para validar el dataset una vez por arbol, en O(1)).
"""
struct RegistroNodo
    hijo_izquierdo::Int32
    hijo_derecho::Int32
    tamano_subarbol::Int32
    altura::Int16
    tipo::UInt8
    banderas::UInt8
    valor::Float64
end

"""
Grafo que contiene muchos arboles que comparten nodos. Los nodos solo se agregan al
final y nunca cambian. El cache de resultados (opcional) vive en arreglos paralelos y en
bloques grandes de Float64, no en un objeto por nodo.
"""
mutable struct Graph
    nodos::Vector{RegistroNodo}
    nodo_de_variable::Vector{Int32}             # nodo compartido de cada variable (0 = aun no existe)
    cache_activado::Bool                     # hay arreglos de cache por nodo
    dataset_en_cache::Vector{Int32}         # dataset del cache: 0 = ninguno, -id_dataset = llenandose
    posicion_en_cache::Vector{Int64}        # (bloque << 32) | inicio dentro del bloque
    bloques_cache::Vector{Vector{Float64}}
    usado_en_ultimo_bloque::Int
    valores_en_cache::Int               # valores de cache reservados (para medir memoria)
    nodos_llenando_cache::Vector{Int32}          # nodos cuyo cache se llena en la evaluacion actual
end

Graph() = Graph(RegistroNodo[], Int32[], false, Int32[], Int64[], Vector{Float64}[], 0, 0, Int32[])

"Grafo por omision (arboles creados fuera de full_gp y benchmark_crossover)."
const GRAFO_POR_OMISION = Graph()

"Un arbol: su grafo y el indice de su raiz. Copiarlo no copia nodos."
struct Tree
    grafo::Graph
    raiz::Int32
end

@inline se_lee_directo(registro::RegistroNodo) = registro.tipo <= TIPO_VARIABLE || (registro.banderas & BANDERA_PLEGADO) != 0
@inline es_constante_o_plegado(registro::RegistroNodo) = registro.tipo == TIPO_CONSTANTE || (registro.banderas & BANDERA_PLEGADO) != 0

"Mayor indice de variable del subarbol (0 = sin variables), en O(1)."
@inline function mayor_indice_variable(registro::RegistroNodo)::Int
    registro.tipo == TIPO_VARIABLE && return Int(registro.hijo_izquierdo)
    es_constante_o_plegado(registro) && return 0
    return Int(registro.valor)
end

function activar_cache!(grafo::Graph)
    if !grafo.cache_activado
        total_nodos = length(grafo.nodos)
        grafo.dataset_en_cache = zeros(Int32, total_nodos)
        grafo.posicion_en_cache = zeros(Int64, total_nodos)
        grafo.cache_activado = true
    end
    return grafo
end

@inline function agregar_nodo!(grafo::Graph, registro::RegistroNodo)::Int32
    push!(grafo.nodos, registro)
    if grafo.cache_activado
        push!(grafo.dataset_en_cache, Int32(0))
        push!(grafo.posicion_en_cache, Int64(0))
    end
    return Int32(length(grafo.nodos))
end

"Registro de un operador a partir de sus hijos: tamano, altura, plegado (siempre) y variables."
@inline function registro_operador(grafo::Graph, operador::UInt8, hijo_izquierdo::Int32, hijo_derecho::Int32)::RegistroNodo
    nodos = grafo.nodos
    registro_izquierdo = @inbounds nodos[hijo_izquierdo]
    if hijo_derecho == 0
        esta_plegado = es_constante_o_plegado(registro_izquierdo)
        valor = esta_plegado ? raiz_protegida(registro_izquierdo.valor) : Float64(mayor_indice_variable(registro_izquierdo))
        return RegistroNodo(hijo_izquierdo, Int32(0), registro_izquierdo.tamano_subarbol + Int32(1), registro_izquierdo.altura + Int16(1), operador,
                       esta_plegado ? BANDERA_PLEGADO : 0x00, valor)
    end
    registro_derecho = @inbounds nodos[hijo_derecho]
    esta_plegado = es_constante_o_plegado(registro_izquierdo) && es_constante_o_plegado(registro_derecho)
    valor = esta_plegado ? aplicar_operador(operador, registro_izquierdo.valor, registro_derecho.valor) :
                     Float64(max(mayor_indice_variable(registro_izquierdo), mayor_indice_variable(registro_derecho)))
    return RegistroNodo(hijo_izquierdo, hijo_derecho, registro_izquierdo.tamano_subarbol + registro_derecho.tamano_subarbol + Int32(1),
                   max(registro_izquierdo.altura, registro_derecho.altura) + Int16(1), operador,
                   esta_plegado ? BANDERA_PLEGADO : 0x00, valor)
end

nodo_constante(grafo::Graph, valor::Float64) =
    agregar_nodo!(grafo, RegistroNodo(Int32(0), Int32(0), Int32(1), Int16(0), TIPO_CONSTANTE, 0x00, valor))

"Nodo de la variable x`indice`: hay una sola instancia por grafo, compartida."
function nodo_variable(grafo::Graph, indice::Integer)
    indice >= 1 || throw(ArgumentError("las variables empiezan en x1 (indice >= 1)"))
    while length(grafo.nodo_de_variable) < indice
        push!(grafo.nodo_de_variable, Int32(0))
    end
    nodo = @inbounds grafo.nodo_de_variable[indice]
    if nodo == 0
        nodo = agregar_nodo!(grafo, RegistroNodo(Int32(indice), Int32(0), Int32(1), Int16(0), TIPO_VARIABLE, 0x00, 0.0))
        grafo.nodo_de_variable[indice] = nodo
    end
    return nodo
end

"Nodo operador validado (para el lector de texto y las pruebas)."
function nodo_operador(grafo::Graph, operador::UInt8, hijo_izquierdo::Integer, hijo_derecho::Integer=0)
    (OP_SUMA <= operador <= OP_RAIZ) || throw(ArgumentError("codigo de operacion invalido: $operador"))
    (operador == OP_RAIZ) == (hijo_derecho == 0) ||
        throw(ArgumentError("'$(simbolo_operador(operador))' requiere $(operador == OP_RAIZ ? 1 : 2) hijo(s)"))
    total_nodos = length(grafo.nodos)
    (1 <= hijo_izquierdo <= total_nodos && 0 <= hijo_derecho <= total_nodos) || throw(ArgumentError("hijo inexistente en el grafo"))
    return agregar_nodo!(grafo, registro_operador(grafo, operador, Int32(hijo_izquierdo), Int32(hijo_derecho)))
end

"Suelta los nodos creados despues de `marca_nodos` (por ejemplo, los hijos del benchmark)."
function soltar_nodos_desde!(grafo::Graph, marca_nodos::Int)
    resize!(grafo.nodos, marca_nodos)
    if grafo.cache_activado
        resize!(grafo.dataset_en_cache, marca_nodos)
        resize!(grafo.posicion_en_cache, marca_nodos)
    end
    for indice_variable in eachindex(grafo.nodo_de_variable)
        grafo.nodo_de_variable[indice_variable] > marca_nodos && (grafo.nodo_de_variable[indice_variable] = 0)
    end
    return grafo
end

@inline registro_de_la_raiz(arbol::Tree) = arbol.grafo.nodos[arbol.raiz]
"Numero de nodos (O(1): se guarda en cada nodo)."
node_count(arbol::Tree) = Int(registro_de_la_raiz(arbol).tamano_subarbol)
"Profundidad del arbol, hoja sola = 0 (O(1): se guarda en cada nodo)."
tree_depth(arbol::Tree) = Int(registro_de_la_raiz(arbol).altura)

"""
Clonacion. Los nodos nunca cambian, asi que compartirlos es seguro: ningun operador
puede alterar a un padre. Por eso `clone` devuelve el mismo arbol (aprobado por el
profesor). `copia_profunda_arbol` hace una copia nodo por nodo, solo para pruebas.
"""
clone(arbol::Tree) = arbol
copia_profunda_arbol(arbol::Tree) = Tree(arbol.grafo, copia_profunda_nodo!(arbol.grafo, arbol.raiz))
function copia_profunda_nodo!(grafo::Graph, nodo::Int32)::Int32
    registro = grafo.nodos[nodo]
    registro.tipo == TIPO_CONSTANTE && return nodo_constante(grafo, registro.valor)
    registro.tipo == TIPO_VARIABLE && return nodo
    copia_izquierda = copia_profunda_nodo!(grafo, registro.hijo_izquierdo)
    copia_derecha = registro.hijo_derecho == 0 ? Int32(0) : copia_profunda_nodo!(grafo, registro.hijo_derecho)
    return agregar_nodo!(grafo, registro_operador(grafo, registro.tipo, copia_izquierda, copia_derecha))
end

function grafo_comun(arbol_a::Tree, arbol_b::Tree)
    arbol_a.grafo === arbol_b.grafo || throw(ArgumentError("los dos arboles deben estar en el mismo grafo"))
    return arbol_a.grafo
end

function expression(arbol::Tree, precision::Integer=8)
    salida = IOBuffer()
    escribir_expresion(salida, arbol.grafo.nodos, arbol.raiz, Int(precision))
    return String(take!(salida))
end

function escribir_expresion(io::IO, nodos::Vector{RegistroNodo}, nodo::Int32, precision::Int)
    registro = nodos[nodo]
    if registro.tipo == TIPO_CONSTANTE
        print(io, format_number(registro.valor, precision))
    elseif registro.tipo == TIPO_VARIABLE
        print(io, 'x', registro.hijo_izquierdo)
    elseif registro.tipo == OP_RAIZ
        print(io, "sqrt(")
        escribir_expresion(io, nodos, registro.hijo_izquierdo, precision)
        print(io, ')')
    else
        print(io, '(')
        escribir_expresion(io, nodos, registro.hijo_izquierdo, precision)
        print(io, ' ', simbolo_operador(registro.tipo), ' ')
        escribir_expresion(io, nodos, registro.hijo_derecho, precision)
        print(io, ')')
    end
end

Base.show(io::IO, arbol::Tree) = print(io, expression(arbol))

# ---------------------------------------------------------------------------
# Lectura del formato de texto comun
# ---------------------------------------------------------------------------
mutable struct LectorExpresion
    texto::String
    posicion_actual::Int
    grafo::Graph
end

error_de_lectura(lector::LectorExpresion, motivo) =
    throw(ArgumentError("Expresion invalida ($motivo) en posicion $(lector.posicion_actual): $(lector.texto)"))
caracter_actual(lector::LectorExpresion) = lector.posicion_actual <= ncodeunits(lector.texto) ? Char(codeunit(lector.texto, lector.posicion_actual)) : '\0'

function saltar_espacios!(lector::LectorExpresion)
    while caracter_actual(lector) == ' ' || caracter_actual(lector) == '\t'
        lector.posicion_actual += 1
    end
end

function exigir_caracter!(lector::LectorExpresion, caracter_esperado::Char)
    saltar_espacios!(lector)
    caracter_actual(lector) == caracter_esperado || error_de_lectura(lector, "se esperaba '$caracter_esperado'")
    lector.posicion_actual += 1
end

function coincide_texto(lector::LectorExpresion, palabra::String)
    largo_palabra = ncodeunits(palabra)
    lector.posicion_actual + largo_palabra - 1 <= ncodeunits(lector.texto) || return false
    for desplazamiento in 1:largo_palabra
        codeunit(lector.texto, lector.posicion_actual + desplazamiento - 1) == codeunit(palabra, desplazamiento) || return false
    end
    return true
end

function leer_palabra!(lector::LectorExpresion)
    inicio = lector.posicion_actual
    while lector.posicion_actual <= ncodeunits(lector.texto) && !(caracter_actual(lector) in (' ', '\t', '(', ')'))
        lector.posicion_actual += 1
    end
    return String(codeunits(lector.texto)[inicio:lector.posicion_actual-1])
end

function leer_nodo!(lector::LectorExpresion)::Int32
    saltar_espacios!(lector)
    caracter = caracter_actual(lector)
    caracter == '\0' && error_de_lectura(lector, "fin inesperado")
    if caracter == '('
        lector.posicion_actual += 1
        hijo_izquierdo = leer_nodo!(lector)
        saltar_espacios!(lector)
        operador = get(OPERADOR_BINARIO_POR_SIMBOLO, caracter_actual(lector), nothing)
        operador === nothing && error_de_lectura(lector, "operador desconocido")
        lector.posicion_actual += 1
        hijo_derecho = leer_nodo!(lector)
        exigir_caracter!(lector, ')')
        return nodo_operador(lector.grafo, operador, hijo_izquierdo, hijo_derecho)
    elseif coincide_texto(lector, "sqrt(")
        lector.posicion_actual += 5
        hijo_en_monticulo = leer_nodo!(lector)
        exigir_caracter!(lector, ')')
        return nodo_operador(lector.grafo, OP_RAIZ, hijo_en_monticulo)
    elseif caracter == 'x'
        lector.posicion_actual += 1
        indice = tryparse(Int, leer_palabra!(lector))
        (indice === nothing || indice < 1) && error_de_lectura(lector, "variable invalida")
        return nodo_variable(lector.grafo, indice)
    end
    valor = tryparse(Float64, leer_palabra!(lector))
    valor === nothing && error_de_lectura(lector, "numero invalido")
    return nodo_constante(lector.grafo, valor)
end

"Lee el formato de expression(): \"((x1 + -0.25) * sqrt(x2))\"."
function parse_expression(texto::AbstractString; grafo::Graph=GRAFO_POR_OMISION)::Tree
    lector = LectorExpresion(String(texto), 1, grafo)
    raiz = leer_nodo!(lector)
    saltar_espacios!(lector)
    lector.posicion_actual <= ncodeunits(lector.texto) && error_de_lectura(lector, "texto sobrante")
    return Tree(grafo, raiz)
end

# ---------------------------------------------------------------------------
# Dataset (por filas para eval_row y por columnas para las operaciones vectoriales)
# ---------------------------------------------------------------------------
const CONTADOR_DATASETS = Ref(0)

# Un Dataset NO debe modificarse despues de crearse: el cache de los nodos se identifica
# con `id_dataset`. El constructor copia los datos.
struct Dataset
    filas::Vector{Vector{Float64}}
    valores_y::Vector{Float64}
    id_dataset::Int  # identifica el dataset en el cache de los nodos
    columnas::Matrix{Float64}  # columnas[i, j] = x_j de la fila i (para las operaciones vectoriales)
    function Dataset(filas::AbstractVector, valores_y::AbstractVector)
        (isempty(filas) || length(filas) != length(valores_y)) &&
            throw(ArgumentError("Dataset vacio o inconsistente"))
        numero_variables_dataset = length(filas[1])
        all(fila -> length(fila) == numero_variables_dataset, filas) ||
            throw(ArgumentError("Dimensiones inconsistentes del dataset"))
        columnas = Matrix{Float64}(undef, length(filas), numero_variables_dataset)
        for (i, fila) in enumerate(filas), j in 1:numero_variables_dataset
            columnas[i, j] = fila[j]
        end
        CONTADOR_DATASETS[] += 1
        return new([Vector{Float64}(fila) for fila in filas], Vector{Float64}(valores_y), CONTADOR_DATASETS[],
                   columnas)
    end
end

nvariables(datos::Dataset) = length(datos.filas[1])
nrows(datos::Dataset) = length(datos.valores_y)
dataset_from_rows(filas::AbstractVector, valores_y::AbstractVector) = Dataset(filas, valores_y)

"Mismo formato que B: x1,...,xn,y; encabezado opcional en la primera linea."
function read_csv(ruta::AbstractString)
    filas = Vector{Vector{Float64}}()
    valores_y = Float64[]
    columnas_esperadas = 0
    # readlines lee y CIERRA el archivo antes de procesarlo: si una linea es invalida y se
    # lanza un error, el archivo no queda abierto (en Windows impediria borrarlo).
    for (numero_linea, linea) in enumerate(readlines(ruta))
        isempty(strip(linea)) && continue
        campos = [strip(campo) for campo in split(linea, ',')]
        numeros_leidos = [tryparse(Float64, campo) for campo in campos]
        # Encabezado solo si NINGUN campo es numerico (p. ej. x1,x2,y), igual que A y B.
        numero_linea == 1 && all(isnothing, numeros_leidos) && continue
        valores = Float64[]
        problema = ""
        for (campo, numero_leido) in zip(campos, numeros_leidos)
            if numero_leido === nothing || !isfinite(numero_leido)
                problema = isempty(campo) ? "campo vacio" : "numero invalido: $campo"
                break
            end
            push!(valores, numero_leido)
        end
        if isempty(problema) && length(valores) < 2
            problema = "faltan columnas"
        end
        if isempty(problema)
            columnas_esperadas == 0 && (columnas_esperadas = length(valores))
            length(valores) == columnas_esperadas || (problema = "columnas inconsistentes")
        end
        isempty(problema) || error("CSV linea $numero_linea: $problema")
        push!(valores_y, pop!(valores))
        push!(filas, valores)
    end
    isempty(filas) && error("Dataset sin filas numericas")
    return Dataset(filas, valores_y)
end

# ---------------------------------------------------------------------------
# Evaluacion de referencia (recursiva) y piezas comunes
# ---------------------------------------------------------------------------
"Referencia recursiva sin cache y sin leer el plegado: evalua el arbol en un vector."
eval_row(arbol::Tree, fila::AbstractVector{Float64})::Float64 = evaluar_fila_recursiva(arbol.grafo.nodos, arbol.raiz, fila)

function evaluar_fila_recursiva(nodos::Vector{RegistroNodo}, nodo::Int32, fila::AbstractVector{Float64})::Float64
    registro = nodos[nodo]
    registro.tipo == TIPO_CONSTANTE && return registro.valor
    if registro.tipo == TIPO_VARIABLE
        1 <= registro.hijo_izquierdo <= length(fila) || throw(ArgumentError("Indice de variable fuera del vector"))
        return @inbounds fila[registro.hijo_izquierdo]
    end
    valor_izquierdo = evaluar_fila_recursiva(nodos, registro.hijo_izquierdo, fila)
    registro.tipo == OP_RAIZ && return raiz_protegida(valor_izquierdo)
    return aplicar_operador(registro.tipo, valor_izquierdo, evaluar_fila_recursiva(nodos, registro.hijo_derecho, fila))
end

const FILA_SIN_VARIABLES = [0.0]  # fila de relleno para datasets sin variables

# Valor de un nodo que se lee directo (constante, variable o plegado), sin saltos: se
# leen las dos posibilidades y se elige una con `ifelse`. fila tiene al menos un elemento.
# Se usa cuando la raiz misma se lee directo (fitness no arma lista para ella).
@inline function valor_directo(registro::RegistroNodo, fila::Vector{Float64})::Float64
    es_variable = registro.tipo == TIPO_VARIABLE
    valor_variable = @inbounds fila[ifelse(es_variable, registro.hijo_izquierdo, Int32(1))]
    return ifelse(es_variable, valor_variable, registro.valor)
end

@inline function bloque_e_inicio_cache(grafo::Graph, nodo::Int32)
    posicion_cache = @inbounds grafo.posicion_en_cache[nodo]
    return @inbounds(grafo.bloques_cache[posicion_cache >> 32]), Int(posicion_cache & 0xffffffff)
end

function reservar_cache!(grafo::Graph, numero_filas::Int)::Int64
    if isempty(grafo.bloques_cache) || grafo.usado_en_ultimo_bloque + numero_filas > length(grafo.bloques_cache[end])
        push!(grafo.bloques_cache, Vector{Float64}(undef, max(VALORES_POR_BLOQUE_CACHE, numero_filas)))
        grafo.usado_en_ultimo_bloque = 0
    end
    inicio = grafo.usado_en_ultimo_bloque
    grafo.usado_en_ultimo_bloque += numero_filas
    grafo.valores_en_cache += numero_filas
    return (Int64(length(grafo.bloques_cache)) << 32) | Int64(inicio)
end

function descartar_cache_incompleto!(grafo::Graph)
    for nodo in grafo.nodos_llenando_cache
        @inbounds grafo.dataset_en_cache[nodo] = Int32(0)
    end
    empty!(grafo.nodos_llenando_cache)
end

# ---------------------------------------------------------------------------
# Evaluacion con lista postfija
# ---------------------------------------------------------------------------
# Antes de recorrer las filas, el arbol se traduce UNA vez a una lista lineal de
# instrucciones en postfijo, y luego esa lista se recorre con operaciones vectoriales
# (mas abajo). Se ahorran las revisiones que una recursion repetiria en cada nodo y en
# cada fila (cache, tipo de hijo). Mismas operaciones y en el mismo orden que la
# recursion (eval_row): el MSE es identico bit a bit.
const INSTR_APILAR_VARIABLE = Int32(1)     # apila x[argumento]
const INSTR_APILAR_CONSTANTE = Int32(2)   # apila valor
const INSTR_APILAR_CACHE = Int32(3)   # apila el cache del nodo: bloques_cache[argumento][inicio + i]
const INSTR_SUMA = Int32(4)
const INSTR_RESTA = Int32(5)
const INSTR_MULTIPLICACION = Int32(6)
const INSTR_DIVISION = Int32(7)
const INSTR_RAIZ = Int32(8)
const INSTR_GUARDAR_CACHE = Int32(9)   # guarda el tope en el cache del nodo: bloques_cache[argumento][inicio + i]

"Instruccion de la lista postfija (24 bytes, sin punteros)."
struct InstruccionPostfija
    codigo::Int32
    argumento::Int32      # variable (INSTR_APILAR_VARIABLE) o bloque del cache (INSTR_APILAR_CACHE, INSTR_GUARDAR_CACHE)
    inicio::Int      # inicio dentro del bloque (INSTR_APILAR_CACHE, INSTR_GUARDAR_CACHE)
    valor::Float64  # constante (INSTR_APILAR_CONSTANTE)
end

# Nodo chico que ya se evaluo una vez sin guardar cache (ver tamano_minimo_reuso).
const VISTO_UNA_VEZ = typemin(Int32)
# Una sola evaluacion a la vez (un hilo): la lista y su pila se reutilizan.
const LISTA_POSTFIJA = InstruccionPostfija[]
const PILA_POSTFIJA = Float64[]

instruccion_de_operador(operador::UInt8) = operador == OP_SUMA ? INSTR_SUMA : operador == OP_RESTA ? INSTR_RESTA : operador == OP_MULTIPLICACION ? INSTR_MULTIPLICACION :
                        operador == OP_DIVISION ? INSTR_DIVISION : INSTR_RAIZ

# Traduce el subarbol `nodo` a postfijo (hijo izquierdo, derecho y luego el operador):
# - nodo que se lee directo (variable, constante o plegado): INSTR_APILAR_VARIABLE o INSTR_APILAR_CONSTANTE;
# - nodo con cache completo para este dataset: INSTR_APILAR_CACHE (no se recorre su subarbol);
# - nodo de tamano >= tamano_minimo_cache: guarda su cache desde la primera vez que se evalua;
# - nodo con minimo_reuso <= tamano < tamano_minimo_cache: guarda su cache la SEGUNDA vez que se evalua (la
#   primera solo se marca con VISTO_UNA_VEZ). Asi solo guardan cache los subarboles chicos que de
#   verdad se reusan, sin el costo de memoria de bajar tamano_minimo_cache para toda la poblacion.
# INSTR_GUARDAR_CACHE lleva el nodo en `argumento`; su lugar en el cache se reserva despues
# (reservar_lugares_cache!).
# `cubierto_por_ancestro`: un ancestro chico ya va a guardar su cache en esta evaluacion. Entonces este
# nodo no guarda ni se marca: la proxima vez se lee el ancestro y no se baja hasta aqui.
# Sin esta regla, en profundidad 15 (S = 512) cada hijo guardaba cientos de subarboles
# anidados y la memoria se disparaba (modelo en C++: 5.9 GB contra 2.0 GB con 2,000 arboles).
function traducir_a_postfijo!(lista::Vector{InstruccionPostfija}, grafo::Graph, nodo::Int32, id_dataset::Int32,
                   tamano_minimo_cache::Int, minimo_reuso::Int,
                   cubierto_por_ancestro::Bool=false)
    registro = @inbounds grafo.nodos[nodo]
    if se_lee_directo(registro)
        push!(lista, registro.tipo == TIPO_VARIABLE ? InstruccionPostfija(INSTR_APILAR_VARIABLE, registro.hijo_izquierdo, 0, 0.0) :
                                           InstruccionPostfija(INSTR_APILAR_CONSTANTE, Int32(0), 0, registro.valor))
        return nothing
    end
    estado_cache = @inbounds grafo.dataset_en_cache[nodo]
    if estado_cache == id_dataset
        posicion_cache = @inbounds grafo.posicion_en_cache[nodo]
        push!(lista, InstruccionPostfija(INSTR_APILAR_CACHE, Int32(posicion_cache >> 32), Int(posicion_cache & 0xffffffff), 0.0))
        return nothing
    end
    es_subarbol_chico = !cubierto_por_ancestro && minimo_reuso > 0 && minimo_reuso <= registro.tamano_subarbol < tamano_minimo_cache
    hijos_cubiertos = cubierto_por_ancestro || (es_subarbol_chico && estado_cache == VISTO_UNA_VEZ)  # este nodo guardara: sus hijos no
    traducir_a_postfijo!(lista, grafo, registro.hijo_izquierdo, id_dataset, tamano_minimo_cache, minimo_reuso, hijos_cubiertos)
    registro.tipo == OP_RAIZ ||
        traducir_a_postfijo!(lista, grafo, registro.hijo_derecho, id_dataset, tamano_minimo_cache, minimo_reuso, hijos_cubiertos)
    push!(lista, InstruccionPostfija(instruccion_de_operador(registro.tipo), Int32(0), 0, 0.0))
    debe_guardar_cache = registro.tamano_subarbol >= tamano_minimo_cache || estado_cache == -id_dataset
    if !debe_guardar_cache && es_subarbol_chico
        if estado_cache == VISTO_UNA_VEZ
            debe_guardar_cache = true
        else
            @inbounds grafo.dataset_en_cache[nodo] = VISTO_UNA_VEZ
        end
    end
    debe_guardar_cache && push!(lista, InstruccionPostfija(INSTR_GUARDAR_CACHE, nodo, 0, 0.0))
    return nothing
end

# Reserva el cache de los nodos que se van a guardar y pone su lugar en la lista.
function reservar_lugares_cache!(lista::Vector{InstruccionPostfija}, grafo::Graph, id_dataset::Int32, numero_filas::Int)
    @inbounds for posicion in eachindex(lista)
        instruccion = lista[posicion]
        instruccion.codigo == INSTR_GUARDAR_CACHE || continue
        nodo = instruccion.argumento
        if grafo.dataset_en_cache[nodo] != -id_dataset   # un nodo repetido en el arbol se reserva una sola vez
            grafo.posicion_en_cache[nodo] = reservar_cache!(grafo, numero_filas)
            grafo.dataset_en_cache[nodo] = -id_dataset
            push!(grafo.nodos_llenando_cache, nodo)
        end
        posicion_cache = grafo.posicion_en_cache[nodo]
        lista[posicion] = InstruccionPostfija(INSTR_GUARDAR_CACHE, Int32(posicion_cache >> 32), Int(posicion_cache & 0xffffffff), 0.0)
    end
    return nothing
end

# --- Lista postfija con operaciones vectoriales (aprobadas por el profesor) ---------
# Cada instruccion de la lista es una operacion vectorial sobre FILAS_POR_VECTOR filas: apilar
# la columna de una variable, sumar dos columnas, etc. Cada lugar de la pila es un vector
# de FILAS_POR_VECTOR valores (la pila es un solo Vector: el lugar p ocupa
# (p-1)*FILAS_POR_VECTOR+1 .. p*FILAS_POR_VECTOR). Son las mismas operaciones, y la suma del error se
# hace fila por fila en el mismo orden, con el mismo corte: el MSE es identico bit a bit.
# El costo de decidir cada instruccion se reparte entre las filas del vector, asi que la
# lista conviene tambien en los arboles largos.
const FILAS_POR_VECTOR = 64

function ejecutar_lista_postfija!(lista::Vector{InstruccionPostfija}, pila::Vector{Float64},
                          bloques_cache::Vector{Vector{Float64}}, columnas::Matrix{Float64},
                          inicio_grupo::Int, filas_en_grupo::Int)
    filas_por_lugar = FILAS_POR_VECTOR
    lugares_usados = 0
    @inbounds for instruccion in lista
        codigo = instruccion.codigo
        if codigo == INSTR_APILAR_VARIABLE
            inicio_lugar = lugares_usados * filas_por_lugar
            lugares_usados += 1
            variable = Int(instruccion.argumento)
            for fila in 1:filas_en_grupo
                pila[inicio_lugar + fila] = columnas[inicio_grupo + fila, variable]
            end
        elseif codigo == INSTR_APILAR_CONSTANTE
            inicio_lugar = lugares_usados * filas_por_lugar
            lugares_usados += 1
            valor_constante = instruccion.valor
            for fila in 1:filas_en_grupo
                pila[inicio_lugar + fila] = valor_constante
            end
        elseif codigo == INSTR_APILAR_CACHE
            inicio_lugar = lugares_usados * filas_por_lugar
            lugares_usados += 1
            bloque = bloques_cache[instruccion.argumento]
            inicio_en_cache = instruccion.inicio + inicio_grupo
            for fila in 1:filas_en_grupo
                pila[inicio_lugar + fila] = bloque[inicio_en_cache + fila]
            end
        elseif codigo == INSTR_GUARDAR_CACHE
            inicio_lugar = (lugares_usados - 1) * filas_por_lugar
            bloque = bloques_cache[instruccion.argumento]
            inicio_en_cache = instruccion.inicio + inicio_grupo
            for fila in 1:filas_en_grupo
                bloque[inicio_en_cache + fila] = pila[inicio_lugar + fila]
            end
        elseif codigo == INSTR_RAIZ
            inicio_lugar = (lugares_usados - 1) * filas_por_lugar
            for fila in 1:filas_en_grupo
                pila[inicio_lugar + fila] = raiz_protegida(pila[inicio_lugar + fila])
            end
        else
            inicio_lugar_derecho = (lugares_usados - 1) * filas_por_lugar
            lugares_usados -= 1
            inicio_lugar_izquierdo = (lugares_usados - 1) * filas_por_lugar
            if codigo == INSTR_SUMA
                for fila in 1:filas_en_grupo
                    pila[inicio_lugar_izquierdo + fila] = pila[inicio_lugar_izquierdo + fila] + pila[inicio_lugar_derecho + fila]
                end
            elseif codigo == INSTR_RESTA
                for fila in 1:filas_en_grupo
                    pila[inicio_lugar_izquierdo + fila] = pila[inicio_lugar_izquierdo + fila] - pila[inicio_lugar_derecho + fila]
                end
            elseif codigo == INSTR_MULTIPLICACION
                for fila in 1:filas_en_grupo
                    pila[inicio_lugar_izquierdo + fila] = pila[inicio_lugar_izquierdo + fila] * pila[inicio_lugar_derecho + fila]
                end
            else
                for fila in 1:filas_en_grupo
                    pila[inicio_lugar_izquierdo + fila] = division_protegida(pila[inicio_lugar_izquierdo + fila], pila[inicio_lugar_derecho + fila])
                end
            end
        end
    end
    return nothing
end

# Ciclo de filas de fitness, con las predicciones de FILAS_POR_VECTOR filas a la vez.
function mse_con_lista_postfija(grafo::Graph, datos::Dataset, id_dataset::Int32, numero_filas::Int,
                             lugares_en_pila::Int, corte_mse::Float64)::Float64
    lista = LISTA_POSTFIJA
    reservar_lugares_cache!(lista, grafo, id_dataset, numero_filas)
    pila = PILA_POSTFIJA
    length(pila) < FILAS_POR_VECTOR * lugares_en_pila && resize!(pila, FILAS_POR_VECTOR * lugares_en_pila)
    bloques_cache, columnas, valores_y = grafo.bloques_cache, datos.columnas, datos.valores_y
    suma_errores = 0.0
    for inicio_grupo in 0:FILAS_POR_VECTOR:(numero_filas - 1)
        filas_en_grupo = min(FILAS_POR_VECTOR, numero_filas - inicio_grupo)
        ejecutar_lista_postfija!(lista, pila, bloques_cache, columnas, inicio_grupo, filas_en_grupo)
        @inbounds for fila in 1:filas_en_grupo  # pila[1:filas_en_grupo] = prediccion de las filas del vector
            diferencia = valores_y[inicio_grupo + fila] - pila[fila]
            error_cuadrado = diferencia * diferencia
            if !isfinite(error_cuadrado)
                descartar_cache_incompleto!(grafo)
                return Inf
            end
            suma_errores += error_cuadrado
            if !isfinite(suma_errores) || suma_errores / numero_filas > corte_mse
                descartar_cache_incompleto!(grafo)
                return Inf
            end
        end
    end
    for nodo in grafo.nodos_llenando_cache
        @inbounds grafo.dataset_en_cache[nodo] = id_dataset  # cache completo para todas las filas
    end
    empty!(grafo.nodos_llenando_cache)
    return suma_errores / numero_filas
end

"""
MSE (como el pseudocodigo del manual): el arbol se traduce a una lista postfija y se
evalua con operaciones vectoriales de FILAS_POR_VECTOR filas; el error se suma fila por fila,
en orden. Mismas operaciones y mismo orden de suma que A y B: el MSE es identico bit a bit.

Cache de resultados: los subarboles de tamano >= tamano_minimo_cache guardan su resultado desde
la primera vez (SIN_CACHE lo desactiva), y con `tamano_minimo_reuso = K > 0` los de K nodos o
mas (y menos de tamano_minimo_cache) lo guardan la segunda vez que se evaluan. No cambia el MSE.

Con `corte_mse` finito, deja de evaluar en cuanto el MSE parcial (suma/n) supera `corte_mse`: las
filas restantes solo pueden sumar, asi que el MSE final seria mayor; devuelve +Inf.
"""
function fitness(arbol::Tree, datos::Dataset, tamano_minimo_cache::Integer=TAMANO_MINIMO_CACHE_POR_OMISION;
                 corte_mse::Float64=Inf, tamano_minimo_reuso::Integer=0)::Float64
    grafo = activar_cache!(arbol.grafo)
    registro_raiz = grafo.nodos[arbol.raiz]
    numero_variables_dataset = nvariables(datos)
    # Indices de variable validados UNA vez por arbol (el mayor esta en la raiz).
    mayor_indice_variable(registro_raiz) <= numero_variables_dataset || throw(ArgumentError("Indice de variable fuera del vector"))
    descartar_cache_incompleto!(grafo)  # por si una evaluacion anterior se interrumpio
    numero_filas = nrows(datos)
    id_dataset = Int32(datos.id_dataset)
    if !se_lee_directo(registro_raiz)
        tamano_minimo_acotado = Int(min(tamano_minimo_cache, typemax(Int32) + 1))
        tamano_reuso_efectivo = tamano_minimo_cache >= SIN_CACHE ? 0 : Int(tamano_minimo_reuso)
        empty!(LISTA_POSTFIJA)
        traducir_a_postfijo!(LISTA_POSTFIJA, grafo, arbol.raiz, id_dataset, tamano_minimo_acotado, tamano_reuso_efectivo)
        return mse_con_lista_postfija(grafo, datos, id_dataset, numero_filas, Int(registro_raiz.altura) + 2, corte_mse)
    end
    # Raiz que se lee directo (constante, variable o plegada): no hace falta lista.
    suma_errores = 0.0
    @inbounds for i in 1:numero_filas
        fila = numero_variables_dataset == 0 ? FILA_SIN_VARIABLES : datos.filas[i]
        diferencia = datos.valores_y[i] - valor_directo(registro_raiz, fila)
        error_cuadrado = diferencia * diferencia
        isfinite(error_cuadrado) || return Inf
        suma_errores += error_cuadrado
        (!isfinite(suma_errores) || suma_errores / numero_filas > corte_mse) && return Inf
    end
    return suma_errores / numero_filas
end

"""
Tamano minimo de subarbol que guarda cache desde que se crea. Con operaciones vectoriales
recalcular es tan barato que S = 2^(profundidad_maxima + 1): ningun arbol llega a ese tamano (tiene a
lo mas 2^(profundidad_maxima + 1) - 1 nodos), asi que solo guardan cache los subarboles que se reusan
(`tamano_minimo_reuso`). Da 256, 1024 y 8192 en profundidades 7, 9 y 12.
S crece si la estimacion del cache pasa de 4 veces `megabytes_cache` megabytes (estimacion muy
conservadora: poblacion + descendientes, arboles grow_full); la memoria real la acota la
compactacion del grafo (cache > 2 * megabytes_cache).
"""
function auto_cache_min_size(poblacion::Integer, profundidad_maxima::Integer, numero_filas::Integer,
                             megabytes_cache::Integer)
    megabytes_cache <= 0 && return SIN_CACHE
    presupuesto_bytes = megabytes_cache * 2.0^20
    nodos_esperados_por_arbol = sum(1.8^nivel for nivel in 0:profundidad_maxima)
    tamano_minimo = 2^(profundidad_maxima + 1)
    while tamano_minimo < 2^20 && 2.0 * poblacion * nodos_esperados_por_arbol / tamano_minimo * numero_filas * 8.0 > 4.0 * presupuesto_bytes
        tamano_minimo *= 2
    end
    return tamano_minimo
end

# ---------------------------------------------------------------------------
# Generacion (mismas reglas y mismo consumo del generador que A)
# ---------------------------------------------------------------------------
@inline constante_aleatoria(rng::AbstractRNG) = 2.0 * rand(rng) - 1.0  # igual que A

# El padre se reserva ANTES que sus hijos: el arbol queda en memoria en preorden. El
# generador se consume igual que en A: operador, hijo izquierdo, hijo derecho.
function crecer_nodo!(grafo::Graph, niveles_restantes::Int, cantidad_variables::Int, rng::AbstractRNG, completo::Bool)::Int32
    if niveles_restantes == 0 || (!completo && rand(rng, 0:3) == 0)
        if cantidad_variables == 0 || rand(rng, 0:1) == 0
            return nodo_constante(grafo, constante_aleatoria(rng))
        end
        return nodo_variable(grafo, rand(rng, 1:cantidad_variables))
    end
    operador_sorteado = OPERADORES_SORTEABLES[rand(rng, 1:5)]
    padre = agregar_nodo!(grafo, RegistroNodo(Int32(0), Int32(0), Int32(0), Int16(0), operador_sorteado, 0x00, 0.0))
    hijo_izquierdo = crecer_nodo!(grafo, niveles_restantes - 1, cantidad_variables, rng, completo)
    hijo_derecho = operador_sorteado == OP_RAIZ ? Int32(0) : crecer_nodo!(grafo, niveles_restantes - 1, cantidad_variables, rng, completo)
    @inbounds grafo.nodos[padre] = registro_operador(grafo, operador_sorteado, hijo_izquierdo, hijo_derecho)
    return padre
end

validar_profundidad(profundidad::Integer) = profundidad >= 0 || throw(ArgumentError("La profundidad debe ser >= 0"))

"Arbol con profundidad de A LO MAS `profundidad`."
function grow_random(profundidad::Integer, numero_variables::Integer, rng::AbstractRNG;
                     grafo::Graph=GRAFO_POR_OMISION)::Tree
    validar_profundidad(profundidad)
    return Tree(grafo, crecer_nodo!(grafo, Int(profundidad), Int(numero_variables), rng, false))
end

"Arbol cuyas hojas estan TODAS exactamente a profundidad `profundidad`."
function grow_full(profundidad::Integer, numero_variables::Integer, rng::AbstractRNG;
                   grafo::Graph=GRAFO_POR_OMISION)::Tree
    validar_profundidad(profundidad)
    return Tree(grafo, crecer_nodo!(grafo, Int(profundidad), Int(numero_variables), rng, true))
end

"Nodos esperados de grow_full(profundidad): sum 1.8^k (operador binario 4/5, sqrt 1/5)."
nodos_esperados_arbol_completo(profundidad::Integer) = sum(1.8^nivel for nivel in 0:profundidad)

# ---------------------------------------------------------------------------
# Navegacion y copia de camino
# ---------------------------------------------------------------------------
"k-esimo nodo en PREORDEN (1 = raiz; luego subarbol izquierdo y derecho, como A) y su profundidad."
function nodo_en_preorden(nodos::Vector{RegistroNodo}, raiz::Int32, posicion::Int)
    nodo = raiz
    profundidad = 0
    while posicion > 1
        registro = @inbounds nodos[nodo]
        posicion -= 1
        tamano_izquierdo = Int(@inbounds(nodos[registro.hijo_izquierdo]).tamano_subarbol)
        if posicion <= tamano_izquierdo
            nodo = registro.hijo_izquierdo
        else
            posicion -= tamano_izquierdo
            nodo = registro.hijo_derecho
        end
        profundidad += 1
    end
    return nodo, profundidad
end

"Arbol igual a `nodo` con el nodo numero `posicion` (preorden) cambiado por `reemplazo`. Solo crea el camino."
function reemplazar_subarbol!(grafo::Graph, nodo::Int32, posicion::Int, reemplazo::Int32)::Int32
    posicion == 1 && return reemplazo
    registro = @inbounds grafo.nodos[nodo]
    posicion -= 1
    tamano_izquierdo = Int(@inbounds(grafo.nodos[registro.hijo_izquierdo]).tamano_subarbol)
    if posicion <= tamano_izquierdo
        nuevo_izquierdo = reemplazar_subarbol!(grafo, registro.hijo_izquierdo, posicion, reemplazo)
        return agregar_nodo!(grafo, registro_operador(grafo, registro.tipo, nuevo_izquierdo, registro.hijo_derecho))
    end
    nuevo_derecho = reemplazar_subarbol!(grafo, registro.hijo_derecho, posicion - tamano_izquierdo, reemplazo)
    return agregar_nodo!(grafo, registro_operador(grafo, registro.tipo, registro.hijo_izquierdo, nuevo_derecho))
end

# ---------------------------------------------------------------------------
# Operadores geneticos (mismo consumo del generador que A)
# ---------------------------------------------------------------------------
"Intercambia un subarbol de cada padre. Los padres no cambian (sus nodos son inmutables)."
function crossover(padre_a::Tree, padre_b::Tree, rng::AbstractRNG)
    grafo = grafo_comun(padre_a, padre_b)
    punto_corte_a = rand(rng, 1:node_count(padre_a))
    punto_corte_b = rand(rng, 1:node_count(padre_b))
    subarbol_a, _ = nodo_en_preorden(grafo.nodos, padre_a.raiz, punto_corte_a)
    subarbol_b, _ = nodo_en_preorden(grafo.nodos, padre_b.raiz, punto_corte_b)
    return Tree(grafo, reemplazar_subarbol!(grafo, padre_a.raiz, punto_corte_a, subarbol_b)),
           Tree(grafo, reemplazar_subarbol!(grafo, padre_b.raiz, punto_corte_b, subarbol_a))
end

"Reemplaza un subarbol por uno nuevo de grow_random."
function mutation(padre::Tree, numero_variables::Integer, rng::AbstractRNG,
                  profundidad_maxima_subarbol_nuevo::Integer=3)
    validar_profundidad(profundidad_maxima_subarbol_nuevo)
    grafo = padre.grafo
    reemplazo = crecer_nodo!(grafo, rand(rng, 0:Int(profundidad_maxima_subarbol_nuevo)), Int(numero_variables), rng, false)
    punto_corte = rand(rng, 1:node_count(padre))
    return Tree(grafo, reemplazar_subarbol!(grafo, padre.raiz, punto_corte, reemplazo))
end

"Dos subarboles son iguales: misma forma, mismos operadores, mismas variables y constantes con los mismos bits."
function subarboles_iguales(nodos::Vector{RegistroNodo}, nodo_x::Int32, nodo_y::Int32)::Bool
    nodo_x == nodo_y && return true
    registro_x = @inbounds nodos[nodo_x]
    registro_y = @inbounds nodos[nodo_y]
    (registro_x.tipo == registro_y.tipo && registro_x.tamano_subarbol == registro_y.tamano_subarbol) || return false
    registro_x.tipo == TIPO_CONSTANTE && return reinterpret(UInt64, registro_x.valor) == reinterpret(UInt64, registro_y.valor)
    registro_x.tipo == TIPO_VARIABLE && return registro_x.hijo_izquierdo == registro_y.hijo_izquierdo
    subarboles_iguales(nodos, registro_x.hijo_izquierdo, registro_y.hijo_izquierdo) || return false
    return registro_x.hijo_derecho == 0 || subarboles_iguales(nodos, registro_x.hijo_derecho, registro_y.hijo_derecho)
end

# Crossover protegido que ademas, con detectar_copias = true, avisa si un hijo es copia exacta de un
# padre (HIJOS_COPIAN_PADRES o HIJOS_COPIAN_PADRES_INTERCAMBIADOS) y en ese caso devuelve los padres mismos, sin crear
# nodos. Solo compara: consume el generador igual y los hijos son los mismos arboles.
function crossover_protegido_detectando_copias(padre_a::Tree, padre_b::Tree, profundidad_maxima::Integer, rng::AbstractRNG,
                              detectar_copias::Bool)
    validar_profundidad(profundidad_maxima)
    (tree_depth(padre_a) > profundidad_maxima || tree_depth(padre_b) > profundidad_maxima) &&
        throw(ArgumentError("Un padre supera max_depth"))
    grafo = grafo_comun(padre_a, padre_b)
    nodos = grafo.nodos
    tamano_a, tamano_b = node_count(padre_a), node_count(padre_b)
    for _ in 1:INTENTOS_CROSSOVER_PROTEGIDO
        punto_corte_a = rand(rng, 1:tamano_a)
        punto_corte_b = rand(rng, 1:tamano_b)
        subarbol_a, profundidad_punto_a = nodo_en_preorden(nodos, padre_a.raiz, punto_corte_a)
        subarbol_b, profundidad_punto_b = nodo_en_preorden(nodos, padre_b.raiz, punto_corte_b)
        if profundidad_punto_a + Int(@inbounds(nodos[subarbol_b]).altura) <= profundidad_maxima &&
           profundidad_punto_b + Int(@inbounds(nodos[subarbol_a]).altura) <= profundidad_maxima
            if detectar_copias
                (punto_corte_a == 1 && punto_corte_b == 1) && return (padre_b, padre_a, HIJOS_COPIAN_PADRES_INTERCAMBIADOS)
                subarboles_iguales(nodos, subarbol_a, subarbol_b) && return (padre_a, padre_b, HIJOS_COPIAN_PADRES)
            end
            return (Tree(grafo, reemplazar_subarbol!(grafo, padre_a.raiz, punto_corte_a, subarbol_b)),
                    Tree(grafo, reemplazar_subarbol!(grafo, padre_b.raiz, punto_corte_b, subarbol_a)), HIJOS_NUEVOS)
        end
    end
    return (padre_b, padre_a, detectar_copias ? HIJOS_COPIAN_PADRES_INTERCAMBIADOS : HIJOS_NUEVOS)
end

"""
Crossover cuyos hijos no superan profundidad_maxima: el intercambio i <-> j es valido si
prof_A(i) + altura_B(j) <= max y prof_B(j) + altura_A(i) <= max (misma regla que A
y B: 128 intentos y, si ninguno sirve, intercambio de raices).
"""
function depth_protected_crossover(padre_a::Tree, padre_b::Tree, profundidad_maxima::Integer, rng::AbstractRNG)
    primer_hijo, segundo_hijo, _ = crossover_protegido_detectando_copias(padre_a, padre_b, profundidad_maxima, rng, false)
    return primer_hijo, segundo_hijo
end

# Mutacion protegida que, con detectar_copias = true, avisa si el subarbol nuevo es igual al que
# reemplaza; en ese caso devuelve el padre mismo (hijo identico, mismo MSE).
function mutacion_protegida_detectando_copias(padre::Tree, numero_variables::Integer, profundidad_maxima::Integer,
                             rng::AbstractRNG, detectar_copias::Bool)
    validar_profundidad(profundidad_maxima)
    tree_depth(padre) > profundidad_maxima && throw(ArgumentError("El padre supera max_depth"))
    grafo = padre.grafo
    punto_corte = rand(rng, 1:node_count(padre))
    subarbol_viejo, profundidad_punto_corte = nodo_en_preorden(grafo.nodos, padre.raiz, punto_corte)
    profundidad_disponible = Int(profundidad_maxima) - profundidad_punto_corte
    reemplazo = crecer_nodo!(grafo, rand(rng, 0:profundidad_disponible), Int(numero_variables), rng, false)
    (detectar_copias && subarboles_iguales(grafo.nodos, subarbol_viejo, reemplazo)) && return (padre, true)
    return (Tree(grafo, reemplazar_subarbol!(grafo, padre.raiz, punto_corte, reemplazo)), false)
end

"Mutacion cuyo subarbol nuevo cabe en el presupuesto de profundidad restante."
function depth_protected_mutation(padre::Tree, numero_variables::Integer, profundidad_maxima::Integer,
                                  rng::AbstractRNG)
    return first(mutacion_protegida_detectando_copias(padre, numero_variables, profundidad_maxima, rng, false))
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
    cache_min_size::Int = 0      # 0 = automatico segun cache_mb; SIN_CACHE = sin cache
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

struct Individuo
    mse::Float64
    raiz::Int32  # raiz dentro del grafo de la corrida
end

mse_de(individuo::Individuo) = individuo.mse

# Monticulo de maximos con los `capacidad` mejores MSE de los hijos ya evaluados. monticulo_mejores[1] es el
# (capacidad)-esimo mejor: solo puede bajar conforme llegan hijos.
function registrar_en_mejores!(monticulo_mejores::Vector{Float64}, mse::Float64, capacidad::Int)
    if length(monticulo_mejores) < capacidad
        push!(monticulo_mejores, mse)
        posicion = length(monticulo_mejores)
        @inbounds while posicion > 1
            posicion_padre = posicion >> 1
            monticulo_mejores[posicion_padre] >= monticulo_mejores[posicion] && break
            monticulo_mejores[posicion_padre], monticulo_mejores[posicion] = monticulo_mejores[posicion], monticulo_mejores[posicion_padre]
            posicion = posicion_padre
        end
    elseif mse < monticulo_mejores[1]
        monticulo_mejores[1] = mse
        tamano_monticulo = length(monticulo_mejores)
        posicion = 1
        @inbounds while true
            hijo_en_monticulo = 2posicion
            hijo_en_monticulo > tamano_monticulo && break
            (hijo_en_monticulo < tamano_monticulo && monticulo_mejores[hijo_en_monticulo + 1] > monticulo_mejores[hijo_en_monticulo]) && (hijo_en_monticulo += 1)
            monticulo_mejores[posicion] >= monticulo_mejores[hijo_en_monticulo] && break
            monticulo_mejores[posicion], monticulo_mejores[hijo_en_monticulo] = monticulo_mejores[hijo_en_monticulo], monticulo_mejores[posicion]
            posicion = hijo_en_monticulo
        end
    end
    return monticulo_mejores
end

function evaluar_hijo!(monticulo_mejores::Vector{Float64}, arbol::Tree, datos::Dataset, tamano_minimo_cache::Int, mitad_poblacion::Int,
                       corte_temprano::Bool, tamano_minimo_reuso::Int)
    corte_mse = (corte_temprano && length(monticulo_mejores) == mitad_poblacion) ? @inbounds(monticulo_mejores[1]) : Inf
    mse = fitness(arbol, datos, tamano_minimo_cache; corte_mse=corte_mse, tamano_minimo_reuso=tamano_minimo_reuso)
    registrar_en_mejores!(monticulo_mejores, mse, mitad_poblacion)
    return mse
end

# Hijo que es copia exacta de un padre: su MSE es el del padre, sin evaluar las filas. Se
# registra igual que si se hubiera evaluado: con el corte temprano, fitness habria devuelto
# +Inf justo cuando el MSE pasa del corte.
function registrar_hijo_copia!(monticulo_mejores::Vector{Float64}, mse_padre::Float64, mitad_poblacion::Int, corte_temprano::Bool)
    corte_mse = (corte_temprano && length(monticulo_mejores) == mitad_poblacion) ? @inbounds(monticulo_mejores[1]) : Inf
    mse = mse_padre > corte_mse ? Inf : mse_padre
    registrar_en_mejores!(monticulo_mejores, mse, mitad_poblacion)
    return mse
end

# Copia los arboles vivos (y su cache completo) a un grafo nuevo, conservando lo que
# comparten. Se usa en corridas largas para que la memoria no crezca sin limite.
function compactar_grafo(grafo_viejo::Graph, poblacion::Vector{Individuo}, datos::Dataset)
    grafo_nuevo = activar_cache!(Graph())
    indice_nuevo_de = zeros(Int32, length(grafo_viejo.nodos))
    numero_filas = nrows(datos)
    id_dataset = Int32(datos.id_dataset)
    for posicion in eachindex(poblacion)
        individuo = poblacion[posicion]
        raiz_nueva = copiar_nodo_a_grafo_nuevo!(grafo_nuevo, grafo_viejo, individuo.raiz, indice_nuevo_de, numero_filas, id_dataset)
        poblacion[posicion] = Individuo(individuo.mse, raiz_nueva)
    end
    return grafo_nuevo
end

function copiar_nodo_a_grafo_nuevo!(grafo_nuevo::Graph, grafo_viejo::Graph, nodo::Int32, indice_nuevo_de::Vector{Int32},
                     numero_filas::Int, id_dataset::Int32)::Int32
    nodo_nuevo = indice_nuevo_de[nodo]
    nodo_nuevo != 0 && return nodo_nuevo
    registro = grafo_viejo.nodos[nodo]
    if registro.tipo == TIPO_CONSTANTE
        nodo_nuevo = nodo_constante(grafo_nuevo, registro.valor)
    elseif registro.tipo == TIPO_VARIABLE
        nodo_nuevo = nodo_variable(grafo_nuevo, registro.hijo_izquierdo)
    else
        nodo_nuevo = agregar_nodo!(grafo_nuevo, registro)  # reservado en preorden; los hijos se corrigen abajo
        nuevo_izquierdo = copiar_nodo_a_grafo_nuevo!(grafo_nuevo, grafo_viejo, registro.hijo_izquierdo, indice_nuevo_de, numero_filas, id_dataset)
        nuevo_derecho = registro.hijo_derecho == 0 ? Int32(0) :
                    copiar_nodo_a_grafo_nuevo!(grafo_nuevo, grafo_viejo, registro.hijo_derecho, indice_nuevo_de, numero_filas, id_dataset)
        grafo_nuevo.nodos[nodo_nuevo] = RegistroNodo(nuevo_izquierdo, nuevo_derecho, registro.tamano_subarbol, registro.altura,
                                            registro.tipo, registro.banderas, registro.valor)
        if grafo_viejo.dataset_en_cache[nodo] == id_dataset
            grafo_nuevo.posicion_en_cache[nodo_nuevo] = reservar_cache!(grafo_nuevo, numero_filas)
            bloque_nuevo, inicio_nuevo = bloque_e_inicio_cache(grafo_nuevo, nodo_nuevo)
            bloque_viejo, inicio_viejo = bloque_e_inicio_cache(grafo_viejo, nodo)
            copyto!(bloque_nuevo, inicio_nuevo + 1, bloque_viejo, inicio_viejo + 1, numero_filas)
            grafo_nuevo.dataset_en_cache[nodo_nuevo] = id_dataset
        end
    end
    indice_nuevo_de[nodo] = nodo_nuevo
    return nodo_nuevo
end
##¡full_gp
function full_gp(datos::Dataset, opciones::GPOptions)
    tamano_poblacion = opciones.population_size
    nvariables(datos) > 0 || throw(ArgumentError("Se necesita un dataset con variables"))
    (tamano_poblacion >= 4 && tamano_poblacion % 4 == 0) ||
        throw(ArgumentError("population_size debe ser multiplo de 4 y >= 4"))
    validar_profundidad(opciones.max_depth)
    opciones.generations >= 0 || throw(ArgumentError("generations debe ser >= 0"))
    rng = Xoshiro(opciones.seed)
    cantidad_variables, profundidad_maxima = nvariables(datos), opciones.max_depth
    tamano_minimo_cache = opciones.cache_min_size > 0 ? opciones.cache_min_size :
        auto_cache_min_size(tamano_poblacion, profundidad_maxima, nrows(datos), opciones.cache_mb)
    mitad_poblacion = tamano_poblacion ÷ 2
    # Grafo propio de la corrida; se reserva memoria para que no se copie al crecer.
    grafo = activar_cache!(Graph())
    nodos_esperados = ceil(Int, 1.1 * tamano_poblacion * nodos_esperados_arbol_completo(profundidad_maxima)) +
               opciones.generations * tamano_poblacion * (2 * profundidad_maxima + 16) + 1024
    sizehint!(grafo.nodos, nodos_esperados)
    sizehint!(grafo.dataset_en_cache, nodos_esperados)
    sizehint!(grafo.posicion_en_cache, nodos_esperados)
    # Corridas largas: compactar cuando el cache ocupa el doble del presupuesto.
    valores_para_compactar = opciones.cache_mb > 0 ? 2 * opciones.cache_mb * 2^20 ÷ 8 : typemax(Int)

    poblacion = Individuo[]
    sizehint!(poblacion, tamano_poblacion)
    for _ in 1:tamano_poblacion
        raiz = crecer_nodo!(grafo, profundidad_maxima, cantidad_variables, rng, true)
        push!(poblacion, Individuo(fitness(Tree(grafo, raiz), datos, tamano_minimo_cache;
                                             tamano_minimo_reuso=opciones.reuse_min_size), raiz))
    end

    historial_mejor_mse = Float64[]
    raices_ganadores = Vector{Int32}(undef, tamano_poblacion)
    mse_ganadores = Vector{Float64}(undef, tamano_poblacion)  # MSE de cada ganador del torneo
    hijos_evaluados = Individuo[]
    sizehint!(hijos_evaluados, tamano_poblacion)
    monticulo_mejores = Float64[]
    sizehint!(monticulo_mejores, mitad_poblacion)
    raices_hijos = Vector{Int32}(undef, tamano_poblacion)        # hijos en orden de creacion
    mse_padre_de_raiz = Vector{Float64}(undef, tamano_poblacion)  # MSE del padre del que hereda la raiz
    mse_hijos = Vector{Float64}(undef, tamano_poblacion)
    mse_si_es_copia = Vector{Float64}(undef, tamano_poblacion)    # MSE del padre si el hijo es su copia (NaN = evaluar)
    detectar_copias = opciones.skip_duplicates
    orden_evaluacion = Vector{Int}(undef, tamano_poblacion)
    for generacion in 0:opciones.generations
        push!(historial_mejor_mse, minimum(mse_de, poblacion))
        opciones.on_generation === nothing || opciones.on_generation(generacion, historial_mejor_mse[end])
        generacion == opciones.generations && break

        for i in 1:tamano_poblacion  # torneo binario repetido
            competidor_a = poblacion[rand(rng, 1:tamano_poblacion)]
            competidor_b = poblacion[rand(rng, 1:tamano_poblacion)]
            ganador = competidor_a.mse <= competidor_b.mse ? competidor_a : competidor_b
            raices_ganadores[i] = ganador.raiz
            mse_ganadores[i] = ganador.mse
        end

        # Primero se CREAN todos los hijos (mismo orden y mismo consumo del generador que
        # antes) y despues se evaluan empezando por los de mejores padres: el umbral del
        # corte temprano baja antes y se corta mas. El orden de evaluacion no cambia el MSE
        # de ningun sobreviviente ni el orden de creacion (que decide los empates).
        empty!(hijos_evaluados)
        empty!(monticulo_mejores)
        hijos_creados = 0
        for _ in 1:(tamano_poblacion ÷ 4)  # N/2 hijos por crossover
            lugar_primer_padre = rand(rng, 1:tamano_poblacion)
            lugar_segundo_padre = rand(rng, 1:tamano_poblacion)
            primer_hijo, segundo_hijo, tipo_copia = crossover_protegido_detectando_copias(Tree(grafo, raices_ganadores[lugar_primer_padre]),
                                                             Tree(grafo, raices_ganadores[lugar_segundo_padre]), profundidad_maxima,
                                                             rng, detectar_copias)
            hijos_creados += 1
            raices_hijos[hijos_creados] = primer_hijo.raiz
            mse_padre_de_raiz[hijos_creados] = mse_ganadores[lugar_primer_padre]  # primer_hijo conserva la raiz de su primer padre
            mse_si_es_copia[hijos_creados] = tipo_copia == HIJOS_COPIAN_PADRES ? mse_ganadores[lugar_primer_padre] :
                                      tipo_copia == HIJOS_COPIAN_PADRES_INTERCAMBIADOS ? mse_ganadores[lugar_segundo_padre] : NaN
            hijos_creados += 1
            raices_hijos[hijos_creados] = segundo_hijo.raiz
            mse_padre_de_raiz[hijos_creados] = mse_ganadores[lugar_segundo_padre]
            mse_si_es_copia[hijos_creados] = tipo_copia == HIJOS_COPIAN_PADRES ? mse_ganadores[lugar_segundo_padre] :
                                      tipo_copia == HIJOS_COPIAN_PADRES_INTERCAMBIADOS ? mse_ganadores[lugar_primer_padre] : NaN
        end
        for _ in 1:(tamano_poblacion ÷ 2)  # N/2 hijos por mutacion
            lugar_padre = rand(rng, 1:tamano_poblacion)
            mutante, es_copia = mutacion_protegida_detectando_copias(Tree(grafo, raices_ganadores[lugar_padre]), cantidad_variables, profundidad_maxima, rng, detectar_copias)
            hijos_creados += 1
            raices_hijos[hijos_creados] = mutante.raiz
            mse_padre_de_raiz[hijos_creados] = mse_ganadores[lugar_padre]
            mse_si_es_copia[hijos_creados] = es_copia ? mse_ganadores[lugar_padre] : NaN
        end
        if opciones.order_by_parent
            sortperm!(orden_evaluacion, mse_padre_de_raiz; alg=MergeSort)  # estable
        else
            orden_evaluacion .= 1:tamano_poblacion  # orden de creacion
        end
        for i in orden_evaluacion
            mse_hijos[i] = isnan(mse_si_es_copia[i]) ?
                evaluar_hijo!(monticulo_mejores, Tree(grafo, raices_hijos[i]), datos, tamano_minimo_cache, mitad_poblacion, opciones.early_cut,
                              opciones.reuse_min_size) :
                registrar_hijo_copia!(monticulo_mejores, mse_si_es_copia[i], mitad_poblacion, opciones.early_cut)
        end
        for i in 1:tamano_poblacion
            push!(hijos_evaluados, Individuo(mse_hijos[i], raices_hijos[i]))
        end

        # Reemplazo 50/50 (orden estable: mismos empates que A).
        sort!(poblacion; by=mse_de, alg=MergeSort)
        sort!(hijos_evaluados; by=mse_de, alg=MergeSort)
        poblacion = vcat(poblacion[1:mitad_poblacion], hijos_evaluados[1:mitad_poblacion])
        if grafo.valores_en_cache > valores_para_compactar
            grafo = compactar_grafo(grafo, poblacion, datos)
        end
    end
    mejor_individuo = poblacion[argmin(map(mse_de, poblacion))]
    return GPResult(Tree(grafo, mejor_individuo.raiz), mejor_individuo.mse, historial_mejor_mse)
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
Los `cantidad_arboles` padres (grow_full) estan en memoria AL MISMO TIEMPO (batch_pairs = 0;
con poca RAM, batch_pairs = 2500 deja 5000 a la vez). Se cronometra SOLO el
crossover; los hijos se sueltan cada 16 cruces, fuera del cronometro.
"""
function benchmark_crossover(cantidad_arboles::Integer, profundidad::Integer, numero_variables::Integer;
                             seed::Integer=42, batch_pairs::Integer=0)
    (cantidad_arboles >= 2 && iseven(cantidad_arboles) && numero_variables >= 1 && batch_pairs >= 0) ||
        throw(ArgumentError("trees debe ser par >= 2, variables >= 1 y batch_pairs >= 0"))
    validar_profundidad(profundidad)
    rng = Xoshiro(seed)
    total_pares = cantidad_arboles ÷ 2
    pares_por_tanda = (batch_pairs == 0 || batch_pairs > total_pares) ? total_pares : Int(batch_pairs)
    segundos_medidos = 0.0
    total_nodos = 0
    pares_padres = Tuple{Int32, Int32}[]
    pares_procesados = 0
    while pares_procesados < total_pares
        pares_en_tanda = min(pares_por_tanda, total_pares - pares_procesados)
        empty!(pares_padres)
        # Grafo nuevo por tanda: la tanda anterior se libera (fuera del cronometro).
        grafo = Graph()
        sizehint!(grafo.nodos, ceil(Int, 2.1 * pares_en_tanda * nodos_esperados_arbol_completo(profundidad)) +
                           2 * HIJOS_POR_TANDA_BENCHMARK * (profundidad + 2) + 1024)
        for _ in 1:pares_en_tanda
            primer_padre = crecer_nodo!(grafo, Int(profundidad), Int(numero_variables), rng, true)
            segundo_padre = crecer_nodo!(grafo, Int(profundidad), Int(numero_variables), rng, true)
            total_nodos += Int(grafo.nodos[primer_padre].tamano_subarbol) + Int(grafo.nodos[segundo_padre].tamano_subarbol)
            push!(pares_padres, (primer_padre, segundo_padre))
        end
        GC.gc()  # fuera del cronometro
        marca_nodos = length(grafo.nodos)
        for inicio_tanda in 1:HIJOS_POR_TANDA_BENCHMARK:pares_en_tanda
            fin_tanda = min(pares_en_tanda, inicio_tanda + HIJOS_POR_TANDA_BENCHMARK - 1)
            inicio_ns = time_ns()
            for indice_par in inicio_tanda:fin_tanda
                primer_padre, segundo_padre = @inbounds pares_padres[indice_par]
                crossover(Tree(grafo, primer_padre), Tree(grafo, segundo_padre), rng)
            end
            segundos_medidos += (time_ns() - inicio_ns) / 1e9
            soltar_nodos_desde!(grafo, marca_nodos)  # hijos soltados fuera del cronometro
        end
        pares_procesados += pares_en_tanda
    end
    return CrossoverTiming(profundidad, cantidad_arboles, 2 * pares_por_tanda, total_pares, segundos_medidos, segundos_medidos / total_pares,
                           total_nodos / cantidad_arboles)
end

# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
function lanza_argument_error(accion)
    try
        accion()
        return false
    catch excepcion
        return excepcion isa ArgumentError
    end
end

function lanza_algun_error(accion)
    try
        accion()
        return false
    catch
        return true
    end
end

# Metadatos guardados == recalculados, en todo el subarbol.
function metadatos_correctos(grafo::Graph, nodo::Int32)
    registro = grafo.nodos[nodo]
    registro.tipo <= TIPO_VARIABLE && return registro.tamano_subarbol == 1 && registro.altura == 0
    registro_izquierdo = grafo.nodos[registro.hijo_izquierdo]
    tamano_calculado = 1 + Int(registro_izquierdo.tamano_subarbol)
    altura_calculada = Int(registro_izquierdo.altura)
    mayor_variable = mayor_indice_variable(registro_izquierdo)
    es_constante = es_constante_o_plegado(registro_izquierdo)
    if registro.hijo_derecho != 0
        registro_derecho = grafo.nodos[registro.hijo_derecho]
        tamano_calculado += Int(registro_derecho.tamano_subarbol)
        altura_calculada = max(altura_calculada, Int(registro_derecho.altura))
        mayor_variable = max(mayor_variable, mayor_indice_variable(registro_derecho))
        es_constante &= es_constante_o_plegado(registro_derecho)
    end
    esta_plegado = (registro.banderas & BANDERA_PLEGADO) != 0
    correcto = registro.tamano_subarbol == tamano_calculado && registro.altura == altura_calculada + 1 && esta_plegado == es_constante &&
         (esta_plegado || mayor_indice_variable(registro) == mayor_variable)
    return correcto && metadatos_correctos(grafo, registro.hijo_izquierdo) && (registro.hijo_derecho == 0 || metadatos_correctos(grafo, registro.hijo_derecho))
end
metadatos_correctos(arbol::Tree) = metadatos_correctos(arbol.grafo, arbol.raiz)

function contar_nodos(grafo::Graph, nodo::Int32)
    registro = grafo.nodos[nodo]
    registro.tipo <= TIPO_VARIABLE && return 1
    return 1 + contar_nodos(grafo, registro.hijo_izquierdo) + (registro.hijo_derecho == 0 ? 0 : contar_nodos(grafo, registro.hijo_derecho))
end

function profundidades_de_hojas(grafo::Graph, nodo::Int32, profundidad, profundidades)
    registro = grafo.nodos[nodo]
    if registro.tipo <= TIPO_VARIABLE
        push!(profundidades, profundidad)
    else
        profundidades_de_hojas(grafo, registro.hijo_izquierdo, profundidad + 1, profundidades)
        registro.hijo_derecho == 0 || profundidades_de_hojas(grafo, registro.hijo_derecho, profundidad + 1, profundidades)
    end
    return profundidades
end

function mse_de_referencia(arbol, filas_prueba, valores_y_prueba)
    suma_errores = 0.0
    for indice_fila in eachindex(valores_y_prueba)
        diferencia = valores_y_prueba[indice_fila] - eval_row(arbol, filas_prueba[indice_fila])
        suma_errores += diferencia * diferencia
        isfinite(suma_errores) || return Inf
    end
    return suma_errores / length(valores_y_prueba)
end

# Cada subarbol plegado vale, bit a bit, lo mismo que recorrerlo; y esta plegado si y
# solo si no tiene variables.
function plegado_correcto(grafo::Graph, nodo::Int32)
    registro = grafo.nodos[nodo]
    registro.tipo <= TIPO_VARIABLE && return true
    subarbol = Tree(grafo, nodo)
    esta_plegado = (registro.banderas & BANDERA_PLEGADO) != 0
    esta_plegado == !occursin('x', expression(subarbol)) || return false
    esta_plegado && !(registro.valor === eval_row(subarbol, Float64[])) && return false
    return plegado_correcto(grafo, registro.hijo_izquierdo) && (registro.hijo_derecho == 0 || plegado_correcto(grafo, registro.hijo_derecho))
end

# Los operadores de un arbol nuevo estan en preorden: cada operador va despues de su
# padre y su hijo izquierdo (si no es una variable compartida) va justo despues de el.
function esta_en_preorden(grafo::Graph, nodo::Int32)
    registro = grafo.nodos[nodo]
    registro.tipo <= TIPO_VARIABLE && return true
    registro_izquierdo = grafo.nodos[registro.hijo_izquierdo]
    (registro_izquierdo.tipo == TIPO_VARIABLE || registro.hijo_izquierdo == nodo + 1) || return false
    registro.hijo_derecho == 0 || grafo.nodos[registro.hijo_derecho].tipo == TIPO_VARIABLE || registro.hijo_derecho > registro.hijo_izquierdo || return false
    return esta_en_preorden(grafo, registro.hijo_izquierdo) && (registro.hijo_derecho == 0 || esta_en_preorden(grafo, registro.hijo_derecho))
end

function run_tests(; verbose::Bool=false)
    pruebas_pasadas = Ref(0)
    function verificar(condicion::Bool, descripcion::AbstractString)
        condicion || error("Fallo en prueba: $descripcion")
        pruebas_pasadas[] += 1
        verbose && println("  ok  ", descripcion)
    end
    rng = Xoshiro(42)
    grafo_pruebas = GRAFO_POR_OMISION

    # --- Parte 1: representacion, expression, eval, MSE ---------------------
    verificar(sizeof(RegistroNodo) == 24 && isbitstype(RegistroNodo), "registro de nodo de 24 bytes sin punteros")
    arbol_formula = Tree(grafo_pruebas, nodo_operador(grafo_pruebas, OP_SUMA, nodo_variable(grafo_pruebas, 1),
                              nodo_operador(grafo_pruebas, OP_MULTIPLICACION, nodo_variable(grafo_pruebas, 2), nodo_constante(grafo_pruebas, 0.5))))
    verificar(expression(arbol_formula) == "(x1 + (x2 * 0.5))", "expression")
    verificar(eval_row(arbol_formula, [2.0, 3.0]) == 3.5, "eval_row (x1 + x2*0.5) en [2, 3] = 3.5")
    verificar(node_count(arbol_formula) == 5 && tree_depth(arbol_formula) == 2, "tamano y profundidad")
    verificar(nodo_variable(grafo_pruebas, 2) == nodo_variable(grafo_pruebas, 2), "las variables se comparten")
    verificar(lanza_argument_error(() -> nodo_operador(grafo_pruebas, OP_SUMA, nodo_constante(grafo_pruebas, 1.0))), "binario sin hijo derecho es rechazado")
    verificar(lanza_argument_error(() -> nodo_operador(grafo_pruebas, 0x07, nodo_constante(grafo_pruebas, 1.0), nodo_constante(grafo_pruebas, 2.0))),
          "codigo de operacion invalido")
    verificar(lanza_argument_error(() -> nodo_variable(grafo_pruebas, 0)), "indice de variable 0 rechazado")

    dataset_exacto = Dataset([[2.0, 3.0], [1.0, 2.0]], [3.5, 2.0])
    dataset_manual = Dataset([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [2.0, 0.5, 1.0]], [2.5, 1.0, 3.5])
    verificar(fitness(arbol_formula, dataset_exacto) == 0.0, "MSE cero")
    mse_esperado = ((2.5 - 2.0)^2 + (1.0 - 0.5)^2 + (3.5 - 2.25)^2) / 3
    verificar(isapprox(fitness(arbol_formula, dataset_manual), mse_esperado), "MSE de la tabla del manual")
    verificar(eval_row(parse_expression("(1 / 0)"), Float64[]) == 1e12, "division protegida")
    verificar(eval_row(parse_expression("sqrt(-5)"), Float64[]) == 0.0, "sqrt protegida")
    verificar(fitness(parse_expression("((x1 * 1e300) * 1e300)"), dataset_exacto) == Inf,
          "MSE no finito = +Inf")
    verificar(lanza_argument_error(() -> fitness(parse_expression("(x3 + 1)"), dataset_exacto, 1)), "variable fuera de rango")
    verificar(expression(parse_expression("sqrt((x3 / -0.25))")) == "sqrt((x3 / -0.25))",
          "parse con constante negativa")
    verificar(lanza_argument_error(() -> Dataset([[1.0, 2.0], [1.0]], [1.0, 2.0])), "Dataset inconsistente")
    for (texto, debe_leerse) in (("x1,x2,y\n1,2,3\n", true), ("1,abc,3\n4,5,6\n", false),
                              ("x1,x2,y\n1,2,\n", false))
        mktemp() do ruta, io
            write(io, texto)
            close(io)
            verificar(debe_leerse ? nrows(read_csv(ruta)) == 1 : lanza_algun_error(() -> read_csv(ruta)),
                  "lector CSV: $(repr(texto))")
        end
    end

    # --- Parte 2: generacion -----------------------------------------------
    for profundidad in 0:8, cantidad_variables in (1, 2, 5)
        arbol_completo = grow_full(profundidad, cantidad_variables, rng)
        arbol_aleatorio = grow_random(profundidad, cantidad_variables, rng)
        verificar(tree_depth(arbol_completo) == profundidad && metadatos_correctos(arbol_completo), "grow_full profundidad exacta")
        verificar(tree_depth(arbol_aleatorio) <= profundidad && metadatos_correctos(arbol_aleatorio), "grow_random profundidad maxima")
        verificar(node_count(arbol_completo) == contar_nodos(grafo_pruebas, arbol_completo.raiz), "tamano guardado = tamano real")
        verificar(esta_en_preorden(grafo_pruebas, arbol_completo.raiz) && esta_en_preorden(grafo_pruebas, arbol_aleatorio.raiz), "arboles nuevos en preorden")
        arbol_releido = parse_expression(expression(arbol_completo, 17))
        verificar(expression(arbol_releido, 17) == expression(arbol_completo, 17), "expression(17) -> parse sin perdida")
    end
    arbol_profundidad_6 = grow_full(6, 3, rng)
    verificar(unique(profundidades_de_hojas(grafo_pruebas, arbol_profundidad_6.raiz, 0, Int[])) == [6],
          "grow_full: TODAS las hojas a profundidad exacta")

    # --- Plegado de constantes ------------------------------------------------
    arbol_plegado = parse_expression("((sqrt(0.25) + 0.1) * (x1 - (1 / 0)))")
    registro_raiz_plegada = grafo_pruebas.nodos[arbol_plegado.raiz]
    registro_hijo_izq, registro_hijo_der = grafo_pruebas.nodos[registro_raiz_plegada.hijo_izquierdo], grafo_pruebas.nodos[registro_raiz_plegada.hijo_derecho]
    verificar((registro_hijo_izq.banderas & BANDERA_PLEGADO) != 0 && registro_hijo_izq.valor === 0.6 && (registro_raiz_plegada.banderas & BANDERA_PLEGADO) == 0 &&
          (registro_hijo_der.banderas & BANDERA_PLEGADO) == 0 && (grafo_pruebas.nodos[registro_hijo_der.hijo_derecho].banderas & BANDERA_PLEGADO) != 0 &&
          grafo_pruebas.nodos[registro_hijo_der.hijo_derecho].valor === 1e12, "plegado de constantes: valores y marcas")
    verificar(expression(arbol_plegado) == "((sqrt(0.25) + 0.1) * (x1 - (1 / 0)))" && node_count(arbol_plegado) == 10,
          "el plegado no cambia expression ni tamano")
    todo_plegado_correcto = true
    for t in 1:300
        arbol = grow_random(1 + t % 10, t % 4, rng)  # 0 variables = arbol solo de constantes
        todo_plegado_correcto &= plegado_correcto(grafo_pruebas, arbol.raiz)
    end
    verificar(todo_plegado_correcto, "cada subarbol constante vale lo mismo, bit a bit, que recorrerlo")
    arbol_constante_no_finito = parse_expression("((1e300 * 1e300) - (1e300 * 1e300))")  # Inf - Inf = NaN
    verificar((grafo_pruebas.nodos[arbol_constante_no_finito.raiz].banderas & BANDERA_PLEGADO) != 0 && isnan(grafo_pruebas.nodos[arbol_constante_no_finito.raiz].valor) &&
          fitness(arbol_constante_no_finito, dataset_exacto) == Inf, "constante no finita: MSE = +Inf como sin plegado")

    # --- Cache: mismo MSE bit a bit con y sin cache, en frio y en caliente ---
    generador_dos = Xoshiro(7)
    filas_prueba = [[(i % 17 == 0) ? 0.0 : (6.0 * rand(generador_dos) - 3.0) * 10.0^rand(generador_dos, (-8, 0, 0, 3))
           for _ in 1:3] for i in 1:150]
    valores_y_prueba = [6.0 * rand(generador_dos) - 3.0 for _ in 1:150]
    dataset_dificil = Dataset(filas_prueba, valores_y_prueba)
    dataset_otro = Dataset(filas_prueba[1:40], valores_y_prueba[41:80])
    diferencias = 0
    let grafo = grafo_pruebas
        arboles = [grow_random(1 + t % 9, 3, rng; grafo=grafo) for t in 1:200]
        for t in arboles
            mse_ref = mse_de_referencia(t, filas_prueba, valores_y_prueba)
            mse_ref_otro = mse_de_referencia(t, filas_prueba[1:40], valores_y_prueba[41:80])
            for S in (SIN_CACHE, 1, 4, 16)
                fitness(t, dataset_dificil, S) === mse_ref || (diferencias += 1)   # frio o caliente
                fitness(t, dataset_dificil, S) === mse_ref || (diferencias += 1)   # caliente
                fitness(t, dataset_otro, S) === mse_ref_otro || (diferencias += 1)  # otro dataset
            end
        end
        # Hijos evaluados con los padres ya en cache (se calienta el cache primero).
        foreach(t -> fitness(t, dataset_dificil, 1), arboles)
        for _ in 1:200
            a, b = arboles[rand(rng, 1:200)], arboles[rand(rng, 1:200)]
            c, d = crossover(a, b, rng)
            m = mutation(a, 3, rng)
            for t in (c, d, m)
                fitness(t, dataset_dificil, 1) === mse_de_referencia(t, filas_prueba, valores_y_prueba) || (diferencias += 1)
            end
        end
    end
    verificar(diferencias == 0, "MSE con cache == sin cache == referencia, bit a bit")

    # --- Corte temprano: si devuelve un numero, es el MSE exacto ---------------
    corte_correcto = true
    for t in 1:300
        arbol = grow_random(1 + t % 8, 3, rng)
        mse_exacto = mse_de_referencia(arbol, filas_prueba, valores_y_prueba)
        corte_mse = 10.0^rand(rng, -2:4)
        s = fitness(arbol, dataset_dificil, 4; corte_mse=corte_mse)
        corte_correcto &= isinf(s) ? (mse_exacto > corte_mse || isinf(mse_exacto)) : (s === mse_exacto && s <= corte_mse)
    end
    verificar(corte_correcto, "corte temprano: MSE exacto o +Inf solo si el MSE real supera el corte")

    # --- Lista postfija vectorial y cache al reusarse: mismo MSE bit a bit -------
    # 150 filas (dos vectores llenos y uno de 22) y 40 (uno incompleto); en frio, la
    # segunda vez (cuando los subarboles chicos guardan cache) y en caliente; con otro
    # dataset; arboles grandes (grow_full de profundidad 9), corte temprano e hijos con los
    # padres en cache.
    diferencias_vectoriales = 0
    let grafo = Graph()
        arboles = [grow_random(1 + t % 9, 3, rng; grafo=grafo) for t in 1:120]
        append!(arboles, [grow_full(9, 3, rng; grafo=grafo) for _ in 1:4])
        for t in arboles, S in (SIN_CACHE, 1, 4, 16), minimo_reuso in (0, 2, 4)
            mse_ref = mse_de_referencia(t, filas_prueba, valores_y_prueba)
            for _ in 1:3
                fitness(t, dataset_dificil, S; tamano_minimo_reuso=minimo_reuso) === mse_ref || (diferencias_vectoriales += 1)
            end
            fitness(t, dataset_otro, S; tamano_minimo_reuso=minimo_reuso) ===
                mse_de_referencia(t, filas_prueba[1:40], valores_y_prueba[41:80]) || (diferencias_vectoriales += 1)
        end
        for t in arboles
            mse_exacto = mse_de_referencia(t, filas_prueba, valores_y_prueba)
            corte_mse = 10.0^rand(rng, -2:4)
            s = fitness(t, dataset_dificil, 4; corte_mse=corte_mse, tamano_minimo_reuso=2)
            (isinf(s) ? (mse_exacto > corte_mse || isinf(mse_exacto)) : (s === mse_exacto && s <= corte_mse)) ||
                (diferencias_vectoriales += 1)
        end
        for _ in 1:300
            a, b = arboles[rand(rng, 1:length(arboles))], arboles[rand(rng, 1:length(arboles))]
            c, d = crossover(a, b, rng)
            for t in (c, d, mutation(a, 3, rng)), _ in 1:2
                fitness(t, dataset_dificil, 16; tamano_minimo_reuso=4) === mse_de_referencia(t, filas_prueba, valores_y_prueba) ||
                    (diferencias_vectoriales += 1)
            end
        end
    end
    texto_que_desborda = "(x1 / 0)"
    for _ in 1:6
        texto_que_desborda = "($texto_que_desborda * $texto_que_desborda)"
    end
    for texto in ("sqrt(($texto_que_desborda - $texto_que_desborda))", "($texto_que_desborda - $texto_que_desborda)", "sqrt((x1 * x2))")
        t = parse_expression(texto; grafo=activar_cache!(Graph()))
        fitness(t, dataset_dificil, 1) === mse_de_referencia(t, filas_prueba, valores_y_prueba) ||
            (diferencias_vectoriales += 1)
    end
    verificar(diferencias_vectoriales == 0, "lista postfija vectorial == referencia, bit a bit")
    arbol_anidado = parse_expression("((x1 + x2) * (x2 - 0.5))"; grafo=activar_cache!(Graph()))
    fitness(arbol_anidado, dataset_dificil, 16; tamano_minimo_reuso=2)  # primera vez: solo se marcan
    empty!(LISTA_POSTFIJA)
    traducir_a_postfijo!(LISTA_POSTFIJA, arbol_anidado.grafo, arbol_anidado.raiz, Int32(dataset_dificil.id_dataset), 16, 2)
    verificar(count(operador -> operador.codigo == INSTR_GUARDAR_CACHE, LISTA_POSTFIJA) == 1,
          "cache al reusarse: solo guarda el subarbol chico mas externo")

    # --- Crossover y mutacion: copia de camino --------------------------------
    a, b = grow_full(4, 2, rng), grow_full(3, 2, rng)
    texto_original_a, texto_original_b = expression(a, 17), expression(b, 17)
    for _ in 1:200
        nodos_antes = length(grafo_pruebas.nodos)
        c, d = crossover(a, b, rng)
        verificar(node_count(c) + node_count(d) == node_count(a) + node_count(b),
              "crossover conserva el total de nodos")
        verificar(metadatos_correctos(c) && metadatos_correctos(d), "metadatos correctos en los hijos")
        verificar(length(grafo_pruebas.nodos) - nodos_antes <= tree_depth(a) + tree_depth(b),
              "copia de camino: solo se crean los nodos del camino")
        m = mutation(a, 2, rng)
        verificar(metadatos_correctos(m), "mutacion con metadatos correctos")
        x, y = depth_protected_crossover(a, b, 4, rng)
        verificar(tree_depth(x) <= 4 && tree_depth(y) <= 4, "crossover protegido")
        verificar(tree_depth(depth_protected_mutation(a, 2, 4, rng)) <= 4, "mutacion protegida")
    end
    verificar(expression(a, 17) == texto_original_a && expression(b, 17) == texto_original_b,
          "los operadores no alteran a los padres")
    for _ in 1:100
        padre_uno, padre_dos = grow_full(5, 2, rng), grow_full(5, 2, rng)
        hijo_uno, hijo_dos = depth_protected_crossover(padre_uno, padre_dos, 5, rng)
        verificar(tree_depth(hijo_uno) <= 5 && tree_depth(hijo_dos) <= 5, "crossover protegido al limite")
        verificar(tree_depth(depth_protected_mutation(padre_uno, 2, 5, rng)) <= 5,
              "mutacion protegida al limite")
    end
    arbol_profundo = grow_full(6, 2, rng)
    verificar(lanza_argument_error(() -> depth_protected_crossover(arbol_profundo, b, 4, rng)),
          "padre que supera max_depth es rechazado")
    verificar(expression(copia_profunda_arbol(arbol_profundo), 17) == expression(arbol_profundo, 17), "copia profunda de prueba")
    verificar(lanza_argument_error(() -> crossover(a, grow_full(3, 2, rng; grafo=Graph()), rng)),
          "no se mezclan arboles de grafos distintos")

    # Deteccion de hijos que copian a un padre: mismos hijos (mismo texto), mismo consumo
    # del generador, y cuando se reporta una copia, el hijo es el padre que dice.
    let generador_uno = Xoshiro(11), generador_dos = Xoshiro(11), copias_detectadas = 0, correcto = true
        for t in 1:3000
            padre_uno = grow_random(1 + t % 4, 2, generador_uno)
            padre_dos = grow_random(1 + (t ÷ 4) % 4, 2, generador_uno)
            padre_uno_ref = grow_random(1 + t % 4, 2, generador_dos)
            padre_dos_ref = grow_random(1 + (t ÷ 4) % 4, 2, generador_dos)
            hijo_uno, hijo_dos, copia_detectada = crossover_protegido_detectando_copias(padre_uno, padre_dos, 4, generador_uno, true)
            hijo_uno_ref, hijo_dos_ref = depth_protected_crossover(padre_uno_ref, padre_dos_ref, 4, generador_dos)
            correcto &= expression(hijo_uno, 17) == expression(hijo_uno_ref, 17) && expression(hijo_dos, 17) == expression(hijo_dos_ref, 17)
            if copia_detectada == HIJOS_COPIAN_PADRES
                copias_detectadas += 1
                correcto &= hijo_uno.raiz == padre_uno.raiz && hijo_dos.raiz == padre_dos.raiz
            elseif copia_detectada == HIJOS_COPIAN_PADRES_INTERCAMBIADOS
                copias_detectadas += 1
                correcto &= hijo_uno.raiz == padre_dos.raiz && hijo_dos.raiz == padre_uno.raiz
            end
            m, es_igual = mutacion_protegida_detectando_copias(padre_uno, 2, 4, generador_uno, true)
            n = depth_protected_mutation(padre_uno_ref, 2, 4, generador_dos)
            correcto &= expression(m, 17) == expression(n, 17)
            if es_igual
                copias_detectadas += 1
                correcto &= m.raiz == padre_uno.raiz
            end
        end
        correcto &= rand(generador_uno, UInt64) == rand(generador_dos, UInt64)
        verificar(correcto && copias_detectadas > 0, "deteccion de hijos que copian a un padre")
    end
    verificar(!subarboles_iguales(grafo_pruebas.nodos, parse_expression("(x1 + 0)").raiz, parse_expression("(x1 + -0)").raiz),
          "constantes iguales solo con los mismos bits")

    # --- GP completo --------------------------------------------------------
    verificar(lanza_argument_error(() -> full_gp(dataset_exacto, GPOptions(generations=-1))), "generaciones negativas rechazadas")
    corrida = full_gp(dataset_exacto, GPOptions(population_size=24, max_depth=3, generations=3))
    historial = corrida.best_fitness_per_generation
    verificar(length(historial) == 4, "historial de fitness")
    verificar(all(historial[i] <= historial[i-1] for i in 2:length(historial)), "elitismo: el mejor MSE no aumenta")
    misma_corrida(corrida_a, corrida_b) = corrida_a.best_fitness_per_generation == corrida_b.best_fitness_per_generation &&
                       expression(corrida_a.best, 17) == expression(corrida_b.best, 17) &&
                       corrida_a.best_fitness === corrida_b.best_fitness
    avance_registrado = Tuple{Int,Float64}[]
    corrida_repetida = full_gp(dataset_exacto, GPOptions(population_size=24, max_depth=3, generations=3,
                                     on_generation=(generacion, mejor_mse) -> push!(avance_registrado, (generacion, mejor_mse))))
    verificar(first.(avance_registrado) == 0:3 && last.(avance_registrado) == historial, "on_generation da el historial en orden")
    verificar(misma_corrida(corrida, corrida_repetida), "on_generation no cambia el GP")
    for seed in 1:3
        opciones_base = GPOptions(population_size=200, max_depth=6, generations=6, seed=seed)
        corrida_ref = full_gp(dataset_dificil, opciones_base)
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, cache_min_size=SIN_CACHE))),
              "el cache no altera el GP")
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, early_cut=false))),
              "el corte temprano no altera el GP")
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, order_by_parent=false))),
              "evaluar primero los hijos de mejores padres no altera el GP")
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, skip_duplicates=false))),
              "reutilizar el MSE de los hijos que copian a un padre no altera el GP")
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, reuse_min_size=0))),
              "el cache al reusarse no altera el GP")
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, reuse_min_size=0,
                                                    cache_min_size=4))),
              "sin cache al reusarse, con otro S: mismo GP")
        # cache_mb=1 con S=1 fuerza la compactacion del grafo en cada generacion.
        verificar(misma_corrida(corrida_ref, full_gp(dataset_dificil, GPOptions(population_size=200, max_depth=6, generations=6,
                                                    seed=seed, cache_mb=1, cache_min_size=1))),
              "la compactacion del grafo no altera el GP")
    end
    verificar(auto_cache_min_size(5000, 12, 49, 1024) >= 16 &&
          auto_cache_min_size(5000, 12, 49, 0) == SIN_CACHE, "tamano automatico del cache")
    # Con el dataset oficial (961 filas): S = 2^(profundidad + 1) (solo cache al reusarse).
    verificar(auto_cache_min_size(5000, 7, 961, 1024) == 256 &&
          auto_cache_min_size(5000, 9, 961, 1024) == 1024 &&
          auto_cache_min_size(5000, 12, 961, 1024) == 8192, "tamano automatico con 961 filas")

    t = benchmark_crossover(40, 4, 2; seed=1)
    verificar(t.crossovers == 20 && t.resident_trees == 40 && t.seconds > 0, "benchmark de crossover")
    t = benchmark_crossover(40, 4, 2; seed=1, batch_pairs=5)
    verificar(t.resident_trees == 10, "benchmark de crossover por lotes")
    return pruebas_pasadas[]
end

end # module
