#> ================================================================================
#> GPC_comentado.jl - copia COMENTADA de GP_JL_C/src/GPC.jl (implementación C)
#> ================================================================================
#> Este archivo NO es parte del repositorio. El código es idéntico, línea por línea, al de
#> GP_JL_C/src/GPC.jl (versión del 30 de noviembre de 2026: plegado, lista postfija y
#> operaciones vectoriales siempre activos; variables con nombres descriptivos). Lo único
#> que se agregó son comentarios.
#>
#> Cómo distinguir los comentarios:
#>   - Las líneas que empiezan con "#>" son las explicaciones agregadas en este archivo.
#>   - Los demás comentarios (#) y docstrings (texto entre comillas antes de una función)
#>     son los originales del repositorio.
#>   - Si se quitan todas las líneas "#>" (por ejemplo con  grep -v '^\s*#>' ), queda
#>     exactamente GPC.jl. Por eso este archivo también se puede cargar y correr igual.
#>
#> Qué hay en este archivo (en orden):
#>    1. Constantes y operadores protegidos (división y raíz).
#>    2. Representación: NodeRec (registro de 24 bytes), Graph (todos los árboles), Tree.
#>    3. Lector del formato de texto "((x1 + 0.5) * sqrt(x2))".
#>    4. Dataset y lectura del CSV.
#>    5. Evaluación de referencia recursiva (eval_row) y piezas del cache.
#>    6. Lista postfija: _compile! (árbol -> lista) y _resolve_stores!.
#>    7. Operaciones vectoriales de 64 filas sobre la lista (_run_tape_vector!).
#>    8. fitness (el MSE) y auto_cache_min_size (elige S).
#>    9. Generación de árboles (_grow!), navegación (_node_at) y copia de camino (_replace!).
#>   10. Operadores genéticos protegidos y detección de hijos idénticos a un padre.
#>   11. El GP completo (full_gp), el montículo del corte temprano y la compactación.
#>   12. Benchmark de crossover y pruebas (run_tests).
#>
#> Glosario (palabras que se usan en todos los comentarios):
#>   - nodo: un registro NodeRec. Se identifica por su ÍNDICE (Int32) dentro de graph.nodes,
#>     no por un puntero. "El nodo 57" = graph.nodes[57].
#>   - tamaño (size): número de nodos del subárbol, contando al nodo. Una hoja tiene 1.
#>   - altura (height): distancia del nodo a su hoja más lejana. Una hoja tiene 0.
#>   - profundidad (depth): distancia del nodo a la raíz. La raíz tiene 0. La
#>     "profundidad de un árbol" es la altura de su raíz.
#>   - nodo "directo": su valor se lee sin bajar a sus hijos: una constante, una variable
#>     o un subárbol plegado.
#>   - plegado: un subárbol SIN variables vale lo mismo en todas las filas; su valor se
#>     calcula una vez al crear el nodo y se guarda en el campo `value`.
#>   - fila: un renglón del dataset (x1, ..., xn, y). dataset3a tiene 961 filas.
#>   - MSE: error cuadrático medio = suma de (y - predicción)^2 entre el número de filas.
#>   - cache de un nodo: el valor de su subárbol en TODAS las filas (961 Float64 = 7.5 KB
#>     con dataset3a), guardado para no recalcularlo cuando otro árbol comparte ese nodo.
#>   - S (cache_min_size): tamaño mínimo para que un nodo guarde cache desde la primera vez
#>     que se evalúa.
#>   - K (reuse_min_size): tamaño mínimo para que un nodo "chico" (K <= tamaño < S) guarde
#>     cache, pero solo la SEGUNDA vez que se evalúa (cuando ya se vio que se reusa).
#>   - id: número único de cada Dataset; el cache recuerda para qué dataset se calculó.
#>   - lista postfija (en inglés "tape", cinta): el árbol traducido a una lista de
#>     instrucciones para una máquina de pila, como una calculadora RPN.
#>   - operación vectorial: una instrucción de la lista aplicada a 64 filas seguidas.
#>   - corte temprano: dejar de evaluar un hijo cuando ya es seguro que no sobrevivirá.
#>   - copia de camino: un hijo solo crea los nodos entre la raíz y el punto de corte;
#>     todo lo demás lo comparte con sus padres.
#>
#> Recorrido de una corrida (full_gp):
#>   población inicial (N árboles grow_full) -> fitness de cada uno
#>   repetir G veces:
#>     torneo binario (N ganadores) -> N/4 crossovers (N/2 hijos) + N/2 mutaciones
#>     -> ordenar los hijos por el MSE de su padre -> evaluarlos (con corte temprano)
#>     -> quedarse con el mejor 50% de los padres y el mejor 50% de los hijos
#>     -> compactar el grafo si el cache ya ocupa demasiada memoria
#>
#> Recorrido de una evaluación (fitness):
#>   _compile! (árbol -> lista postfija) -> _resolve_stores! (reservar el cache a llenar)
#>   -> para cada grupo de 64 filas: _run_tape_vector! (predicciones de esas 64 filas)
#>      y sumar el error fila por fila, en orden, revisando el corte temprano
#>   -> marcar como completos los caches que se llenaron (o descartarlos si hubo corte).
#>
#> Regla de oro de todo el archivo: ninguna optimización cambia el resultado. Se hacen
#> las mismas operaciones IEEE (suma, resta, etc. de Float64) en el mismo orden que A y B,
#> así que el MSE sale idéntico bit a bit y la corrida del GP es la misma.
#> ================================================================================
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
#> Todo el código vive dentro del módulo GPC. main.jl carga este archivo y usa las
#> funciones exportadas. Lo que empieza con "_" (guion bajo) es interno: por convención de
#> Julia no se usa desde fuera, aunque el lenguaje no lo prohíbe.
module GPC

using Random
using Printf

#> Lista de nombres públicos: lo que main.jl y las herramientas de tools/ pueden usar
#> sin escribir "GPC." antes.
export Tree, Graph, Dataset,
       expression, parse_expression, format_number, node_count, tree_depth, clone,
       eval_row, fitness, read_csv, dataset_from_rows, nvariables, nrows,
       grow_random, grow_full, crossover, mutation,
       depth_protected_crossover, depth_protected_mutation, auto_cache_min_size,
       GPOptions, GPResult, full_gp, CrossoverTiming, benchmark_crossover, run_tests

#> Constantes generales:
#>   - EPS: umbral de la división protegida. Si |b| < 1e-12, se divide entre +1e-12 (no
#>     entre -1e-12: el signo de un denominador diminuto se pierde, igual que en A y B).
#>     Ejemplo: 1 / 0 = 1 / 1e-12 = 1e12 (hay una prueba que revisa exactamente eso).
#>   - PROTECTED_ATTEMPTS: intentos del crossover protegido antes de rendirse e
#>     intercambiar las raíces. Debe ser igual que en A y B: cada intento consume dos
#>     números aleatorios, y si cambiara el número de intentos cambiaría toda la corrida.
#>   - CHILDREN_CHUNK: en el benchmark de crossover, cada 16 cruces se borran los hijos
#>     creados (fuera del cronómetro) para que la memoria no crezca.
#>   - DEFAULT_CACHE_MIN_SIZE: S que usa fitness cuando nadie le pasa uno (pruebas, uso
#>     suelto). full_gp siempre calcula el suyo con auto_cache_min_size.
#>   - NO_CACHE: un S tan grande que ningún nodo llega a él, así que nadie guarda cache.
#>   - BLOCK_VALUES: 2^20 = 1,048,576 valores Float64 = 8 MB por bloque de cache. Con
#>     dataset3a (961 filas) caben 1,091 caches de nodo en cada bloque.
const EPS = 1e-12
const PROTECTED_ATTEMPTS = 128   # igual que A y B
const CHILDREN_CHUNK = 16        # benchmark: hijos liberados cada 16 cruces
const DEFAULT_CACHE_MIN_SIZE = 16
const NO_CACHE = typemax(Int)    # cache_min_size que desactiva el cache
const BLOCK_VALUES = 1 << 20     # valores Float64 por bloque de cache (8 MB)

#> Códigos de tipo de nodo (campo `kind`, un byte):
#>   - 0 = constante y 1 = variable: son las hojas. Por eso el código usa mucho la
#>     comparación `kind <= K_VAR` para preguntar "¿es hoja?".
#>   - 2 a 6 = operadores, en un rango continuo: `OP_ADD <= op <= OP_SQRT` valida un
#>     operador con dos comparaciones.
#>   - RANDOM_OPS es la tupla de la que se sortea el operador con rand(rng, 1:5). El ORDEN
#>     importa: el número 3 sacado del generador debe significar "*" en A, B y C para que
#>     con la misma semilla salgan los mismos árboles.
#>   - BINARY_BY_CHAR traduce el carácter leído por el lector de texto a su código.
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
#> FOLDED es un bit dentro del campo `flags` (un byte). Se prueba con
#> `(record.flags & FOLDED) != 0`. Es la única bandera que existe; como ocupa un solo bit, en
#> el mismo byte caben otras 7 sin cambiar el tamaño del registro.
const FOLDED = 0x01              # bandera: subarbol sin variables, valor ya calculado
#> Códigos que devuelve _protected_crossover para decir si un hijo es una COPIA EXACTA de
#> un padre (y por lo tanto no hace falta evaluarlo: su MSE es el del padre):
#>   - COPY_NONE: hijos nuevos, hay que evaluarlos.
#>   - COPY_PARENTS: se intercambiaron dos subárboles idénticos (por ejemplo x1 por x1),
#>     así que hijo1 = padre a y hijo2 = padre b.
#>   - COPY_SWAPPED: se intercambiaron las raíces completas (i = 1 y j = 1, o los 128
#>     intentos fallaron), así que hijo1 = padre b y hijo2 = padre a.
# Hijo de un operador protegido que es copia exacta de un padre (mismo arbol => mismo MSE).
const COPY_NONE = 0x00           # hijo(s) nuevo(s)
const COPY_PARENTS = 0x01        # hijo1 = padre a, hijo2 = padre b (subarboles iguales)
const COPY_SWAPPED = 0x02        # hijo1 = padre b, hijo2 = padre a (intercambio de raices)

#> Símbolo de texto de cada operador, para imprimir árboles y mensajes de error.
_symbol(op::UInt8) = op == OP_ADD ? "+" : op == OP_SUB ? "-" : op == OP_MUL ? "*" :
                     op == OP_DIV ? "/" : "sqrt"

#> Operadores protegidos (los mismos que A y B):
#>   - protected_div(a, b): si |b| < EPS divide entre EPS; si no, entre b. Con b = NaN,
#>     abs(NaN) < EPS es falso y se divide entre NaN (resultado NaN): el NaN se propaga y
#>     ese árbol acaba con MSE = Inf, igual que en A.
#>   - protected_sqrt(a): raíz de max(a, 0). OJO con NaN: `NaN < 0.0` es falso, así que
#>     sqrt(NaN) = NaN y el NaN se propaga. Si se escribiera `a > 0.0 ? a : 0.0`, un NaN se
#>     convertiría en 0 (porque `NaN > 0.0` también es falso) y el resultado cambiaría: ese
#>     es justo el detalle de la línea 376 de B.
#> @inline le pide al compilador que copie el cuerpo de la función donde se llama, en vez
#> de hacer una llamada: en funciones tan cortas la llamada costaría más que la operación.
@inline protected_div(a::Float64, b::Float64) = a / (abs(b) < EPS ? EPS : b)
@inline protected_sqrt(a::Float64) = sqrt(a < 0.0 ? 0.0 : a)

#> `apply` decide el operador con comparaciones y saltos (`&& return`). Se usa al plegar
#> constantes al crear un nodo y en eval_row (la referencia). La evaluación del GP no lo
#> usa: la lista postfija tiene un ciclo aparte para cada operador (_run_tape_vector!).
"Operador binario (plegado de constantes y eval_row)."
@inline function apply(op::UInt8, a::Float64, b::Float64)
    op == OP_ADD && return a + b
    op == OP_SUB && return a - b
    op == OP_MUL && return a * b
    return protected_div(a, b)
end

#> Formatos de Printf ya construidos. Construir un Printf.Format a partir del texto es
#> caro, y format_number se llama por cada constante impresa, así que se guardan los dos
#> que se usan siempre (8 y 17 dígitos).
const FMT8 = Printf.Format("%.8g")
const FMT17 = Printf.Format("%.17g")

#> format_number imprime como C++ con setprecision(p) (formato %g: el más corto entre
#> notación normal y científica, con p cifras significativas). Así A, B y C imprimen las
#> mismas constantes con el mismo texto. Con 17 cifras cualquier Float64 se puede volver a
#> leer sin perder un solo bit (sirve para comparar árboles entre implementaciones).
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
#> ------------------------------------------------------------------------------
#> NodeRec: cómo se ve un nodo en memoria
#> ------------------------------------------------------------------------------
#>   left   Int32    4 bytes  hijo izquierdo (índice), o el número de variable si es xk
#>   right  Int32    4 bytes  hijo derecho (índice); 0 si no hay (hojas y sqrt)
#>   size   Int32    4 bytes  nodos del subárbol
#>   height Int16    2 bytes  altura (cabe hasta 32,767, de sobra)
#>   kind   UInt8    1 byte   tipo (K_CONST, K_VAR, OP_...)
#>   flags  UInt8    1 byte   banderas (FOLDED)
#>   value  Float64  8 bytes  ver abajo
#>                  --------
#>                  24 bytes, sin relleno y sin punteros.
#> Como no tiene punteros (Julia lo llama "isbits"), un Vector{NodeRec} guarda los
#> registros uno tras otro en un solo bloque de memoria, como un arreglo de structs en C.
#> El recolector de basura no tiene que revisar cada nodo: para él es un solo arreglo.
#>
#> El campo `value` tiene TRES usos según el nodo:
#>   1. constante: su valor (por ejemplo -0.37).
#>   2. operador plegado (FOLDED): el valor ya calculado del subárbol.
#>   3. cualquier otro operador: el mayor índice de variable de su subárbol, guardado como
#>      Float64 (2.0 si el subárbol usa x1 y x2). Así fitness verifica en O(1), mirando
#>      solo la raíz, que el dataset tiene todas las variables que el árbol usa.
#> En una variable `value` no se usa (vale 0.0): el índice está en `left`.
#>
#> Por qué índices de 32 bits y no punteros: ocupan la mitad (4 bytes contra 8), permiten
#> que el registro sea isbits y alcanzan para 2,147 millones de nodos (51 GB de nodos).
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

#> ------------------------------------------------------------------------------
#> Graph: el contenedor de TODOS los árboles de una corrida
#> ------------------------------------------------------------------------------
#> Un árbol no es un objeto: es un índice de raíz dentro de graph.nodes. Muchos árboles
#> apuntan a los mismos nodos (un hijo comparte casi todo con sus padres). Como los nodos
#> nunca cambian después de creados, compartirlos es seguro: cambiar un árbol "de verdad"
#> significa crear nodos nuevos, y los viejos siguen ahí para quien los use.
#>
#> Los arreglos cache_id y cache_off son PARALELOS a nodes: la posición n de cada uno
#> habla del nodo n. Se guardan aparte (y no dentro de NodeRec) para que el registro siga
#> siendo de 24 bytes y para no pagarlos cuando no hay cache (track = false).
"""
Grafo que contiene muchos arboles que comparten nodos. Los nodos solo se agregan al
final y nunca cambian. El cache de resultados (opcional) vive en arreglos paralelos y en
bloques grandes de Float64, no en un objeto por nodo.
"""
mutable struct Graph
    #> nodes: todos los nodos de todos los árboles. Solo se agregan al final (push!) y nunca
    #> se modifican, salvo al reservar el padre antes que sus hijos (ver _grow! y _copy_into!).
    nodes::Vector{NodeRec}
    #> vars[k]: índice del ÚNICO nodo de la variable xk en este grafo. Todas las hojas x1 de
    #> todos los árboles son el mismo nodo. Ahorra memoria y hace que comparar "x1 con x1"
    #> sea comparar dos índices iguales.
    vars::Vector{Int32}             # nodo compartido de cada variable (0 = aun no existe)
    #> track: si ya existen cache_id y cache_off. _track! los crea la primera vez que hace
    #> falta (en fitness). Los árboles del benchmark de crossover nunca los necesitan.
    track::Bool                     # hay arreglos de cache por nodo
    #> cache_id[n]: estado del cache del nodo n. Valores posibles:
    #>      0      sin cache.
    #>     id      cache COMPLETO (todas las filas) para el dataset con ese id. Se lee.
    #>    -id      se está llenando en la evaluación actual (lugar reservado, a medias).
    #>    SEEN     (= typemin(Int32) = -2,147,483,648) nodo chico que ya se evaluó una vez
    #>             sin guardar; la próxima vez guardará (ver reuse_min_size). Nunca choca con
    #>             -id porque id es positivo y cabe en Int32.
    #> Comparar con id (y no solo "tiene cache sí/no") evita usar por error un cache calculado
    #> con otro dataset.
    cache_id::Vector{Int32}         # dataset del cache: 0 = ninguno, -id = llenandose
    #> cache_off[n]: dónde está el cache del nodo n, empacado en un solo Int64:
    #>    bits 32 a 63: número de bloque (1, 2, 3, ...)       -> off >> 32
    #>    bits  0 a 31: posición inicial dentro del bloque    -> off & 0xffffffff
    #> El valor de la fila i (contando desde 1) está en blocks[bloque][inicio + i].
    #> Ejemplo: bloque 3, inicio 1922 -> off = (3 << 32) | 1922; la fila 1 está en
    #> blocks[3][1923] y la fila 961 en blocks[3][2883].
    #> Empacarlo en un Int64 (en vez de dos arreglos) ahorra memoria y una lectura.
    cache_off::Vector{Int64}        # (bloque << 32) | inicio dentro del bloque
    #> blocks: la memoria del cache, en bloques de 8 MB. Por qué bloques y no un solo arreglo
    #> enorme: para crecer, un arreglo único tendría que copiarse completo (y por un momento
    #> ocupar el doble). Un bloque nunca se mueve, así que las posiciones guardadas en
    #> cache_off siguen siendo válidas para siempre.
    blocks::Vector{Vector{Float64}}
    #> block_used: cuántos valores del ÚLTIMO bloque ya están ocupados.
    block_used::Int
    #> cache_values: total de valores reservados en todos los bloques. full_gp lo compara con
    #> su límite para decidir cuándo compactar el grafo.
    cache_values::Int               # valores de cache reservados (para medir memoria)
    #> filling: nodos que están en estado -id en esta evaluación. Al terminar, si todo salió
    #> bien, pasan a id (completos); si hubo corte temprano o un valor no finito, regresan a 0
    #> (_abandon_filling!). Su memoria no se recupera en ese momento: queda reservada hasta la
    #> siguiente compactación.
    filling::Vector{Int32}          # nodos cuyo cache se llena en la evaluacion actual
end

#> Constructor: Graph() crea un grafo vacío. Los valores van en el orden de los campos de
#> arriba: nodes, vars, track (false), cache_id, cache_off, blocks, block_used (0),
#> cache_values (0), filling.
Graph() = Graph(NodeRec[], Int32[], false, Int32[], Int64[], Vector{Float64}[], 0, 0, Int32[])

#> DEFAULT_GRAPH: grafo global que se usa cuando no se pasa uno (pruebas, parse_expression
#> desde main.jl). full_gp y benchmark_crossover crean su propio grafo para poder soltarlo
#> completo al terminar.
"Grafo por omision (arboles creados fuera de full_gp y benchmark_crossover)."
const DEFAULT_GRAPH = Graph()

#> Tree: solo dos campos (referencia al grafo + índice de la raíz). Pasarlo o copiarlo
#> cuesta lo mismo que pasar dos números; nunca se copian nodos.
"Un arbol: su grafo y el indice de su raiz. Copiarlo no copia nodos."
struct Tree
    graph::Graph
    root::Int32
end

#> _isdirect(record): ¿el valor del nodo se obtiene sin bajar a sus hijos? Sí para constantes
#> y variables (kind <= K_VAR) y para operadores plegados.
#> _isconst(record): ¿el nodo NO depende de las variables? Sí para constantes y plegados. Una
#> variable es directa pero no constante.
@inline _isdirect(record::NodeRec) = record.kind <= K_VAR || (record.flags & FOLDED) != 0
@inline _isconst(record::NodeRec) = record.kind == K_CONST || (record.flags & FOLDED) != 0

#> _maxvar lee el "mayor índice de variable" sin recorrer el subárbol: en una variable es
#> su propio índice, en algo constante es 0, y en un operador está guardado en `value`.
"Mayor indice de variable del subarbol (0 = sin variables), en O(1)."
@inline function _maxvar(record::NodeRec)::Int
    record.kind == K_VAR && return Int(record.left)
    _isconst(record) && return 0
    return Int(record.value)
end

#> _track!: crea los arreglos paralelos del cache (llenos de ceros = "sin cache") la
#> primera vez. Desde ahí _push! los mantiene del mismo largo que nodes.
function _track!(graph::Graph)
    if !graph.track
        total_nodes = length(graph.nodes)
        graph.cache_id = zeros(Int32, total_nodes)
        graph.cache_off = zeros(Int64, total_nodes)
        graph.track = true
    end
    return graph
end

#> _push!: agrega un nodo al final y devuelve su índice. Si hay cache, agrega también su
#> estado inicial (0, sin cache) para que los tres arreglos sigan alineados.
@inline function _push!(graph::Graph, record::NodeRec)::Int32
    push!(graph.nodes, record)
    if graph.track
        push!(graph.cache_id, Int32(0))
        push!(graph.cache_off, Int64(0))
    end
    return Int32(length(graph.nodes))
end

#> _op_record: arma el registro de un operador a partir de sus hijos ya existentes:
#>   - size   = tamaño izquierdo + tamaño derecho + 1
#>   - height = mayor altura de los hijos + 1
#>   - plegado (siempre activo): si TODOS los hijos son constantes, el nodo se pliega y
#>     `value` = el resultado de aplicar el operador a los valores de los hijos. Es la misma
#>     operación protegida que haría la evaluación, así que el valor es idéntico bit a bit.
#>   - si no se pliega: `value` = mayor índice de variable de los hijos.
#> Se usa al crear nodos en _grow!, _replace!, op_node y _deep_copy!.
"Registro de un operador a partir de sus hijos: tamano, altura, plegado (siempre) y variables."
@inline function _op_record(graph::Graph, op::UInt8, left::Int32, right::Int32)::NodeRec
    nodes = graph.nodes
    left_record = @inbounds nodes[left]
    #> r == 0 significa "no hay hijo derecho": es una raíz cuadrada (único operador unario).
    if right == 0
        folded = _isconst(left_record)
        value = folded ? protected_sqrt(left_record.value) : Float64(_maxvar(left_record))
        return NodeRec(left, Int32(0), left_record.size + Int32(1), left_record.height + Int16(1), op,
                       folded ? FOLDED : 0x00, value)
    end
    #> @inbounds quita la revisión de límites del arreglo (los índices vienen del propio grafo,
    #> así que son válidos). En código que se ejecuta millones de veces esa revisión se nota.
    right_record = @inbounds nodes[right]
    folded = _isconst(left_record) && _isconst(right_record)
    value = folded ? apply(op, left_record.value, right_record.value) :
                     Float64(max(_maxvar(left_record), _maxvar(right_record)))
    return NodeRec(left, right, left_record.size + right_record.size + Int32(1),
                   max(left_record.height, right_record.height) + Int16(1), op,
                   folded ? FOLDED : 0x00, value)
end

#> const_node: cada constante es un nodo NUEVO (no se comparten como las variables: las
#> constantes aleatorias casi nunca se repiten).
const_node(graph::Graph, value::Float64) =
    _push!(graph, NodeRec(Int32(0), Int32(0), Int32(1), Int16(0), K_CONST, 0x00, value))

#> var_node: devuelve el nodo compartido de xk, creándolo la primera vez. El ciclo while
#> alarga `vars` con ceros si k es mayor que las variables vistas hasta ahora.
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

#> op_node: versión "con revisiones" de crear un operador (código válido, número correcto
#> de hijos, hijos existentes). La usan el lector de texto y las pruebas. El GP no la usa:
#> ahí los datos ya son válidos por construcción y se llama directo a _op_record.
"Nodo operador validado (para el lector de texto y las pruebas)."
function op_node(graph::Graph, op::UInt8, left::Integer, right::Integer=0)
    (OP_ADD <= op <= OP_SQRT) || throw(ArgumentError("codigo de operacion invalido: $op"))
    (op == OP_SQRT) == (right == 0) ||
        throw(ArgumentError("'$(_symbol(op))' requiere $(op == OP_SQRT ? 1 : 2) hijo(s)"))
    total_nodes = length(graph.nodes)
    (1 <= left <= total_nodes && 0 <= right <= total_nodes) || throw(ArgumentError("hijo inexistente en el grafo"))
    return _push!(graph, _op_record(graph, op, Int32(left), Int32(right)))
end

#> _truncate!: "olvida" todos los nodos con índice mayor que `mark` (los del final). Sirve
#> porque los nodos solo se agregan al final: todo lo creado después de `mark` está junto.
#> Si alguna variable se creó después de `mark`, se borra también de `vars`. Solo lo usa el
#> benchmark, que no tiene cache, así que no toca los bloques.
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

#> node_count y tree_depth cuestan O(1): leen size y height de la raíz, que se calcularon
#> al crear el nodo. En una implementación con punteros habría que recorrer el árbol.
@inline _rec(tree::Tree) = tree.graph.nodes[tree.root]
"Numero de nodos (O(1): se guarda en cada nodo)."
node_count(tree::Tree) = Int(_rec(tree).size)
"Profundidad del arbol, hoja sola = 0 (O(1): se guarda en cada nodo)."
tree_depth(tree::Tree) = Int(_rec(tree).height)

#> clone devuelve el MISMO árbol. Es correcto porque nada puede modificar un nodo: un
#> operador genético que "cambia" un árbol en realidad crea nodos nuevos. deep_copy_tree
#> copia nodo por nodo (menos las variables, que por diseño son únicas por grafo) y solo
#> existe para que una prueba compare contra una copia real.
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

#> Un crossover mezcla nodos de los dos padres, así que ambos deben vivir en el mismo
#> grafo (los índices de un grafo no significan nada en otro).
function _same_graph(tree_a::Tree, tree_b::Tree)
    tree_a.graph === tree_b.graph || throw(ArgumentError("los dos arboles deben estar en el mismo grafo"))
    return tree_a.graph
end

#> expression: el árbol como texto, en el formato común a A, B y C:
#>   binario  "(izquierdo op derecho)"    raíz  "sqrt(hijo)"    variable "x2"
#>   constante con format_number (8 cifras por omisión, 17 para no perder bits).
#> Se escribe en un IOBuffer (texto en memoria) y al final se convierte en String.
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

#> Base.show define cómo se ve un Tree al imprimirlo en la consola de Julia.
Base.show(io::IO, tree::Tree) = print(io, expression(tree))

# ---------------------------------------------------------------------------
# Lectura del formato de texto comun
# ---------------------------------------------------------------------------
#> ------------------------------------------------------------------------------
#> Lector de texto: convierte "((x1 + -0.25) * sqrt(x2))" en nodos del grafo.
#> ------------------------------------------------------------------------------
#> Gramática (descenso recursivo: una función que se llama a sí misma por cada paréntesis):
#>   nodo := "(" nodo operador nodo ")"     operador: + - * /
#>         | "sqrt(" nodo ")"
#>         | "x" entero                      (x1, x2, ...)
#>         | número                          (0.5, -0.25, 1e-3, ...)
#> El estado es el texto `text`, la posición actual `pos` (en bytes, empezando en 1) y el
#> grafo donde se crean los nodos.
#> Detalle del signo menos: "-" solo se toma como operador cuando aparece DESPUÉS de un
#> nodo izquierdo completo. Al inicio de un nodo, "-0.25" se lee como un número negativo.
mutable struct _Parser
    text::String
    pos::Int
    graph::Graph
end

#> _fail lanza un error con la posición y el texto completo. _peek mira el carácter actual
#> sin avanzar; devuelve '\0' al llegar al final. Se trabaja con bytes (codeunit) porque la
#> gramática solo usa caracteres ASCII, y así no hay que pensar en UTF-8.
_fail(parser::_Parser, reason) =
    throw(ArgumentError("Expresion invalida ($reason) en posicion $(parser.pos): $(parser.text)"))
_peek(parser::_Parser) = parser.pos <= ncodeunits(parser.text) ? Char(codeunit(parser.text, parser.pos)) : '\0'

#> _skip!: avanza sobre espacios y tabuladores.
function _skip!(parser::_Parser)
    while _peek(parser) == ' ' || _peek(parser) == '\t'
        parser.pos += 1
    end
end

#> _expect!: exige el carácter c (después de saltar espacios) o lanza un error.
function _expect!(parser::_Parser, expected::Char)
    _skip!(parser)
    _peek(parser) == expected || _fail(parser, "se esperaba '$expected'")
    parser.pos += 1
end

#> _matches: ¿el texto que sigue empieza con `word`? (sin avanzar). Se usa para "sqrt(".
function _matches(parser::_Parser, word::String)
    word_length = ncodeunits(word)
    parser.pos + word_length - 1 <= ncodeunits(parser.text) || return false
    for offset in 1:word_length
        codeunit(parser.text, parser.pos + offset - 1) == codeunit(word, offset) || return false
    end
    return true
end

#> _token!: lee una "palabra" hasta un espacio o un paréntesis. Se usa para números y para
#> el índice de una variable.
function _token!(parser::_Parser)
    start = parser.pos
    while parser.pos <= ncodeunits(parser.text) && !(_peek(parser) in (' ', '\t', '(', ')'))
        parser.pos += 1
    end
    return String(codeunits(parser.text)[start:parser.pos-1])
end

#> _parse_node!: lee UN nodo completo (con todo su subárbol) y devuelve su índice.
function _parse_node!(parser::_Parser)::Int32
    _skip!(parser)
    char = _peek(parser)
    char == '\0' && _fail(parser, "fin inesperado")
    #> Caso binario: "(" izquierdo operador derecho ")". Aquí los hijos se crean antes que el
    #> operador, así que el árbol leído NO queda en preorden. No importa: el preorden es solo
    #> una ventaja de memoria de los árboles de _grow!, nada depende de él para funcionar.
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
    #> Caso raíz: se saltan los 5 bytes de "sqrt(".
    elseif _matches(parser, "sqrt(")
        parser.pos += 5
        child = _parse_node!(parser)
        _expect!(parser, ')')
        return op_node(parser.graph, OP_SQRT, child)
    #> Caso variable: "x" seguido de un entero >= 1.
    elseif char == 'x'
        parser.pos += 1
        index = tryparse(Int, _token!(parser))
        (index === nothing || index < 1) && _fail(parser, "variable invalida")
        return var_node(parser.graph, index)
    end
    #> Cualquier otra cosa debe ser un número. tryparse devuelve `nothing` si no lo es (en vez
    #> de lanzar un error), así se puede dar un mensaje propio.
    value = tryparse(Float64, _token!(parser))
    value === nothing && _fail(parser, "numero invalido")
    return const_node(parser.graph, value)
end

#> parse_expression: lee el texto completo; si sobra algo después del árbol, es un error.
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
#> DATASET_COUNTER: contador global (Ref = caja mutable) que da a cada Dataset nuevo un id
#> distinto: 1, 2, 3...
const DATASET_COUNTER = Ref(0)

#> ------------------------------------------------------------------------------
#> Dataset: los datos se guardan DOS veces, en dos acomodos distintos
#> ------------------------------------------------------------------------------
#>   rows[i]  = la fila i como vector (x1, ..., xn): la usan eval_row (la referencia) y
#>              fitness cuando la raíz se lee directo; necesitan las variables de UNA fila.
#>   cols     = matriz filas x variables. Julia guarda las matrices por COLUMNAS: los 961
#>              valores de x1 quedan seguidos en memoria, luego los 961 de x2. Las
#>              operaciones vectoriales leen "x1 de las filas 65 a 128" de corrido, que es
#>              la forma más rápida de leer memoria.
#>   y        = valores objetivo.
#>   id       = identificador para el cache (ver cache_id en Graph).
#> Con dataset3a duplicar los datos cuesta 961 x 2 x 8 bytes = 15 KB: nada.
# Un Dataset NO debe modificarse despues de crearse: el cache de los nodos se identifica
# con `id`. El constructor copia los datos.
struct Dataset
    #> rows: vector de filas (cada fila es su propio Vector{Float64}).
    rows::Vector{Vector{Float64}}
    y::Vector{Float64}
    #> id: si se creara otro Dataset (por ejemplo, en las pruebas), tendría otro id y ningún
    #> nodo confundiría su cache con el de este.
    id::Int  # identifica el dataset en el cache de los nodos
    cols::Matrix{Float64}  # cols[i, j] = x_j de la fila i (para las operaciones vectoriales)
    #> Constructor interno: valida (no vacío, mismo largo que y, todas las filas del mismo
    #> ancho), arma `cols` y COPIA los datos (así nadie puede modificarlos desde fuera
    #> después). `new(...)` es la forma de Julia de crear el objeto dentro de su constructor.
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

#> nvariables = columnas x (sin y). nrows = filas.
nvariables(data::Dataset) = length(data.rows[1])
nrows(data::Dataset) = length(data.y)
dataset_from_rows(rows::AbstractVector, y::AbstractVector) = Dataset(rows, y)

#> read_csv: formato x1,...,xn,y separado por comas. Reglas:
#>   - Líneas vacías: se ignoran.
#>   - Encabezado: SOLO la primera línea, y solo si NINGÚN campo es número ("x1,x2,y").
#>     dataset3a no tiene encabezado.
#>   - Cualquier campo vacío, no numérico, NaN o infinito es un error con número de línea.
#>   - Todas las filas deben tener el mismo número de columnas (al menos 2: una x y la y).
#>   - La última columna es y.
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
        #> pop! quita el último valor (la y) y lo devuelve; lo que queda en `values` son las x.
        push!(y, pop!(values))
        push!(rows, values)
    end
    isempty(rows) && error("Dataset sin filas numericas")
    return Dataset(rows, y)
end

# ---------------------------------------------------------------------------
# Evaluacion de referencia (recursiva) y piezas comunes
# ---------------------------------------------------------------------------
#> ------------------------------------------------------------------------------
#> Evaluación: dos caminos, con el mismo resultado
#> ------------------------------------------------------------------------------
#>   eval_row                        referencia recursiva (con saltos, sin cache). La usan
#>                                   las pruebas y tools/cross_check.jl; el GP no la usa.
#>   _compile! + _run_tape_vector!   lo que usa fitness: el árbol se traduce a una lista
#>                                   postfija y la lista se ejecuta sobre 64 filas a la vez.
#> eval_row no usa el plegado (baja hasta las constantes), y aun así da lo mismo porque el
#> valor plegado se calculó con las mismas operaciones.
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

#> ZERO_ROW: fila de relleno para un dataset sin variables (solo en pruebas). _direct
#> siempre lee x[1] (ver abajo), así que la fila necesita al menos un elemento.
const ZERO_ROW = [0.0]  # fila de relleno para datasets sin variables

#> _direct sin saltos: siempre lee x[índice], donde índice es el de la variable si el nodo
#> es variable o 1 si no lo es (x[1] siempre existe), y luego elige con ifelse entre ese
#> valor y `value`. Así no hay que adivinar "¿variable o constante?", que en un árbol
#> aleatorio es tan impredecible como el operador.
# Valor de un nodo que se lee directo (constante, variable o plegado), sin saltos: se
# leen las dos posibilidades y se elige una con `ifelse`. row tiene al menos un elemento.
# Se usa cuando la raiz misma se lee directo (fitness no arma lista para ella).
@inline function _direct(record::NodeRec, row::Vector{Float64})::Float64
    is_variable = record.kind == K_VAR
    variable_value = @inbounds row[ifelse(is_variable, record.left, Int32(1))]
    return ifelse(is_variable, variable_value, record.value)
end

#> _cache_ref: desempaca cache_off[n] en (bloque, inicio). La fila i está en
#> bloque[inicio + i].
@inline function _cache_ref(graph::Graph, node::Int32)
    cache_offset = @inbounds graph.cache_off[node]
    return @inbounds(graph.blocks[cache_offset >> 32]), Int(cache_offset & 0xffffffff)
end

#> _new_slot!: reserva `rows` valores seguidos para el cache de un nodo y devuelve su
#> posición empacada. El cache de un nodo nunca queda partido entre dos bloques: si no
#> cabe en lo que queda del último bloque, se abre uno nuevo (y lo que sobraba del anterior
#> se desperdicia: menos de `rows` valores). max(BLOCK_VALUES, rows) cubre datasets de
#> más de un millón de filas. La memoria nueva no se llena de ceros (`undef`): no hace
#> falta, porque nadie lee un cache hasta que está completo.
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

#> _abandon_filling!: la evaluación no terminó (corte temprano o valor no finito), así que
#> los caches a medias no sirven: regresan a 0. Sin esto, otra evaluación podría leer un
#> cache incompleto.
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
#> ------------------------------------------------------------------------------
#> Lista postfija: ejemplo completo
#> ------------------------------------------------------------------------------
#> Árbol:   ((x1 + 0.5) * sqrt(x2))
#> Lista:   T_VAR 1, T_CONST 0.5, T_ADD, T_VAR 2, T_SQRT, T_MUL
#> Se ejecuta con una pila, de izquierda a derecha. Con x1 = 3 y x2 = 4:
#>    T_VAR 1     pila: [3]
#>    T_CONST 0.5 pila: [3, 0.5]
#>    T_ADD       pila: [3.5]          (saca dos, mete la suma)
#>    T_VAR 2     pila: [3.5, 4]
#>    T_SQRT      pila: [3.5, 2]       (cambia el tope por su raíz)
#>    T_MUL       pila: [7]            resultado = lo único que queda
#> Es el mismo orden en que la recursión de eval_row hace las operaciones (izquierdo,
#> derecho, operador), por eso el resultado es idéntico.
#> Si el nodo (x1 + 0.5) tuviera cache completo, la lista sería:
#>    T_CACHE (x1 + 0.5), T_VAR 2, T_SQRT, T_MUL
#> y su subárbol ni siquiera aparece en la lista.
#> T_STORE no mete ni saca nada: copia el tope de la pila al cache del nodo que se acaba de
#> calcular (va justo después de la instrucción de ese nodo).
#> Los códigos empiezan en 1 y son Int32 para que TapeOp quede en 24 bytes.
const T_VAR = Int32(1)     # apila x[arg]
const T_CONST = Int32(2)   # apila value
const T_CACHE = Int32(3)   # apila el cache del nodo: blocks[arg][start + i]
const T_ADD = Int32(4)
const T_SUB = Int32(5)
const T_MUL = Int32(6)
const T_DIV = Int32(7)
const T_SQRT = Int32(8)
const T_STORE = Int32(9)   # guarda el tope en el cache del nodo: blocks[arg][start + i]

#> TapeOp: todas las instrucciones usan el mismo registro de 24 bytes
#> (code 4 + arg 4 + start 8 + value 8); los campos que una instrucción no usa valen 0.
#>   T_VAR    arg = número de variable
#>   T_CONST  value = la constante (o el valor plegado)
#>   T_CACHE  arg = bloque, start = inicio del cache del nodo dentro del bloque
#>   T_STORE  igual que T_CACHE. OJO: recién salido de _compile!, arg guarda el ÍNDICE
#>            DEL NODO; _resolve_stores! lo cambia por el bloque y el inicio.
#>   T_ADD ... T_SQRT  no usan campos.
"Instruccion de la lista postfija (24 bytes, sin punteros)."
struct TapeOp
    code::Int32
    arg::Int32      # variable (T_VAR) o bloque del cache (T_CACHE, T_STORE)
    start::Int      # inicio dentro del bloque (T_CACHE, T_STORE)
    value::Float64  # constante (T_CONST)
end

#> SEEN: ver la explicación del estado en cache_id (estructura Graph).
# Nodo chico que ya se evaluo una vez sin guardar cache (ver reuse_min_size).
const SEEN = typemin(Int32)
#> TAPE y TAPE_STACK son arreglos globales que se vacían y se reutilizan en cada
#> evaluación: así no se pide memoria nueva miles de veces por generación. Es seguro porque
#> el programa tiene un solo hilo y fitness nunca se llama a sí misma.
# Una sola evaluacion a la vez (un hilo): la lista y su pila se reutilizan.
const TAPE = TapeOp[]
const TAPE_STACK = Float64[]

#> Traduce el código de operador del nodo (OP_ADD...) al de la lista (T_ADD...).
_tape_code(op::UInt8) = op == OP_ADD ? T_ADD : op == OP_SUB ? T_SUB : op == OP_MUL ? T_MUL :
                        op == OP_DIV ? T_DIV : T_SQRT

#> ------------------------------------------------------------------------------
#> _compile!: árbol -> lista postfija, decidiendo qué nodos leen o guardan cache
#> ------------------------------------------------------------------------------
#> Argumentos: tape (donde se escribe), g, n (nodo a traducir), id del dataset,
#> S (cache_min_size), reuse (= K, reuse_min_size) y covered (ver abajo).
#>
#> Para cada nodo, en este orden:
#>   1. ¿directo? -> T_VAR o T_CONST y listo.
#>   2. ¿cache completo para este dataset? -> T_CACHE y listo (no se baja a sus hijos).
#>   3. si no: se traducen sus hijos, luego su operador, y si debe guardar, un T_STORE.
#>
#> ¿Quién guarda cache (T_STORE)?
#>   - Nodos grandes (tamaño >= S): siempre, desde la primera vez.
#>   - Nodos chicos (K <= tamaño < S): la PRIMERA vez que se ven solo se marcan con SEEN;
#>     la SEGUNDA vez guardan. La idea: un subárbol chico que se ve dos veces probablemente
#>     se comparte entre muchos hijos (por ejemplo, porque está en un buen padre que gana
#>     muchos torneos), y vale la pena guardarlo. Uno que solo aparece una vez no.
#>   - Nodos de menos de K nodos: nunca (recalcularlos es más barato que leer su cache).
#> En el GP, S = 2^(profundidad + 1) es mayor que cualquier
#> árbol, así que en la práctica NINGÚN nodo es "grande": solo funciona la regla de guardar
#> la segunda vez, para todos los subárboles de K nodos o más.
#>
#> La regla `covered` (cubierto), con un ejemplo. P es un nodo chico de tamaño 10 que ya
#> está marcado SEEN, y Q es un nodo chico de tamaño 5 dentro de P:
#>   - Esta vez P va a guardar. Entonces Q se traduce con covered = true: no guarda y ni
#>     siquiera se marca.
#>   - La próxima vez que aparezca P, la lista dirá T_CACHE P y no bajará hasta Q, así que
#>     un cache para Q no se habría leído nunca.
#>   Sin esta regla, en profundidad 15 cada hijo guardaba cientos de subárboles anidados
#>   uno dentro de otro, y la memoria llegaba a 5.9 GB en vez de 2.0 GB (modelo en C++,
#>   2,000 árboles).
#>   La regla solo se activa debajo de un nodo CHICO que guarda; un nodo grande que guarda
#>   no cubre a sus hijos.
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
    #> Paso 1: nodo directo.
    record = @inbounds graph.nodes[node]
    if _isdirect(record)
        push!(tape, record.kind == K_VAR ? TapeOp(T_VAR, record.left, 0, 0.0) :
                                           TapeOp(T_CONST, Int32(0), 0, record.value))
        return nothing
    end
    #> Paso 2: cache completo. Se copia el bloque y el inicio desempacados a la instrucción,
    #> para que al ejecutarla no haya que volver a cache_off.
    cache_state = @inbounds graph.cache_id[node]
    if cache_state == dataset_id
        cache_offset = @inbounds graph.cache_off[node]
        push!(tape, TapeOp(T_CACHE, Int32(cache_offset >> 32), Int(cache_offset & 0xffffffff), 0.0))
        return nothing
    end
    #> is_small: ¿este nodo es "chico" y puede guardar al reusarse? No si un ancestro lo cubre,
    #> no si K = 0 (sin cache al reusarse) y solo si K <= tamaño < S.
    is_small = !covered && reuse > 0 && reuse <= record.size < cache_min_size
    #> children_covered: ¿los hijos de este nodo quedan cubiertos? Sí si este nodo ya estaba cubierto,
    #> o si es chico y ya era SEEN (es decir, va a guardar en esta evaluación).
    children_covered = covered || (is_small && cache_state == SEEN)  # este nodo guardara: sus hijos no
    #> Paso 3: postfijo = hijo izquierdo, hijo derecho (si no es sqrt) y luego el operador.
    #> La recursión aquí solo traduce, no evalúa: se hace una vez por árbol, no por fila.
    _compile!(tape, graph, record.left, dataset_id, cache_min_size, reuse, children_covered)
    record.kind == OP_SQRT ||
        _compile!(tape, graph, record.right, dataset_id, cache_min_size, reuse, children_covered)
    push!(tape, TapeOp(_tape_code(record.kind), Int32(0), 0, 0.0))
    #> must_store: ¿guardar el resultado de este nodo? Siempre si es grande.
    #> `cache_state == -dataset_id` es una
    #> protección: en la práctica no ocurre, porque fitness limpia los caches a medias antes
    #> de traducir.
    must_store = record.size >= cache_min_size || cache_state == -dataset_id
    #> Nodo chico: si ya era SEEN, guarda (segunda vez); si no, se marca SEEN (primera vez).
    #> Si el mismo nodo aparece dos veces en este árbol, la segunda aparición ya lo ve SEEN y
    #> guarda; _resolve_stores! reserva su lugar una sola vez.
    if !must_store && is_small
        if cache_state == SEEN
            must_store = true
        else
            @inbounds graph.cache_id[node] = SEEN
        end
    end
    #> T_STORE con el índice del nodo en `arg`; el lugar real se pone después.
    must_store && push!(tape, TapeOp(T_STORE, node, 0, 0.0))
    return nothing
end

#> _resolve_stores!: recorre la lista, y por cada T_STORE reserva el cache de su nodo,
#> lo marca -id (llenándose), lo anota en `filling` y reescribe la instrucción con el
#> bloque y el inicio. Se hace DESPUÉS de traducir, justo antes de ejecutar la lista.
# Reserva el cache de los nodos que se van a guardar y pone su lugar en la lista.
function _resolve_stores!(tape::Vector{TapeOp}, graph::Graph, dataset_id::Int32, rows::Int)
    @inbounds for position in eachindex(tape)
        instruction = tape[position]
        instruction.code == T_STORE || continue
        node = instruction.arg
        #> Si el nodo ya está en -id es porque aparece dos veces en la lista: ya tiene lugar.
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
#> ------------------------------------------------------------------------------
#> Operaciones vectoriales: cómo se acomoda la pila
#> ------------------------------------------------------------------------------
#> Cada lugar de la pila ya no es UN número sino 64 (uno por fila). Toda la pila es un
#> solo Vector{Float64}, partido en tramos de 64:
#>    lugar 1 = stack[1:64]    lugar 2 = stack[65:128]    lugar 3 = stack[129:192] ...
#>    lugar p = stack[(p-1)*64+1 : p*64]
#> `slots_used` cuenta los lugares ocupados. Las 961 filas de dataset3a se recorren en 16
#> grupos: 15 de 64 filas (inicios 0, 64, ..., 896) y uno de 1 fila (la 961).
#> Con un árbol de profundidad 12 la pila mide (12 + 2) x 64 x 8 bytes = 7 KB: cabe
#> completa en la memoria caché L1 del procesador (no confundir con el cache de resultados
#> de los nodos), así que leerla y escribirla es casi gratis.
#> Se probaron grupos de 32 a 128 filas con resultados parecidos; con 256 o más ya era
#> más lento (en el modelo en C++).
const VECTOR_ROWS = 64

#> _run_tape_vector!: ejecuta la lista completa para las filas group_start+1 ...
#> group_start+group_rows. Al terminar, el lugar 1 (stack[1:group_rows]) tiene las
#> predicciones de esas filas. `group_start` cuenta desde 0 (filas ya procesadas) y
#> `group_rows` es 64, salvo en el último grupo.
#> Cada instrucción es un ciclo `for row in 1:group_rows` sobre memoria seguida: el compilador
#> puede convertir esos ciclos en instrucciones SIMD (varias sumas de Float64 en una sola
#> instrucción), y aun sin eso la ganancia principal es que "¿qué instrucción sigue?" se
#> decide una vez por cada 64 filas y no en cada fila.
function _run_tape_vector!(tape::Vector{TapeOp}, stack::Vector{Float64},
                          blocks::Vector{Vector{Float64}}, cols::Matrix{Float64},
                          group_start::Int, group_rows::Int)
    slot_size = VECTOR_ROWS
    slots_used = 0
    @inbounds for instruction in tape
        code = instruction.code
        #> Apilar: el lugar nuevo empieza en slots_used * slot_size (justo después del último ocupado).
        #> T_VAR copia la columna `variable` de las filas del grupo: cols[group_start+1:group_start+group_rows, variable] está
        #> seguida en memoria porque Julia guarda las matrices por columnas.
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
        #> T_CACHE: el cache del nodo está en block[instruction.start + fila].
        #> `cache_start = instruction.start + group_start`, así que block[cache_start + row] es la
        #> fila group_start + row.
        elseif code == T_CACHE
            slot_start = slots_used * slot_size
            slots_used += 1
            block = blocks[instruction.arg]
            cache_start = instruction.start + group_start
            for row in 1:group_rows
                stack[slot_start + row] = block[cache_start + row]
            end
        #> T_STORE: copia el lugar del tope (que empieza en (slots_used - 1) * slot_size) al cache
        #> del nodo. No cambia slots_used.
        elseif code == T_STORE
            slot_start = (slots_used - 1) * slot_size
            block = blocks[instruction.arg]
            cache_start = instruction.start + group_start
            for row in 1:group_rows
                block[cache_start + row] = stack[slot_start + row]
            end
        #> T_SQRT: cambia el tope por su raíz protegida, fila por fila.
        elseif code == T_SQRT
            slot_start = (slots_used - 1) * slot_size
            for row in 1:group_rows
                stack[slot_start + row] = protected_sqrt(stack[slot_start + row])
            end
        #> Binarios: right_slot = lugar del tope, left_slot = el de abajo. El resultado se
        #> escribe sobre left_slot y slots_used baja en 1: igual que "sacar dos, meter uno". Hay un ciclo
        #> separado por operador para que dentro del ciclo no haya ninguna decisión.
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

#> _fitness_tape_vector: el ciclo de filas de fitness, en grupos de 64 filas:
#>   1. _run_tape_vector! calcula las 64 predicciones.
#>   2. El error se suma FILA POR FILA, en el orden 1, 2, 3, ..., con las mismas revisiones
#>      que _reference_mse. Por eso la suma (y su redondeo) es la misma que con eval_row y el
#>      corte ocurre en la misma fila: el MSE es idéntico bit a bit.
#> Si hay corte a media tanda, se calcularon de más hasta 63 predicciones: no importa,
#> porque el resultado es Inf y los caches a medias se descartan.
# Ciclo de filas de fitness, con las predicciones de VECTOR_ROWS filas a la vez.
function _fitness_tape_vector(graph::Graph, data::Dataset, dataset_id::Int32, rows::Int,
                             stack_slots::Int, cut::Float64)::Float64
    tape = TAPE
    _resolve_stores!(tape, graph, dataset_id, rows)
    stack = TAPE_STACK
    #> La pila necesita 64 valores por lugar.
    length(stack) < VECTOR_ROWS * stack_slots && resize!(stack, VECTOR_ROWS * stack_slots)
    blocks, cols, y = graph.blocks, data.cols, data.y
    total = 0.0
    for group_start in 0:VECTOR_ROWS:(rows - 1)
        group_rows = min(VECTOR_ROWS, rows - group_start)
        _run_tape_vector!(tape, stack, blocks, cols, group_start, group_rows)
        #> stack[row] = predicción de la fila group_start + row (está en el lugar 1).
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

#> ------------------------------------------------------------------------------
#> fitness: el MSE de un árbol
#> ------------------------------------------------------------------------------
#>   raíz directa (constante, variable o plegada)  -> se lee en cada fila, sin lista.
#>   cualquier otro árbol                          -> lista postfija + operaciones
#>                                                    vectoriales (_fitness_tape_vector).
#>
#> Corte temprano (`cut`): por qué es exacto. Después de cada fila se revisa
#> suma_parcial / filas_totales > cut. Las filas que faltan solo pueden SUMAR (cada error
#> al cuadrado es >= 0, y sumar algo >= 0 en Float64 nunca baja el total), así que el MSE
#> final sería todavía mayor que cut. Se divide entre las filas TOTALES (no entre las
#> filas vistas) para comparar contra el MSE final, no contra un promedio parcial.
#> Se usa ">" y no ">=": un hijo con MSE exactamente igual al corte no se corta, porque un
#> empate podría decidirse a su favor por el orden de creación.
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
    #> Asegura que existan los arreglos del cache.
    graph = _track!(tree.graph)
    root_record = graph.nodes[tree.root]
    width = nvariables(data)
    # Indices de variable validados UNA vez por arbol (el mayor esta en la raiz).
    _maxvar(root_record) <= width || throw(ArgumentError("Indice de variable fuera del vector"))
    #> Si una evaluación anterior se interrumpió con un error, aquí se limpian sus caches a
    #> medias. Por eso en _compile! nunca debería verse un -id.
    _abandon_filling!(graph)  # por si una evaluacion anterior se interrumpio
    rows = nrows(data)
    dataset_id = Int32(data.id)
    if !_isdirect(root_record)
        #> S se limita a 2^31: ningún tamaño (Int32) llega ahí, así que NO_CACHE sigue
        #> significando "nadie guarda cache".
        clipped_min_size = Int(min(cache_min_size, typemax(Int32) + 1))
        #> Sin cache (NO_CACHE) tampoco hay cache al reusarse.
        reuse_size = cache_min_size >= NO_CACHE ? 0 : Int(reuse_min_size)
        empty!(TAPE)
        #> Traducción del árbol a lista (una vez por evaluación, no por fila).
        _compile!(TAPE, graph, tree.root, dataset_id, clipped_min_size, reuse_size)
        #> Ejecuta la lista con operaciones vectoriales (no hay límite de largo de la lista).
        return _fitness_tape_vector(graph, data, dataset_id, rows, Int(root_record.height) + 2, cut)
    end
    # Raiz que se lee directo (constante, variable o plegada): no hace falta lista.
    #> Raíz directa: el ciclo de filas "clásico" del manual, leyendo el valor en cada fila.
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

#> ------------------------------------------------------------------------------
#> auto_cache_min_size: cómo se elige S
#> ------------------------------------------------------------------------------
#> 1. Punto de partida: 2^(max_depth + 1) = 256, 1024 y 8192 en profundidades 7, 9 y 12.
#>    Por qué 2^(max_depth + 1): un árbol de profundidad D tiene a lo más 2^(D + 1) - 1
#>    nodos (el árbol binario completo), así que NINGÚN subárbol llega a S. Entonces nadie
#>    guarda cache "de entrada": solo el cache al reusarse (K = 4) guarda los subárboles que
#>    se ven por segunda vez, y solo el más externo (regla covered). Con operaciones
#>    vectoriales recalcular un subárbol para 64 filas es tan barato que guardar de entrada
#>    no compensa. En profundidad 12, contra S = 256 (modelo en C++): 4 veces menos cache
#>    escrito (unos 3 GB contra 12.6 GB en 100 generaciones) y 1 compactación en vez de 5, a
#>    cambio de ~22% más operaciones. En el modelo empatan; en Julia fue más rápido.
#>    En profundidad 7 es exactamente el valor anterior (2^8 = 256).
#> 2. Estimación de memoria del cache, en bytes:
#>      2 x N x nodos_esperados / S x filas x 8
#>    - nodos_esperados = 1 + 1.8 + 1.8^2 + ... + 1.8^D: un árbol grow_full de
#>      profundidad D. 1.8 = hijos promedio de un operador (4/5 binarios con 2 hijos y
#>      1/5 raíces con 1: 0.8 x 2 + 0.2 x 1 = 1.8).
#>    - nodos_esperados / S: aproximación de cuántos nodos de un árbol miden S o más.
#>    - 2 x N: padres e hijos.
#>    - filas x 8: bytes del cache de un nodo.
#> 3. Mientras la estimación pase de 4 x cache_mb, S se duplica.
#> Ejemplo con N = 5000, cache_mb = 1024 (límite 4 GiB), 961 filas y D = 12:
#>    nodos_esperados = 2,602; S = 8192 da 0.02 GiB: nunca se duplica. Con S = 2^(D + 1)
#>    el paso 3 prácticamente no actúa.
#> La estimación es muy pesimista (supone que todos los árboles son grow_full); la
#> memoria real la controla la compactación del grafo en full_gp.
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
    #> budget en bytes (cache_mb megabytes).
    budget = cache_mb * 2.0^20
    expected_nodes = sum(1.8^level for level in 0:max_depth)
    min_size = 2^(max_depth + 1)
    #> El tope 2^20 solo evita un ciclo infinito con números absurdos.
    while min_size < 2^20 && 2.0 * population * expected_nodes / min_size * rows * 8.0 > 4.0 * budget
        min_size *= 2
    end
    return min_size
end

# ---------------------------------------------------------------------------
# Generacion (mismas reglas y mismo consumo del generador que A)
# ---------------------------------------------------------------------------
#> Constante aleatoria uniforme en [-1, 1). Debe ser la misma fórmula que A.
@inline random_constant(rng::AbstractRNG) = 2.0 * rand(rng) - 1.0  # igual que A

#> ------------------------------------------------------------------------------
#> _grow!: crea un árbol aleatorio nuevo dentro del grafo
#> ------------------------------------------------------------------------------
#>   remaining = niveles que quedan (al llegar a 0, hoja obligatoria).
#>   full = true  -> grow_full: nunca hay hojas antes de tiempo; todas las hojas quedan
#>                   exactamente a la profundidad pedida.
#>   full = false -> grow_random: en cada nodo, 1 de cada 4 veces (rand(0:3) == 0) se
#>                   pone una hoja antes de tiempo.
#> Una hoja es constante o variable con probabilidad 1/2 (si no hay variables, siempre
#> constante, y entonces NO se gasta ese número aleatorio: `||` no evalúa lo de la derecha
#> cuando lo de la izquierda ya es verdadero; A hace lo mismo).
#> El orden de consumo del generador es el de A: ¿hoja?, operador, todo el hijo izquierdo,
#> todo el hijo derecho. Cualquier cambio en ese orden daría árboles distintos.
#>
#> Por qué reservar el padre antes que sus hijos: el registro del padre se agrega con
#> ceros (un "lugar apartado"), luego se crean los hijos (que quedan justo después) y al
#> final se reescribe el padre con _op_record, cuando ya se conocen sus hijos. Así el árbol
#> queda en memoria en preorden: raíz, subárbol izquierdo completo, subárbol derecho. Al
#> recorrerlo en ese mismo orden, la memoria se lee de corrido.
#> (Las variables son la excepción: son nodos compartidos que ya existían.)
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
    #> Lugar apartado para el padre: todos los campos en 0 menos el operador.
    parent = _push!(graph, NodeRec(Int32(0), Int32(0), Int32(0), Int16(0), operator, 0x00, 0.0))
    left = _grow!(graph, remaining - 1, nvars, rng, full)
    right = operator == OP_SQRT ? Int32(0) : _grow!(graph, remaining - 1, nvars, rng, full)
    #> Ya con los hijos, se escribe el registro definitivo (tamaño, altura, plegado...). Es
    #> el único lugar donde se modifica un nodo ya agregado, y nadie lo ha usado todavía.
    @inbounds graph.nodes[parent] = _op_record(graph, operator, left, right)
    return parent
end

_check_depth(depth::Integer) = depth >= 0 || throw(ArgumentError("La profundidad debe ser >= 0"))

#> grow_random y grow_full son la versión pública de _grow! (crean el árbol en el grafo
#> que se pase, o en DEFAULT_GRAPH).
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

#> Nodos esperados de un grow_full(D): la suma de 1.8^k para k = 0..D (ver
#> auto_cache_min_size). Se usa para reservar memoria por adelantado.
"Nodos esperados de grow_full(depth): sum 1.8^k (operador binario 4/5, sqrt 1/5)."
_expected_full_size(depth::Integer) = sum(1.8^level for level in 0:depth)

# ---------------------------------------------------------------------------
# Navegacion y copia de camino
# ---------------------------------------------------------------------------
#> ------------------------------------------------------------------------------
#> _node_at: encontrar el nodo número position (en preorden) sin recorrer el árbol
#> ------------------------------------------------------------------------------
#> Preorden: 1 = raíz, luego todos los nodos del subárbol izquierdo, luego los del derecho
#> (mismo orden que A usa para elegir el punto de corte). Ejemplo con (x1 + sqrt(x2)):
#>    1: +    2: x1    3: sqrt    4: x2
#> Como cada nodo sabe su tamaño, se baja directo: en cada paso se descuenta el nodo
#> actual (position -= 1); si position cae dentro del tamaño del hijo izquierdo se baja a la izquierda;
#> si no, se le resta ese tamaño y se baja a la derecha. Buscar position = 4:
#>    en +   : position = 3; tamaño de x1 = 1; 3 > 1 -> position = 2, derecha (sqrt)
#>    en sqrt: position = 1; tamaño de x2 = 1; 1 <= 1 -> izquierda (x2)      position = 1: es este.
#> Cuesta O(profundidad), no O(tamaño). También devuelve la profundidad del nodo, que el
#> crossover protegido necesita. En una raíz cuadrada nunca se baja a la derecha (position nunca
#> pasa del tamaño del único hijo).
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

#> ------------------------------------------------------------------------------
#> _replace!: copia de camino
#> ------------------------------------------------------------------------------
#> Devuelve la raíz de un árbol NUEVO igual a `node` pero con el nodo número `position`
#> (preorden) cambiado por `replacement`. Baja igual que _node_at, y al regresar crea un nodo nuevo por cada nivel del
#> camino: ese nodo nuevo apunta al hijo nuevo por un lado y al hijo VIEJO (compartido)
#> por el otro. Ejemplo, cambiar x2 por 0.7 en (x1 + sqrt(x2)):
#>    nuevo sqrt -> 0.7          (y queda plegado: su hijo es constante)
#>    nuevo +    -> x1 (el mismo nodo de antes), nuevo sqrt
#> Solo se crearon 2 nodos; el árbol original sigue intacto. Los nodos nuevos recalculan
#> tamaño, altura y plegado (si `replacement` es constante y el hermano también, el padre nuevo
#> queda plegado). Los nodos compartidos conservan su cache: por eso evaluar a un hijo es
#> barato, casi todo ya está calculado.
"Arbol igual a `node` con el nodo numero `position` (preorden) cambiado por `replacement`. Solo crea el camino."
function _replace!(graph::Graph, node::Int32, position::Int, replacement::Int32)::Int32
    #> position = 1: este es el nodo a reemplazar; el "nuevo subárbol" es `replacement` mismo.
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
#> crossover sin protección de profundidad (lo usa el benchmark de crossover y algunas
#> pruebas). Orden del generador: punto en a, punto en b. hijo1 = a con su nodo i cambiado
#> por el subárbol j de b; hijo2 = al revés. Los dos hijos comparten nodos con los padres.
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

#> mutation sin protección: primero sortea la profundidad del subárbol nuevo y lo crea,
#> DESPUÉS sortea el punto. (La mutación protegida sortea primero el punto: ese es el orden
#> de A en cada caso.)
"Reemplaza un subarbol por uno nuevo de grow_random."
function mutation(parent::Tree, no_variables::Integer, rng::AbstractRNG,
                  new_subtree_max_depth::Integer=3)
    _check_depth(new_subtree_max_depth)
    graph = parent.graph
    replacement = _grow!(graph, rand(rng, 0:Int(new_subtree_max_depth)), Int(no_variables), rng, false)
    point = rand(rng, 1:node_count(parent))
    return Tree(graph, _replace!(graph, parent.root, point, replacement))
end

#> _same_subtree: ¿dos subárboles son el mismo árbol? Primero el atajo (mismo índice);
#> luego tipo y tamaño (descarta casi todo rápido); luego recursión.
#> Las constantes se comparan por sus BITS (reinterpret a UInt64), no con ==: 0.0 == -0.0
#> es verdadero, pero no son el mismo número: se imprimen distinto ("0" y "-0") y x * 0.0
#> y x * -0.0 dan ceros de signo distinto. Para decir "es el mismo árbol" tienen que ser
#> idénticos. (Y al revés: NaN == NaN es falso, pero dos NaN con los mismos bits sí son la
#> misma constante.) Hay una prueba con "(x1 + 0)" contra "(x1 + -0)".
#> Las variables se comparan por su índice (left).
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

#> ------------------------------------------------------------------------------
#> _protected_crossover: crossover que respeta max_depth (igual que A y B)
#> ------------------------------------------------------------------------------
#> Hasta 128 intentos. En cada uno se sortea un punto i en a y uno j en b, y el
#> intercambio vale si ninguno de los dos hijos pasa de max_depth:
#>    profundidad de i en a + altura del subárbol j de b <= max_depth   y
#>    profundidad de j en b + altura del subárbol i de a <= max_depth.
#> Si ningún intento sirve, se intercambian las raíces (hijo1 = b, hijo2 = a).
#>
#> Con detect = true, además avisa cuando los hijos son copias de los padres:
#>   - i = 1 y j = 1: intercambiar raíces da (b, a) -> COPY_SWAPPED.
#>   - los subárboles i y j son iguales: los hijos son idénticos a (a, b) -> COPY_PARENTS.
#> En esos casos devuelve los padres mismos (sin crear nodos). La detección se hace
#> DESPUÉS de sortear y no sortea nada, así que el generador avanza igual con o sin ella,
#> y los hijos son los mismos árboles: el GP no cambia (hay pruebas para eso).
#> Puede pasar seguido: el torneo puede elegir el mismo padre dos veces, y cambiar x1 por
#> x1 se detecta al instante porque las variables son nodos compartidos (mismo índice).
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
        #> Revisión de profundidad en O(1): la profundidad la dio _node_at y la altura está en
        #> el registro del subárbol.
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
    #> Los 128 intentos fallaron: intercambio de raíces. Sin detect se reporta COPY_NONE
    #> (los árboles son los mismos de todos modos; solo cambia que se evaluarán).
    return (parent_b, parent_a, detect ? COPY_SWAPPED : COPY_NONE)
end

#> depth_protected_crossover: la versión pública, sin detección.
"""
Crossover cuyos hijos no superan max_depth: el intercambio i <-> j es valido si
prof_A(i) + altura_B(j) <= max y prof_B(j) + altura_A(i) <= max (misma regla que A
y B: 128 intentos y, si ninguno sirve, intercambio de raices).
"""
function depth_protected_crossover(parent_a::Tree, parent_b::Tree, max_depth::Integer, rng::AbstractRNG)
    child1, child2, _ = _protected_crossover(parent_a, parent_b, max_depth, rng, false)
    return child1, child2
end

#> _protected_mutation: orden del generador (el de A): punto k, profundidad del subárbol
#> nuevo entre 0 y el presupuesto, y el subárbol (grow_random). presupuesto = max_depth -
#> profundidad del punto, así el hijo nunca pasa de max_depth. Con detect, si el subárbol
#> nuevo es igual al que reemplaza, devuelve el padre mismo (el subárbol nuevo ya se creó
#> en el grafo y queda sin usar: son unos cuantos nodos).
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
#> ------------------------------------------------------------------------------
#> GPOptions: todas las opciones de una corrida
#> ------------------------------------------------------------------------------
#> Base.@kwdef permite crearla con nombres y valores por omisión:
#>    GPOptions(population_size=5000, max_depth=12, generations=30, seed=5)
#> Los campos que no se den toman el valor de aquí. main.jl traduce las banderas de la
#> línea de comandos (--no-cut, --no-order, --no-dup, --reuse-min-size, ...) a estos campos.
#> Las opciones de velocidad que quedan (early_cut, order_by_parent, skip_duplicates,
#> reuse_min_size) se pueden apagar y NINGUNA cambia el resultado: las pruebas corren el
#> GP con cada una apagada y comparan. El plegado, la lista postfija y las operaciones
#> vectoriales ya no son opciones: siempre están activos.
Base.@kwdef struct GPOptions
    #> population_size (N): debe ser múltiplo de 4 (N/4 crossovers dan N/2 hijos, más N/2
    #> mutaciones, y sobrevive la mitad).
    population_size::Int = 40
    max_depth::Int = 5
    generations::Int = 5
    #> seed: semilla del generador Xoshiro. Misma semilla = misma corrida. (main.jl sortea una
    #> si no se da --seed y la imprime.)
    seed::Int = 42
    #> cache_mb: presupuesto aproximado de memoria del cache, en MB. Se usa para elegir S y
    #> para decidir cuándo compactar (cuando el cache llega al doble). 0 = sin cache (si S
    #> es automático).
    cache_mb::Int = 1024         # presupuesto aproximado del cache de resultados
    #> cache_min_size (S): 0 = elegirlo con auto_cache_min_size; un número = usar ese.
    cache_min_size::Int = 0      # 0 = automatico segun cache_mb; NO_CACHE = sin cache
    #> early_cut: corte temprano exacto (ver fitness y _score_child!).
    early_cut::Bool = true       # corte temprano exacto (--no-cut lo apaga)
    #> order_by_parent: evaluar primero los hijos de los mejores padres para que el umbral del
    #> corte baje antes (ver el ciclo de evaluación en full_gp).
    order_by_parent::Bool = true # evaluar primero los hijos de mejores padres (--no-order lo apaga)
    #> skip_duplicates: si un hijo es copia exacta de un padre, recibe el MSE del padre sin
    #> evaluarse (ver _protected_crossover y _score_copy!).
    skip_duplicates::Bool = true # un hijo identico a su padre recibe su MSE sin evaluarse (--no-dup)
    #> reuse_min_size (K): subárboles de K nodos o más (y menos de S) guardan cache la segunda
    #> vez que se evalúan. 0 lo apaga.
    reuse_min_size::Int = 4      # subarboles de este tamano o mas guardan cache al reusarse (0 = no)
    #> on_generation: `Any` porque puede ser cualquier función o `nothing`.
    # Funcion (generacion, mejor_mse) llamada al terminar cada generacion (0 = poblacion
    # inicial), para mostrar el avance en vivo. No toca el generador: el GP da lo mismo.
    on_generation::Any = nothing
end

#> GPResult: el mejor árbol final, su MSE y el mejor MSE de cada generación (la posición 1
#> es la población inicial, así que tiene generations + 1 valores).
struct GPResult
    best::Tree
    best_fitness::Float64
    best_fitness_per_generation::Vector{Float64}
end

#> Individual: un miembro de la población = su MSE + el índice de su raíz en el grafo. Es
#> isbits (16 bytes), así que un Vector{Individual} es un arreglo plano y ordenarlo solo
#> mueve números.
struct Individual
    score::Float64
    tree::Int32  # raiz dentro del grafo de la corrida
end

_score(individual::Individual) = individual.score

#> ------------------------------------------------------------------------------
#> _record_best!: el umbral del corte temprano
#> ------------------------------------------------------------------------------
#> Sobreviven N/2 hijos (cap = half). Mientras se evalúan, `heap` guarda los cap MEJORES
#> (menores) MSE vistos hasta ahora, en un montículo de máximos: heap[1] es el mayor de
#> ellos, o sea el "cap-ésimo mejor". Un hijo cuyo MSE pase de heap[1] tiene ya cap hijos
#> estrictamente mejores, así que no puede quedar entre los sobrevivientes: es seguro
#> cortarlo. heap[1] solo puede bajar conforme llegan hijos, así que el corte se vuelve cada
#> vez más estricto.
#> Montículo en un arreglo (índices desde 1): los hijos de la posición p están en 2p y
#> 2p + 1, y su padre en p >> 1 (= p ÷ 2). Cada padre es >= que sus hijos.
#>   - Si aún no está lleno: se agrega al final y "sube" mientras sea mayor que su padre.
#>   - Si está lleno y score < heap[1]: score reemplaza a la raíz (el peor de los mejores sale) y
#>     "baja" intercambiándose con su hijo mayor mientras sea menor que él.
#> Cada operación cuesta O(log N).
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

#> _score_child!: evalúa un hijo con el corte del momento. El corte solo existe cuando el
#> montículo ya está lleno (ya hay N/2 hijos evaluados); antes es Inf (sin corte). Luego
#> registra el resultado: un hijo cortado (Inf) no cambia el montículo.
function _score_child!(heap::Vector{Float64}, tree::Tree, data::Dataset, cache_min_size::Int, half::Int,
                       early_cut::Bool, reuse_min_size::Int)
    cut = (early_cut && length(heap) == half) ? @inbounds(heap[1]) : Inf
    score = fitness(tree, data, cache_min_size; cut=cut, reuse_min_size=reuse_min_size)
    _record_best!(heap, score, half)
    return score
end

#> _score_copy!: el hijo es el mismo árbol que un padre, así que fitness daría el MSE del
#> padre... o Inf si ese MSE pasa del corte actual (fitness lo habría cortado, como muy
#> tarde, en la última fila). Se imita exactamente eso para que todo dé igual que sin la
#> detección.
#> Por qué el MSE del padre es exacto y no un Inf de un corte: un hijo cortado nunca entra
#> a la población (hay N/2 hijos estrictamente mejores), así que todos los MSE de la
#> población son MSE reales.
# Hijo que es copia exacta de un padre: su MSE es el del padre, sin evaluar las filas. Se
# registra igual que si se hubiera evaluado: con el corte temprano, fitness habria devuelto
# +Inf justo cuando el MSE pasa del corte.
function _score_copy!(heap::Vector{Float64}, parent_mse::Float64, half::Int, early_cut::Bool)
    cut = (early_cut && length(heap) == half) ? @inbounds(heap[1]) : Inf
    score = parent_mse > cut ? Inf : parent_mse
    _record_best!(heap, score, half)
    return score
end

#> ------------------------------------------------------------------------------
#> _compact: compactación del grafo
#> ------------------------------------------------------------------------------
#> El grafo solo crece: cada generación agrega los nodos de los hijos y sus caches, y
#> los hijos que no sobreviven quedan como basura dentro de los arreglos. Cuando el cache
#> pasa de 2 x cache_mb, full_gp crea un grafo nuevo con SOLO los árboles vivos:
#>   - `new_index_of[node]` = índice nuevo del nodo viejo `node` (0 = aún no copiado). Con eso un nodo
#>     compartido por muchos árboles se copia una sola vez: se conserva lo que comparten.
#>   - Se copian los caches completos (estado id) para no recalcularlos.
#>   - No se copian los SEEN ni caches de otros datasets: solo cuesta algo de velocidad.
#> El grafo viejo deja de usarse y el recolector de basura libera sus nodos y bloques.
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

#> _copy_into!: copia recursiva de un nodo (y su subárbol) al grafo nuevo.
function _copy_into!(new_graph::Graph, old_graph::Graph, node::Int32, new_index_of::Vector{Int32},
                     rows::Int, dataset_id::Int32)::Int32
    #> Ya copiado (lo comparte otro árbol vivo): se devuelve el mismo índice nuevo.
    new_node = new_index_of[node]
    new_node != 0 && return new_node
    record = old_graph.nodes[node]
    if record.kind == K_CONST
        new_node = const_node(new_graph, record.value)
    elseif record.kind == K_VAR
        new_node = var_node(new_graph, record.left)
    else
        #> Igual que en _grow!: se aparta el lugar del padre antes de copiar a sus hijos (el árbol
        #> copiado queda en preorden). Por un momento el registro tiene los índices VIEJOS de sus
        #> hijos; se corrigen dos líneas abajo.
        new_node = _push!(new_graph, record)  # reservado en preorden; los hijos se corrigen abajo
        new_left = _copy_into!(new_graph, old_graph, record.left, new_index_of, rows, dataset_id)
        new_right = record.right == 0 ? Int32(0) :
                    _copy_into!(new_graph, old_graph, record.right, new_index_of, rows, dataset_id)
        new_graph.nodes[new_node] = NodeRec(new_left, new_right, record.size, record.height,
                                            record.kind, record.flags, record.value)
        #> Si el nodo tenía cache completo: se reserva lugar en el grafo nuevo y se copian sus
        #> `rows` valores con copyto!(destino, inicio_destino, origen, inicio_origen, cantidad).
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
#> ==============================================================================
#> full_gp: el algoritmo completo (el mismo que A y B)
#> ==============================================================================
#>   1. Validaciones y preparación (S, grafo, memoria).
#>   2. Población inicial: N árboles grow_full de profundidad max_depth, cada uno evaluado.
#>   3. Por cada generación:
#>      a. Guardar el mejor MSE (historial).
#>      b. Torneo binario: N veces se toman 2 al azar y gana el de menor MSE.
#>      c. Crear TODOS los hijos: N/4 crossovers protegidos (N/2 hijos) y N/2 mutaciones
#>         protegidas, en el mismo orden y con el mismo consumo del generador que A.
#>      d. Evaluar los hijos (empezando por los de mejores padres), con corte temprano.
#>      e. Reemplazo 50/50: los N/2 mejores padres + los N/2 mejores hijos.
#>      f. Compactar el grafo si el cache ya es muy grande.
#>   4. Devolver el mejor de la población final.
#> Separar "crear" (c) de "evaluar" (d) es lo que permite cambiar el orden de evaluación:
#> la evaluación no toca el generador aleatorio, así que crear los hijos en el orden de A
#> basta para que la corrida sea la misma.
#> (La línea "##¡full_gp" de abajo ya estaba en el archivo y se conserva; en VS Code,
#> "##" al inicio de una línea marca el inicio de una celda de código.)
##¡full_gp
function full_gp(data::Dataset, options::GPOptions)
    population_size = options.population_size
    #> Validaciones: dataset con variables, N múltiplo de 4, profundidad y generaciones >= 0.
    nvariables(data) > 0 || throw(ArgumentError("Se necesita un dataset con variables"))
    (population_size >= 4 && population_size % 4 == 0) ||
        throw(ArgumentError("population_size debe ser multiplo de 4 y >= 4"))
    _check_depth(options.max_depth)
    options.generations >= 0 || throw(ArgumentError("generations debe ser >= 0"))
    #> Xoshiro: el generador aleatorio estándar de Julia, el mismo que usa A. Mismo generador
    #> + misma semilla + mismo orden de consumo = mismos números = misma corrida.
    rng = Xoshiro(options.seed)
    nvars, max_depth = nvariables(data), options.max_depth
    #> S: el que se pidió, o el automático (auto_cache_min_size).
    cache_min_size = options.cache_min_size > 0 ? options.cache_min_size :
        auto_cache_min_size(population_size, max_depth, nrows(data), options.cache_mb)
    #> half = N/2: cuántos padres y cuántos hijos sobreviven, y el tamaño del montículo.
    half = population_size ÷ 2
    # Grafo propio de la corrida; se reserva memoria para que no se copie al crecer.
    graph = _track!(Graph())
    #> sizehint!: se le avisa al arreglo cuántos elementos tendrá, para que reserve memoria
    #> de una vez. Si no, al llenarse se copiaría completo a uno del doble de tamaño, varias
    #> veces (y con millones de nodos esas copias se notan). La cuenta: población inicial
    #> (con 10% de margen) + por generación N hijos con unos 2 x profundidad + 16 nodos nuevos
    #> cada uno (camino copiado y subárbol de mutación) + 1024 de margen.
    expected = ceil(Int, 1.1 * population_size * _expected_full_size(max_depth)) +
               options.generations * population_size * (2 * max_depth + 16) + 1024
    sizehint!(graph.nodes, expected)
    sizehint!(graph.cache_id, expected)
    sizehint!(graph.cache_off, expected)
    #> compact_values: el límite en número de valores Float64 (2 x cache_mb MB / 8 bytes).
    # Corridas largas: compactar cuando el cache ocupa el doble del presupuesto.
    compact_values = options.cache_mb > 0 ? 2 * options.cache_mb * 2^20 ÷ 8 : typemax(Int)

    population = Individual[]
    sizehint!(population, population_size)
    #> Población inicial: todos grow_full (como A), evaluados sin corte (cut = Inf por omisión).
    for _ in 1:population_size
        root = _grow!(graph, max_depth, nvars, rng, true)
        push!(population, Individual(fitness(Tree(graph, root), data, cache_min_size;
                                             reuse_min_size=options.reuse_min_size), root))
    end

    #> Arreglos de trabajo, creados una vez y reutilizados en cada generación:
    #>   pool / pool_score       ganadores del torneo (raíz y MSE).
    #>   children                raíz de cada hijo, en ORDEN DE CREACIÓN (decide empates).
    #>   parent_score            MSE del padre de cada hijo (para ordenar la evaluación).
    #>   copy_score              MSE del padre si el hijo es su copia exacta; NaN = evaluar.
    #>   child_score             MSE final de cada hijo (exacto o Inf si se cortó).
    #>   evaluation_order        permutación de 1:N con el orden de evaluación.
    #>   heap                    montículo del corte temprano.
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
    #> La generación 0 es la población inicial. En la última vuelta solo se registra el
    #> historial y se sale (por eso hay generations + 1 valores en el historial).
    for generation in 0:options.generations
        push!(history, minimum(_score, population))
        options.on_generation === nothing || options.on_generation(generation, history[end])
        generation == options.generations && break

        for i in 1:population_size  # torneo binario repetido
            contender_a = population[rand(rng, 1:population_size)]
            contender_b = population[rand(rng, 1:population_size)]
            #> Empate: gana `contender_a` (el primero sorteado), igual que en A.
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
        #> child_count cuenta los hijos creados (1 a N).
        child_count = 0
        for _ in 1:(population_size ÷ 4)  # N/2 hijos por crossover
            parent_slot1 = rand(rng, 1:population_size)
            parent_slot2 = rand(rng, 1:population_size)
            #> Crossover protegido con detección de copias.
            child1, child2, copy_kind = _protected_crossover(Tree(graph, pool[parent_slot1]),
                                                             Tree(graph, pool[parent_slot2]), max_depth,
                                                             rng, detect)
            child_count += 1
            children[child_count] = child1.root
            #> parent_score: el hijo 1 hereda la raíz de p1 (salvo que se haya cambiado la raíz
            #> completa); el MSE de p1 sirve como estimación de qué tan bueno será. Solo se usa para
            #> ORDENAR la evaluación, así que una mala estimación no cambia ningún resultado.
            parent_score[child_count] = pool_score[parent_slot1]  # child1 conserva la raiz de su primer padre
            #> copy_score: COPY_PARENTS -> hijo 1 = p1; COPY_SWAPPED -> hijo 1 = p2; si no, NaN
            #> (hay que evaluarlo). Para el hijo 2 es al revés.
            copy_score[child_count] = copy_kind == COPY_PARENTS ? pool_score[parent_slot1] :
                                      copy_kind == COPY_SWAPPED ? pool_score[parent_slot2] : NaN
            child_count += 1
            children[child_count] = child2.root
            parent_score[child_count] = pool_score[parent_slot2]
            copy_score[child_count] = copy_kind == COPY_PARENTS ? pool_score[parent_slot2] :
                                      copy_kind == COPY_SWAPPED ? pool_score[parent_slot1] : NaN
        end
        #> Mutaciones protegidas: si el subárbol nuevo es igual al viejo, el hijo es el padre.
        for _ in 1:(population_size ÷ 2)  # N/2 hijos por mutacion
            parent_slot = rand(rng, 1:population_size)
            mutant, is_copy = _protected_mutation(Tree(graph, pool[parent_slot]), nvars, max_depth, rng, detect)
            child_count += 1
            children[child_count] = mutant.root
            parent_score[child_count] = pool_score[parent_slot]
            copy_score[child_count] = is_copy ? pool_score[parent_slot] : NaN
        end
        #> Orden de evaluación: por MSE del padre, de menor a mayor. sortperm! no mueve a los
        #> hijos: llena evaluation_order con los índices en ese orden. MergeSort es estable (a
        #> igual MSE se respeta el orden de creación), así que el orden es el mismo en cada
        #> corrida. Evaluar primero los hijos de buenos padres llena el montículo con MSE bajos
        #> desde el principio, y el corte se vuelve estricto antes: se cortan más hijos.
        #> ¿Por qué no cambia el resultado? Un hijo solo se corta si ya hay N/2 hijos
        #> estrictamente mejores; en cualquier otro orden esos N/2 hijos también existirían, así
        #> que tampoco sobreviviría. Los hijos que sobreviven tienen su MSE exacto en cualquier
        #> orden.
        if options.order_by_parent
            sortperm!(evaluation_order, parent_score; alg=MergeSort)  # estable
        else
            evaluation_order .= 1:population_size  # orden de creacion
        end
        #> isnan(copy_score[i]) = "no es copia": se evalúa. Si es copia, se toma el MSE del padre.
        for i in evaluation_order
            child_score[i] = isnan(copy_score[i]) ?
                _score_child!(heap, Tree(graph, children[i]), data, cache_min_size, half, options.early_cut,
                              options.reuse_min_size) :
                _score_copy!(heap, copy_score[i], half, options.early_cut)
        end
        #> offspring se arma en ORDEN DE CREACIÓN (no de evaluación): así los empates del
        #> ordenamiento siguiente se deciden igual que en A.
        for i in 1:population_size
            push!(offspring, Individual(child_score[i], children[i]))
        end

        # Reemplazo 50/50 (orden estable: mismos empates que A).
        #> Ordenamientos estables (MergeSort): a igual MSE se conserva el orden previo. El orden
        #> de `population` importa: en el siguiente torneo population[rand(rng, 1:N)] depende de
        #> qué individuo quedó en cada posición, y debe ser la misma que en A.
        sort!(population; by=_score, alg=MergeSort)
        sort!(offspring; by=_score, alg=MergeSort)
        #> Reemplazo 50/50: mejor mitad de los padres seguida de la mejor mitad de los hijos.
        population = vcat(population[1:half], offspring[1:half])
        if graph.cache_values > compact_values
            graph = _compact(graph, population, data)
        end
    end
    #> argmin devuelve la PRIMERA posición con el MSE mínimo (desempate igual que A).
    best = population[argmin(map(_score, population))]
    return GPResult(Tree(graph, best.tree), best.score, history)
end

# ---------------------------------------------------------------------------
# Benchmark de crossover (mismo protocolo que A y B)
# ---------------------------------------------------------------------------
#> ------------------------------------------------------------------------------
#> Benchmark de crossover
#> ------------------------------------------------------------------------------
#> Resultado: profundidad, árboles, árboles en memoria a la vez (resident_trees), número
#> de cruces, segundos totales medidos, segundos promedio por cruce y nodos promedio por
#> árbol.
struct CrossoverTiming
    depth::Int
    trees::Int
    resident_trees::Int
    crossovers::Int
    seconds::Float64
    mean_seconds_per_crossover::Float64
    mean_nodes_per_tree::Float64
end

#> Protocolo (igual que A y B): se crean `trees` padres con grow_full, se hacen
#> trees/2 cruces (cada par se cruza una vez, con crossover sin protección) y se mide SOLO
#> el tiempo de los cruces. En C un cruce cuesta O(profundidad): solo se busca el punto y
#> se crea el camino; no se copia ningún subárbol. Por eso es mucho más rápido que copiar
#> árboles completos.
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
    #> per_batch: cuántos pares por tanda (todos si batch_pairs = 0).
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
        #> Memoria reservada para los padres de la tanda (2.1 x pares x nodos esperados, con
        #> margen) y para los hijos de un grupo de 16 cruces.
        sizehint!(graph.nodes, ceil(Int, 2.1 * pairs_in_batch * _expected_full_size(depth)) +
                           2 * CHILDREN_CHUNK * (depth + 2) + 1024)
        for _ in 1:pairs_in_batch
            parent1 = _grow!(graph, Int(depth), Int(no_variables), rng, true)
            parent2 = _grow!(graph, Int(depth), Int(no_variables), rng, true)
            total_nodes += Int(graph.nodes[parent1].size) + Int(graph.nodes[parent2].size)
            push!(parents, (parent1, parent2))
        end
        #> Se fuerza una recolección de basura ANTES de medir, para que no le toque hacerla a
        #> media medición.
        GC.gc()  # fuera del cronometro
        #> mark: hasta aquí llegan los padres. Lo que se cree después son hijos.
        mark = length(graph.nodes)
        #> De 16 en 16 cruces: se mide el grupo y luego, ya con el cronómetro parado, se borran
        #> sus hijos con _truncate! (los padres quedan intactos porque están antes de `mark`).
        for chunk_start in 1:CHILDREN_CHUNK:pairs_in_batch
            chunk_stop = min(pairs_in_batch, chunk_start + CHILDREN_CHUNK - 1)
            #> time_ns: reloj en nanosegundos.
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
#> ------------------------------------------------------------------------------
#> Pruebas (julia main.jl --test)
#> ------------------------------------------------------------------------------
#> Funciones auxiliares:
#>   _throws(f)      ¿f lanza un ArgumentError? (errores de validación esperados)
#>   _throws_any(f)  ¿f lanza cualquier error?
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

#> _metadata_ok: recalcula tamaño, altura, plegado y mayor variable de cada nodo y los
#> compara con lo guardado en su registro, en todo el subárbol.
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

#> _count_nodes: cuenta los nodos recorriendo (para comparar con `size`, que es O(1)).
function _count_nodes(graph::Graph, node::Int32)
    record = graph.nodes[node]
    record.kind <= K_VAR && return 1
    return 1 + _count_nodes(graph, record.left) + (record.right == 0 ? 0 : _count_nodes(graph, record.right))
end

#> _leaf_depths: lista con la profundidad de cada hoja (en grow_full deben ser todas
#> iguales).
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

#> _reference_mse: MSE calculado de la forma más simple (eval_row, sin cache), contra el
#> que se compara todo lo demás con === (identidad de bits, que también distingue NaN y
#> -0.0).
function _reference_mse(tree, xs, ys)
    total = 0.0
    for row_index in eachindex(ys)
        difference = ys[row_index] - eval_row(tree, xs[row_index])
        total += difference * difference
        isfinite(total) || return Inf
    end
    return total / length(ys)
end

#> _folding_ok: un nodo está plegado si y solo si su texto no tiene ninguna "x", y su valor
#> plegado es === al de recorrerlo con eval_row.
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

#> _preorder_ok: revisa el acomodo de _grow!: el hijo izquierdo está justo después del
#> padre (n + 1), salvo cuando es una variable compartida.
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

#> run_tests: cada `check` que se cumple suma 1; el primero que falla detiene todo con un
#> error que dice cuál fue. Devuelve el número de comprobaciones. Las partes:
#>   1. Representación (registro de 24 bytes), texto, eval_row, MSE y lector de CSV.
#>   2. Generación: profundidades, metadatos, preorden, texto de ida y vuelta sin pérdida.
#>   3. Plegado de constantes (valores, marcas, NaN).
#>   4. Cache: mismo MSE con y sin cache, en frío y en caliente, con otro dataset y en
#>      hijos con los padres en cache.
#>   5. Corte temprano: o devuelve el MSE exacto, o Inf solo si el MSE real pasa del corte.
#>   6. Lista postfija vectorial y cache al reusarse contra la referencia eval_row
#>      (150 filas = 2 grupos de 64 + uno de 22; y 40 filas; árboles que llegan a Inf/NaN).
#>   7. Crossover y mutación: copia de camino, padres intactos, límites de profundidad,
#>      detección de copias con el mismo consumo del generador.
#>   8. GP completo: el mismo resultado con cada optimización apagada, y S automático.
#>   9. Benchmark de crossover.
function run_tests(; verbose::Bool=false)
    passed = Ref(0)
    function check(condition::Bool, description::AbstractString)
        condition || error("Fallo en prueba: $description")
        passed[] += 1
        verbose && println("  ok  ", description)
    end
    #> Semilla fija para las pruebas: siempre los mismos árboles de prueba.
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
    #> Revisión del S automático con los números de la explicación de auto_cache_min_size.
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

#> Fin del módulo GPC.
end # module
