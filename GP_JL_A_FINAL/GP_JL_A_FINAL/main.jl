#!/usr/bin/env julia
# Interfaz de terminal de la implementacion A (mismas opciones que B y C).
#
#   julia main.jl --test [-v]
#   julia main.jl --demo [--data=data/ejemplo.csv]
#   julia main.jl --bench-crossover [--trees=10000] [--depths=7,9,10,12,15]
#                                   [--variables=2] [--seed=5] [--batch-pairs=0]
#   julia main.jl --bench-gp [--data=dataset.csv] [--population=5000]
#                            [--depths=7,9,12] [--generations=100] [--seed=5] [--history=archivo.csv]
#                            [--quiet]
#   julia main.jl --eval-file --file=arboles.txt [--data=dataset.csv]
#        Una expresion por linea -> MSE(17 digitos)<TAB>profundidad<TAB>nodos<TAB>expresion
#   julia main.jl --export-trees [--count=100] [--depth=5] [--variables=2] [--seed=5] [--full]
#
# Antes de cronometrar se ejecuta una corrida pequena de calentamiento, para que
# el tiempo de compilacion JIT de Julia no se cuente en los benchmarks.

# Cargo el módulo desde la carpeta del script, independientemente del directorio actual de la
# terminal.
include(joinpath(@__DIR__, "src", "GPA.jl"))
using .GPA
using Printf
using Random

const HELP = """
GP A - Julia, implementacion convencional de alto nivel

  julia main.jl --test [-v]
  julia main.jl --demo [--data=data/ejemplo.csv]
  julia main.jl --bench-crossover [--trees=10000] [--depths=7,9,10,12,15]
                                  [--variables=2] [--seed=5] [--batch-pairs=0]
  julia main.jl --bench-gp [--data=dataset.csv] [--population=5000]
                           [--depths=7,9,12] [--generations=100] [--seed=5] [--history=archivo.csv]
                           [--quiet]
  julia main.jl --eval-file --file=arboles.txt [--data=dataset.csv]
  julia main.jl --export-trees [--count=100] [--depth=5] [--variables=2] [--seed=5] [--full]

--batch-pairs: parejas de padres en memoria a la vez en el benchmark de crossover
               (0 = los 10000 arboles a la vez, protocolo acordado; 2500 = 5000).
El manual no fija el numero de generaciones; se acordo usar 100 (valor por defecto, igual que B y C).
--history=archivo.csv: escribe el mejor MSE de cada generacion (depth,generation,best_mse, 17 digitos),
               fuera del cronometro. La generacion 0 es la poblacion inicial.
--bench-gp muestra en vivo, por stderr, el mejor MSE de cada generacion y el tiempo que lleva;
               stdout queda como CSV. El tiempo de imprimir esas lineas se descuenta del
               cronometro. --quiet las apaga.
"""

const INT_OPTIONS = Set(["trees", "population", "generations", "variables", "seed",
                         "batch-pairs", "count", "depth"])
const STRING_OPTIONS = Set(["data", "depths", "file", "history"])

# Interpreto el primer argumento como modo de ejecución y guardo las opciones en un diccionario
# con valores predeterminados.
function parse_args(args)
    # Asigno mode mediante un operador ternario: elijo una de las dos expresiones según la condición.
    mode = isempty(args) ? "--help" : args[1]
    o = Dict{String, Any}(
        "data" => joinpath(@__DIR__, "data", "ejemplo.csv"), "depths" => "", "file" => "",
        "history" => "",
        "trees" => 10000, "population" => 5000, "generations" => 100, "variables" => 2,
        "seed" => 5, "batch-pairs" => 0, "count" => 100, "depth" => 5,
        "full" => false, "verbose" => false, "quiet" => false)
    # Recorro los argumentos restantes y distingo banderas booleanas de opciones con formato
    # clave=valor.
    # Repito el bloque para cada elemento del rango o colección indicado.
    for arg in args[2:end]
        # Evalúo esta condición booleana; ejecuto el bloque siguiente únicamente si es verdadera.
        if arg == "--full"
            o["full"] = true
        elseif arg == "-v"
            o["verbose"] = true
        elseif arg == "--quiet"
            o["quiet"] = true
        elseif startswith(arg, "--") && occursin('=', arg)
            key, value = split(arg[3:end], '='; limit=2)
            # Evalúo esta condición booleana; ejecuto el bloque siguiente únicamente si es verdadera.
            if key in INT_OPTIONS
                # Intento convertir el texto y guardo el resultado en n; si falla obtengo nothing.
                n = tryparse(Int, value)
                # Convierto las opciones numéricas a enteros y rechazo valores inválidos o
                # negativos.
                (n === nothing || n < 0) && error("--$key requiere un entero no negativo: $value")
                o[key] = n
            elseif key in STRING_OPTIONS
                o[key] = String(value)
            else
                error("Opcion desconocida: --$key")
            end
        else
            error("Se esperaba --opcion=valor: $arg")
        end
    end
    # Devuelvo el resultado de esta expresión al código que llamó a la función.
    return mode, o
end

parse_depths(text, default) = [parse(Int, strip(s)) for s in split(isempty(text) ? default : text, ',')
                               if !isempty(strip(s))]

# Avance en vivo del GP: el mejor MSE de cada generacion sale por stderr (stdout queda como
# Convierto la lista de profundidades separadas por comas en un vector de enteros.
# CSV para los scripts). Lo que tarda imprimirlo se acumula en `paused` y se descuenta del
# tiempo medido.
mutable struct Progress
    io::IO
    # Distancia en aristas desde la raíz hasta esta posición.
    depth::Int
    generations::Int
    start::UInt64
    paused::UInt64
end

# Defino un objeto invocable para mostrar el avance y acumular el tiempo dedicado a imprimir.
function (p::Progress)(generation::Int, best::Float64)
    # Registro o acumulo en now el tiempo medido con el reloj de nanosegundos.
    now = time_ns()
    @printf(p.io, "  prof %d  gen %3d/%d  mejor MSE %.10g  (%.1f s)\n", p.depth, generation,
            p.generations, best, (now - p.start - p.paused) / 1e9)
    p.io === devnull || flush(p.io)
    # Registro o acumulo en p.paused el tiempo medido con el reloj de nanosegundos.
    p.paused += time_ns() - now
    # Termino sin devolver un resultado útil; el efecto de la función ya ocurrió sobre sus argumentos.
    return nothing
end

function main(args)
    mode, o = parse_args(args)
    # Evalúo esta condición booleana; ejecuto el bloque siguiente únicamente si es verdadera.
    if mode in ("--help", "-h")
        print(HELP)
    # Ejecuto las pruebas internas y muestro el total de comprobaciones correctas.
    elseif mode == "--test"
        count = run_tests(; verbose=o["verbose"])
        println("OK: $count comprobaciones correctas.")
    # La demostración utiliza una población pequeña para comprobar rápidamente el funcionamiento.
    elseif mode == "--demo"
        data = read_csv(o["data"])
        result = full_gp(data, GPOptions(population_size=40, max_depth=4, generations=5,
                                         seed=o["seed"]))
        @printf("MSE final: %.6g\n", result.best_fitness)
        println("Expresion: ", expression(result.best))
        println("Mejor MSE por generacion:")
        # Repito el bloque para cada elemento del rango o colección indicado.
        for (i, v) in enumerate(result.best_fitness_per_generation)
            @printf("  Generacion %d: %.6g\n", i - 1, v)
        end
    # Realizo un calentamiento para reducir el efecto de la compilación inicial sobre el
    # benchmark.
    elseif mode == "--bench-crossover"
        benchmark_crossover(40, 3, o["variables"]; seed=1)  # calentamiento (JIT)
        println("depth,trees,resident_trees,crossovers,elapsed_seconds,",
                "mean_seconds_per_crossover,mean_nodes")
        # Repito el bloque para cada elemento del rango o colección indicado.
        for depth in parse_depths(o["depths"], "7,9,10,12,15")
            t = benchmark_crossover(o["trees"], depth, o["variables"]; seed=o["seed"],
                                    batch_pairs=o["batch-pairs"])
            @printf("%d,%d,%d,%d,%.9g,%.9g,%.6g\n", t.depth, t.trees, t.resident_trees,
                    t.crossovers, t.seconds, t.mean_seconds_per_crossover, t.mean_nodes_per_tree)
            flush(stdout)
        end
    # Cargo los datos antes de iniciar las mediciones del algoritmo completo.
    elseif mode == "--bench-gp"
        data = read_csv(o["data"])
        # Calentamiento (JIT), tambien de la impresion del avance.
        # Caliento el GP y la función de avance con una configuración pequeña.
        full_gp(data, GPOptions(population_size=8, max_depth=3, generations=1,
                                on_generation=Progress(devnull, 3, 1, time_ns(), 0)))
        # Mejor MSE de cada generacion (0 = poblacion inicial), escrito fuera del cronometro.
        # Abro el archivo de historial solo si se solicitó; la escritura de resultados queda fuera
        # del tiempo medido.
        # Asigno history mediante un operador ternario: elijo una de las dos expresiones según la condición.
        history = isempty(o["history"]) ? nothing : open(o["history"], "w")
        history === nothing || println(history, "depth,generation,best_mse")
        println("depth,population,generations,elapsed_seconds,best_mse,best_expression")
        # Repito el bloque para cada elemento del rango o colección indicado.
        for depth in parse_depths(o["depths"], "7,9,12")
            # Asigno progress mediante un operador ternario: elijo una de las dos expresiones según la condición.
            progress = o["quiet"] ? nothing : Progress(stderr, depth, o["generations"], 0, 0)
            # Construyo las opciones de cada corrida con los parámetros recibidos desde la
            # terminal.
            options = GPOptions(population_size=o["population"], max_depth=depth,
                                generations=o["generations"], seed=o["seed"],
                                on_generation=progress)
            # Inicio la medición en nanosegundos y sincronizo el objeto de avance con el mismo
            # instante.
            # Registro o acumulo en t0 el tiempo medido con el reloj de nanosegundos.
            t0 = time_ns()
            progress === nothing || (progress.start = t0)
            result = full_gp(data, options)
            # Resto el tiempo de impresión registrado y convierto los nanosegundos a segundos.
            # Registro o acumulo en elapsed el tiempo medido con el reloj de nanosegundos.
            elapsed = (time_ns() - t0 - (progress === nothing ? 0 : progress.paused)) / 1e9
            # Cuanto costo imprimir el avance (ya descontado de `elapsed`).
            progress === nothing ||
                @printf(stderr, "  prof %d  tiempo de imprimir el avance (descontado): %.3f ms\n",
                        depth, progress.paused / 1e6)
            @printf("%d,%d,%d,%.9g,%.9g,\"%s\"\n", depth, options.population_size,
                    options.generations, elapsed, result.best_fitness, expression(result.best))
            flush(stdout)
            # Guardo el historial con 17 cifras significativas para facilitar comparaciones
            # numéricas.
            # Evalúo esta condición booleana; ejecuto el bloque siguiente únicamente si es verdadera.
            if history !== nothing
                # Repito el bloque para cada elemento del rango o colección indicado.
                for (g, v) in enumerate(result.best_fitness_per_generation)
                    println(history, depth, ',', g - 1, ',', format_number(v, 17))
                end
                flush(history)
            end
        end
        history === nothing || close(history)
    elseif mode == "--eval-file"
        isempty(o["file"]) && error("Falta --file=arboles.txt")
        # Evalúo expresiones importadas con el fitness convencional y reporto tamaño y
        # profundidad.
        data = read_csv(o["data"])
        # Repito el bloque para cada elemento del rango o colección indicado.
        for line in eachline(o["file"])
            line = rstrip(line, '\r')
            isempty(strip(line)) && continue
            # Guardo en tree la representación textual del árbol.
            tree = parse_expression(line)
            println(format_number(fitness(tree, data), 17), '\t', tree_depth(tree), '\t',
                    node_count(tree), '\t', line)
        end
    elseif mode == "--export-trees"
        rng = Xoshiro(o["seed"])
        # Exporto árboles reproducibles usando la semilla y el modo de crecimiento solicitado.
        # Asigno grow mediante un operador ternario: elijo una de las dos expresiones según la condición.
        grow = o["full"] ? grow_full : grow_random
        # Repito el bloque para cada elemento del rango o colección indicado.
        for _ in 1:o["count"]
            println(expression(grow(o["depth"], o["variables"], rng), 17))
        end
    else
        error("Modo no reconocido: $mode")
    end
    # Devuelvo el resultado de esta expresión al código que llamó a la función.
    return 0
end

try
    main(ARGS)
catch err
    err isa InterruptException && rethrow()
    println(stderr, "ERROR: ", sprint(showerror, err))
    exit(1)
end
