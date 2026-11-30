#include "gp.hpp" // Cabecera principal de Programacion Genetica

#include <chrono>    // Para medir tiempos reales descontando impresion en stderr
#include <cstdint>   // Para std::uint64_t
#include <cstdio>    // Para std::snprintf, std::fputs, std::fflush, std::fprintf
#include <cstdlib>   // Para utilidades estandar
#include <exception> // Para std::exception
#include <fstream>   // Para std::ifstream y std::ofstream
#include <iomanip>   // Para std::setprecision
#include <iostream>  // Para std::cout, std::cerr, std::endl
#include <random>    // Para std::mt19937_64
#include <sstream>   // Para std::stringstream
#include <stdexcept> // Para std::invalid_argument y std::runtime_error
#include <string>    // Para std::string
#include <vector>    // Para std::vector

namespace {

struct Args {		//argumentos por defecto al correr el programa
    std::string mode = "--help";
    std::string data = "./data/dataset1a.csv";
    std::string depths;
    std::string file;
    std::string history;
    std::size_t trees = 10000;
    std::size_t count = 100;
    int profundidad = 5;
    bool full = false;
    bool fold_Constantes = true;
    bool early_cut = true;
    bool order_by_parent = true;
    bool skip_duplicates = true;
    bool quiet = false;
    std::size_t population = 5000;
    std::size_t generations = 100;
    std::size_t variables = 2;
    std::size_t batch_pairs = 0;
    std::uint64_t seed = 5;
};

std::uint64_t parse_unsigned(const std::string& key, const std::string& value) { //Seguro contra trolls, osea valida que el argumento sea valido
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {//No negativo, ignora espacios
        throw std::invalid_argument(key + " requiere un entero no negativo: " + value);
    }
    return std::stoull(value);	//y lo manda como cadena valida
}

Args parse_args(int argc, char** argv) {//funcion de tipo estructura args (argumentos)
    Args opts; //variable de tipo estructura args
    if (argc > 1) opts.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--full") { opts.full = true; continue; }
        if (arg == "--no-fold") { opts.fold_Constantes = false; continue; }
        if (arg == "--no-cut") { opts.early_cut = false; continue; }
        if (arg == "--no-order") { opts.order_by_parent = false; continue; }
        if (arg == "--no-dup") { opts.skip_duplicates = false; continue; }
        if (arg == "--quiet") { opts.quiet = true; continue; }

        const std::size_t equal = arg.find('=');//verificamos que se ponga signo '='
        if (equal == std::string::npos) {
            throw std::invalid_argument("Se esperaba --opcion=valor " + arg);
        }
        const std::string key = arg.substr(0, equal);//guarda el argumento hasta el signo '='
        const std::string value = arg.substr(equal + 1);//guarda el valor que se asigna al argumento
		//asignamos segun lo obtenido a los argumentos dentro de la estructura opts de tipo estructura arg
        if (key == "--data") opts.data = value;
        else if (key == "--depths") opts.depths = value;
        else if (key == "--file") opts.file = value;
        else if (key == "--history") opts.history = value;
        else if (key == "--count") opts.count = parse_unsigned(key, value);
        else if (key == "--profundidad") opts.profundidad = std::stoi(value);
        else if (key == "--trees") opts.trees = parse_unsigned(key, value);
        else if (key == "--population") opts.population = parse_unsigned(key, value);
        else if (key == "--generations") opts.generations = parse_unsigned(key, value);
        else if (key == "--variables") opts.variables = parse_unsigned(key, value);
        else if (key == "--seed") opts.seed = parse_unsigned(key, value);
        else if (key == "--batch-pairs") opts.batch_pairs = parse_unsigned(key, value);
        else throw std::invalid_argument("Opcion desconocida: " + key);//Si no existe dicho argumento da el mensaje
    }
    return opts;
}

std::vector<int> parse_depths(std::string list) {
    std::vector<int> result;
    std::stringstream stream(list);
    std::string item;
    while (std::getline(stream, item, ',')) {//mientras(toma la entrada, cada numero se vuelve item y se separan por ','
        result.push_back(std::stoi(item)); //stoi--string to integer
    }
    if (result.empty()) throw std::invalid_argument("Lista de profundidades vacia");
    return result;//resultado es un vector de varias profundidades
}

void print_help() {
    std::cout << R"(GP B - C++20, implementacion convencional

  gp_b --test
  gp_b --demo [--data=data/ejemplo.csv]
  gp_b --bench-crossover [--trees=10000] [--depths=7,9,10,12,15]
                          [--variables=2] [--seed=5] [--batch-pairs=0]
  gp_b --bench-gp [--data=dataset.csv] [--population=5000]
                  [--depths=7,9,12] [--generations=100] [--seed=5] [--history=archivo.csv]
                  [--no-fold] [--no-cut] [--no-order] [--no-dup] [--quiet]
  gp_b --eval-file --file=arboles.txt [--data=dataset.csv]
       Lee una expresion por linea e imprime MSE (17 digitos), profundidad,
       nodos y la expresion, separados por tabuladores (para comparar con A y C).
  gp_b --export-trees [--count=100] [--profundidad=5] [--variables=2] [--seed=5] [--full]
       Escribe arboles crecimiento_aleatorio (o crecimiento_completo) sin perdida, uno por linea.

El CSV debe tener cabecera opcional, x1,x2,...,y, y como ultima columna.
El manual no fija el numero de generaciones; se acordo usar 100 (valor por defecto).
--history=archivo.csv: escribe el mejor MSE de cada generacion (profundidad,generation,best_mse,
con 17 digitos), fuera del cronometro. La generacion 0 es la poblacion inicial.
--bench-gp muestra en vivo, por la salida de errores (stderr), el mejor MSE de cada generacion
y el tiempo que lleva; la salida normal (stdout) queda como CSV. El tiempo de imprimir esas
lineas se descuenta del cronometro. --quiet las apaga.
En el benchmark de crossover se mide solo el crossover, no generar padres.
Por defecto los 10000 padres estan en memoria a la vez (protocolo acordado).
--batch-pairs=2500 deja 5000 a la vez si no alcanza la RAM.
--no-fold: no plegar subarboles sin variables. --no-cut: sin corte temprano exacto.
--no-order: evaluar los hijos en orden de creacion (por defecto, primero los de mejores padres).
--no-dup: evaluar tambien los hijos identicos a su padre (por defecto reciben el MSE del padre).
Las cuatro optimizaciones dan el mismo resultado; se pueden apagar si el profesor no las acepta.
)";
}

void run_gp_benchmark(const gp::Dataset& data, const std::vector<int>& depths, const Args& args) {
    std::ofstream history; //iniciamos el archivo donde se guarda el benchmark
    if (!args.history.empty()) {//valida que este vacio
        history.open(args.history);//se abre el archivo
        if (!history) throw std::runtime_error("No se pudo crear: " + args.history);//si no se pudo crear, se imprime el error
        history << "profundidad,generation,best_mse\n" << std::setprecision(17);//sino, va escribiendo en el archivo
    }
    for (int profundidad : depths) {
        gp::GPOptions opts;
        opts.population_size = args.population;
        opts.max_profundidad = profundidad;
        opts.generations = args.generations;
        opts.seed = args.seed;
        opts.fold_Constantes = args.fold_Constantes;
        opts.early_cut = args.early_cut;
        opts.order_by_parent = args.order_by_parent;
        opts.skip_duplicates = args.skip_duplicates;

        using clock = std::chrono::steady_clock;
        clock::time_point start;
        clock::duration paused{};
        if (!args.quiet) {
            opts.on_generation = [&](std::size_t generation, double best) {
                const auto now = clock::now();
                const double so_far = std::chrono::duration<double>(now - start - paused).count();
                char line[160];
                std::snprintf(line, sizeof line, " profundidad %d  gen %3zu/%zu  MSE %.10g  (%.1f s)\n",
                              profundidad, generation, opts.generations, best, so_far);
                std::fputs(line, stderr);
                std::fflush(stderr);
                paused += clock::now() - now;
            };
        }
        start = clock::now();
        auto result = gp::full_gp(data, opts);
        const auto stop = clock::now();
        const double seconds = std::chrono::duration<double>(stop - start - paused).count();
        if (!args.quiet) {
            std::fprintf(stderr, "  prof %d  tiempo de imprimir el avance (descontado): %.3f ms\n",
                         profundidad, std::chrono::duration<double, std::milli>(paused).count());
        }
        std::cout << "profundidad,poblacion,generaciones,segundos transcurridos,mejor fitness(best_mse)\n";
        std::cout << profundidad << "," << opts.population_size << ","<< opts.generations << "," << std::setprecision(9) << seconds << "," << result.best_fitness << std::endl;
        std::cout << "best_expresion\n\"" << result.best->expresion() << "\"\n";
        std::cout.flush();
        if (history) {
            const auto& per_generation = result.best_fitness_per_generation;
            for (std::size_t g = 0; g < per_generation.size(); ++g) {
                history << profundidad << "," << g << "," << per_generation[g] << '\n';
            }
            history.flush();
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        if (args.mode == "--help" || args.mode == "-h") {
            print_help();
        } else if (args.mode == "--test") {
            gp::run_tests();
            std::cout << "OK: todas las pruebas terminaron correctamente.\n";
        } else if (args.mode == "--demo") {
            const gp::Dataset data = gp::Dataset::from_csv(args.data);
            gp::GPOptions options;
            options.population_size = 40;
            options.max_profundidad = 4;
            options.generations = 5;
            options.seed = args.seed;
            options.fold_Constantes = args.fold_Constantes;
            options.early_cut = args.early_cut;
            options.order_by_parent = args.order_by_parent;
            options.skip_duplicates = args.skip_duplicates;
            gp::GPResult result = gp::full_gp(data, options);
            std::cout << "MSE final: " << result.best_fitness << '\n';
            std::cout << "Expresion: " << result.best->expresion() << '\n';
            std::cout << "Mejor MSE por generacion:\n";
            for (std::size_t i = 0; i < result.best_fitness_per_generation.size(); ++i) {
                std::cout << "  Generacion " << i << ": "
                          << result.best_fitness_per_generation[i] << '\n';
            }
        } else if (args.mode == "--bench-crossover") {
            const auto depths = parse_depths(args.depths.empty() ? "7,9,10,12,15" : args.depths);
            std::cout << "profundidad  ||  arboles  ||  resident_trees  ||  crossovers  ||  elapsed_seconds || mean_seconds_per_crossover  ||  mean_Nodos\n";
            for (int profundidad : depths) {
                const auto time = gp::benchmark_crossover(args.trees, profundidad,
                                                            args.variables, args.seed,
                                                            args.batch_pairs);
                std::cout << time.profundidad << "  ||  " << time.trees << "  ||  " << time.resident_trees
                          << "  ||  " << time.crossovers << "  ||  " << std::setprecision(9)
                          << time.seconds << "  ||  " << time.mean_seconds_per_crossover << "  ||  "
                          << std::setprecision(6) << time.mean_Nodos_per_Arbol << std::endl;
            }
        } else if (args.mode == "--eval-file") {
            if (args.file.empty()) throw std::invalid_argument("Falta --file=arboles.txt");
            const gp::Dataset data = gp::Dataset::from_csv(args.data);
            std::ifstream in(args.file);
            if (!in) throw std::runtime_error("No se pudo abrir: " + args.file);
            std::string line;
            std::cout << std::setprecision(17);
            while (std::getline(in, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.find_first_not_of(" \t") == std::string::npos) continue;
                const gp::Arbol Arbol = gp::parse_expresion(line);
                std::cout << gp::fitness(*Arbol, data) << '\t' << gp::Arbol_profundidad(*Arbol) << '\t'
                          << gp::num_Nodo(*Arbol) << '\t' << line << '\n';
            }
        } else if (args.mode == "--export-trees") {
            std::mt19937_64 rng(args.seed);
            for (std::size_t i = 0; i < args.count; ++i) {
                const gp::Arbol Arbol = args.full ? gp::crecimiento_completo(args.profundidad, args.variables, rng)
                                                : gp::crecimiento_aleatorio(args.profundidad, args.variables, rng);
                std::cout << Arbol->expresion(17) << '\n';
            }
        } else if (args.mode == "--bench-gp") {
            const gp::Dataset data = gp::Dataset::from_csv(args.data);
            const auto depths = parse_depths(args.depths.empty() ? "7,9,12" : args.depths);
            run_gp_benchmark(data, depths, args);
        } else {
            throw std::invalid_argument("Modo no reconocido: " + args.mode);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}