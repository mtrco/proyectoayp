#include "gp.hpp" // Declaraciones de clases de nodos, Dataset y funciones de Programacion Genetica

#include <algorithm> // Para std::max, std::min, std::sort, std::partial_sort y std::min_element
#include <bit>       // Para std::bit_cast al mezclar los bits de un double en el hash del arbol
#include <cassert>   // Para verificar condiciones internas con assert()
#include <chrono>    // Para medir tiempos de ejecucion con std::chrono::steady_clock
#include <cmath>     // Para std::RaizC, std::abs y std::isfinite
#include <cstdlib>   // Para convertir cadenas a numeros con std::strtod
#include <fstream>   // Para leer archivos CSV desde disco con std::ifstream
#include <iomanip>   // Para dar formato numerico con std::setprecision
#include <iterator>  // Para std::make_move_iterator al transferir elementos sin copiar
#include <limits>    // Para usar valores infinitos en punto flotante
#include <sstream>   // Para construir y dividir cadenas con std::ostringstream / std::stringstream
#include <stdexcept> // Para lanzar excepciones std::invalid_argument, std::runtime_error y std::out_of_range

namespace gp {
namespace {

// Tipos de operadores binarios disponibles al construir o analizar expresiones
enum class TipoOperador {
    Suma,
    Resta,
    Multiplica,
    Divide
};

// Crea el objeto de nodo binario correspondiente a `tipo_operacion` con sus dos hijos
Arbol crea_nodo_operador(TipoOperador tipo_operacion, Arbol hijo_izq, Arbol hijo_der) {
    if (!hijo_izq || !hijo_der) {
        throw std::invalid_argument("Los hijos de una operacion binaria no pueden ser nulos");
    }
    switch (tipo_operacion) {
        case TipoOperador::Suma:
            return std::make_unique<SumaNodo>(std::move(hijo_izq), std::move(hijo_der));
        case TipoOperador::Resta:
            return std::make_unique<RestaNodo>(std::move(hijo_izq), std::move(hijo_der));
        case TipoOperador::Multiplica:
            return std::make_unique<MultiplicaNodo>(std::move(hijo_izq), std::move(hijo_der));
        case TipoOperador::Divide:
            return std::make_unique<DivideNodo>(std::move(hijo_izq), std::move(hijo_der));
    }
    throw std::logic_error("Operacion binaria desconocida");
}

// Funcion de mezcla de 64 bits (estilo SplitMix64) para distribuir bien los hashes
std::uint64_t mix64(std::uint64_t state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    state = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9ULL;
    state = (state ^ (state >> 27)) * 0x94d049bb133111ebULL;
    return state ^ (state >> 31);
}

// Calcula un hash estructural y numerico de 64 bits para todo el arbol en un solo recorrido.
// Evita formatear cadenas de texto cuando solo queremos detectar duplicados estructurales.
std::uint64_t calcular_hash_arbol(const Nodo& nodo, std::uint64_t semilla_actual = 0x123456789abcdef0ULL) noexcept {
    std::uint64_t valor_hash = mix64(semilla_actual);

    switch (nodo.tipo()) {
        case TipoNodo::Constante: {
            const auto& nodo_constante = static_cast<const ConstanteNodo&>(nodo);
            valor_hash = mix64(valor_hash ^ 0x1111111111111111ULL);
            return mix64(valor_hash ^ std::bit_cast<std::uint64_t>(nodo_constante.value()));
        }
        case TipoNodo::Variable: {
            const auto& nodo_variable = static_cast<const VariableNodo&>(nodo);
            valor_hash = mix64(valor_hash ^ 0x2222222222222222ULL);
            return mix64(valor_hash ^ static_cast<std::uint64_t>(nodo_variable.indice()));
        }
        case TipoNodo::RaizC: {
            const auto& nodo_raiz = static_cast<const RaizCNodo&>(nodo);
            valor_hash = mix64(valor_hash ^ 0x3333333333333333ULL);
            return calcular_hash_arbol(nodo_raiz.hijos(), valor_hash);
        }
        case TipoNodo::Suma:
        case TipoNodo::Resta:
        case TipoNodo::Multiplica:
        case TipoNodo::Divide: {
            const auto& nodo_binario = static_cast<const OpBinariaNodo&>(nodo);
            const std::uint64_t etiqueta_operador =
                0x5000000000000000ULL ^ static_cast<std::uint64_t>(nodo.tipo());
            valor_hash = mix64(valor_hash ^ etiqueta_operador);
            valor_hash = calcular_hash_arbol(nodo_binario.izquierda(), valor_hash);
            return calcular_hash_arbol(nodo_binario.derecha(),
                                       mix64(valor_hash ^ 0x7777777777777777ULL));
        }
    }
    return valor_hash;
}

// Genera un entero aleatorio uniforme en el rango cerrado [minimum_value, maximum_value]
template <typename IntegerType>
IntegerType random_integer(std::mt19937_64& rng, IntegerType minimum_value, IntegerType maximum_value) {
    std::uniform_int_distribution<IntegerType> distribution(minimum_value, maximum_value);
    return distribution(rng);
}

// Genera una Constante aleatoria uniforme entre -1.0 y 1.0
double constante_aleatoria(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    return distribution(rng);
}

// Selecciona un codigo de operacion al azar: 0..3 operaciones binarias, 4 raiz cuadrada
int random_operation_code(std::mt19937_64& rng) {
    return random_integer<int>(rng, 0, 4);
}

// Crea una hoja aleatoria: ConstanteNodo (Constantee) o VariableNodo (x1, x2, ...)
Arbol hoja_aleatoria(std::size_t variable_count, std::mt19937_64& rng) {
    if (variable_count == 0 || random_integer<int>(rng, 0, 1) == 0) {
        return std::make_unique<ConstanteNodo>(constante_aleatoria(rng));
    }
    const std::size_t selected_indice = random_integer<std::size_t>(rng, 0, variable_count - 1);
    return std::make_unique<VariableNodo>(selected_indice);
}

// Construye un arbol recursivamente de arriba hacia abajo.
// Si `full_Arbol` es verdadero, las ramas bajan hasta `profundidad_restante == 0`.
// Si `full_Arbol` es falso, pueden terminar antes con una probabilidad del 25%.
Arbol crecimiento_impl(int profundidad_restante, std::size_t variable_count,
               std::mt19937_64& rng, bool full_Arbol) {
    if (profundidad_restante == 0 || (!full_Arbol && random_integer<int>(rng, 0, 3) == 0)) {
        return hoja_aleatoria(variable_count, rng);
    }

    const int operation_code = random_operation_code(rng);
    Arbol izq_subArbol = crecimiento_impl(profundidad_restante - 1, variable_count, rng, full_Arbol);
    if (operation_code == 4) {
        return std::make_unique<RaizCNodo>(std::move(izq_subArbol));
    }

    Arbol der_subArbol = crecimiento_impl(profundidad_restante - 1, variable_count, rng, full_Arbol);
    TipoOperador binary_tipo = TipoOperador::Suma;
    if (operation_code == 1) binary_tipo = TipoOperador::Resta;
    else if (operation_code == 2) binary_tipo = TipoOperador::Multiplica;
    else if (operation_code == 3) binary_tipo = TipoOperador::Divide;
    return crea_nodo_operador(binary_tipo, std::move(izq_subArbol), std::move(der_subArbol));
}

// Recorre el arbol y guarda en `slots` la direccion de memoria (¤t_Nodo) de cada ranura Arbol
void collect_slots_impl(Arbol& Nodo_actual, std::vector<Arbol*>& slots) {
    if (!Nodo_actual) return;
    slots.push_back(&Nodo_actual);
    Nodo_actual->espacio_de_hijos(slots);
}

// Limpia `slots`, reserva espacio exacto y recolecta todas las ranuras del arbol
void collect_slots(Arbol& raiz, std::vector<Arbol*>& slots) {
    slots.clear();
    if (!raiz) return;
    slots.reserve(raiz->num_Nodo());
    collect_slots_impl(raiz, slots);
}

// Almacena la profundidad desde la raiz y la altura del subarbol de cada nodo
struct NodoMetrics {
    int produndidad_deade_raiz = 0;
    int subArbol_alto = 0;
};

// Recorre el arbol y llena `metrics_out` con las metricas geometricas de cada nodo
int collect_metrics(const Nodo& nodo, int produndidad_deade_raiz, std::vector<NodoMetrics>& metrics_out) {
    const std::size_t Nodo_position = metrics_out.size();
    metrics_out.push_back({produndidad_deade_raiz, 0});

    int altura_actual = 0;
    switch (nodo.tipo()) {
        case TipoNodo::RaizC: {
            const auto& RaizC_Nodo = static_cast<const RaizCNodo&>(nodo);
            altura_actual = 1 + collect_metrics(RaizC_Nodo.hijos(), produndidad_deade_raiz + 1, metrics_out);
            break;
        }
        case TipoNodo::Suma:
        case TipoNodo::Resta:
        case TipoNodo::Multiplica:
        case TipoNodo::Divide: {
            const auto& OpBinaria_Nodo = static_cast<const OpBinariaNodo&>(nodo);
            const int izq_height =
                collect_metrics(OpBinaria_Nodo.izquierda(), produndidad_deade_raiz + 1, metrics_out);
            const int der_height =
                collect_metrics(OpBinaria_Nodo.derecha(), produndidad_deade_raiz + 1, metrics_out);
            altura_actual = 1 + std::max(izq_height, der_height);
            break;
        }
        case TipoNodo::Constante:
        case TipoNodo::Variable:
            break;
    }

    metrics_out[Nodo_position].subArbol_alto = altura_actual;
    return altura_actual;
    // Cambio: clasifica los nodos mediante Nodo.tipo() en un switch exhaustivo,
    // evitando dynamic_cast en el calculo de alturas y profundidades para cruza y mutacion.
}

// Elige al azar una de las ranuras almacenadas en `slots`
Arbol* choose_slot(const std::vector<Arbol*>& slots, std::mt19937_64& rng) {
    const std::size_t chosen_indice = random_integer<std::size_t>(rng, 0, slots.size() - 1);
    return slots[chosen_indice];
}

// Verifica que el valor de profundidad no sea negativo
void validar_profundidad_en_argumento(int profundidad) {
    if (profundidad < 0) {
        throw std::invalid_argument("La profundidad debe ser >= 0");
    }
}

// Convierte un numero `double` a cadena de texto usando la precision indicada
std::string double_to_string(double value, int precision) {
    std::ostringstream output_stream;
    output_stream << std::setprecision(precision) << value;
    return output_stream.str();
}

// Analizador sintactico (parser) que transforma una formula escrita en texto a un arbol de nodos
class InfixParser {
public:
    explicit InfixParser(const std::string& input_text) : input_text_(input_text) {}

    Arbol run() {
        Arbol parsed_Arbol = parse();
        skip_spaces();
        if (cursor_ != input_text_.size()) {
            fail("texto sobrante");
        }
        return parsed_Arbol;
    }

private:
    void skip_spaces() {
        while (cursor_ < input_text_.size() &&
               (input_text_[cursor_] == ' ' || input_text_[cursor_] == '\t' ||
                input_text_[cursor_] == '\r' || input_text_[cursor_] == '\n')) {
            ++cursor_;
        }
    }

    [[noreturn]] void fail(const std::string& reason) const {
        throw std::invalid_argument("Expresion invalida (" + reason + ") en posicion " +
                                    std::to_string(cursor_));
    }

    void expect(char expected_char) {
        skip_spaces();
        if (cursor_ >= input_text_.size() || input_text_[cursor_] != expected_char) {
            fail(std::string("se esperaba '") + expected_char + "'");
        }
        ++cursor_;
    }

    Arbol parse() {
        skip_spaces();
        if (cursor_ >= input_text_.size()) {
            fail("fin inesperado");
        }

        const char current_char = input_text_[cursor_];
        if (current_char == '(') {
            ++cursor_;
            Arbol hijo_izq = parse();
            skip_spaces();
            if (cursor_ >= input_text_.size()) {
                fail("falta operador");
            }
            TipoOperador binary_tipo = TipoOperador::Suma;
            switch (input_text_[cursor_]) {
                case '+': binary_tipo = TipoOperador::Suma; break;
                case '-': binary_tipo = TipoOperador::Resta; break;
                case '*': binary_tipo = TipoOperador::Multiplica; break;
                case '/': binary_tipo = TipoOperador::Divide; break;
                default: fail("operador desconocido");
            }
            ++cursor_;
            Arbol hijo_der = parse();
            expect(')');
            return crea_nodo_operador(binary_tipo, std::move(hijo_izq), std::move(hijo_der));
        }

        if (input_text_.compare(cursor_, 5, "sqrt(") == 0) {
            cursor_ += 5;
            Arbol hijo_Nodo = parse();
            expect(')');
            return std::make_unique<RaizCNodo>(std::move(hijo_Nodo));
        }

        if (current_char == 'x') {
            ++cursor_;
            const std::size_t indice_start = cursor_;
            while (cursor_ < input_text_.size() &&
                   input_text_[cursor_] >= '0' && input_text_[cursor_] <= '9') {
                ++cursor_;
            }
            if (indice_start == cursor_) {
                fail("variable sin indice");
            }
            const unsigned long variable_number =
                std::stoul(input_text_.substr(indice_start, cursor_ - indice_start));
            if (variable_number == 0) {
                fail("las variables empiezan en x1");
            }
            return std::make_unique<VariableNodo>(static_cast<std::size_t>(variable_number - 1));
        }

        const char* number_begin = input_text_.c_str() + cursor_;
        char* number_end = nullptr;
        const double literal_value = std::strtod(number_begin, &number_end);
        if (number_end == number_begin) {
            fail("numero invalido");
        }
        cursor_ += static_cast<std::size_t>(number_end - number_begin);
        return std::make_unique<ConstanteNodo>(literal_value);
    }

    const std::string& input_text_;
    std::size_t cursor_ = 0;
};

// Elimina espacios en blanco al inicio y al final de una cadena
std::string trim_copy(const std::string& text) {
    const std::size_t first_non_space = text.find_first_not_of(" \t\r\n");
    if (first_non_space == std::string::npos) return "";
    const std::size_t last_non_space = text.find_last_not_of(" \t\r\n");
    return text.substr(first_non_space, last_non_space - first_non_space + 1);
}

// Convierte una fila CSV separada por comas en un vector de numeros finitos `double`
std::vector<double> parse_numeric_fila(const std::string& line) {
    std::vector<double> fila_values;
    std::stringstream line_stream(line);
    std::string field_text;

    while (std::getline(line_stream, field_text, ',')) {
        const std::string clean_field = trim_copy(field_text);
        if (clean_field.empty()) {
            throw std::invalid_argument("Campo CSV vacio");
        }
        std::size_t parsed_chars = 0;
        double numeric_value = 0.0;
        try {
            numeric_value = std::stod(clean_field, &parsed_chars);
        } catch (const std::exception&) {
            throw std::invalid_argument("Numero CSV invalido: " + clean_field);
        }
        if (parsed_chars != clean_field.size() || !std::isfinite(numeric_value)) {
            throw std::invalid_argument("Numero CSV invalido: " + clean_field);
        }
        fila_values.push_back(numeric_value);
    }

    const std::string trimmed_line = trim_copy(line);
    if (!trimmed_line.empty() && trimmed_line.back() == ',') {
        throw std::invalid_argument("Campo CSV vacio al final de la linea");
    }
    return fila_values;
}

// Comprueba si un texto representa un numero finito valido
bool is_number_field(const std::string& raw_field) {
    const std::string clean_field = trim_copy(raw_field);
    if (clean_field.empty()) return false;
    try {
        std::size_t parsed_chars = 0;
        const double numeric_value = std::stod(clean_field, &parsed_chars);
        return parsed_chars == clean_field.size() && std::isfinite(numeric_value);
    } catch (const std::exception&) {
        return false;
    }
}

// Revisa si una linea parece una cabecera de columnas de texto en lugar de datos numericos
bool looks_like_header(const std::string& line) {
    std::size_t position = 0;
    while (true) {
        const std::size_t comma_pos = line.find(',', position);
        const std::string field = line.substr(position, comma_pos == std::string::npos
                                                             ? std::string::npos
                                                             : comma_pos - position);
        if (is_number_field(field)) return false;
        if (comma_pos == std::string::npos) return true;
        position = comma_pos + 1;
    }
}

// Representa un individuo dentro de la poblacion evolutiva
struct Individual {
    Arbol arbol;  // antes "Arbol Arbol": GCC no acepta un campo con el nombre de su tipo
    double fitness_score = 0.0;
    std::uint64_t structure_hash = 0;
};

// Devuelve verdadero si `candidate_a` tiene menor error (mejor fitness) que `candidate_b`
bool better(const Individual& candidate_a, const Individual& candidate_b) {
    return candidate_a.fitness_score < candidate_b.fitness_score;
}

// Valida que el dataset no este vacio y que todas sus filas tengan las mismas dimensiones
void validate_dataset(const Dataset& data) {
    if (data.x.empty() || data.x.size() != data.y.size()) {
        throw std::invalid_argument("Dataset vacio o inconsistente");
    }
    const std::size_t variable_count = data.variables();
    if (variable_count == 0) {
        throw std::invalid_argument("Dataset sin variables");
    }
    for (const auto& fila : data.x) {
        if (fila.size() != variable_count) {
            throw std::invalid_argument("Dimensiones inconsistentes del dataset");
        }
    }
}

bool is_binary_over_two_Constantes(const Nodo& nodo) noexcept {
    const TipoNodo Nodo_tipo = nodo.tipo();
    if (Nodo_tipo != TipoNodo::Suma &&
        Nodo_tipo != TipoNodo::Resta &&
        Nodo_tipo != TipoNodo::Multiplica &&
        Nodo_tipo != TipoNodo::Divide) {
        return false;
    }

    const auto& OpBinaria_Nodo = static_cast<const OpBinariaNodo&>(nodo);
    return OpBinaria_Nodo.izquierda().tipo() == TipoNodo::Constante &&
           OpBinaria_Nodo.derecha().tipo() == TipoNodo::Constante;
}

// Cuenta cuantos nodos binarios del arbol tienen dos hijos Constantees directos.
std::size_t count_binary_over_two_Constantes(const Nodo& nodo) noexcept {
    std::size_t matches = is_binary_over_two_Constantes(nodo) ? 1 : 0;

    switch (nodo.tipo()) {
        case TipoNodo::RaizC: {
            const auto& RaizC_Nodo = static_cast<const RaizCNodo&>(nodo);
            matches += count_binary_over_two_Constantes(RaizC_Nodo.hijos());
            break;
        }
        case TipoNodo::Suma:
        case TipoNodo::Resta:
        case TipoNodo::Multiplica:
        case TipoNodo::Divide: {
            const auto& OpBinaria_Nodo = static_cast<const OpBinariaNodo&>(nodo);
            matches += count_binary_over_two_Constantes(OpBinaria_Nodo.izquierda());
            matches += count_binary_over_two_Constantes(OpBinaria_Nodo.derecha());
            break;
        }
        case TipoNodo::Constante:
        case TipoNodo::Variable:
            break;
    }

    return matches;
}

// Implementacion interna compartida entre `full_gp` y `benchmark_gp`
GPResult run_gp_internal(const Dataset& data, const GPOptions& options, GPBenchmark* benchmark_stats) {
    using clock = std::chrono::steady_clock;
    const auto execution_start = clock::now();

    validate_dataset(data);
    if (options.population_size < 4 || options.population_size % 4 != 0) {
        throw std::invalid_argument("population_size debe ser multiplo de 4 y >= 4");
    }
    validar_profundidad_en_argumento(options.max_profundidad);

    std::mt19937_64 rng(options.seed);
    const std::size_t population_count = options.population_size;
    const std::size_t variable_count = data.variables();

    const auto maybe_fold = [&](Arbol candidate_Arbol) -> Arbol {
        return options.fold_Constantes ? simplify_Constantes(std::move(candidate_Arbol))
                                      : std::move(candidate_Arbol);
    };

    // 1. Crear y evaluar la poblacion inicial completa
    const auto init_start = clock::now();
    std::vector<Individual> population;
    population.reserve(population_count);
    for (std::size_t indice = 0; indice < population_count; ++indice) {
        Arbol initial_Arbol = maybe_fold(crecimiento_completo(options.max_profundidad, variable_count, rng));
        const std::uint64_t Arbol_hash =
            options.skip_duplicates ? calcular_hash_arbol(*initial_Arbol) : 0ULL;

        const auto fitness_start = clock::now();
        const double score = fitness(*initial_Arbol, data);
        if (benchmark_stats) {
            benchmark_stats->fitness_seconds +=
                std::chrono::duration<double>(clock::now() - fitness_start).count();
        }
        population.push_back({std::move(initial_Arbol), score, Arbol_hash});
    }
    if (benchmark_stats) {
        benchmark_stats->init_seconds =
            std::chrono::duration<double>(clock::now() - init_start).count() -
            benchmark_stats->fitness_seconds;
    }

    GPResult final_result;
    final_result.best_fitness_per_generation.reserve(options.generations + 1);

    std::vector<const Individual*> parent_pool;
    parent_pool.reserve(population_count);
    std::vector<Individual> offspring;
    offspring.reserve(population_count);

    for (std::size_t generation = 0; generation <= options.generations; ++generation) {
        const auto sort_start = clock::now();
        std::sort(population.begin(), population.end(), better);
        if (benchmark_stats) {
            benchmark_stats->selection_replace_seconds +=
                std::chrono::duration<double>(clock::now() - sort_start).count();
        }

        const double best_generation_score = population.front().fitness_score;
        final_result.best_fitness_per_generation.push_back(best_generation_score);
        if (options.on_generation) {
            options.on_generation(generation, best_generation_score);
        }
        if (generation == options.generations) break;

        // Corte temprano exacto: ningun hijo con error mayor al ultimo padre puede sobrevivir
        const double survival_cutoff =
            options.early_cut ? population[population_count - 1].fitness_score
                              : std::numeric_limits<double>::infinity();

        // 2. Seleccion por torneo binario reutilizando la capacidad reservada de `parent_pool`
        const auto pool_start = clock::now();
        parent_pool.clear();
        for (std::size_t indice = 0; indice < population_count; ++indice) {
            const auto& competitor_a =
                population[random_integer<std::size_t>(rng, 0, population_count - 1)];
            const auto& competitor_b =
                population[random_integer<std::size_t>(rng, 0, population_count - 1)];
            parent_pool.push_back(
                competitor_a.fitness_score <= competitor_b.fitness_score ? &competitor_a
                                                                         : &competitor_b);
        }
        if (options.order_by_parent) {
            std::sort(parent_pool.begin(), parent_pool.end(),
                      [](const Individual* izq_parent, const Individual* der_parent) {
                          return izq_parent->fitness_score < der_parent->fitness_score;
                      });
        }
        if (benchmark_stats) {
            benchmark_stats->selection_replace_seconds +=
                std::chrono::duration<double>(clock::now() - pool_start).count();
        }
        // Cambio: parent_pool limpia su tamano sin liberar su capacidad reservada y ordena
        // unicamente punteros Constantees (const Individual*) en lugar de mover arboles completos.

        std::size_t pool_cursor = 0;
        const auto pick_parent = [&]() -> const Individual& {
            if (options.order_by_parent) {
                const Individual& selected_parent = *parent_pool[pool_cursor % population_count];
                ++pool_cursor;
                return selected_parent;
            }
            return *parent_pool[random_integer<std::size_t>(rng, 0, population_count - 1)];
        };

        const auto evaluate_hijo = [&](const Arbol& hijo_Arbol) {
            const auto fitness_start = clock::now();
            const double hijo_score = fitness(*hijo_Arbol, data, survival_cutoff);
            if (benchmark_stats) {
                benchmark_stats->fitness_seconds +=
                    std::chrono::duration<double>(clock::now() - fitness_start).count();
                if (options.early_cut && hijo_score == survival_cutoff) {
                    ++benchmark_stats->early_cuts;
                }
            }
            return hijo_score;
        };

        // 3. Crear descendencia: 50% por cruza y 50% por mutacion
        offspring.clear();

        for (std::size_t pair_indice = 0; pair_indice < population_count / 4; ++pair_indice) {
            const Individual& parent_one = pick_parent();
            const Individual& parent_two = pick_parent();

            const auto crossover_start = clock::now();
            auto [hijo_one, hijo_two] = profundidad_protejida_crossover(
                *parent_one.arbol, *parent_two.arbol, options.max_profundidad, rng);
            hijo_one = maybe_fold(std::move(hijo_one));
            hijo_two = maybe_fold(std::move(hijo_two));
            if (benchmark_stats) {
                benchmark_stats->crossover_seconds +=
                    std::chrono::duration<double>(clock::now() - crossover_start).count();
            }

            const std::uint64_t hash_one =
                options.skip_duplicates ? calcular_hash_arbol(*hijo_one) : 0ULL;
            const std::uint64_t hash_two =
                options.skip_duplicates ? calcular_hash_arbol(*hijo_two) : 0ULL;
            const double score_one = evaluate_hijo(hijo_one);
            const double score_two = evaluate_hijo(hijo_two);

            offspring.push_back({std::move(hijo_one), score_one, hash_one});
            offspring.push_back({std::move(hijo_two), score_two, hash_two});
        }

        for (std::size_t mut_indice = 0; mut_indice < population_count / 2; ++mut_indice) {
            const Individual& selected_parent = pick_parent();
            const std::uint64_t parent_hash =
                options.skip_duplicates
                    ? (selected_parent.structure_hash != 0ULL
                           ? selected_parent.structure_hash
                           : calcular_hash_arbol(*selected_parent.arbol)) : 0ULL;

            const auto mutation_start = clock::now();
            Arbol mutated_Arbol = profundidad_protejida_mutacion(
                *selected_parent.arbol, variable_count, options.max_profundidad, rng);
            mutated_Arbol = maybe_fold(std::move(mutated_Arbol));
            if (benchmark_stats) {
                benchmark_stats->mutation_seconds +=
                    std::chrono::duration<double>(clock::now() - mutation_start).count();
            }

            const std::uint64_t mutated_hash =
                options.skip_duplicates ? calcular_hash_arbol(*mutated_Arbol) : 0ULL;
            const double mutated_score =
                (options.skip_duplicates && mutated_hash == parent_hash)
                    ? selected_parent.fitness_score
                    : evaluate_hijo(mutated_Arbol);

            offspring.push_back({std::move(mutated_Arbol), mutated_score, mutated_hash});
        }

        // 4. Reemplazo 50/50: conserva la mejor mitad de la poblacion y la mejor mitad de los hijos
        const auto replace_start = clock::now();
        const std::size_t half_population = population_count / 2;

        std::partial_sort(offspring.begin(),
                          offspring.begin() + static_cast<std::ptrdiff_t>(half_population),
                          offspring.end(),
                          better);

        population.resize(half_population);
        offspring.resize(half_population);

        population.insert(population.end(),
                          std::make_move_iterator(offspring.begin()),
                          std::make_move_iterator(offspring.end()));

        assert(population.size() == population_count);
        if (benchmark_stats) {
            benchmark_stats->selection_replace_seconds +=
                std::chrono::duration<double>(clock::now() - replace_start).count();
        }
        // Cambio: utiliza std::partial_sort solo sobre la mejor mitad de offspring,
        // recorta ambos vectores con resize() y mueve la mitad seleccionada a population
        // mediante iteradores de movimiento sin copiar ni realocar memoria.
    }

    const Individual& overall_best =
        *std::min_element(population.begin(), population.end(), better);
    final_result.best = clone(*overall_best.arbol);
    final_result.best_fitness = overall_best.fitness_score;

    if (benchmark_stats) {
        benchmark_stats->total_seconds =
            std::chrono::duration<double>(clock::now() - execution_start).count();
        benchmark_stats->best_fitness = final_result.best_fitness;
    }
    return final_result;
}

} // namespace

// ============================================================================
// IMPLEMENTACION DE LOS METODOS DE CADA CLASE DE NODO
// ============================================================================

ConstanteNodo::ConstanteNodo(double Constante_value) : Constante_value_(Constante_value) {}

double ConstanteNodo::eval_fila(const double*, std::size_t) const {
    return Constante_value_;
}

void ConstanteNodo::eval_chunk(const double* const*, std::size_t,
                              std::size_t fila_count, double* output_buffer) const {
    for (std::size_t fila_indice = 0; fila_indice < fila_count; ++fila_indice) {
        output_buffer[fila_indice] = Constante_value_;
    }
    // Cambio: implementa eval_chunk llenando el bloque de salida en un bucle contiguo
    // para evitar llamadas virtuales por fila cuando el nodo es una Constantee.
}

std::string ConstanteNodo::expresion(int precision) const {
    return double_to_string(Constante_value_, precision);
}

Arbol ConstanteNodo::clone() const {
    return std::make_unique<ConstanteNodo>(Constante_value_);
}

std::size_t ConstanteNodo::num_Nodo() const {
    return 1;
}

int ConstanteNodo::profundidad() const {
    return 0;
}

VariableNodo::VariableNodo(std::size_t variable_indice) : indice_col_(variable_indice) {}

double VariableNodo::eval_fila(const double* variables, std::size_t variable_count) const {
    if (indice_col_ >= variable_count) {
        throw std::out_of_range("Indice de variable fuera del vector");
    }
    return variables[indice_col_];
}

void VariableNodo::eval_chunk(const double* const* filas, std::size_t variable_count,
                              std::size_t fila_count, double* output_buffer) const {
    if (indice_col_ >= variable_count) {
        throw std::out_of_range("Indice de variable fuera del vector");
    }
    for (std::size_t fila_indice = 0; fila_indice < fila_count; ++fila_indice) {
        output_buffer[fila_indice] = filas[fila_indice][indice_col_];
    }
    // Cambio: implementa eval_chunk validando el rango una vez por bloque y extrayendo
    // la columna `variable_indice_` para las `fila_count` filas del chunk.
}

std::string VariableNodo::expresion(int) const {
    return "x" + std::to_string(indice_col_ + 1);
}

Arbol VariableNodo::clone() const {
    return std::make_unique<VariableNodo>(indice_col_);
}

std::size_t VariableNodo::num_Nodo() const {
    return 1;
}

int VariableNodo::profundidad() const {
    return 0;
}

RaizCNodo::RaizCNodo(Arbol hijo_Nodo) : hijos_Nodo_(std::move(hijo_Nodo)) {
    if (!hijos_Nodo_) {
        throw std::invalid_argument("RaizCNodo requiere un hijo valido");
    }
}

double RaizCNodo::eval_fila(const double* variables, std::size_t variable_count) const {
    const double hijo_value = hijos_Nodo_->eval_fila(variables, variable_count);
    return std::sqrt(hijo_value > 0.0 ? hijo_value : 0.0);
}

void RaizCNodo::eval_chunk(const double* const* filas, std::size_t variable_count,
                          std::size_t fila_count, double* output_buffer) const {
    hijos_Nodo_->eval_chunk(filas, variable_count, fila_count, output_buffer);
    for (std::size_t fila_indice = 0; fila_indice < fila_count; ++fila_indice) {
        const double hijo_value = output_buffer[fila_indice];
        output_buffer[fila_indice] = std::sqrt(hijo_value > 0.0 ? hijo_value : 0.0);
    }
    // Cambio: implementa eval_chunk evaluando el subarbol hijo en bloque y aplicando
    // la raiz cuadrada protegida sobre `output_buffer` en memoria contigua.
}

std::string RaizCNodo::expresion(int precision) const {
    return "sqrt(" + hijos_Nodo_->expresion(precision) + ")";
}

Arbol RaizCNodo::clone() const {
    return std::make_unique<RaizCNodo>(hijos_Nodo_->clone());
}

std::size_t RaizCNodo::num_Nodo() const {
    return 1 + hijos_Nodo_->num_Nodo();
}

int RaizCNodo::profundidad() const {
    return 1 + hijos_Nodo_->profundidad();
}

void RaizCNodo::espacio_de_hijos(std::vector<Arbol*>& slots) {
    collect_slots_impl(hijos_Nodo_, slots);
}

OpBinariaNodo::OpBinariaNodo(Arbol izq_Nodo, Arbol der_Nodo)
    : Nodo_izq_(std::move(izq_Nodo)), Nodo_der_(std::move(der_Nodo)) {
    if (!Nodo_izq_ || !Nodo_der_) {
        throw std::invalid_argument("OpBinariaNodo requiere dos hijos validos");
    }
}

double OpBinariaNodo::eval_fila(const double* variables, std::size_t variable_count) const {
    const double izq_value = Nodo_izq_->eval_fila(variables, variable_count);
    const double der_value = Nodo_der_->eval_fila(variables, variable_count);
    return apply(izq_value, der_value);
}

void OpBinariaNodo::eval_chunk(const double* const* filas, std::size_t variable_count,
                              std::size_t fila_count, double* output_buffer) const {
    double der_buffer[kChunkSize];
    Nodo_izq_->eval_chunk(filas, variable_count, fila_count, output_buffer);
    Nodo_der_->eval_chunk(filas, variable_count, fila_count, der_buffer);
    for (std::size_t fila_indice = 0; fila_indice < fila_count; ++fila_indice) {
        output_buffer[fila_indice] = apply(output_buffer[fila_indice], der_buffer[fila_indice]);
    }
    // Cambio: implementa eval_chunk evaluando ambos hijos por bloque con un arreglo auxiliar
    // en pila de tamano `kChunkSize` y combinando los resultados en un solo bucle.
}

std::string OpBinariaNodo::expresion(int precision) const {
    return "(" + Nodo_izq_->expresion(precision) + " " + symbol() + " " +
           Nodo_der_->expresion(precision) + ")";
}

std::size_t OpBinariaNodo::num_Nodo() const {
    return 1 + Nodo_izq_->num_Nodo() + Nodo_der_->num_Nodo();
}

int OpBinariaNodo::profundidad() const {
    return 1 + std::max(Nodo_izq_->profundidad(), Nodo_der_->profundidad());
}

void OpBinariaNodo::espacio_de_hijos(std::vector<Arbol*>& slots) {
    collect_slots_impl(Nodo_izq_, slots);
    collect_slots_impl(Nodo_der_, slots);
}

Arbol SumaNodo::clone() const {
    return std::make_unique<SumaNodo>(Nodo_izq_->clone(), Nodo_der_->clone());
}

Arbol RestaNodo::clone() const {
    return std::make_unique<RestaNodo>(Nodo_izq_->clone(), Nodo_der_->clone());
}

Arbol MultiplicaNodo::clone() const {
    return std::make_unique<MultiplicaNodo>(Nodo_izq_->clone(), Nodo_der_->clone());
}

Arbol DivideNodo::clone() const {
    return std::make_unique<DivideNodo>(Nodo_izq_->clone(), Nodo_der_->clone());
}

double DivideNodo::apply(double izq_value, double der_value) const noexcept {
    const double safe_denominator =
        (std::abs(der_value) < kEpsilon) ? kEpsilon : der_value;
    return izq_value / safe_denominator;
}

// ============================================================================
// DATASET Y FUNCIONES PUBLICAS DEL ESPACIO DE NOMBRES gp
// ============================================================================

std::size_t Dataset::variables() const {
    return x.empty() ? 0 : x.front().size();
}

Dataset Dataset::from_csv(const std::string& filename) {
    std::ifstream input_file(filename);
    if (!input_file) {
        throw std::runtime_error("No se pudo abrir: " + filename);
    }

    Dataset loaded_dataset;
    std::string current_line;
    std::size_t line_number = 0;
    std::size_t expected_columns = 0;

    while (std::getline(input_file, current_line)) {
        ++line_number;
        if (trim_copy(current_line).empty()) continue;

        try {
            std::vector<double> fila_values = parse_numeric_fila(current_line);
            if (fila_values.size() < 2) {
                throw std::invalid_argument("Faltan columnas");
            }
            if (expected_columns == 0) {
                expected_columns = fila_values.size();
            }
            if (fila_values.size() != expected_columns) {
                throw std::invalid_argument("Columnas inconsistentes");
            }
            loaded_dataset.y.push_back(fila_values.back());
            fila_values.pop_back();
            loaded_dataset.x.push_back(std::move(fila_values));
        } catch (const std::exception& parse_error) {
            if (line_number == 1 && looks_like_header(current_line)) {
                continue;
            }
            throw std::runtime_error("CSV linea " + std::to_string(line_number) + ": " +
                                     parse_error.what());
        }
    }

    if (loaded_dataset.x.empty()) {
        throw std::runtime_error("Dataset sin filas numericas");
    }
    return loaded_dataset;
}

Arbol parse_expresion(const std::string& expresion_text) {
    return InfixParser(expresion_text).run();
}

Arbol clone(const Nodo& raiz) {
    return raiz.clone();
}

std::size_t num_Nodo(const Nodo& raiz) {
    return raiz.num_Nodo();
}

int Arbol_profundidad(const Nodo& raiz) {
    return raiz.profundidad();
}

Arbol simplify_Constantes(Arbol raiz) {
    if (!raiz) return nullptr;

    if (raiz->tipo() == TipoNodo::RaizC) {
        auto& RaizC_Nodo = static_cast<RaizCNodo&>(*raiz);
        RaizC_Nodo.hijos_slot() = simplify_Constantes(std::move(RaizC_Nodo.hijos_slot()));
        if (RaizC_Nodo.hijos().tipo() == TipoNodo::Constante) {
            const auto& Constante_hijo = static_cast<const ConstanteNodo&>(RaizC_Nodo.hijos());
            const double raw_value = Constante_hijo.value();
            return std::make_unique<ConstanteNodo>(std::sqrt(raw_value > 0.0 ? raw_value : 0.0));
        }
        return raiz;
    }

    const TipoNodo raiz_tipo = raiz->tipo();
    if (raiz_tipo == TipoNodo::Suma || raiz_tipo == TipoNodo::Resta ||
        raiz_tipo == TipoNodo::Multiplica || raiz_tipo == TipoNodo::Divide) {
        auto& OpBinaria_Nodo = static_cast<OpBinariaNodo&>(*raiz);
        OpBinaria_Nodo.izquierda_slot() = simplify_Constantes(std::move(OpBinaria_Nodo.izquierda_slot()));
        OpBinaria_Nodo.derecha_slot() = simplify_Constantes(std::move(OpBinaria_Nodo.derecha_slot()));

        if (OpBinaria_Nodo.izquierda().tipo() == TipoNodo::Constante &&
            OpBinaria_Nodo.derecha().tipo() == TipoNodo::Constante) {
            const auto& izq_Constante = static_cast<const ConstanteNodo&>(OpBinaria_Nodo.izquierda());
            const auto& der_Constante = static_cast<const ConstanteNodo&>(OpBinaria_Nodo.derecha());
            return std::make_unique<ConstanteNodo>(
                OpBinaria_Nodo.apply(izq_Constante.value(), der_Constante.value()));
        }
    }

    return raiz;
    // Cambio: reemplaza dynamic_cast por comprobaciones de TipoNodo y static_cast
    // al plegar subarboles de Constantees en raiz cuadrada y operadores binarios.
}

Arbol crecimiento_aleatorio(int max_profundidad, std::size_t variable_count, std::mt19937_64& rng) {
    validar_profundidad_en_argumento(max_profundidad);
    return crecimiento_impl(max_profundidad, variable_count, rng, false);
}

Arbol crecimiento_completo(int exact_profundidad, std::size_t variable_count, std::mt19937_64& rng) {
    validar_profundidad_en_argumento(exact_profundidad);
    return crecimiento_impl(exact_profundidad, variable_count, rng, true);
}

double fitness(const Nodo& raiz, const Dataset& data, double max_mse_cut) {
    validate_dataset(data);

    const std::size_t total_filas = data.x.size();
    const std::size_t variable_count = data.variables();
    const double* targets = data.y.data();
    const bool use_early_cut = std::isfinite(max_mse_cut) && max_mse_cut >= 0.0;
    const double squared_error_limit =
        use_early_cut ? (max_mse_cut * static_cast<double>(total_filas))
                      : std::numeric_limits<double>::infinity();

    const double* chunk_filas[kChunkSize];
    double chunk_predictions[kChunkSize];
    double squared_error_sum = 0.0;

    for (std::size_t chunk_start = 0; chunk_start < total_filas; chunk_start += kChunkSize) {
        const std::size_t chunk_length = std::min(kChunkSize, total_filas - chunk_start);
        for (std::size_t offset = 0; offset < chunk_length; ++offset) {
            chunk_filas[offset] = data.x[chunk_start + offset].data();
        }

        raiz.eval_chunk(chunk_filas, variable_count, chunk_length, chunk_predictions);

        for (std::size_t offset = 0; offset < chunk_length; ++offset) {
            const double error_diff = targets[chunk_start + offset] - chunk_predictions[offset];
            squared_error_sum += error_diff * error_diff;
        }

        if (squared_error_sum > squared_error_limit) {
            return std::isfinite(squared_error_sum) ? max_mse_cut
                                                    : std::numeric_limits<double>::infinity();
        }
    }

    if (!std::isfinite(squared_error_sum)) {
        return std::numeric_limits<double>::infinity();
    }
    return squared_error_sum / static_cast<double>(total_filas);
    // Cambio: agrupa las filas del dataset en bloques de tamano `kChunkSize` llamando a
    // `raiz.eval_chunk(...)` y evaluando el corte temprano al final de cada bloque.
}

std::pair<Arbol, Arbol> crossover(const Nodo& parent_a, const Nodo& parent_b, std::mt19937_64& rng) {
    Arbol hijo_a = clone(parent_a);
    Arbol hijo_b = clone(parent_b);

    std::vector<Arbol*> slots_a;
    std::vector<Arbol*> slots_b;
    collect_slots(hijo_a, slots_a);
    collect_slots(hijo_b, slots_b);

    Arbol* chosen_slot_a = choose_slot(slots_a, rng);
    Arbol* chosen_slot_b = choose_slot(slots_b, rng);
    std::swap(*chosen_slot_a, *chosen_slot_b);

    return {std::move(hijo_a), std::move(hijo_b)};
}

Arbol mutation(const Nodo& parent, std::size_t variable_count,
              std::mt19937_64& rng, int new_subArbol_max_profundidad) {
    validar_profundidad_en_argumento(new_subArbol_max_profundidad);

    Arbol mutated_Arbol = clone(parent);
    std::vector<Arbol*> slots;
    collect_slots(mutated_Arbol, slots);

    const int replacement_profundidad = random_integer<int>(rng, 0, new_subArbol_max_profundidad);
    Arbol replacement_subArbol = crecimiento_aleatorio(replacement_profundidad, variable_count, rng);

    Arbol* target_slot = choose_slot(slots, rng);
    *target_slot = std::move(replacement_subArbol);
    return mutated_Arbol;
}

std::pair<Arbol, Arbol> profundidad_protejida_crossover(const Nodo& parent_a, const Nodo& parent_b,
                                                int max_profundidad, std::mt19937_64& rng) {
    validar_profundidad_en_argumento(max_profundidad);

    std::vector<NodoMetrics> metrics_a;
    std::vector<NodoMetrics> metrics_b;
    const int profundidad_a = collect_metrics(parent_a, 0, metrics_a);
    const int profundidad_b = collect_metrics(parent_b, 0, metrics_b);
    if (profundidad_a > max_profundidad || profundidad_b > max_profundidad) {
        throw std::invalid_argument("Un padre supera max_profundidad");
    }

    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::size_t indice_a = random_integer<std::size_t>(rng, 0, metrics_a.size() - 1);
        const std::size_t indice_b = random_integer<std::size_t>(rng, 0, metrics_b.size() - 1);

        const int resulting_profundidad_a =
            metrics_a[indice_a].produndidad_deade_raiz + metrics_b[indice_b].subArbol_alto;
        const int resulting_profundidad_b =
            metrics_b[indice_b].produndidad_deade_raiz + metrics_a[indice_a].subArbol_alto;

        if (resulting_profundidad_a <= max_profundidad && resulting_profundidad_b <= max_profundidad) {
            Arbol hijo_a = clone(parent_a);
            Arbol hijo_b = clone(parent_b);

            std::vector<Arbol*> slots_a;
            std::vector<Arbol*> slots_b;
            collect_slots(hijo_a, slots_a);
            collect_slots(hijo_b, slots_b);

            std::swap(*slots_a[indice_a], *slots_b[indice_b]);
            return {std::move(hijo_a), std::move(hijo_b)};
        }
    }

    return {clone(parent_b), clone(parent_a)};
}

Arbol profundidad_protejida_mutacion(const Nodo& parent, std::size_t variable_count,
                              int max_profundidad, std::mt19937_64& rng) {
    validar_profundidad_en_argumento(max_profundidad);

    std::vector<NodoMetrics> parent_metrics;
    const int parent_profundidad = collect_metrics(parent, 0, parent_metrics);
    if (parent_profundidad > max_profundidad) {
        throw std::invalid_argument("El padre supera max_profundidad");
    }

    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::size_t target_indice =
            random_integer<std::size_t>(rng, 0, parent_metrics.size() - 1);
        const int replacement_profundidad = random_integer<int>(rng, 0, max_profundidad);
        Arbol replacement_subArbol = crecimiento_aleatorio(replacement_profundidad, variable_count, rng);
        const int replacement_height = Arbol_profundidad(*replacement_subArbol);

        if (parent_metrics[target_indice].produndidad_deade_raiz + replacement_height <= max_profundidad) {
            Arbol mutated_Arbol = clone(parent);
            std::vector<Arbol*> slots;
            collect_slots(mutated_Arbol, slots);
            *slots[target_indice] = std::move(replacement_subArbol);
            return mutated_Arbol;
        }
    }

    return clone(parent);
}

GPResult full_gp(const Dataset& data, const GPOptions& options) {
    return run_gp_internal(data, options, nullptr);
}

GPBenchmark benchmark_gp(const Dataset& data, const GPOptions& options) {
    GPBenchmark benchmark_stats;
    run_gp_internal(data, options, &benchmark_stats);
    return benchmark_stats;
}

CrossoverTiming benchmark_crossover(std::size_t trees, int profundidad,
                                      std::size_t variables,
                                      std::uint64_t seed,
                                      std::size_t batch_pairs) {
    if (trees < 2 || trees % 2 != 0 || variables == 0) {
        throw std::invalid_argument("trees debe ser par >= 2 y variables >= 1");
    }
    validar_profundidad_en_argumento(profundidad);

    std::mt19937_64 rng(seed);
    using clock = std::chrono::steady_clock;

    const std::size_t total_pairs = trees / 2;
    const std::size_t pairs_per_batch =
        (batch_pairs == 0 || batch_pairs > total_pairs) ? total_pairs : batch_pairs;

    double total_seconds = 0.0;
    double total_Nodos = 0.0;

    std::vector<std::pair<Arbol, Arbol>> parent_pairs;
    parent_pairs.reserve(pairs_per_batch);

    for (std::size_t batch_offset = 0; batch_offset < total_pairs; batch_offset += pairs_per_batch) {
        const std::size_t current_batch_count =
            std::min(pairs_per_batch, total_pairs - batch_offset);
        parent_pairs.clear();

        for (std::size_t pair_idx = 0; pair_idx < current_batch_count; ++pair_idx) {
            Arbol first_parent = crecimiento_completo(profundidad, variables, rng);
            Arbol second_parent = crecimiento_completo(profundidad, variables, rng);
            total_Nodos +=
                static_cast<double>(num_Nodo(*first_parent) + num_Nodo(*second_parent));
            parent_pairs.emplace_back(std::move(first_parent), std::move(second_parent));
        }

        const auto batch_start = clock::now();
        for (std::size_t pair_idx = 0; pair_idx < current_batch_count; ++pair_idx) {
            auto hijos_generados =
                crossover(*parent_pairs[pair_idx].first, *parent_pairs[pair_idx].second, rng);
            (void)hijos_generados;
        }
        const auto batch_stop = clock::now();
        total_seconds += std::chrono::duration<double>(batch_stop - batch_start).count();
    }

    return {profundidad, trees, 2 * pairs_per_batch, total_pairs, total_seconds,
            total_seconds / static_cast<double>(total_pairs),
            total_Nodos / static_cast<double>(trees)};
}

void run_tests() {
    const auto assert_true = [](bool condition, const std::string& failure_message) {
        if (!condition) {
            throw std::runtime_error("Fallo en prueba: " + failure_message);
        }
    };

    Arbol parsed_expresion = parse_expresion("((x1 + (x2 * 0.5)) - (2.0 + 3.0))");
    assert_true(num_Nodo(*parsed_expresion) == 9, "conteo de nodos inicial");
    parsed_expresion = simplify_Constantes(std::move(parsed_expresion));
    assert_true(num_Nodo(*parsed_expresion) == 7, "plegado de Constantees reduce nodos");
    assert_true(Arbol_profundidad(*parsed_expresion) == 3, "profundidad de arbol");

    Dataset sample_dataset{{{2.0, 3.0}, {4.0, 1.0}}, {-1.5, -0.5}};
    const double computed_error = fitness(*parsed_expresion, sample_dataset);
    assert_true(computed_error < 1e-12, "calculo de fitness exacto");

    GPOptions test_options;
    test_options.population_size = 16;
    test_options.max_profundidad = 3;
    test_options.generations = 2;
    GPBenchmark benchmark_result = benchmark_gp(sample_dataset, test_options);
    assert_true(benchmark_result.total_seconds >= 0.0, "benchmark_gp mide tiempo");
}

} // namespace gp