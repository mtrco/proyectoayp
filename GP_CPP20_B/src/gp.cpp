#include "gp.hpp" // Declaraciones de clases de nodos, Dataset y funciones de Programacion Genetica

#include <algorithm> // Para std::max, std::min, std::sort y std::min_element
#include <bit>       // Para std::bit_cast al mezclar los bits de un double en el hash del arbol
#include <cassert>   // Para verificar condiciones internas con assert()
#include <chrono>    // Para medir tiempos de ejecucion con std::chrono::steady_clock
#include <cmath>     // Para std::sqrt, std::abs y std::isfinite
#include <cstdlib>   // Para convertir cadenas a numeros con std::strtod
#include <fstream>   // Para leer archivos CSV desde disco con std::ifstream
#include <iomanip>   // Para dar formato numerico con std::setprecision
#include <limits>    // Para usar valores infinitos en punto flotante
#include <sstream>   // Para construir y dividir cadenas con std::ostringstream / std::stringstream
#include <stdexcept> // Para lanzar excepciones std::invalid_argument, std::runtime_error y std::out_of_range

namespace gp {
namespace {

// Tipos de operadores binarios disponibles al construir o analizar expresiones
enum class BinaryKind {
    Add,
    Subtract,
    Multiply,
    Divide
};

// Crea el objeto de nodo binario correspondiente a `operation_kind` con sus dos hijos
Tree make_binary_node(BinaryKind operation_kind, Tree left_child, Tree right_child) {
    if (!left_child || !right_child) {
        throw std::invalid_argument("Los hijos de una operacion binaria no pueden ser nulos");
    }
    switch (operation_kind) {
        case BinaryKind::Add:
            return std::make_unique<AddNode>(std::move(left_child), std::move(right_child));
        case BinaryKind::Subtract:
            return std::make_unique<SubtractNode>(std::move(left_child), std::move(right_child));
        case BinaryKind::Multiply:
            return std::make_unique<MultiplyNode>(std::move(left_child), std::move(right_child));
        case BinaryKind::Divide:
            return std::make_unique<DivideNode>(std::move(left_child), std::move(right_child));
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
// Evita formatear cadenas de texto cuando solo queremos saber si dos arboles son iguales.
std::uint64_t compute_tree_hash(const Node& node,
                                std::uint64_t current_seed = 0x123456789abcdef0ULL) noexcept {
    std::uint64_t hash_value = mix64(current_seed);

    if (const auto* constant_node = dynamic_cast<const ConstantNode*>(&node)) {
        hash_value = mix64(hash_value ^ 0x1111111111111111ULL);
        return mix64(hash_value ^ std::bit_cast<std::uint64_t>(constant_node->value()));
    }
    if (const auto* variable_node = dynamic_cast<const VariableNode*>(&node)) {
        hash_value = mix64(hash_value ^ 0x2222222222222222ULL);
        return mix64(hash_value ^ static_cast<std::uint64_t>(variable_node->index()));
    }
    if (const auto* sqrt_node = dynamic_cast<const SqrtNode*>(&node)) {
        hash_value = mix64(hash_value ^ 0x3333333333333333ULL);
        return compute_tree_hash(sqrt_node->child(), hash_value);
    }
    if (const auto* binary_node = dynamic_cast<const BinaryOpNode*>(&node)) {
        std::uint64_t operator_tag = 0x4444444444444444ULL;
        if (dynamic_cast<const AddNode*>(binary_node)) operator_tag = 0x5151515151515151ULL;
        else if (dynamic_cast<const SubtractNode*>(binary_node)) operator_tag = 0x5252525252525252ULL;
        else if (dynamic_cast<const MultiplyNode*>(binary_node)) operator_tag = 0x5353535353535353ULL;
        else if (dynamic_cast<const DivideNode*>(binary_node)) operator_tag = 0x5454545454545454ULL;

        hash_value = mix64(hash_value ^ operator_tag);
        hash_value = compute_tree_hash(binary_node->left(), hash_value);
        return compute_tree_hash(binary_node->right(), mix64(hash_value ^ 0x7777777777777777ULL));
    }
    return hash_value;
}

// Genera un entero aleatorio uniforme en el rango cerrado [minimum_value, maximum_value]
template <typename IntegerType>
IntegerType random_integer(std::mt19937_64& rng, IntegerType minimum_value, IntegerType maximum_value) {
    std::uniform_int_distribution<IntegerType> distribution(minimum_value, maximum_value);
    return distribution(rng);
}

// Genera una constante aleatoria uniforme entre -1.0 y 1.0
double random_constant(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    return distribution(rng);
}

// Selecciona un codigo de operacion al azar: 0..3 operaciones binarias, 4 raiz cuadrada
int random_operation_code(std::mt19937_64& rng) {
    return random_integer<int>(rng, 0, 4);
}

// Crea una hoja aleatoria: ConstantNode (constante) o VariableNode (x1, x2, ...)
Tree random_leaf(std::size_t variable_count, std::mt19937_64& rng) {
    if (variable_count == 0 || random_integer<int>(rng, 0, 1) == 0) {
        return std::make_unique<ConstantNode>(random_constant(rng));
    }
    const std::size_t selected_index = random_integer<std::size_t>(rng, 0, variable_count - 1);
    return std::make_unique<VariableNode>(selected_index);
}

// Construye un arbol recursivamente de arriba hacia abajo.
// Si `full_tree` es verdadero, las ramas bajan hasta `remaining_depth == 0`.
// Si `full_tree` es falso, pueden terminar antes con una probabilidad del 25%.
Tree grow_impl(int remaining_depth, std::size_t variable_count,
               std::mt19937_64& rng, bool full_tree) {
    if (remaining_depth == 0 || (!full_tree && random_integer<int>(rng, 0, 3) == 0)) {
        return random_leaf(variable_count, rng);
    }

    const int operation_code = random_operation_code(rng);
    Tree left_subtree = grow_impl(remaining_depth - 1, variable_count, rng, full_tree);
    if (operation_code == 4) {
        return std::make_unique<SqrtNode>(std::move(left_subtree));
    }

    Tree right_subtree = grow_impl(remaining_depth - 1, variable_count, rng, full_tree);
    BinaryKind binary_kind = BinaryKind::Add;
    if (operation_code == 1) binary_kind = BinaryKind::Subtract;
    else if (operation_code == 2) binary_kind = BinaryKind::Multiply;
    else if (operation_code == 3) binary_kind = BinaryKind::Divide;
    return make_binary_node(binary_kind, std::move(left_subtree), std::move(right_subtree));
}

// Recorre el arbol y guarda en `slots` la direccion de memoria (&current_node) de cada ranura Tree
void collect_slots_impl(Tree& current_node, std::vector<Tree*>& slots) {
    if (!current_node) return;
    slots.push_back(&current_node);
    current_node->collect_child_slots(slots);
}

// Limpia `slots`, reserva espacio exacto y recolecta todas las ranuras del arbol
void collect_slots(Tree& root, std::vector<Tree*>& slots) {
    slots.clear();
    if (!root) return;
    slots.reserve(root->node_count());
    collect_slots_impl(root, slots);
}

// Almacena la profundidad desde la raiz y la altura del subarbol de cada nodo
struct NodeMetrics {
    int depth_from_root = 0;
    int subtree_height = 0;
};

// Recorre el arbol y llena `metrics_out` con las metricas geometricas de cada nodo
int collect_metrics(const Node& node, int depth_from_root, std::vector<NodeMetrics>& metrics_out) {
    const std::size_t node_position = metrics_out.size();
    metrics_out.push_back({depth_from_root, 0});

    int current_height = 0;
    if (const auto* sqrt_node = dynamic_cast<const SqrtNode*>(&node)) {
        current_height = 1 + collect_metrics(sqrt_node->child(), depth_from_root + 1, metrics_out);
    } else if (const auto* binary_node = dynamic_cast<const BinaryOpNode*>(&node)) {
        const int left_height = collect_metrics(binary_node->left(), depth_from_root + 1, metrics_out);
        const int right_height = collect_metrics(binary_node->right(), depth_from_root + 1, metrics_out);
        current_height = 1 + std::max(left_height, right_height);
    }

    metrics_out[node_position].subtree_height = current_height;
    return current_height;
}

// Elige al azar una de las ranuras almacenadas en `slots`
Tree* choose_slot(const std::vector<Tree*>& slots, std::mt19937_64& rng) {
    const std::size_t chosen_index = random_integer<std::size_t>(rng, 0, slots.size() - 1);
    return slots[chosen_index];
}

// Verifica que el valor de profundidad no sea negativo
void ensure_depth_argument(int depth) {
    if (depth < 0) {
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

    Tree run() {
        Tree parsed_tree = parse();
        skip_spaces();
        if (cursor_ != input_text_.size()) {
            fail("texto sobrante");
        }
        return parsed_tree;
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

    Tree parse() {
        skip_spaces();
        if (cursor_ >= input_text_.size()) {
            fail("fin inesperado");
        }

        const char current_char = input_text_[cursor_];
        if (current_char == '(') {
            ++cursor_;
            Tree left_child = parse();
            skip_spaces();
            if (cursor_ >= input_text_.size()) {
                fail("falta operador");
            }
            BinaryKind binary_kind = BinaryKind::Add;
            switch (input_text_[cursor_]) {
                case '+': binary_kind = BinaryKind::Add; break;
                case '-': binary_kind = BinaryKind::Subtract; break;
                case '*': binary_kind = BinaryKind::Multiply; break;
                case '/': binary_kind = BinaryKind::Divide; break;
                default: fail("operador desconocido");
            }
            ++cursor_;
            Tree right_child = parse();
            expect(')');
            return make_binary_node(binary_kind, std::move(left_child), std::move(right_child));
        }

        if (input_text_.compare(cursor_, 5, "sqrt(") == 0) {
            cursor_ += 5;
            Tree child_node = parse();
            expect(')');
            return std::make_unique<SqrtNode>(std::move(child_node));
        }

        if (current_char == 'x') {
            ++cursor_;
            const std::size_t index_start = cursor_;
            while (cursor_ < input_text_.size() &&
                   input_text_[cursor_] >= '0' && input_text_[cursor_] <= '9') {
                ++cursor_;
            }
            if (index_start == cursor_) {
                fail("variable sin indice");
            }
            const unsigned long variable_number =
                std::stoul(input_text_.substr(index_start, cursor_ - index_start));
            if (variable_number == 0) {
                fail("las variables empiezan en x1");
            }
            return std::make_unique<VariableNode>(static_cast<std::size_t>(variable_number - 1));
        }

        const char* number_begin = input_text_.c_str() + cursor_;
        char* number_end = nullptr;
        const double literal_value = std::strtod(number_begin, &number_end);
        if (number_end == number_begin) {
            fail("numero invalido");
        }
        cursor_ += static_cast<std::size_t>(number_end - number_begin);
        return std::make_unique<ConstantNode>(literal_value);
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
std::vector<double> parse_numeric_row(const std::string& line) {
    std::vector<double> row_values;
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
        row_values.push_back(numeric_value);
    }

    const std::string trimmed_line = trim_copy(line);
    if (!trimmed_line.empty() && trimmed_line.back() == ',') {
        throw std::invalid_argument("Campo CSV vacio al final de la linea");
    }
    return row_values;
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
    Tree tree;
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
    for (const auto& row : data.x) {
        if (row.size() != variable_count) {
            throw std::invalid_argument("Dimensiones inconsistentes del dataset");
        }
    }
}

// Implementacion interna compartida entre `full_gp` y `benchmark_gp`
GPResult run_gp_internal(const Dataset& data, const GPOptions& options, GPBenchmark* benchmark_stats) {
    using clock = std::chrono::steady_clock;
    const auto execution_start = clock::now();

    validate_dataset(data);
    if (options.population_size < 4 || options.population_size % 4 != 0) {
        throw std::invalid_argument("population_size debe ser multiplo de 4 y >= 4");
    }
    ensure_depth_argument(options.max_depth);

    std::mt19937_64 rng(options.seed);
    const std::size_t population_count = options.population_size;
    const std::size_t variable_count = data.variables();

    const auto maybe_fold = [&](Tree candidate_tree) -> Tree {
        return options.fold_constants ? simplify_constants(std::move(candidate_tree))
                                      : std::move(candidate_tree);
    };

    // 1. Crear y evaluar la poblacion inicial completa
    const auto init_start = clock::now();
    std::vector<Individual> population;
    population.reserve(population_count);
    for (std::size_t index = 0; index < population_count; ++index) {
        Tree initial_tree = maybe_fold(grow_full(options.max_depth, variable_count, rng));
        const std::uint64_t tree_hash =
            options.skip_duplicates ? compute_tree_hash(*initial_tree) : 0ULL;

        const auto fitness_start = clock::now();
        const double score = fitness(*initial_tree, data);
        if (benchmark_stats) {
            benchmark_stats->fitness_seconds +=
                std::chrono::duration<double>(clock::now() - fitness_start).count();
        }
        population.push_back({std::move(initial_tree), score, tree_hash});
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

        // 2. Seleccion por torneo binario
        const auto pool_start = clock::now();
        parent_pool.clear();
        for (std::size_t index = 0; index < population_count; ++index) {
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
                      [](const Individual* left_parent, const Individual* right_parent) {
                          return left_parent->fitness_score < right_parent->fitness_score;
                      });
        }
        if (benchmark_stats) {
            benchmark_stats->selection_replace_seconds +=
                std::chrono::duration<double>(clock::now() - pool_start).count();
        }

        std::size_t pool_cursor = 0;
        const auto pick_parent = [&]() -> const Individual& {
            if (options.order_by_parent) {
                const Individual& selected_parent = *parent_pool[pool_cursor % population_count];
                ++pool_cursor;
                return selected_parent;
            }
            return *parent_pool[random_integer<std::size_t>(rng, 0, population_count - 1)];
        };

        const auto evaluate_child = [&](const Tree& child_tree) {
            const auto fitness_start = clock::now();
            const double child_score = fitness(*child_tree, data, survival_cutoff);
            if (benchmark_stats) {
                benchmark_stats->fitness_seconds +=
                    std::chrono::duration<double>(clock::now() - fitness_start).count();
                if (options.early_cut && child_score == survival_cutoff) {
                    ++benchmark_stats->early_cuts;
                }
            }
            return child_score;
        };

        // 3. Crear descendencia: 50% por cruza y 50% por mutacion
        offspring.clear();

        for (std::size_t pair_index = 0; pair_index < population_count / 4; ++pair_index) {
            const Individual& parent_one = pick_parent();
            const Individual& parent_two = pick_parent();

            const auto crossover_start = clock::now();
            auto [child_one, child_two] = depth_protected_crossover(
                *parent_one.tree, *parent_two.tree, options.max_depth, rng);
            child_one = maybe_fold(std::move(child_one));
            child_two = maybe_fold(std::move(child_two));
            if (benchmark_stats) {
                benchmark_stats->crossover_seconds +=
                    std::chrono::duration<double>(clock::now() - crossover_start).count();
            }

            const std::uint64_t hash_one =
                options.skip_duplicates ? compute_tree_hash(*child_one) : 0ULL;
            const std::uint64_t hash_two =
                options.skip_duplicates ? compute_tree_hash(*child_two) : 0ULL;
            const double score_one = evaluate_child(child_one);
            const double score_two = evaluate_child(child_two);

            offspring.push_back({std::move(child_one), score_one, hash_one});
            offspring.push_back({std::move(child_two), score_two, hash_two});
        }

        for (std::size_t mut_index = 0; mut_index < population_count / 2; ++mut_index) {
            const Individual& selected_parent = pick_parent();
            const std::uint64_t parent_hash =
                options.skip_duplicates
                    ? (selected_parent.structure_hash != 0ULL
                           ? selected_parent.structure_hash
                           : compute_tree_hash(*selected_parent.tree))
                    : 0ULL;

            const auto mutation_start = clock::now();
            Tree mutated_tree = depth_protected_mutation(
                *selected_parent.tree, variable_count, options.max_depth, rng);
            mutated_tree = maybe_fold(std::move(mutated_tree));
            if (benchmark_stats) {
                benchmark_stats->mutation_seconds +=
                    std::chrono::duration<double>(clock::now() - mutation_start).count();
            }

            const std::uint64_t mutated_hash =
                options.skip_duplicates ? compute_tree_hash(*mutated_tree) : 0ULL;
            const double mutated_score =
                (options.skip_duplicates && mutated_hash == parent_hash)
                    ? selected_parent.fitness_score
                    : evaluate_child(mutated_tree);

            offspring.push_back({std::move(mutated_tree), mutated_score, mutated_hash});
        }

        // 4. Reemplazo 50/50: conserva la mejor mitad de la poblacion y la mejor mitad de los hijos
        const auto replace_start = clock::now();
        std::sort(offspring.begin(), offspring.end(), better);
        const std::ptrdiff_t half_population =
            static_cast<std::ptrdiff_t>(population_count / 2);
        population.erase(population.begin() + half_population, population.end());
        offspring.erase(offspring.begin() + half_population, offspring.end());

        for (auto& child_individual : offspring) {
            population.push_back(std::move(child_individual));
        }
        assert(population.size() == population_count);
        if (benchmark_stats) {
            benchmark_stats->selection_replace_seconds +=
                std::chrono::duration<double>(clock::now() - replace_start).count();
        }
    }

    const Individual& overall_best =
        *std::min_element(population.begin(), population.end(), better);
    final_result.best = clone(*overall_best.tree);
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

ConstantNode::ConstantNode(double constant_value) : constant_value_(constant_value) {}

double ConstantNode::eval_row(const double*, std::size_t) const {
    return constant_value_;
}

void ConstantNode::eval_chunk(const double* const*, std::size_t,
                              std::size_t row_count, double* output_buffer) const {
    for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
        output_buffer[row_index] = constant_value_;
    }
}

std::string ConstantNode::expression(int precision) const {
    return double_to_string(constant_value_, precision);
}

Tree ConstantNode::clone() const {
    return std::make_unique<ConstantNode>(constant_value_);
}

std::size_t ConstantNode::node_count() const {
    return 1;
}

int ConstantNode::depth() const {
    return 0;
}

VariableNode::VariableNode(std::size_t variable_index) : variable_index_(variable_index) {}

double VariableNode::eval_row(const double* variables, std::size_t variable_count) const {
    if (variable_index_ >= variable_count) {
        throw std::out_of_range("Indice de variable fuera del vector");
    }
    return variables[variable_index_];
}

void VariableNode::eval_chunk(const double* const* rows, std::size_t variable_count,
                              std::size_t row_count, double* output_buffer) const {
    if (variable_index_ >= variable_count) {
        throw std::out_of_range("Indice de variable fuera del vector");
    }
    for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
        output_buffer[row_index] = rows[row_index][variable_index_];
    }
}

std::string VariableNode::expression(int) const {
    return "x" + std::to_string(variable_index_ + 1);
}

Tree VariableNode::clone() const {
    return std::make_unique<VariableNode>(variable_index_);
}

std::size_t VariableNode::node_count() const {
    return 1;
}

int VariableNode::depth() const {
    return 0;
}

SqrtNode::SqrtNode(Tree child_node) : child_node_(std::move(child_node)) {
    if (!child_node_) {
        throw std::invalid_argument("SqrtNode requiere un hijo valido");
    }
}

double SqrtNode::eval_row(const double* variables, std::size_t variable_count) const {
    const double child_value = child_node_->eval_row(variables, variable_count);
    return std::sqrt(child_value > 0.0 ? child_value : 0.0);
}

void SqrtNode::eval_chunk(const double* const* rows, std::size_t variable_count,
                          std::size_t row_count, double* output_buffer) const {
    child_node_->eval_chunk(rows, variable_count, row_count, output_buffer);
    for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
        const double child_value = output_buffer[row_index];
        output_buffer[row_index] = std::sqrt(child_value > 0.0 ? child_value : 0.0);
    }
}

std::string SqrtNode::expression(int precision) const {
    return "sqrt(" + child_node_->expression(precision) + ")";
}

Tree SqrtNode::clone() const {
    return std::make_unique<SqrtNode>(child_node_->clone());
}

std::size_t SqrtNode::node_count() const {
    return 1 + child_node_->node_count();
}

int SqrtNode::depth() const {
    return 1 + child_node_->depth();
}

void SqrtNode::collect_child_slots(std::vector<Tree*>& slots) {
    collect_slots_impl(child_node_, slots);
}

BinaryOpNode::BinaryOpNode(Tree left_node, Tree right_node)
    : left_node_(std::move(left_node)), right_node_(std::move(right_node)) {
    if (!left_node_ || !right_node_) {
        throw std::invalid_argument("BinaryOpNode requiere dos hijos validos");
    }
}

double BinaryOpNode::eval_row(const double* variables, std::size_t variable_count) const {
    const double left_value = left_node_->eval_row(variables, variable_count);
    const double right_value = right_node_->eval_row(variables, variable_count);
    return apply(left_value, right_value);
}

void BinaryOpNode::eval_chunk(const double* const* rows, std::size_t variable_count,
                              std::size_t row_count, double* output_buffer) const {
    double right_buffer[kChunkSize];
    left_node_->eval_chunk(rows, variable_count, row_count, output_buffer);
    right_node_->eval_chunk(rows, variable_count, row_count, right_buffer);
    for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
        output_buffer[row_index] = apply(output_buffer[row_index], right_buffer[row_index]);
    }
}

std::string BinaryOpNode::expression(int precision) const {
    return "(" + left_node_->expression(precision) + " " + symbol() + " " +
           right_node_->expression(precision) + ")";
}

std::size_t BinaryOpNode::node_count() const {
    return 1 + left_node_->node_count() + right_node_->node_count();
}

int BinaryOpNode::depth() const {
    return 1 + std::max(left_node_->depth(), right_node_->depth());
}

void BinaryOpNode::collect_child_slots(std::vector<Tree*>& slots) {
    collect_slots_impl(left_node_, slots);
    collect_slots_impl(right_node_, slots);
}

Tree AddNode::clone() const {
    return std::make_unique<AddNode>(left_node_->clone(), right_node_->clone());
}

Tree SubtractNode::clone() const {
    return std::make_unique<SubtractNode>(left_node_->clone(), right_node_->clone());
}

Tree MultiplyNode::clone() const {
    return std::make_unique<MultiplyNode>(left_node_->clone(), right_node_->clone());
}

Tree DivideNode::clone() const {
    return std::make_unique<DivideNode>(left_node_->clone(), right_node_->clone());
}

double DivideNode::apply(double left_value, double right_value) const noexcept {
    const double safe_denominator =
        (std::abs(right_value) < kEpsilon) ? kEpsilon : right_value;
    return left_value / safe_denominator;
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
            std::vector<double> row_values = parse_numeric_row(current_line);
            if (row_values.size() < 2) {
                throw std::invalid_argument("Faltan columnas");
            }
            if (expected_columns == 0) {
                expected_columns = row_values.size();
            }
            if (row_values.size() != expected_columns) {
                throw std::invalid_argument("Columnas inconsistentes");
            }
            loaded_dataset.y.push_back(row_values.back());
            row_values.pop_back();
            loaded_dataset.x.push_back(std::move(row_values));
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

Tree parse_expression(const std::string& expression_text) {
    return InfixParser(expression_text).run();
}

Tree clone(const Node& root) {
    return root.clone();
}

std::size_t node_count(const Node& root) {
    return root.node_count();
}

int tree_depth(const Node& root) {
    return root.depth();
}

Tree simplify_constants(Tree root) {
    if (!root) return nullptr;

    if (auto* sqrt_node = dynamic_cast<SqrtNode*>(root.get())) {
        sqrt_node->child_slot() = simplify_constants(std::move(sqrt_node->child_slot()));
        if (const auto* constant_child = dynamic_cast<const ConstantNode*>(&sqrt_node->child())) {
            const double raw_value = constant_child->value();
            return std::make_unique<ConstantNode>(std::sqrt(raw_value > 0.0 ? raw_value : 0.0));
        }
        return root;
    }

    if (auto* binary_node = dynamic_cast<BinaryOpNode*>(root.get())) {
        binary_node->left_slot() = simplify_constants(std::move(binary_node->left_slot()));
        binary_node->right_slot() = simplify_constants(std::move(binary_node->right_slot()));

        const auto* left_constant = dynamic_cast<const ConstantNode*>(&binary_node->left());
        const auto* right_constant = dynamic_cast<const ConstantNode*>(&binary_node->right());
        if (left_constant && right_constant) {
            return std::make_unique<ConstantNode>(
                binary_node->apply(left_constant->value(), right_constant->value()));
        }
    }

    return root;
}

Tree grow_random(int max_depth, std::size_t variable_count, std::mt19937_64& rng) {
    ensure_depth_argument(max_depth);
    return grow_impl(max_depth, variable_count, rng, false);
}

Tree grow_full(int exact_depth, std::size_t variable_count, std::mt19937_64& rng) {
    ensure_depth_argument(exact_depth);
    return grow_impl(exact_depth, variable_count, rng, true);
}

// Calcula el Error Cuadratico Medio (MSE) evaluando el arbol en bloques de `kChunkSize` filas
double fitness(const Node& root, const Dataset& data, double max_mse_cut) {
    validate_dataset(data);

    const std::size_t total_rows = data.x.size();
    const std::size_t variable_count = data.variables();
    const double* targets = data.y.data();
    const bool use_early_cut = std::isfinite(max_mse_cut) && max_mse_cut >= 0.0;
    const double squared_error_limit =
        use_early_cut ? (max_mse_cut * static_cast<double>(total_rows))
                      : std::numeric_limits<double>::infinity();

    const double* chunk_rows[kChunkSize];
    double chunk_predictions[kChunkSize];
    double squared_error_sum = 0.0;

    for (std::size_t chunk_start = 0; chunk_start < total_rows; chunk_start += kChunkSize) {
        const std::size_t chunk_length = std::min(kChunkSize, total_rows - chunk_start);
        for (std::size_t offset = 0; offset < chunk_length; ++offset) {
            chunk_rows[offset] = data.x[chunk_start + offset].data();
        }

        root.eval_chunk(chunk_rows, variable_count, chunk_length, chunk_predictions);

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
    return squared_error_sum / static_cast<double>(total_rows);
}

std::pair<Tree, Tree> crossover(const Node& parent_a, const Node& parent_b, std::mt19937_64& rng) {
    Tree child_a = clone(parent_a);
    Tree child_b = clone(parent_b);

    std::vector<Tree*> slots_a;
    std::vector<Tree*> slots_b;
    collect_slots(child_a, slots_a);
    collect_slots(child_b, slots_b);

    Tree* chosen_slot_a = choose_slot(slots_a, rng);
    Tree* chosen_slot_b = choose_slot(slots_b, rng);
    std::swap(*chosen_slot_a, *chosen_slot_b);

    return {std::move(child_a), std::move(child_b)};
}

Tree mutation(const Node& parent, std::size_t variable_count,
              std::mt19937_64& rng, int new_subtree_max_depth) {
    ensure_depth_argument(new_subtree_max_depth);

    Tree mutated_tree = clone(parent);
    std::vector<Tree*> slots;
    collect_slots(mutated_tree, slots);

    const int replacement_depth = random_integer<int>(rng, 0, new_subtree_max_depth);
    Tree replacement_subtree = grow_random(replacement_depth, variable_count, rng);

    Tree* target_slot = choose_slot(slots, rng);
    *target_slot = std::move(replacement_subtree);
    return mutated_tree;
}

std::pair<Tree, Tree> depth_protected_crossover(const Node& parent_a, const Node& parent_b,
                                                int max_depth, std::mt19937_64& rng) {
    ensure_depth_argument(max_depth);

    std::vector<NodeMetrics> metrics_a;
    std::vector<NodeMetrics> metrics_b;
    const int depth_a = collect_metrics(parent_a, 0, metrics_a);
    const int depth_b = collect_metrics(parent_b, 0, metrics_b);
    if (depth_a > max_depth || depth_b > max_depth) {
        throw std::invalid_argument("Un padre supera max_depth");
    }

    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::size_t index_a = random_integer<std::size_t>(rng, 0, metrics_a.size() - 1);
        const std::size_t index_b = random_integer<std::size_t>(rng, 0, metrics_b.size() - 1);

        const int resulting_depth_a =
            metrics_a[index_a].depth_from_root + metrics_b[index_b].subtree_height;
        const int resulting_depth_b =
            metrics_b[index_b].depth_from_root + metrics_a[index_a].subtree_height;

        if (resulting_depth_a <= max_depth && resulting_depth_b <= max_depth) {
            Tree child_a = clone(parent_a);
            Tree child_b = clone(parent_b);

            std::vector<Tree*> slots_a;
            std::vector<Tree*> slots_b;
            collect_slots(child_a, slots_a);
            collect_slots(child_b, slots_b);

            std::swap(*slots_a[index_a], *slots_b[index_b]);
            return {std::move(child_a), std::move(child_b)};
        }
    }

    return {clone(parent_b), clone(parent_a)};
}

Tree depth_protected_mutation(const Node& parent, std::size_t variable_count,
                              int max_depth, std::mt19937_64& rng) {
    ensure_depth_argument(max_depth);

    std::vector<NodeMetrics> parent_metrics;
    const int parent_depth = collect_metrics(parent, 0, parent_metrics);
    if (parent_depth > max_depth) {
        throw std::invalid_argument("El padre supera max_depth");
    }

    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::size_t target_index =
            random_integer<std::size_t>(rng, 0, parent_metrics.size() - 1);
        const int replacement_depth = random_integer<int>(rng, 0, max_depth);
        Tree replacement_subtree = grow_random(replacement_depth, variable_count, rng);
        const int replacement_height = tree_depth(*replacement_subtree);

        if (parent_metrics[target_index].depth_from_root + replacement_height <= max_depth) {
            Tree mutated_tree = clone(parent);
            std::vector<Tree*> slots;
            collect_slots(mutated_tree, slots);
            *slots[target_index] = std::move(replacement_subtree);
            return mutated_tree;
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

CrossoverTiming benchmark_crossover(std::size_t trees, int depth,
                                      std::size_t variables,
                                      std::uint64_t seed,
                                      std::size_t batch_pairs) {
    if (trees < 2 || trees % 2 != 0 || variables == 0) {
        throw std::invalid_argument("trees debe ser par >= 2 y variables >= 1");
    }
    ensure_depth_argument(depth);

    std::mt19937_64 rng(seed);
    using clock = std::chrono::steady_clock;

    const std::size_t total_pairs = trees / 2;
    const std::size_t pairs_per_batch =
        (batch_pairs == 0 || batch_pairs > total_pairs) ? total_pairs : batch_pairs;

    double total_seconds = 0.0;
    double total_nodes = 0.0;

    std::vector<std::pair<Tree, Tree>> parent_pairs;
    parent_pairs.reserve(pairs_per_batch);

    for (std::size_t batch_offset = 0; batch_offset < total_pairs; batch_offset += pairs_per_batch) {
        const std::size_t current_batch_count =
            std::min(pairs_per_batch, total_pairs - batch_offset);
        parent_pairs.clear();

        for (std::size_t pair_idx = 0; pair_idx < current_batch_count; ++pair_idx) {
            Tree first_parent = grow_full(depth, variables, rng);
            Tree second_parent = grow_full(depth, variables, rng);
            total_nodes +=
                static_cast<double>(node_count(*first_parent) + node_count(*second_parent));
            parent_pairs.emplace_back(std::move(first_parent), std::move(second_parent));
        }

        const auto batch_start = clock::now();
        for (std::size_t pair_idx = 0; pair_idx < current_batch_count; ++pair_idx) {
            auto generated_children =
                crossover(*parent_pairs[pair_idx].first, *parent_pairs[pair_idx].second, rng);
            (void)generated_children;
        }
        const auto batch_stop = clock::now();
        total_seconds += std::chrono::duration<double>(batch_stop - batch_start).count();
    }

    return {depth, trees, 2 * pairs_per_batch, total_pairs, total_seconds,
            total_seconds / static_cast<double>(total_pairs),
            total_nodes / static_cast<double>(trees)};
}

void run_tests() {
    const auto assert_true = [](bool condition, const std::string& failure_message) {
        if (!condition) {
            throw std::runtime_error("Fallo en prueba: " + failure_message);
        }
    };

    Tree parsed_expression = parse_expression("((x1 + (x2 * 0.5)) - (2.0 + 3.0))");
    assert_true(node_count(*parsed_expression) == 9, "conteo de nodos inicial");
    parsed_expression = simplify_constants(std::move(parsed_expression));
    assert_true(node_count(*parsed_expression) == 7, "plegado de constantes reduce nodos");
    assert_true(tree_depth(*parsed_expression) == 3, "profundidad de arbol");

    Dataset sample_dataset{{{2.0, 3.0}, {4.0, 1.0}}, {-1.5, -0.5}};
    const double computed_error = fitness(*parsed_expression, sample_dataset);
    assert_true(computed_error < 1e-12, "calculo de fitness exacto");

    GPOptions test_options;
    test_options.population_size = 16;
    test_options.max_depth = 3;
    test_options.generations = 2;
    GPBenchmark benchmark_result = benchmark_gp(sample_dataset, test_options);
    assert_true(benchmark_result.total_seconds >= 0.0, "benchmark_gp mide tiempo");
}

} // namespace gp