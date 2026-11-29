#pragma once // Evita que este archivo de cabecera se incluya mas de una vez en la misma compilacion

#include <cstddef>    // Para usar tipos de tamano e indices como std::size_t y std::ptrdiff_t
#include <cstdint>    // Para usar enteros de ancho fijo como std::uint64_t (semillas y hashes)
#include <functional> // Para usar std::function (funciones callback como on_generation)
#include <limits>     // Para obtener valores extremos como std::numeric_limits<double>::infinity()
#include <memory>     // Para usar punteros inteligentes std::unique_ptr y gestionar memoria sin fugas
#include <random>     // Para usar el generador aleatorio std::mt19937_64 y distribuciones numericas
#include <string>     // Para usar cadenas de caracteres std::string
#include <utility>    // Para usar parejas de valores std::pair y std::move
#include <vector>     // Para usar arreglos dinamicos std::vector

namespace gp {

// Constante pequena para evitar divisiones entre cero o entre valores cercanos a cero
constexpr double kEpsilon = 1e-12;

// Tamano de bloque (chunk) de filas evaluadas en cada recorrido del arbol para aprovechar cache L1
constexpr std::size_t kChunkSize = 64;

// ============================================================================
// JERARQUIA DE CLASES DE NODOS (ARBOL SINTACTICO)
// ============================================================================

// Clase base abstracta: representa cualquier componente de una formula matematica en forma de arbol.
// Cada subclase concreta define como evaluarse, convertirse a texto, copiarse y recorrerse.
class Node {
public:
    virtual ~Node() = default;

    // Evalua el subarbol usando un vector con los valores de entrada (x1, x2, ...)
    double eval(const std::vector<double>& variables) const {
        return eval_row(variables.data(), variables.size());
    }

    // Evalua el subarbol para una sola fila recibiendo puntero directo a sus variables
    virtual double eval_row(const double* variables, std::size_t variable_count) const = 0;

    // Evalua un bloque (chunk) de `row_count` filas (row_count <= kChunkSize) y escribe
    // las predicciones en el arreglo `output_buffer` en un solo recorrido del arbol
    virtual void eval_chunk(const double* const* rows, std::size_t variable_count,
                            std::size_t row_count, double* output_buffer) const = 0;

    // Convierte el subarbol en una expresion matematica legible en texto
    virtual std::string expression(int precision = 8) const = 0;

    // Crea una copia profunda e independiente en memoria de este nodo y de toda su rama inferior
    virtual std::unique_ptr<Node> clone() const = 0;

    // Cuenta cuantos nodos existen en este subarbol (incluyendose a si mismo)
    virtual std::size_t node_count() const = 0;

    // Calcula la profundidad maxima desde este nodo hacia una hoja (una hoja tiene profundidad 0)
    virtual int depth() const = 0;

    // Agrega a `slots` las direcciones de memoria de los punteros a hijos directos.
    // Las hojas no tienen hijos, por lo que no agregan ninguna ranura.
    virtual void collect_child_slots(std::vector<std::unique_ptr<Node>*>&) {}
};

// Alias para simplificar la escritura: un arbol (o subarbol) es un puntero unico a un Node
using Tree = std::unique_ptr<Node>;

// Nodo hoja que almacena un numero constante fijo (por ejemplo 2.5 o -0.75)
class ConstantNode final : public Node {
public:
    // Construye una constante con el valor numerico indicado
    explicit ConstantNode(double constant_value);

    // Devuelve el valor constante almacenado
    double value() const noexcept { return constant_value_; }

    // Siempre devuelve el valor constante sin depender de las variables de entrada
    double eval_row(const double* variables, std::size_t variable_count) const final override;

    // Llena `output_buffer` con el valor constante para cada fila del bloque
    void eval_chunk(const double* const* rows, std::size_t variable_count,
                    std::size_t row_count, double* output_buffer) const final override;

    // Convierte la constante a texto con la precision solicitada
    std::string expression(int precision = 8) const override;

    // Clona este nodo constante
    Tree clone() const override;

    // Una hoja siempre cuenta como 1 nodo
    std::size_t node_count() const override;

    // Una hoja siempre tiene profundidad 0
    int depth() const override;

private:
    double constant_value_ = 0.0; // Valor numerico constante
};

// Nodo hoja que lee una variable de entrada del dataset (indice 0 -> x1, indice 1 -> x2, ...)
class VariableNode final : public Node {
public:
    // Construye un nodo que lee la columna `variable_index` (base 0)
    explicit VariableNode(std::size_t variable_index);

    // Devuelve el indice de columna que lee este nodo
    std::size_t index() const noexcept { return variable_index_; }

    // Lee `variables[variable_index_]` para una sola fila
    double eval_row(const double* variables, std::size_t variable_count) const final override;

    // Lee `rows[row_idx][variable_index_]` para cada fila del bloque
    void eval_chunk(const double* const* rows, std::size_t variable_count,
                    std::size_t row_count, double* output_buffer) const final override;

    // Devuelve el nombre de la variable en texto (por ejemplo "x1")
    std::string expression(int precision = 8) const override;

    // Clona este nodo variable
    Tree clone() const override;

    // Una hoja siempre cuenta como 1 nodo
    std::size_t node_count() const override;

    // Una hoja siempre tiene profundidad 0
    int depth() const override;

private:
    std::size_t variable_index_ = 0; // Indice de la variable en la fila de entrada
};

// Nodo unario que calcula la raiz cuadrada protegida: sqrt(max(hijo, 0.0))
class SqrtNode final : public Node {
public:
    // Construye un nodo raiz cuadrada tomando posesion del subarbol `child_node`
    explicit SqrtNode(Tree child_node);

    // Devuelve una referencia constante al subarbol hijo
    const Node& child() const noexcept { return *child_node_; }

    // Devuelve una referencia modificable al puntero del hijo (para simplificar o mutar)
    Tree& child_slot() noexcept { return child_node_; }

    // Evalua el hijo para una fila y calcula su raiz cuadrada protegida
    double eval_row(const double* variables, std::size_t variable_count) const final override;

    // Evalua el hijo por bloque (chunk) y aplica raiz cuadrada protegida a cada elemento
    void eval_chunk(const double* const* rows, std::size_t variable_count,
                    std::size_t row_count, double* output_buffer) const final override;

    // Devuelve el texto "sqrt(<expresion_del_hijo>)"
    std::string expression(int precision = 8) const override;

    // Clona este nodo y recursivamente su subarbol hijo
    Tree clone() const override;

    // Devuelve 1 mas la cantidad de nodos del hijo
    std::size_t node_count() const override;

    // Devuelve 1 mas la profundidad del hijo
    int depth() const override;

    // Recolecta las ranuras modificables del subarbol hijo
    void collect_child_slots(std::vector<Tree*>& slots) override;

private:
    Tree child_node_; // Subarbol argumento de la raiz cuadrada
};

// Clase base intermedia para operadores matematicos con dos hijos (izquierdo y derecho)
class BinaryOpNode : public Node {
public:
    // Construye un nodo binario tomando posesion de `left_node` y `right_node`
    BinaryOpNode(Tree left_node, Tree right_node);

    // Accesos de lectura y escritura a los subarboles izquierdo y derecho
    const Node& left() const noexcept { return *left_node_; }
    const Node& right() const noexcept { return *right_node_; }
    Tree& left_slot() noexcept { return left_node_; }
    Tree& right_slot() noexcept { return right_node_; }

    // Devuelve 1 mas los nodos de ambos hijos
    std::size_t node_count() const override;

    // Devuelve 1 mas la mayor profundidad entre el hijo izquierdo y el derecho
    int depth() const override;

    // Recolecta las ranuras modificables de ambos subarboles
    void collect_child_slots(std::vector<Tree*>& slots) override;

    // Aplica la operacion aritmetica concreta sobre dos valores ya calculados
    virtual double apply(double left_value, double right_value) const noexcept = 0;

    // Evalua ambos hijos para una fila y combina sus valores con `apply`
    double eval_row(const double* variables, std::size_t variable_count) const override;

    // Evalua ambos hijos por bloque (chunk) y combina cada par de resultados con `apply`
    void eval_chunk(const double* const* rows, std::size_t variable_count,
                    std::size_t row_count, double* output_buffer) const override;

    // Devuelve la expresion en texto "(<izquierda> <simbolo> <derecha>)"
    std::string expression(int precision = 8) const override;

protected:
    // Devuelve el caracter del operador ('+', '-', '*', '/') para formatear la expresion
    virtual char symbol() const noexcept = 0;

    Tree left_node_;  // Subarbol operando izquierdo
    Tree right_node_; // Subarbol operando derecho
};

// Nodo concreto de suma: (left + right)
class AddNode final : public BinaryOpNode {
public:
    using BinaryOpNode::BinaryOpNode;
    Tree clone() const override;
    double apply(double left_value, double right_value) const noexcept final override {
        return left_value + right_value;
    }

protected:
    char symbol() const noexcept final override { return '+'; }
};

// Nodo concreto de resta: (left - right)
class SubtractNode final : public BinaryOpNode {
public:
    using BinaryOpNode::BinaryOpNode;
    Tree clone() const override;
    double apply(double left_value, double right_value) const noexcept final override {
        return left_value - right_value;
    }

protected:
    char symbol() const noexcept final override { return '-'; }
};

// Nodo concreto de multiplicacion: (left * right)
class MultiplyNode final : public BinaryOpNode {
public:
    using BinaryOpNode::BinaryOpNode;
    Tree clone() const override;
    double apply(double left_value, double right_value) const noexcept final override {
        return left_value * right_value;
    }

protected:
    char symbol() const noexcept final override { return '*'; }
};

// Nodo concreto de division protegida contra denominadores cercanos a cero
class DivideNode final : public BinaryOpNode {
public:
    using BinaryOpNode::BinaryOpNode;
    Tree clone() const override;
    double apply(double left_value, double right_value) const noexcept final override;

protected:
    char symbol() const noexcept final override { return '/'; }
};

// ============================================================================
// DATASET Y FUNCIONES DE PROGRAMACION GENETICA
// ============================================================================

// Almacena los datos del problema:
// - x: filas con valores de variables de entrada (x1, x2, ...)
// - y: valores reales objetivo que el modelo busca aproximar
struct Dataset {
    std::vector<std::vector<double>> x;
    std::vector<double> y;

    // Devuelve cuantas variables tiene cada fila de `x`
    std::size_t variables() const;

    // Carga un archivo CSV (con cabecera opcional) donde la ultima columna es `y`
    static Dataset from_csv(const std::string& filename);
};

// Convierte una expresion en texto (ej. "((x1 + 2.0) * x2)") en un arbol de nodos
Tree parse_expression(const std::string& expression_text);

// Clona completamente un arbol
Tree clone(const Node& root);

// Cuenta el total de nodos de un arbol
std::size_t node_count(const Node& root);

// Calcula la profundidad maxima de un arbol (una raiz hoja tiene profundidad 0)
int tree_depth(const Node& root);

// Simplifica subarboles compuestos solo por constantes (plegado de constantes)
Tree simplify_constants(Tree root);

// Genera un arbol aleatorio permitiendo que las ramas terminen antes de `max_depth`
Tree grow_random(int max_depth, std::size_t variable_count, std::mt19937_64& rng);

// Genera un arbol completo donde todas las ramas llegan hasta `exact_depth`
Tree grow_full(int exact_depth, std::size_t variable_count, std::mt19937_64& rng);

// Calcula el Error Cuadratico Medio (MSE) evaluando por bloques (chunks) sobre el dataset,
// con soporte de corte temprano exacto cuando se especifica `max_mse_cut`
double fitness(const Node& root, const Dataset& data,
               double max_mse_cut = std::numeric_limits<double>::infinity());

// Cruza dos arboles clonandolos e intercambiando un subarbol al azar entre ambos
std::pair<Tree, Tree> crossover(const Node& parent_a, const Node& parent_b, std::mt19937_64& rng);

// Muta un arbol clonandolo y sustituyendo un subarbol elegido al azar por uno nuevo
Tree mutation(const Node& parent, std::size_t variable_count,
              std::mt19937_64& rng, int new_subtree_max_depth = 3);

// Cruza dos arboles verificando antes de clonar que ambos hijos respeten `max_depth`
std::pair<Tree, Tree> depth_protected_crossover(const Node& parent_a, const Node& parent_b,
                                                int max_depth, std::mt19937_64& rng);

// Muta un arbol verificando antes de clonar que el hijo respete `max_depth`
Tree depth_protected_mutation(const Node& parent, std::size_t variable_count,
                              int max_depth, std::mt19937_64& rng);

// Parametros de configuracion para ejecutar el ciclo evolutivo completo
struct GPOptions {
    std::size_t population_size = 40; // Tamano de la poblacion (debe ser multiplo de 4 y >= 4)
    int max_depth = 5;                // Profundidad maxima permitida para los arboles
    std::size_t generations = 5;      // Numero de generaciones a ejecutar
    std::uint64_t seed = 42;          // Semilla para reproducibilidad determinista
    bool fold_constants = true;       // Activa o desactiva el plegado de constantes
    bool early_cut = true;            // Activa o desactiva el corte temprano en fitness
    bool order_by_parent = true;      // Activa o desactiva ordenar padres por calificacion
    bool skip_duplicates = true;      // Activa o desactiva reutilizar MSE en mutaciones identicas
    std::function<void(std::size_t generation, double best_mse)> on_generation; // Callback por generacion
};

// Resultado final devuelto por `full_gp`
struct GPResult {
    Tree best;                                       // Mejor arbol encontrado
    double best_fitness = 0.0;                       // Mejor MSE alcanzado
    std::vector<double> best_fitness_per_generation; // Mejor MSE en cada generacion (indice 0 = inicial)
};

// Ejecuta el algoritmo de Programacion Genetica completo
GPResult full_gp(const Dataset& data, const GPOptions& options);

// Desglose de tiempos medidos por etapa durante una ejecucion de GP
struct GPBenchmark {
    double total_seconds = 0.0;
    double init_seconds = 0.0;
    double fitness_seconds = 0.0;
    double crossover_seconds = 0.0;
    double mutation_seconds = 0.0;
    double selection_replace_seconds = 0.0;
    double best_fitness = 0.0;
    std::size_t early_cuts = 0;
};

// Ejecuta `full_gp` recolectando tiempos detallados de cada etapa
GPBenchmark benchmark_gp(const Dataset& data, const GPOptions& options);

// Resultados del benchmark aislado del operador de cruza
struct CrossoverTiming {
    int depth = 0;
    std::size_t trees = 0;
    std::size_t resident_trees = 0;
    std::size_t crossovers = 0;
    double seconds = 0.0;
    double mean_seconds_per_crossover = 0.0;
    double mean_nodes_per_tree = 0.0;
};

// Mide exclusivamente el tiempo de ejecucion de `crossover`
CrossoverTiming benchmark_crossover(std::size_t trees, int depth,
                                      std::size_t variables,
                                      std::uint64_t seed = 42,
                                      std::size_t batch_pairs = 0);

// Ejecuta pruebas basicas de verificacion del modulo
void run_tests();

} // namespace gp