#pragma once

#include <cstddef>    // Para usar tipos de tamano e indices como std::size_t y std::ptrdiff_t
#include <cstdint>    // Para usar enteros de ancho fijo como std::uint8_t y std::uint64_t
#include <functional> // Para usar std::function (funciones callback como on_generation)
#include <limits>     // Para obtener valores extremos como std::numeric_limits<double>::infinity()
#include <memory>     // Para usar punteros inteligentes std::unique_ptr y gestionar memoria sin fugas
#include <random>     // Para usar el generador aleatorio std::mt19937_64 y distribuciones numericas
#include <string>     // Para usar cadenas de caracteres std::string
#include <utility>    // Para usar parejas de valores std::pair y std::move
#include <vector>     // Para usar arreglos dinamicos std::vector

namespace gp {

// Constantee pequena para evitar divisiones entre cero o entre valores cercanos a cero
constexpr double kEpsilon = 1e-12;

// Tamano de bloque (chunk) de filas evaluadas en cada recorrido del arbol para aprovechar cache L1
constexpr std::size_t kChunkSize = 64;

// Identificador rapido del tipo concreto de nodo.
enum class TipoNodo : std::uint8_t {
    Constante,
    Variable,
    RaizC,
    Suma,
    Resta,
    Multiplica,
    Divide
};

// ============================================================================
// JERARQUIA DE CLASES DE NODOS (ARBOL SINTACTICO)
// ============================================================================

// Clase base abstracta
// Cada subclase concreta define su etiqueta de tipo, evaluacion, representacion en texto y clonacion.
class Nodo {
public:
    virtual ~Nodo() = default; //Destructor

    // Devuelve la etiqueta exacta del tipo concreto de este nodo
    virtual TipoNodo tipo() const noexcept = 0;

    // Evalua el subarbol usando un vector con los valores de entrada (x1, x2, ...)
    double eval(const std::vector<double>& variables) const {
        return eval_fila(variables.data(), variables.size());
    }

    // Evalua el subarbol para una sola fila recibiendo puntero directo a sus variables
    virtual double eval_fila(const double* variables, std::size_t variable_count) const = 0;

    // Evalua un bloque (chunk) de filas (num_fila <= kChunkSize) y escribe
    // las predicciones en el arreglo `buffer_salida` en un solo recorrido del arbol
    virtual void eval_chunk(const double* const* filas, std::size_t variable_count, std::size_t num_fila, double* buffer_salida) const = 0;

    // Convierte el subarbol en una expresion matematica legible en texto
    virtual std::string expresion(int precision = 8) const = 0;

    // Crea una copia profunda e independiente en memoria de este nodo y de toda su rama inferior
    virtual std::unique_ptr<Nodo> clone() const = 0;

    // Cuenta cuantos nodos existen en este subarbol (incluyendose a si mismo)
    virtual std::size_t num_Nodo() const = 0;

    // Calcula la profundidad maxima desde este nodo hacia una hoja (una hoja tiene profundidad 0)
    virtual int profundidad() const = 0;

    // Agrega a `espacios` las direcciones de memoria de los punteros a hijos directos.
    // Las hojas no tienen hijos, por lo que no agregan ninguna ranura.
    virtual void espacio_de_hijos(std::vector<std::unique_ptr<Nodo>*>&) {}
};

// Alias para simplificar la escritura: un arbol (o subarbol) es un puntero unico a un Nodo
using Arbol = std::unique_ptr<Nodo>;

// Nodo hoja que almacena un numero Constante fijo (por ejemplo 2.5 o -0.75)
class ConstanteNodo final : public Nodo {
public:
    // Construye una Constante con el valor numerico indicado
    explicit ConstanteNodo(double Constante_value);

    // Identifica este nodo como Constantee
    TipoNodo tipo() const noexcept final override { return TipoNodo::Constante; }

    // Devuelve el valor Constante almacenado
    double value() const noexcept { return Constante_value_; }

    // Siempre devuelve el valor Constante sin depender de las variables de entrada
    double eval_fila(const double* variables, std::size_t variable_count) const final override;

    // Llena `buffer_salida` con el valor Constante para cada fila del bloque
    void eval_chunk(const double* const* filas, std::size_t variable_count, std::size_t num_fila, double* buffer_salida) const final override;

    // Convierte la Constante a texto con la precision solicitada
    std::string expresion(int precision = 8) const override;

    // Clona este nodo Constante
    Arbol clone() const override;

    // Una hoja siempre cuenta como 1 nodo
    std::size_t num_Nodo() const override;

    // Una hoja siempre tiene profundidad 0
    int profundidad() const override;

private:
    double Constante_value_ = 0.0; // Valor numerico Constante
};

// Nodo hoja que lee una variable de entrada del dataset (indice 0 -> x1, indice 1 -> x2)
class VariableNodo final : public Nodo {
public:
    // Construye un nodo que lee la columna `indice_col` (base 0)
    explicit VariableNodo(std::size_t indice_col);

    // Identifica este nodo como referencia a variable
    TipoNodo tipo() const noexcept final override { return TipoNodo::Variable; }

    // Devuelve el indice de columna que lee este nodo
    std::size_t indice() const noexcept { return indice_col_; }

    // Lee `variables[indice_col_]` para una sola fila
    double eval_fila(const double* variables, std::size_t variable_count) const final override;

    // Lee `filas[indice_fila][indice_col_]` para cada fila del bloque
    void eval_chunk(const double* const* filas, std::size_t variable_count, std::size_t num_fila, double* buffer_salida) const final override;

    // Devuelve el nombre de la variable en texto (por ejemplo "x1")
    std::string expresion(int precision = 8) const override;

    // Clona este nodo variable
    Arbol clone() const override;

    // Una hoja siempre cuenta como 1 nodo
    std::size_t num_Nodo() const override;

    // Una hoja siempre tiene profundidad 0
    int profundidad() const override;

private:
    std::size_t indice_col_ = 0; // Indice de la variable en la fila de entrada
};

// Nodo unitario que calcula la Raiz cuadrada
class RaizCNodo final : public Nodo {
public:
    // Construye un nodo RaizC tomando posesion del subarbol `hijos_Nodo`
    explicit RaizCNodo(Arbol hijos_Nodo);

    // Identifica este nodo como operado Raiz cuadrada
    TipoNodo tipo() const noexcept final override { return TipoNodo::RaizC; }

    // Devuelve una referencia constante al subarbol hijo
    const Nodo& hijos() const noexcept { return *hijos_Nodo_; }

    // Devuelve una referencia modificable al puntero del hijo (para simplificar o mutar)
    Arbol& hijos_slot() noexcept { return hijos_Nodo_; }

    // Evalua el hijo para una fila y calcula su raiz cuadrada
    double eval_fila(const double* variables, std::size_t variable_count) const final override;

// Evalua el hijo por bloque (chunk) y aplica raiz cuadrada protegida a cada elemento

    void eval_chunk(const double* const* filas, std::size_t variable_count, std::size_t num_fila, double* buffer_salida) const final override;

    // Devuelve el texto "RaizC(<expresion_del_hijo>)"
    std::string expresion(int precision = 8) const override;

    // Clona este nodo y recursivamente su subarbol hijo
    Arbol clone() const override;

    // Devuelve 1 mas la cantidad de nodos del hijo
    std::size_t num_Nodo() const override;

    // Devuelve 1 mas la profundidad del hijo
    int profundidad() const override;

    // Recolecta las ranuras modificables del subarbol hijo
    void espacio_de_hijos(std::vector<Arbol*>& espacios) override;

private:
    Arbol hijos_Nodo_; // Subarbol argumento de la RaizC cuadrada
};

// Clase base intermedia para operadores matematicos con dos hijos (izquierdo y derecho)
class OpBinariaNodo : public Nodo {
public:
    // Construye un nodo binario tomando posesion de `Nodo_izq` y `Nodo_der`
    OpBinariaNodo(Arbol Nodo_izq, Arbol Nodo_der);

    // Accesos de lectura y escritura a los subarboles izquierdo y derecho
    const Nodo& izquierda() const noexcept { return *Nodo_izq_; }
    const Nodo& derecha() const noexcept { return *Nodo_der_; }
    Arbol& izquierda_slot() noexcept { return Nodo_izq_; }
    Arbol& derecha_slot() noexcept { return Nodo_der_; }

    // Devuelve 1 mas los nodos de ambos hijos
    std::size_t num_Nodo() const override;

    // Devuelve 1 mas la mayor profundidad entre el hijo izquierdo y el derecho
    int profundidad() const override;

    // Recolecta las ranuras modificables de ambos subarboles
    void espacio_de_hijos(std::vector<Arbol*>& espacios) override;

    // Aplica la operacion aritmetica concreta sobre dos valores ya calculados
    virtual double apply(double izquierda_value, double derecha_value) const noexcept = 0;

    // Evalua ambos hijos para una fila y combina sus valores con `apply`
    double eval_fila(const double* variables, std::size_t variable_count) const override;

    // Evalua ambos hijos por bloque (chunk) y combina cada par de resultados con `apply`
    void eval_chunk(const double* const* filas, std::size_t variable_count, std::size_t num_fila, double* buffer_salida) const override;

    // Devuelve la expresion en texto "(<izquierda> <simbolo> <derecha>)"
    std::string expresion(int precision = 8) const override;

protected:
    // Devuelve el caracter del operador ('+', '-', '*', '/') para formatear la expresion
    virtual char symbol() const noexcept = 0;

    Arbol Nodo_izq_;  // Subarbol operando izquierdo
    Arbol Nodo_der_; // Subarbol operando derecho
};

// Nodo concreto de suma: (izquierda + derecha)
class SumaNodo final : public OpBinariaNodo {
public:
    using OpBinariaNodo::OpBinariaNodo;
    TipoNodo tipo() const noexcept final override { return TipoNodo::Suma; }
    Arbol clone() const override;
    double apply(double izquierda_value, double derecha_value) const noexcept final override {
        return izquierda_value + derecha_value;
    }

protected:
    char symbol() const noexcept final override { return '+'; }
};

// Nodo concreto de resta: (izquierda - derecha)
class RestaNodo final : public OpBinariaNodo {
public:
    using OpBinariaNodo::OpBinariaNodo;
    TipoNodo tipo() const noexcept final override { return TipoNodo::Resta; }
    // Cambio: identifica este nodo binario como resta sin RTTI.
    Arbol clone() const override;
    double apply(double izquierda_value, double derecha_value) const noexcept final override {
        return izquierda_value - derecha_value;
    }

protected:
    char symbol() const noexcept final override { return '-'; }
};

// Nodo concreto de multiplicacion: (izquierda * derecha)
class MultiplicaNodo final : public OpBinariaNodo {
public:
    using OpBinariaNodo::OpBinariaNodo;
    TipoNodo tipo() const noexcept final override { return TipoNodo::Multiplica; }
    // Cambio: identifica este nodo binario como multiplicacion sin RTTI.
    Arbol clone() const override;
    double apply(double izquierda_value, double derecha_value) const noexcept final override {
        return izquierda_value * derecha_value;
    }

protected:
    char symbol() const noexcept final override { return '*'; }
};

// Nodo concreto de division protegida contra denominadores cercanos a cero
class DivideNodo final : public OpBinariaNodo {
public:
    using OpBinariaNodo::OpBinariaNodo;
    TipoNodo tipo() const noexcept final override { return TipoNodo::Divide; }
    // Cambio: identifica este nodo binario como division protegida sin RTTI.
    Arbol clone() const override;
    double apply(double izquierda_value, double derecha_value) const noexcept final override;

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

// Convierte una expresion en texto (ej. "((x1 + (x2 * 0.5)) - (2.0 + 3.0))") en un arbol de nodos
Arbol parse_expresion(const std::string& expresion_text);

// Clona completamente un arbol
Arbol clone(const Nodo& rais);

// Cuenta el total de nodos de un arbol
std::size_t num_Nodo(const Nodo& rais);

// Calcula la profundidad maxima de un arbol (una RaizC hoja tiene profundidad 0)
int Arbol_profundidad(const Nodo& rais);

// Simplifica subarboles compuestos solo por Constantees (plegado de Constantees)
Arbol simplify_Constantes(Arbol rais);

// Genera un arbol aleatorio permitiendo que las ramas terminen antes de `max_profundidad`
Arbol crecimiento_aleatorio(int max_profundidad, std::size_t variable_count, std::mt19937_64& rng);

// Genera un arbol completo donde todas las ramas llegan hasta `exact_profundidad`
Arbol crecimiento_completo(int profundidad_exacta, std::size_t variable_count, std::mt19937_64& rng);

// Codigo de operacion para ejecutar un arbol aplanado de forma lineal sin llamadas virtuales
enum class FlatOpcode : std::uint8_t {
    Constant,
    Variable,
    Sqrt,
    Add,
    Subtract,
    Multiply,
    Divide
};

// Instruccion compacta de una secuencia lineal (orden postfijo) generada desde un Node
struct FlatInstruction {
    FlatOpcode opcode = FlatOpcode::Constant;
    double constant_value = 0.0;
    std::size_t variable_indice = 0;
};

// Representacion plana de un arbol de expresiones lista para evaluarse por bloques
struct FlatProgram {
    std::vector<FlatInstruction> instructions;
    std::size_t max_stack_depth = 1;
};

// Convierte un arbol `Node` en una secuencia plana de instrucciones para evaluacion rapida
FlatProgram compile_flat_program(const Nodo& rais);

// Evalua un bloque de filas usando un programa aplanado y escribe las salidas en `output_buffer`
void evaluate_flat_chunk(const FlatProgram& program,
                          const double* const* filas,
                          std::size_t variable_count,
                          std::size_t row_count,
                          double* output_buffer);

// Calcula el Error Cuadratico Medio (MSE) evaluando por bloques (chunks) sobre el dataset,
// con soporte de corte temprano exacto cuando se especifica `max_mse_cut`
double fitness(const Nodo& rais, const Dataset& data, double max_mse_cut = std::numeric_limits<double>::infinity());

// Cruza dos arboles clonandolos e intercambiando un subarbol al azar entre ambos
std::pair<Arbol, Arbol> crossover(const Nodo& parent_a, const Nodo& parent_b, std::mt19937_64& rng);

// Muta un arbol clonandolo y sustituyendo un subarbol elegido al azar por uno nuevo
Arbol mutation(const Nodo& parent, std::size_t variable_count,
              std::mt19937_64& rng, int new_subArbol_max_profundidad = 3);

// Cruza dos arboles verificando antes de clonar que ambos hijos respeten `max_profundidad`
std::pair<Arbol, Arbol> profundidad_protected_crossover(const Nodo& parent_a, const Nodo& parent_b, int max_profundidad, std::mt19937_64& rng); //ultimo parametro es la generacion pseudoaleatoria

// Muta un arbol verificando antes de clonar que el hijo respete `max_profundidad`
Arbol profundidad_protected_mutation(const Nodo& parent, std::size_t variable_count, int max_profundidad, std::mt19937_64& rng);

// Parametros de configuracion para ejecutar el ciclo evolutivo completo
struct GPOptions {
    std::size_t population_size = 100; // Tamano de la poblacion (debe ser multiplo de 4 y >= 4)
    int max_profundidad = 7;                // Profundidad maxima permitida para los arboles
    std::size_t generations = 10;      // Numero de generaciones a ejecutar
    std::uint64_t seed = 5;          // Semilla para reproducibilidad determinista
    bool fold_Constantes = true;       // Activa o desactiva el plegado de Constantees
    bool early_cut = true;            // Activa o desactiva el corte temprano en fitness
    bool order_by_parent = true;      // Activa o desactiva ordenar padres por calificacion
    bool skip_duplicates = true;      // Activa o desactiva reutilizar MSE en mutaciones identicas
    std::function<void(std::size_t generation, double best_mse)> on_generation; // Callback por generacion
};

// Resultado final devuelto por `full_gp`
struct GPResult {
    Arbol best;                                       // Mejor arbol encontrado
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
    int profundidad = 0;
    std::size_t Arbols = 0;
    std::size_t resident_Arbols = 0;
    std::size_t crossovers = 0;
    double seconds = 0.0;
    double mean_seconds_per_crossover = 0.0;
    double mean_Nodos_per_Arbol = 0.0;
};

// Mide exclusivamente el tiempo de ejecucion de `crossover`
CrossoverTiming benchmark_crossover(std::size_t Arbols, int profundidad,
                                      std::size_t variables,
                                      std::uint64_t seed = 5,
                                      std::size_t batch_pairs = 0);

// Ejecuta pruebas basicas de verificacion del modulo
void run_tests();

} // namespace gp