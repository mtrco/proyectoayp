# Programación Genética (GP) — Implementación A (v6), Julia

Versión **convencional de alto nivel**. Usa la jerarquía de tipos del manual y es la
**referencia** del proyecto: no compite en el torneo, y C reproduce exactamente sus
corridas, lo que sirve para verificar C. Implementa todas las partes del manual.

Es la sexta versión de A (`GP_JL_A_v6`), derivada de la v5. Reemplazó a la carpeta
`GP_JL_A` el 29 de noviembre de 2026. Respecto a la A original, el árbol, los operadores
genéticos y el consumo del generador son los mismos; lo que cambió es **cómo se evalúa el
MSE dentro del GP** y que el clon para crossover y mutación comparte las hojas.

> Que la evaluación postfija por bloques (abajo) cuente como "convencional" es decisión del
> profesor. `fitness`, `--eval-file` y la verificación cruzada usan la evaluación clásica,
> fila por fila.

## Uso

Desde la raíz del repositorio:

```powershell
julia --startup-file=no -O3 GP_JL_A_v6\main.jl --test
julia --startup-file=no -O3 GP_JL_A_v6\main.jl --bench-crossover --trees=10000 --depths=7,9,10,12,15 --variables=2
# GP completo: un comando por profundidad, 100 generaciones
julia --startup-file=no -O3 GP_JL_A_v6\main.jl --bench-gp --data=datos\dataset3a.csv --population=5000 --depths=7 --generations=100 --seed=5 --history=historial_A_7.csv
julia --startup-file=no -O3 GP_JL_A_v6\main.jl --eval-file --file=arboles.txt --data=datos\dataset3a.csv
julia --startup-file=no -O3 GP_JL_A_v6\main.jl --export-trees --count=100 --depth=6 --variables=2 --seed=1 [--full]
```

| Opción | Por defecto | Significado |
|---|---|---|
| `--data=archivo.csv` | `GP_JL_A_v6/data/ejemplo.csv` | Dataset: `x1,...,xn,y`, encabezado opcional |
| `--population=N` | 5000 | Tamaño de la población (múltiplo de 4) |
| `--depths=...` | `7,9,12` (GP) y `7,9,10,12,15` (crossover) | Profundidades a medir |
| `--generations=G` | 100 | Generaciones del GP (lo acordado; el manual no lo fija) |
| `--seed=S` | 5 | Semilla de `Xoshiro` |
| `--history=archivo.csv` | — | CSV `depth,generation,best_mse` (17 dígitos), escrito fuera del cronómetro; la generación 0 es la población inicial |
| `--trees=T`, `--batch-pairs=K` | 10000, 0 | Benchmark de crossover (0 = los 10,000 padres a la vez; 2500 = 5,000) |
| `--count`, `--depth`, `--variables`, `--full` | 100, 5, 2, no | Para `--export-trees` |
| `--quiet` | — | No mostrar el avance por generación |

- `--bench-gp` y `--bench-crossover` escriben **CSV** por stdout. El avance por generación
  sale por stderr y su tiempo se descuenta del cronómetro.
- Antes de cronometrar se hace una corrida pequeña de calentamiento, para que la
  compilación JIT de Julia no se cuente.
- `--eval-file` imprime `MSE<TAB>profundidad<TAB>nodos<TAB>expresión` (MSE con 17 dígitos) y
  `--export-trees` una expresión por línea sin pérdida: el formato común con B y C.

## Representación

| Tipo | Qué es |
|---|---|
| `NodeConstant` (inmutable) | Hoja con un número |
| `NodeVariable` (inmutable) | Hoja que lee `x[index]` (1 → `x1`) |
| `NodeInternal` (mutable) | Operador (`ADD`, `SUB`, `MUL`, `DIV`, `SQRT`) con `left` y `right` (`nothing` en la raíz cuadrada) |

Los hijos se declaran con la unión concreta `Union{NodeInternal, NodeVariable,
NodeConstant}` y no con el tipo abstracto `Node`: así Julia sabe al compilar qué método
llamar y la recursión no paga despacho dinámico.

| Manual | En A |
|---|---|
| `expression()` | `expression(n, precision)` |
| `eval(vector)` | `evaluate(n, x)` (`eval` es una palabra reservada de Julia) |
| fitness (MSE) | `fitness(arbol, data)` |
| `grow_random` / `grow_full` | `grow_random` / `grow_full` |
| `clone` | `clone(n)`: copia profunda, nodo por nodo |
| `crossover`, `mutation` y versiones protegidas | `crossover`, `mutation`, `depth_protected_crossover`, `depth_protected_mutation` |
| `full_gp` y benchmarks | `full_gp`, `benchmark_crossover`, `--bench-gp` |

## Evaluación

Hay dos evaluadores, con el mismo resultado bit a bit:

- **`fitness` (referencia):** el pseudocódigo del manual. Para cada fila llama a
  `evaluate`, que recorre el árbol recursivamente, y suma el error al cuadrado en orden. Lo
  usan `--eval-file`, la verificación cruzada y las pruebas.
- **`_fitness_fast` (el que usa `full_gp`):**
  1. Traduce el árbol a una **lista postfija** de instrucciones (`_compile_node!`). Al
     traducir, pliega los subárboles sin variables en una constante y **fusiona**
     instrucciones: un operador con una constante (`x + c`, `c - x`, `x / c`, …) o con una
     variable a la derecha (`… * x2`) es una sola instrucción.
  2. Ejecuta la lista por **bloques de 512 filas** (`TILE_SIZE`). Cada lugar de la pila es
     una columna de 512 valores, y cada instrucción es un ciclo `@simd` sobre esas filas
     (operaciones vectoriales). Las columnas del dataset están seguidas en memoria
     (`Dataset.cols`).
  3. Suma el error **fila por fila, en el orden de las filas**, igual que `fitness`.
- Las operaciones son las mismas (división y raíz protegidas incluidas, y la raíz
  conserva NaN), y el orden de la suma también. Solo cambia cuándo se calcula cada
  predicción. Por eso el MSE es idéntico; las pruebas lo comparan con `isequal`.
- La lista, sus argumentos y la pila viven en un `EvalWorkspace` que se reserva una vez por
  corrida.

## Operadores genéticos

- **Clonar para operar** (`_clone_slots!`): en el mismo recorrido copia los nodos internos
  y anota cada punto de corte con su profundidad y la altura de su subárbol, en preorden.
  Las hojas no se copian, se comparten: son inmutables, así que compartirlas es seguro.
  `clone`, la función pública del manual, sigue copiando todo.
- **Crossover protegido:** hasta 128 intentos. Cada intento se revisa en O(1): el par
  `i <-> j` sirve si `prof_A(i) + altura_B(j) <= max` y `prof_B(j) + altura_A(i) <= max`. Si
  ninguno sirve, intercambia las raíces.
- **Mutación protegida:** elige un nodo al azar y genera con `grow_random` un subárbol de
  profundidad entre 0 y lo que queda hasta `max_depth`.
- Las listas de puntos de corte se reutilizan entre llamadas.

## GP completo

Población inicial 100% `grow_full`; torneo binario repetido (en empate gana el primero);
N/4 crossovers protegidos (N/2 hijos) y N/2 mutaciones protegidas con padres sacados al
azar de la bolsa; reemplazo con la mejor mitad de la población y la mejor mitad de los
hijos, con **orden estable** (`MergeSort`). A no tiene corte temprano, ni orden de
evaluación, ni detección de hijos idénticos: evalúa a todos los hijos completos.

## Verificación

- **`--test`** comprueba `expression`, `evaluate`, MSE (también la tabla del manual),
  operadores protegidos, lectura de texto y CSV, generación (profundidades y probabilidades),
  crossover y mutación (padres intactos, profundidad máxima) y el GP completo. Además, en la
  v6:
  - `_fitness_fast` igual a `fitness` con `isequal` en 160 árboles, en casos especiales
    (raíz de un negativo, división entre 0, `Inf - Inf`, `sqrt(-0.0)`) y en datasets de
    511, 512, 513, 961 y 1,025 filas (los bordes de los bloques de 512);
  - que evaluar no modifique el árbol;
  - que el clon con hojas compartidas tenga los mismos puntos de corte, en el mismo orden,
    que el clon completo, y que modificarlo no toque al padre.
- **`GP_JL_C\tools\cross_check.jl`**: A y C con la misma semilla generan los mismos árboles
  y los mismos hijos, evalúan igual y dan la misma corrida del GP.
- **`GP_JL_C\tools\verificar_con_b.jl`**: A, B y C evalúan los mismos árboles con el mismo
  MSE bit a bit. El 29 de noviembre A y C coincidieron en los 3,280 árboles.

Las dos herramientas reciben la ruta de A (por defecto buscan `GP_JL_A_v6` junto a
`GP_JL_C`):

```powershell
julia --startup-file=no GP_JL_C\tools\cross_check.jl C:\proyecto\GP_JL_A_v6 C:\proyecto\datos\dataset3a.csv
```

## Archivos

- `src/GPA.jl`: tipos, texto, evaluación (referencia y postfija), operadores, GP, benchmark
  y pruebas.
- `main.jl`: línea de comandos.
- `data/ejemplo.csv`: datos ilustrativos.
