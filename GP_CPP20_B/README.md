# Programación Genética (GP) — Implementación B, C++20

Versión **convencional de bajo nivel**. Cada nodo es un objeto de C++ de una clase
distinta según su tipo, enlazado con `std::unique_ptr`; clonar copia nodo por nodo.
Implementa todas las partes del manual: árboles, `expresion`, `eval`, MSE, crecimiento
aleatorio y completo, clonación, crossover, mutación, versiones protegidas, GP completo,
benchmarks y pruebas. Compite en la categoría 1 (la más rápida convencional).

> **Versión descrita:** la del 29 de noviembre de 2026. Raúl reescribió B el 27 de noviembre
> y el 29 tradujo los nombres del código al español. Ese mismo día se corrigieron cuatro
> cosas para que B siga hablando el mismo "idioma" que A, C y los scripts (ver
> [Cambios del 29 de noviembre](#cambios-del-29-de-noviembre)). La versión anterior de B
> (asignador propio, nodo de 32 bytes, evaluación sin saltos, etc.) ya no está en el código;
> `docs/README.md` la conserva como historial.

## Compilar

### Visual Studio (Windows)

1. Archivo → Abrir → Carpeta, y elige `GP_CPP20_B`. Visual Studio reconoce `CMakeLists.txt`.
2. Elige la configuración **x64-Release**.
3. Compilar → Compilar todo.

El ejecutable queda en **`GP_CPP20_B\out\build\x64-release\gp_b.exe`**, junto con una copia
de la carpeta `data`. Esa es la ruta que hay que pasarles a los scripts y a
`verificar_con_b.jl`.

### Línea de comandos

```powershell
# Developer PowerShell de Visual Studio, desde GP_CPP20_B
cl /std:c++20 /O2 /GL /EHsc /W4 /I include src\main.cpp src\gp.cpp /link /LTCG /OPT:REF /OPT:ICF /OUT:gp_b.exe
```

```bash
# Linux o cualquier sistema con CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

`CMakeLists.txt` configura:

| Compilador | Opciones de Release |
|---|---|
| MSVC | `/O2 /GL` y `/LTCG /OPT:REF /OPT:ICF` al enlazar |
| clang-cl | `-O3 -ffp-contract=off` |
| g++ / clang | `-O3 -flto -ffp-contract=off` |

- `-ffp-contract=off` impide que el compilador fusione una multiplicación y una suma en una
  sola instrucción (FMA). Así el MSE sigue siendo idéntico bit a bit al de A y C.
- `-DGP_AVX2=ON` agrega instrucciones AVX2 (`/arch:AVX2` o `-mavx2`). Está apagado por
  defecto.

## Uso

```powershell
$b = "GP_CPP20_B\out\build\x64-release\gp_b.exe"
& $b --test
& $b --bench-crossover --trees=10000 --depths=7,9,10,12,15 --variables=2
# GP completo: un comando por profundidad, 100 generaciones
& $b --bench-gp --data=datos\dataset3a.csv --population=5000 --depths=7 --generations=100 --history=historial_B_7.csv
& $b --eval-file --file=arboles.txt --data=datos\dataset3a.csv
& $b --export-trees --count=100 --depth=6 --variables=2 --seed=1 [--full]
```

| Opción | Por defecto | Significado |
|---|---|---|
| `--data=archivo.csv` | `./data/dataset1a.csv` | Dataset: `x1,...,xn,y`, encabezado opcional |
| `--population=N` | 5000 | Tamaño de la población (múltiplo de 4) |
| `--depths=7,9,12` | `7,9,12` (GP) y `7,9,10,12,15` (crossover) | Profundidades a medir |
| `--generations=G` | 100 | Generaciones del GP |
| `--seed=S` | 5 | Semilla de `std::mt19937_64` |
| `--history=archivo` | — | Mejor MSE de cada generación (ver "Formato de salida") |
| `--trees=T` | 10000 | Árboles del benchmark de crossover |
| `--batch-pairs=K` | 0 | Parejas de padres en memoria a la vez (0 = los 10,000; 2500 = 5,000) |
| `--count=N`, `--depth=D`, `--variables=V`, `--full` | 100, 5, 2, no | Para `--export-trees` |
| `--no-fold`, `--no-cut`, `--no-order`, `--no-dup` | — | Apagan optimizaciones (ver la sección de optimizaciones) |
| `--quiet` | — | No mostrar el avance por generación |

`--bench-gp` muestra por stderr una línea por generación con el mejor MSE y el tiempo que
lleva, y descuenta del cronómetro el tiempo de imprimirla. Al final de cada profundidad
dice cuánto descontó.

### Formato de salida

`--bench-gp`, `--bench-crossover` e `--history` escriben CSV con las mismas columnas que A y
C: una línea de encabezado y una línea por profundidad (o por generación).

| Modo | Encabezado |
|---|---|
| `--bench-gp` | `depth,population,generations,elapsed_seconds,best_mse,best_expression` |
| `--bench-crossover` | `depth,trees,resident_trees,crossovers,elapsed_seconds,mean_seconds_per_crossover,mean_nodes` |
| `--history` | `depth,generation,best_mse` (MSE con 17 dígitos; la generación 0 es la población inicial) |

Por ejemplo:

```
depth,population,generations,elapsed_seconds,best_mse,best_expression
7,5000,100,<segundos>,<mejor MSE>,"<mejor expresión>"
```

Los scripts de `benchmarks\` toman el encabezado y le agregan las columnas `impl` y `seed`,
así que `gp_B.csv`, `crossover_B.csv` y `gp_historial_B.csv` se abren como tabla junto a los
de A y C. Del 28 al 29 de noviembre B separó las columnas con `||`; ya volvió a CSV.

`--eval-file` (`MSE<TAB>profundidad<TAB>nodos<TAB>expresión`, MSE con 17 dígitos) y
`--export-trees` (una expresión por línea, constantes con 17 dígitos) siguen en el formato
común de A, B y C.

## Representación

| Clase | Qué es |
|---|---|
| `Nodo` | Clase base abstracta. Métodos virtuales: `tipo`, `eval_fila`, `eval_chunk`, `expresion`, `clone`, `num_Nodo`, `profundidad`, `espacio_de_hijos` |
| `ConstanteNodo` | Hoja con un número |
| `VariableNodo` | Hoja que lee la columna `indice_col_` (0 → `x1`) |
| `RaizCNodo` | Raíz cuadrada protegida, con un hijo |
| `OpBinariaNodo` | Base de los operadores con dos hijos; cada subclase define `apply` y su símbolo |
| `SumaNodo`, `RestaNodo`, `MultiplicaNodo`, `DivideNodo` | Los cuatro operadores binarios (la división es protegida) |

- `Arbol` es `std::unique_ptr<Nodo>`.
- Cada clase devuelve su etiqueta `TipoNodo` (un byte). Con ella el código usa
  `static_cast` en un `switch` en vez de `dynamic_cast`.
- Los nodos se crean con `std::make_unique` (memoria del sistema, sin asignador propio).

### Funciones del manual

| Manual | En B |
|---|---|
| `expression()` | `Nodo::expresion(precision)` |
| `eval(vector)` | `Nodo::eval(x)` → `eval_fila` |
| fitness (MSE) | `fitness(arbol, data, corte)` |
| `grow_random` / `grow_full` | `crecimiento_aleatorio` / `crecimiento_completo` |
| `clone` | `clone(arbol)` y `Nodo::clone()` |
| `crossover`, `mutation` | `crossover`, `mutation` |
| Versiones protegidas | `profundidad_protected_crossover`, `profundidad_protected_mutation` |
| `full_gp` | `full_gp(data, opciones)` |
| Benchmarks | `benchmark_crossover`; `--bench-gp` en `main.cpp` |
| Lectura del formato común | `parse_expresion(texto)` |

## Evaluación

- `fitness` recorre el dataset en **bloques de 64 filas** (`kChunkSize`). En cada bloque,
  `eval_chunk` recorre el árbol una sola vez: cada nodo llena un arreglo de 64 valores, y
  un operador binario combina el arreglo de su hijo izquierdo con el del derecho
  (operaciones vectoriales sobre 64 filas).
- El error se suma **fila por fila, en el orden de las filas**, como en A y C. Si la suma
  deja de ser finita, el MSE es `+Inf`.
- División protegida: `a / (|b| < 1e-12 ? 1e-12 : b)`. Raíz protegida:
  `sqrt(x < 0 ? 0 : x)`, que **conserva NaN** igual que A y C.
- `eval_fila` evalúa una sola fila por recursión (la usan `Nodo::eval` y las pruebas).
- `gp.hpp` declara `FlatProgram`, `compile_flat_program` y `evaluate_flat_chunk` (una lista
  postfija), pero **no están implementadas** en `gp.cpp` ni se usan.

## GP completo (`run_gp_internal`)

1. **Población inicial:** N árboles `crecimiento_completo`, plegados (si el plegado está
   activo) y evaluados.
2. **En cada generación:**
   1. Ordena la población por MSE (`std::sort`) y guarda el mejor MSE.
   2. **Torneo binario:** N veces, dos individuos al azar; gana el de menor MSE (en empate,
      el primero). Los ganadores forman la bolsa de padres.
   3. **Selección de padres:** con `--no-order`, al azar de la bolsa, como dice el manual.
      **Por defecto**, la bolsa se ordena por MSE y los padres se toman **en orden**: los
      N/4 crossovers usan la mejor mitad de la bolsa y las N/2 mutaciones la peor mitad.
   4. **N/4 crossovers protegidos** (N/2 hijos) y **N/2 mutaciones protegidas**. Cada hijo
      se pliega y se evalúa con el corte temprano.
   5. **Reemplazo 50/50:** la mejor mitad de la población y la mejor mitad de los hijos
      (`std::partial_sort`).
3. Devuelve una copia del mejor árbol, su MSE y el mejor MSE de cada generación.

`benchmark_gp` corre lo mismo y además mide el tiempo de cada etapa (inicialización,
fitness, crossover, mutación, selección y reemplazo).

## Operadores genéticos

- **`crossover`:** clona los dos padres, enumera sus puntos de corte en preorden, elige uno
  al azar en cada uno e intercambia los subárboles.
- **`mutation`:** clona al padre y reemplaza un subárbol al azar por uno nuevo de
  `crecimiento_aleatorio` (profundidad de 0 a 3 por defecto).
- **`profundidad_protected_crossover`:** recorre cada padre una vez para anotar la
  profundidad y la altura de cada nodo. Después hace hasta 128 intentos, cada uno en O(1):
  el par `i <-> j` sirve si `prof_A(i) + altura_B(j) <= max` y
  `prof_B(j) + altura_A(i) <= max`. Solo clona a los padres cuando encuentra un par válido.
  Si ninguno sirve, intercambia las raíces.
- **`profundidad_protected_mutation`:** hace hasta 128 intentos. En cada uno elige un nodo
  al azar y una profundidad al azar **de 0 a `max_depth`**, genera el subárbol y lo acepta
  si cabe. Si ningún intento sirve, devuelve una copia del padre. (A y C, en cambio,
  sortean la profundidad entre 0 y el presupuesto que queda en ese nodo, así que nunca
  fallan.)

## Optimizaciones y si cambian el resultado

La ayuda de `gp_b` dice que las cuatro dan el mismo resultado. **En esta versión solo
`--no-dup` lo cumple.** Las otras tres cambian qué hace el algoritmo, no solo cuánto
tarda:

| Opción | Qué hace la optimización | ¿Mismo resultado al apagarla? |
|---|---|---|
| plegado (`--no-fold`) | `simplify_Constantes` **reemplaza en el árbol** cada subárbol sin variables por una constante. Los árboles quedan con menos nodos, así que cambian los puntos de corte y la expresión impresa | **No** |
| corte temprano (`--no-cut`) | El umbral es el MSE del **peor padre**. Un hijo que lo pasa deja de evaluarse y recibe ese umbral como MSE (no `+Inf`). Si menos de N/2 hijos quedan bajo el umbral, alguno sobrevive con un MSE que no es el suyo | **No** |
| orden (`--no-order`) | Ordena la bolsa de padres y los toma en orden, en vez de al azar (ver "GP completo") | **No** |
| hijos idénticos (`--no-dup`) | Si el hash de 64 bits de un hijo de **mutación** es igual al de su padre, recibe el MSE del padre sin evaluarse | Sí |

Comprobado el 29 de noviembre con dataset3a, población 400, profundidad 6, 15
generaciones y semilla 3 (g++). Mejor MSE final:

| Corrida | Mejor MSE |
|---|---|
| Todo activo | 0.43538098834057054 |
| `--no-fold` | 0.39835404364597721 |
| `--no-cut` | 0.41592226142774003 |
| `--no-order` | 0.42222661744948958 |
| `--no-dup` | 0.43538098834057054 (igual) |

**El plegado y el manual.** El plegado no cambia el MSE de ningún árbol: en 8,000 árboles
con dataset3a, el MSE antes y después de plegar es igual bit a bit. Lo que cambia es el
árbol que pasa a la siguiente generación, y eso choca con dos puntos del manual:

- **Parte 4 C** pide la población inicial "100% full method", y **Parte 2 A** dice que en
  `grow_full` todas las hojas quedan a la profundidad pedida. Con el plegado, la población
  inicial de B ya no es así. Con semilla 5 y 2 variables (5,000 árboles):

  | Profundidad | Árboles que ya no son completos | Nodos promedio antes → después |
  |---|---|---|
  | 7 | 99.8% (2 quedan reducidos a una sola constante) | 137.0 → 115.4 (15.7% menos) |
  | 9 | 100% | 445.1 → 375.8 (15.6% menos) |
  | 12 | 100% | 2615.1 → 2206.5 (15.6% menos) |

- **Parte 4 A** dice cómo se crean los hijos (crossover o mutación) y **Parte 5 B** pide que
  los operadores conserven el mismo comportamiento en A, B y C. B agrega un paso más: después
  de cada crossover y cada mutación simplifica al hijo. Por eso B hace corridas distintas a
  las de A y C, y trabaja con árboles más chicos que otro B que siga el algoritmo tal cual.

Para que el plegado y el corte volvieran a ser exactos, como en C, el plegado tendría que
guardar el valor sin cambiar el árbol, y un hijo cortado tendría que recibir `+Inf`, con el
umbral en el (N/2)-ésimo mejor hijo y no en el peor padre.

## Benchmark de crossover

- Genera los padres con `crecimiento_completo` (fuera del cronómetro). Por defecto los
  10,000 están en memoria a la vez; `--batch-pairs=2500` deja 5,000.
- Cronometra los N/2 llamados a `crossover` (sin protección).
- **Cada hijo se destruye dentro del cronómetro**, al terminar su iteración. A y C liberan
  a los hijos cada 16 cruces, fuera del cronómetro, como se acordó; así que los tiempos de
  B incluyen trabajo que los de A y C no.

## Verificación

- **`gp_b --test`** comprueba cinco cosas: el conteo de nodos de una expresión, que el
  plegado la reduzca de 9 a 7 nodos, su profundidad, un MSE exacto y que `benchmark_gp`
  corra.
- **`GP_JL_C\tools\verificar_con_b.jl`** hace que B genere árboles y que A, B y C evalúen
  los mismos árboles en tres datasets, y compara el MSE bit a bit:

  ```powershell
  julia --startup-file=no GP_JL_C\tools\verificar_con_b.jl C:\proyecto\GP_CPP20_B\out\build\x64-release\gp_b.exe C:\proyecto\GP_JL_A_v6 C:\proyecto\datos\dataset3a.csv
  ```

  El 29 de noviembre dio 0 diferencias con dataset3a y con el dataset de valores extremos,
  y 11 en el de desborde. Eran de B (la raíz protegida convertía NaN en 0) y ya se
  corrigieron; falta repetir la verificación con el ejecutable nuevo.
- B no se puede comparar corrida contra corrida con A y C: usa otro generador
  (`std::mt19937_64`) y, además, varias de sus optimizaciones cambian el algoritmo.

## Reglas del manual

- Raíz a profundidad 0; `crecimiento_completo(d)` pone todas las hojas a profundidad d.
- Terminales: variables (repetibles) y constantes uniformes en [-1, 1).
- Operadores: +, −, ×, división protegida y raíz protegida.
- Selección por torneo binario; 50% de hijos por crossover y 50% por mutación; reemplazo
  con la mejor mitad de la población y la mejor mitad de los hijos.
- Población inicial 100% `crecimiento_completo`.
- MSE: menor es mejor; un resultado no finito vale `+Inf`.
- Un solo hilo, sin paralelismo.

Diferencias con A y C que conviene explicar en el reporte: la selección de padres en orden
(si no se usa `--no-order`), la mutación protegida con reintentos, el plegado que cambia el
árbol, el corte que no es exacto y el ordenamiento no estable (`std::sort` y
`std::partial_sort`), que en empates puede dejar a los individuos en otro orden.

## Cambios del 29 de noviembre

**Traducción (Raúl).** Los nombres del código pasaron al español: `Nodo`, `Arbol`,
`crecimiento_completo`, `profundidad`, etc.

**Arreglos posteriores**, para que B compile y siga siendo compatible con A, C y los scripts
(los nombres internos quedaron en español):

| Arreglo | Por qué |
|---|---|
| El campo `Arbol Arbol;` de `Individual` pasó a `Arbol arbol;` | g++ no acepta un campo con el mismo nombre que su tipo |
| El lector de expresiones vuelve a reconocer `sqrt(` (la traducción lo había cambiado a `RaizC(`) | B escribe `sqrt(...)`, así que no podía leer ni sus propias expresiones; `--eval-file` fallaba |
| Volvieron las opciones `--trees`, `--depth` y `--export-trees`, y los encabezados `depth`, `trees`, `mean_nodes` y `best_expression` | Los usan los scripts y `verificar_con_b.jl` |
| La raíz protegida pasó de `x > 0 ? x : 0` a `x < 0 ? 0 : x` (evaluación y plegado) | La forma anterior convertía NaN en 0; A y C lo conservan. Era la causa de las 11 diferencias |
| `--bench-gp`, `--bench-crossover` e `--history` volvieron a escribir CSV (antes, columnas separadas con `||`) | Los scripts de `benchmarks\` esperan CSV; con `||` los archivos de B no se podían abrir como tabla |

**Lo que ya no está** (respecto a la versión del 26 de noviembre): el asignador propio de
nodos (`NodePool`), el nodo de 32 bytes, la evaluación sin saltos, los árboles generados en
preorden, clonar y anotar los cortes en una sola pasada, el plegado sin modificar el árbol,
el corte temprano exacto, el reemplazo con orden estable, la detección de hijos idénticos en
el crossover y la semilla al azar cuando no se da `--seed`.

## Archivos

- `include/gp.hpp`: clases de nodos, `Dataset`, opciones y declaraciones.
- `src/gp.cpp`: nodos, lectura de expresiones y CSV, fitness, operadores, GP completo,
  benchmarks y pruebas.
- `src/main.cpp`: línea de comandos.
- `data/`: `ejemplo.csv` y los datasets del profesor (`dataset1a.csv`, `dataset2.csv`,
  `dataset3a.csv`).
- `CMakeLists.txt`, `CMakePresets.json`: proyecto para Visual Studio, GCC y Clang.
