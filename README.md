# Proyecto final: Programación Genética (A, B y C)

Tres implementaciones del mismo sistema de programación genética (regresión simbólica con
árboles), con las reglas del manual y verificadas entre sí:

| Carpeta | Implementación | Categoría del torneo |
|---|---|---|
| [`GP_JL_A_v6/`](GP_JL_A_v6/) | A: convencional de alto nivel (Julia), sexta versión | no compite (referencia) |
| [`GP_CPP20_B/`](GP_CPP20_B/) | B: convencional de bajo nivel (C++20), una clase por tipo de nodo | 1: más rápida convencional |
| [`GP_JL_C/`](GP_JL_C/) | C: no convencional, toda la población en un solo grafo (Julia) | 2: más rápida no convencional |

**Para entender el proyecto empieza por [`docs/README.md`](docs/README.md):** explica, con
diagramas, qué es un individuo, el MSE, cada función del manual y las técnicas de
eficiencia de A, B y C, con sus mediciones. Cada carpeta tiene su propio README con los
detalles y los comandos.

- `benchmarks\benchmark_A.ps1`, `benchmark_B.ps1` y `benchmark_C.ps1`: el benchmark de cada
  implementación por separado, como lo pide el manual (crossover con 10,000 árboles en
  profundidades 7, 9, 10, 12 y 15; GP completo con población 5,000 en profundidades 7, 9 y 12),
  con 100 generaciones, semilla 5 por defecto, un proceso por profundidad y el mejor MSE de
  cada generación (en pantalla mientras corre y en un archivo). Comandos, parámetros y cómo
  leer los resultados: [`benchmarks/LEEME_benchmarks.txt`](benchmarks/LEEME_benchmarks.txt).
- `correr_benchmarks.ps1`: las tres implementaciones juntas, con la verificación cruzada
  entre A, B y C antes de medir (Windows).
- `verificar_cambios.ps1`: verifica el último cambio de C (lista postfija y cache al
  reusarse): pruebas y GP completo con y sin el cambio; el MSE de cada generación debe ser igual.
- `Claude outputs/GPC_comentado.jl`: copia de `GP_JL_C/src/GPC.jl` con comentarios
  explicativos (sin las líneas `#>` es idéntica al original).

**Verificación cruzada:** `GP_JL_C/tools/cross_check.jl` comprueba que A y C, con la misma
semilla, dan exactamente la misma corrida. `GP_JL_C/tools/verificar_con_b.jl` comprueba que
A, B y C dan el mismo MSE, bit a bit, para los mismos árboles. Ver el README de C.

**Optimizaciones que se pueden apagar.**

- **En C** todas dan exactamente el mismo resultado; solo cambia el tiempo: `--no-fold`
  (plegado de constantes), `--no-cut` (corte temprano exacto), `--no-order` (evaluar
  primero los hijos de mejores padres), `--no-dup` (hijos idénticos a su padre reciben su
  MSE sin evaluarse), `--no-tape` (recursión en vez de lista postfija),
  `--reuse-min-size=0` (sin cache en los subárboles chicos que se reusan) y `--no-vector`
  (fila por fila en vez de operaciones vectoriales de 64 filas; el profesor aceptó las
  operaciones vectoriales).
- **En B** existen las mismas cuatro primeras banderas, pero en la versión actual
  `--no-fold`, `--no-cut` y `--no-order` **cambian la corrida**: el plegado modifica el
  árbol, el corte no es exacto y el orden cambia cómo se eligen los padres. Solo `--no-dup`
  da el mismo resultado. Detalles en [`GP_CPP20_B/README.md`](GP_CPP20_B/README.md).
- A no tiene banderas de optimización.

Los scripts de benchmark apagan `--no-fold`, `--no-cut` y `--no-dup` con `-SinPendientes`. El detalle y las
mediciones están en [`docs/README.md`](docs/README.md#5-catálogo-de-técnicas-de-eficiencia).

**Formato de salida de B.** Desde el 28 de noviembre, `--bench-gp`, `--bench-crossover` e
`--history` de B separan las columnas con `||` en vez de comas, así que los archivos CSV que
arman los scripts para B no se pueden abrir como tabla. A y C siguen escribiendo CSV.
