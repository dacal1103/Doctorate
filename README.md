# DBSCAN + Huff + solver exacto para el TSP

Metaheurística de descomposición recursiva para el problema del agente viajero (TSP).

## La idea

1. Se aplica **DBSCAN** sobre los nodos.
2. Los puntos que quedan fuera de todo clúster (ruido) se asignan a un clúster con el
   **modelo de Huff**: `P_ij ∝ A_j^α / d_ij^λ`, con `A_j` el tamaño del clúster.
3. Cada clúster se resuelve con un **solver exacto** (óptimo garantizado).
4. Si un clúster es demasiado grande para el solver exacto, **se vuelve a hacer
   clustering** sobre él (recursión) hasta que todos los trozos son resolubles.

## Decisiones de diseño que la idea dejaba abiertas

Estas partes no estaban definidas en la idea original y se eligieron al implementarla.
Todas son parámetros y se pueden cambiar.

| Decisión | Qué se hizo | Parámetro |
|---|---|---|
| Elección de `eps` | Adaptativa en cada nivel: se recorren cuantiles de la k-distancia de mayor a menor y se toma el primer `eps` que deja ≥ 2 clústeres y ninguno con más de `max_frac` de los puntos | `min_samples=4`, `max_frac=0.75` |
| Si DBSCAN no logra partir | Se relaja `min_samples` hasta 2; último recurso: bisección con k-means | — |
| Modelo de Huff | Atractivo = tamaño del clúster, distancia al centroide, asignación al clúster más probable (o sorteo según `P_ij`) | `huff_lambda=2`, `huff_alpha=1`, `huff_dist`, `huff_mode` |
| Cuándo un clúster "es muy grande" | Más de `max_exact` nodos | `max_exact=12` |
| Solver exacto | Held-Karp (programación dinámica) hasta 13 nodos; por encima, programación entera con cortes de subtour (HiGHS) | `dp_limit=13` |
| **Cómo se unen los clústeres** | `"merge"`: tour cerrado óptimo en cada clúster y fusión de tours quitando una arista de cada uno. `"path"`: orden de clústeres por TSP sobre centroides, nodos de entrada/salida por par más cercano y camino hamiltoniano óptimo dentro de cada clúster | `join="merge"` |

## Uso

```bash
pip install -e ".[bench]"
```

```python
from dbscan_huff_tsp import DBSCANHuffTSP
from dbscan_huff_tsp.tsplib import load_tsplib

name, X = load_tsplib("data/tsplib/pr439.tsp")
res = DBSCANHuffTSP(max_exact=12, huff_lambda=2.0).solve(X)
print(res.length, res.tour[:10], res.stats["leaves"])
```

## Reproducir los experimentos

```bash
python -m pytest                                   # pruebas
python scripts/make_synthetic.py data/synthetic    # instancias sintéticas (ya incluidas)
python scripts/benchmark.py --out results/benchmark.csv
python scripts/report.py results/benchmark.csv results
python scripts/plot_tour.py data/synthetic/C500.tsp results/tour_C500.png
```

## Resultados

23 instancias: 20 de TSPLIB con óptimo conocido (52 a 2,392 nodos) y 3 sintéticas con
clústeres gaussianos más puntos dispersos (referencia: LKH). El gap es la distancia
porcentual al óptimo. Tablas completas por instancia en
[`results/summary.md`](results/summary.md); datos crudos en `results/benchmark.csv`.

| Método | Gap medio | Rango | Tiempo total |
|---|---:|---:|---:|
| **DBSCAN+Huff, unión por fusión** (configuración base) | **19.6 %** | 10.3 – 34.8 % | 21 s |
| DBSCAN+Huff, unión por camino | 34.7 % | 14.2 – 53.3 % | 15 s |
| DBSCAN+Huff (fusión) + pulido 2-opt | 11.8 % | 7.6 – 17.9 % | 22 s |
| k-means en lugar de DBSCAN+Huff (ablación) | 15.8 % | 8.0 – 30.2 % | 5 s |
| Vecino más cercano (NN) | 25.7 % | 17.3 – 42.9 % | < 1 s |
| NN + 2-opt | 10.6 % | 2.8 – 22.2 % | < 1 s |
| LKH (estado del arte) | 0.02 % | 0 – 0.3 % | 463 s |

Los tiempos se midieron con 4 procesos en paralelo en un contenedor de 4 núcleos; sirven
para comparar órdenes de magnitud, no como medición fina.

![Gap medio por método](results/gap_por_metodo.png)

### Qué se aprendió

1. **El método funciona y es rápido, pero en su forma pura no supera a una referencia
   simple.** Queda mejor que vecino más cercano y peor que NN + 2-opt, que además es más
   rápido.
2. **El error está en las fronteras entre clústeres, no dentro de ellos.** Todos los
   clústeres hoja se resolvieron con optimalidad probada (con `max_exact=12`), pero las
   hojas tienen en promedio solo 6–7 nodos y cada frontera cuesta longitud de tour.
3. **Cuanto mayor es el clúster que se resuelve exacto, mejor el resultado**: de 21.9 %
   (`max_exact=5`) a 12.5 % (`max_exact=60`). El tiempo crece rápido a partir de 40.
4. **La forma de unir clústeres importa más que el clustering**: fusión de tours cerrados
   19.6 % frente a camino con entrada/salida fija 34.7 %.
5. **DBSCAN+Huff no mejora a un k-means simple como forma de partir**, ni siquiera en las
   instancias sintéticas con clústeres (C500 24.1 vs 18.6; C1000 21.8 vs 21.2; C2000
   20.7 vs 22.3). DBSCAN produce particiones muy desbalanceadas (un clúster gigante y
   varios satélites) y dentro de una zona de densidad homogénea no tiene por dónde partir.
6. **El atractivo por tamaño de Huff aporta poco al TSP.** Cambiar λ mueve el gap entre
   17 % y 20 %; la mejor variante (17.2 %) es λ = ∞ con distancia al miembro más cercano,
   es decir, sin el efecto gravitacional. El Huff estocástico (sortear según `P_ij`) es
   mucho peor: 69.6 % de media y 56.5 % tomando la mejor de 30 corridas, porque manda
   puntos a clústeres lejanos.

![Gap y tiempo según max_exact](results/gap_vs_max_exact.png)

Ejemplo sobre la instancia sintética C500: primer nivel de DBSCAN con los puntos de
ruido asignados por Huff, y tour final.

![Descomposición y tour en C500](results/tour_C500.png)
