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

