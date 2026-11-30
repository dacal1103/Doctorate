# Descomposición recursiva + solver exacto para el TSP

Metaheurísticas de descomposición para el problema del agente viajero (TSP). Todas
siguen el mismo esquema y cambian en cómo se parte el conjunto de nodos.

## El esquema

1. Se **detectan clústeres** sobre los nodos.
2. Los nodos que quedan fuera se **asignan a un clúster** con una regla de atracción o
   cercanía.
3. Cada clúster se resuelve con un **solver exacto** (óptimo garantizado).
4. Si un clúster es demasiado grande para el solver exacto, **se vuelve a partir**
   (recursión) hasta que todos los trozos son resolubles.
5. **Ciclo de mejora** (opcional, `window > 0`): una vez unido el tour, se reoptimizan
   de forma exacta ventanas de nodos vecinos hasta que ninguna mejora, y sobre eso se
   itera con perturbaciones (búsqueda local iterada).

### Variante 1: DBSCAN + Huff (`partition="dbscan_huff"`)

- DBSCAN detecta los clústeres por densidad.
- El ruido se asigna con el modelo de Huff: `P_ij ∝ A_j^α / d_ij^λ`, con `A_j` el tamaño
  del clúster.

### Variante 2: SOM + función radial (`partition="som_rbf"`)

- Un mapa autoorganizado (SOM) por lotes detecta las concentraciones: cada neurona
  agrupa los nodos que gana, y es una concentración si reúne al menos `som_min_hits`
  veces el promedio de nodos por neurona. Las demás neuronas se disuelven.
- Los nodos de las neuronas disueltas van a la concentración con mayor cercanía radial
  gaussiana, `φ_ij = exp(-d_ij² / 2σ_j²)`, con `σ_j` el radio de la concentración.

### Ciclo de mejora: ventanas exactas + búsqueda local iterada

- Una **ventana** son los nodos más cercanos a un nodo centro. Se sueltan las aristas
  del tour que los tocan; cada tramo del tour que queda fuera se contrae a una arista
  obligatoria entre sus dos extremos, y el TSP pequeño que resulta (hasta `window`
  nodos) se resuelve de forma exacta con Held-Karp. Si la reconexión óptima es más
  corta, se aplica. Así se corrigen las fronteras entre clústeres.
- Se repite sobre todos los nodos hasta que ninguna ventana mejora.
- **Búsqueda local iterada**: se intercambian dos tramos consecutivos del tour
  (doble puente), se reoptimizan solo las ventanas afectadas y el cambio se acepta si el
  tour mejora.

## Decisiones de diseño que las ideas dejaban abiertas

Estas partes no estaban definidas en las ideas originales y se eligieron al
implementarlas. Todas son parámetros y se pueden cambiar.

| Decisión | Qué se hizo | Parámetro |
|---|---|---|
| Cuándo un clúster "es muy grande" | Más de `max_exact` nodos | `max_exact=12` |
| Solver exacto | Held-Karp (programación dinámica) hasta 13 nodos; por encima, programación entera con cortes de subtour (HiGHS) | `dp_limit=13` |
| **Cómo se unen los clústeres** | `"merge"`: tour cerrado óptimo en cada clúster y fusión de tours quitando una arista de cada uno. `"path"`: orden de clústeres por TSP sobre centroides, nodos de entrada/salida por par más cercano y camino hamiltoniano óptimo dentro de cada clúster | `join="merge"` |
| DBSCAN: elección de `eps` | Adaptativa en cada nivel: se recorren cuantiles de la k-distancia de mayor a menor y se toma el primer `eps` que deja ≥ 2 clústeres y ninguno con más de `max_frac` de los puntos | `min_samples=4`, `max_frac=0.75` |
| DBSCAN: si no logra partir | Se relaja `min_samples` hasta 2; último recurso: bisección con k-means | — |
| Huff | Atractivo = tamaño del clúster, distancia al centroide, asignación al clúster más probable (o sorteo según `P_ij`) | `huff_lambda=2`, `huff_alpha=1`, `huff_dist`, `huff_mode` |
| SOM: tamaño | Hasta `som_units` neuronas por nivel (menos si el grupo es pequeño); la forma de la rejilla sigue las dos direcciones principales de los datos | `som_units=9` |
| SOM: entrenamiento | Por lotes, inicialización PCA, vecindad gaussiana que decrece; es determinista | — |
| SOM: qué es una concentración | Neurona con al menos `som_min_hits` veces el promedio de nodos por neurona | `som_min_hits=0.5` |
| Función radial: anchura | `"cluster"`: `σ_j` es el radio de cada concentración. `"common"`: misma anchura para todas, que equivale al centro más cercano | `rbf_width="cluster"` |
| Ciclo de mejora: tamaño de ventana | Nodos del subproblema exacto de cada ventana (entre 8 y 16) | `window=10` |
| Ciclo de mejora: perturbación | Intercambio de dos tramos dentro de un trecho de hasta `kick_segment` posiciones del tour | `kick_segment=200` |
| Ciclo de mejora: parada | Número de perturbaciones por nodo, o tiempo total del método | `kicks_per_node`, `time_limit` |

## Uso

```bash
pip install -e ".[bench]"
```

```python
from dbscan_huff_tsp import DBSCANHuffTSP
from dbscan_huff_tsp.tsplib import load_tsplib

name, X = load_tsplib("data/tsplib/pr439.tsp")
res = DBSCANHuffTSP(partition="som_rbf", max_exact=12).solve(X)   # o partition="dbscan_huff"
print(res.length, res.tour[:10], res.stats["leaves"])

# con el ciclo de mejora: ventanas exactas de 10 nodos y búsqueda local iterada durante 10 s
res = DBSCANHuffTSP(partition="som_rbf", window=10, time_limit=10).solve(X)
```

## Reproducir los experimentos

```bash
python -m pytest                                   # pruebas
python scripts/make_synthetic.py data/synthetic    # instancias sintéticas (ya incluidas)
python scripts/benchmark.py --out results/benchmark.csv
python scripts/report.py results/benchmark.csv results
python scripts/plot_tour.py data/synthetic/C500.tsp results/tour_C500.png
python scripts/plot_tour.py data/synthetic/C500.tsp results/tour_C500_som.png som_rbf
```

## Resultados

23 instancias: 20 de TSPLIB con óptimo conocido (52 a 2,392 nodos) y 3 sintéticas con
clústeres gaussianos más puntos dispersos (referencia: LKH). El gap es la distancia
porcentual al óptimo. Tablas completas por instancia en
[`results/summary.md`](results/summary.md); datos crudos en `results/benchmark.csv`.

| Método | Gap medio | Rango | Tiempo total |
|---|---:|---:|---:|
| **DBSCAN+Huff, unión por fusión** | **19.6 %** | 10.3 – 34.8 % | 21 s |
| DBSCAN+Huff, unión por camino | 34.7 % | 14.2 – 53.3 % | 15 s |
| DBSCAN+Huff (fusión) + pulido 2-opt | 11.8 % | 7.6 – 17.9 % | 22 s |
| **SOM+RBF, unión por fusión** | **16.0 %** | 7.5 – 30.8 % | 3 s |
| SOM+RBF (fusión) + pulido 2-opt | 10.7 % | 5.5 – 21.2 % | 4 s |
| k-means como partición (referencia) | 15.8 % | 8.0 – 30.2 % | 5 s |
| Vecino más cercano (NN) | 25.7 % | 17.3 – 42.9 % | < 1 s |
| NN + 2-opt | 10.6 % | 2.8 – 22.2 % | < 1 s |
| LKH (estado del arte) | 0.02 % | 0 – 0.3 % | 463 s |

Los tiempos se midieron con 4 procesos en paralelo en un contenedor de 4 núcleos; sirven
para comparar órdenes de magnitud, no como medición fina.

![Gap medio por método](results/gap_por_metodo.png)

### Con el ciclo de mejora, frente a metaheurísticas clásicas

Mismas 23 instancias. Los métodos con ILS y las tres metaheurísticas clásicas reciben el
mismo tiempo por instancia (0.02 s por nodo, mínimo 1 s; 335 s en total) y 3 corridas
cada uno. Todo el código pesado está compilado con numba y corre en la misma máquina.

| Método | Gap medio | Mejor de 3 corridas | Rango por instancia |
|---|---:|---:|---:|
| SOM+RBF + ventanas exactas (sin iterar, 7 s en total) | 6.18 % | — | 2.8 – 13.1 % |
| DBSCAN+Huff + ventanas exactas (sin iterar, 22 s en total) | 6.05 % | — | 0 – 13.0 % |
| **SOM+RBF + ventanas + ILS** | **0.77 %** | 0.53 % | 0 – 2.4 % |
| **DBSCAN+Huff + ventanas + ILS** | **0.85 %** | 0.57 % | 0 – 3.7 % |
| NN + ventanas + ILS (sin descomposición) | 1.19 % | 0.79 % | 0 – 5.3 % |
| Recocido simulado | 1.63 % | 1.04 % | 0 – 7.3 % |
| Colonia de hormigas (MAX-MIN, con búsqueda local) | 0.82 % | 0.72 % | 0 – 3.6 % |
| Genético memético (OX + búsqueda local) | 0.21 % | 0.13 % | 0 – 1.2 % |
| LKH (463 s en total) | 0.02 % | — | 0 – 0.3 % |

![Gap medio con el ciclo de mejora](results/comparacion_metaheuristicas.png)

Prueba de Wilcoxon pareada por instancia, SOM+RBF + ventanas + ILS contra cada uno:

| Contra | Gana | Empata | Pierde | p |
|---|---:|---:|---:|---:|
| Recocido simulado | 18 | 1 | 4 | 0.005 |
| Colonia de hormigas | 7 | 3 | 13 | 0.71 |
| Genético memético | 2 | 3 | 18 | 0.0002 |
| NN + ventanas + ILS | 14 | 3 | 6 | 0.15 |
| DBSCAN+Huff + ventanas + ILS | 11 | 3 | 9 | 0.88 |

Lo que muestran estos números:

- **El ciclo de mejora es lo que cambia el resultado**: de 16.0 % a 6.2 % con solo las
  ventanas exactas, y a 0.77 % iterando.
- **Queda al nivel de la colonia de hormigas, mejor que el recocido simulado y peor que
  el genético memético y que LKH.**
- **La descomposición inicial aporta poco una vez que hay ciclo de mejora.** Partir de
  SOM+RBF o de DBSCAN+Huff da lo mismo, y frente a partir de vecino más cercano la
  ventaja (0.77 % contra 1.19 %) no es estadísticamente significativa. Sí se nota en
  las instancias grandes muy agrupadas: fl1400 0.48 % contra 5.20 % y fl1577 1.56 %
  contra 5.26 %.
- **Ventanas más grandes dan mejor óptimo local pero cuestan mucho más**: sin iterar,
  7.6 % con 8 nodos (3 s), 6.2 % con 10 (7 s), 5.2 % con 12 (27 s) y 4.5 % con 14 (114 s).
  A igual tiempo rinde más una ventana de 10 con más perturbaciones.

Sobre las referencias: recocido simulado con movimientos 2-opt entre vecinos y
enfriamiento geométrico; MAX-MIN Ant System con 25 hormigas, ρ = 0.2, β = 2 y 20
candidatos; genético de estado estacionario con población 30, torneo, cruce OX y
mutación de doble puente. Las dos últimas aplican 2-opt + Or-opt a cada solución. El
tamaño de ventana y de perturbación del ciclo de mejora se eligieron probando en 6 de
las 23 instancias, y la temperatura inicial del recocido en 2; nada más se ajustó.

### Qué se aprendió del esquema

1. **Funciona y es rápido, pero en su forma pura no supera a una referencia simple.**
   Las dos variantes quedan mejor que vecino más cercano y peor que NN + 2-opt, que
   además es más rápido.
2. **El error está en las fronteras entre clústeres, no dentro de ellos.** Con
   `max_exact=12` todos los clústeres hoja se resolvieron con optimalidad probada, pero
   tienen en promedio 6–8 nodos y cada frontera cuesta longitud de tour.
3. **Cuanto mayor es el clúster que se resuelve exacto, mejor el resultado.** De
   `max_exact=5` a `60`: DBSCAN+Huff baja de 21.9 % a 12.5 % y SOM+RBF de 17.5 % a 9.2 %.
   El tiempo crece rápido a partir de 40, y con 60 algunos subproblemas agotan el límite
   de 60 s sin probar optimalidad (2 en DBSCAN+Huff, 7 en SOM+RBF).
4. **La forma de unir clústeres importa mucho.** Fusión de tours cerrados frente a camino
   con entrada/salida fija: 19.6 % contra 34.7 % con DBSCAN+Huff, y 16.0 % contra 20.1 %
   con SOM+RBF.

![Gap y tiempo según max_exact](results/gap_vs_max_exact.png)

### DBSCAN + Huff

5. **No mejora a un k-means simple como forma de partir** (19.6 % contra 15.8 %). DBSCAN
   produce particiones muy desbalanceadas (un clúster gigante y varios satélites) y dentro
   de una zona de densidad homogénea no tiene por dónde partir.
6. **El atractivo por tamaño de Huff aporta poco al TSP.** Cambiar λ mueve el gap entre
   17 % y 20 %; la mejor variante (17.2 %) es λ = ∞ con distancia al miembro más cercano,
   es decir, sin el efecto gravitacional. El Huff estocástico (sortear según `P_ij`) es
   mucho peor: 69.6 % de media y 56.5 % tomando la mejor de 30 corridas, porque manda
   puntos a clústeres lejanos.

![DBSCAN + Huff en C500](results/tour_C500.png)

### SOM + función radial

7. **Mejora a DBSCAN+Huff en 21 de las 23 instancias** (16.0 % contra 19.6 %) y es unas 6
   veces más rápido (3 s contra 21 s en total). Las hojas son más grandes: 8.3 nodos de
   media contra 6.7.
8. **Empata con k-means** (16.0 % contra 15.8 %; mejor en 11 de 23). Donde sí lo supera es
   en las tres instancias con clústeres: C500 15.1 contra 18.6, C1000 18.1 contra 21.2,
   C2000 19.5 contra 22.3.
9. **La función radial interviene poco y, cuando interviene más, no ayuda.** Con el
   umbral base solo se reasigna el 2 % de los nodos. Disolver más neuronas
   (`som_min_hits=1`, 23 % reasignado) sube el gap a 18.8 %; no disolver ninguna
   (`som_min_hits=0`, sin función radial) lo deja en 15.4 %.
10. **Cuando hay que reasignar, la anchura por concentración es mejor que el centro más
    cercano**: 18.8 % contra 20.3 % con `som_min_hits=1`.
11. **Más neuronas por nivel ayudan un poco**: de 16.8 % con 4 a 14.4 % con 25.
12. **Con pulido 2-opt llega a 10.7 %**, igual que NN + 2-opt (10.6 %).

![SOM + función radial en C500](results/tour_C500_som.png)

## Trabajos relacionados

El esquema pertenece a familias ya publicadas; estas son las referencias más cercanas.

- Taillard y Helsgaun (2019). POPMUSIC for the travelling salesman problem. *European
  Journal of Operational Research*. doi:10.1016/j.ejor.2018.06.039. Reoptimización
  repetida de partes de la solución; es el pariente más cercano del ciclo de mejora.
- Queiroga, Sadykov y Uchoa (2021). A POPMUSIC matheuristic for the capacitated vehicle
  routing problem. *Computers & Operations Research*. doi:10.1016/j.cor.2021.105475.
  Solver exacto para los subproblemas.
- Archetti y Speranza (2014). A survey on matheuristics for routing problems. *EURO
  Journal on Computational Optimization*. doi:10.1007/s13675-014-0030-7.
- Liao y Liu (2018). A hierarchical algorithm based on density peaks clustering and ant
  colony optimization for traveling salesman problem. *IEEE Access*.
  doi:10.1109/access.2018.2853129. Clustering por densidad, resolución por clúster,
  TSP sobre los centros y k-opt.
- Romanuke (2024). Deep clustering of the traveling salesman problem to parallelize its
  solution. *Computers & Operations Research*. doi:10.1016/j.cor.2024.106548.
  Reclustering recursivo hasta que el subproblema es manejable.
- Avşar y Aliabadi (2015). Parallelized neural network system for solving Euclidean
  traveling salesman problem. *Applied Soft Computing*. doi:10.1016/j.asoc.2015.06.011.
  Divide y vencerás basado en SOM.
- Agostinelli (2017). Density-based clustering heuristics for the traveling salesman
  problem. Tesis, University of Rhode Island. doi:10.23860/thesis-agostinelli-matthew-2017.
  DBSCAN con heurísticas constructivas.

No se encontró, en una búsqueda breve y no sistemática, el uso del modelo de Huff para
asignar el ruido de DBSCAN a los clústeres dentro de una descomposición del TSP.
