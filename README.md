# dbscan-from-scratch

DBSCAN written out by hand: core points, border points and noise, with an adjusted Rand index to score the result against known labels. Density-based clustering needs no cluster count up front, and it can follow shapes a centroid method cannot.

## Layout

```
dbscanlite/cluster.py   dbscan, adjusted_rand_index
tests/test_cluster.py   7 tests
demo.py                 the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
dataset                     points  clusters  noise     ARI      ms
two blobs                      400         2      0   1.000     9.7
two rings                      600         5      0   0.640    10.7
blobs plus uniform noise       330         2     20   1.000     6.6

eps sweep on the two rings (min_samples=5):
   eps  clusters   noise     ARI
  0.05        14     510   0.048
  0.10        24     208   0.280
  0.20        14      25   0.547
  0.30         5       0   0.640
  0.50         2       0   1.000
  0.80         2       0   1.000
  1.20         2       0   1.000
```

`python -m pytest -q`:

```
.......                                                                  [100%]
7 passed in 0.04s
```

## What the numbers say

- Two well-separated blobs (400 points, eps 0.6, min_samples 5): 2 clusters, 0 noise, ARI 1.000, 9.7 ms.
- Two concentric rings (600 points): 5 clusters and ARI 0.640 at eps 0.3, but 2 clusters and ARI 1.000 at eps 0.5. The right eps is not something the algorithm discovers.
- Two blobs with 30 uniform noise points mixed in: 2 clusters, 20 of the 30 noise points left unlabelled, ARI 1.000 on the clustered points.
- The eps sweep on the rings is the useful part: at 0.05 there are 14 clusters and 510 of 600 points called noise; the ARI climbs from 0.048 to 1.000 between eps 0.05 and 0.5.

## Limits

- Distances are computed against the whole array, so time and memory are O(n^2). 400 points took under 10 ms; a million points is not a thing this code can do.
- One eps for every cluster. Two clusters of different density need different eps, and this implementation cannot express that.
- Labels depend on eps and min_samples, and the demo shows how much: the same rings give 14, 24, 14, 5 or 2 clusters depending on eps.
- The ARI numbers need known labels, which real data does not have. It is a check on the implementation, not a quality guarantee.
- Border points can end up in whichever cluster reaches them first when two clusters overlap.
