| Arm | Runs | Median final gap % | Dual bound vs default: median [95% CI] | Dual bound higher | Gap vs default: median (pp) | Gap smaller | Median nodes | Hook CPU % of budget |
|---|---|---|---|---|---|---|---|---|
| Default SCIP | 60 | 0.913 | - | - | - | - | 6,634 | 0.0 |
| + (l,S) at root | 60 | 0.944 | -8.2 [-27.1, 2.7] | 24/60 | 0.020 | 28/60 | 6,400 | 0.3 |
| + (l,S) at every node | 60 | 0.998 | -7.7 [-21.0, 10.6] | 28/60 | 0.072 | 24/60 | 5,025 | 2.8 |
| + window cuts | 60 | 0.954 | -2.3 [-19.2, 8.4] | 29/60 | 0.013 | 27/60 | 5,460 | 10.3 |

Lot sizing, 6 instances x 10 seeds, 60.0 s CPU each, paired by instance and seed. Noise floor: default SCIP's interquartile range of the final dual bound across seeds, median over instances = 34.5.
