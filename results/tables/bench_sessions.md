| Arm | Runs | Median final gap % | Dual bound vs default: median [95% CI] | Dual bound higher | Gap vs default: median (pp) | Gap smaller | Primal bound vs default: median (lower is better) | Primal-dual integral vs default: median | Median nodes | Hook CPU % of budget |
|---|---|---|---|---|---|---|---|---|---|---|
| Default SCIP | 60 | 0.891 | - | - | - | - | - | - | 7,771 | 0.0 |
| Session A final policy | 60 | 0.852 | -31.3 [-41.1, -18.8] | 11/60 | -0.091 | 37/60 | -121.5 | 75.9 | 2,124 | 46.4 |
| Session B final policy | 60 | 0.909 | -54.5 [-61.1, -39.3] | 5/60 | 0.035 | 28/60 | -31.6 | 57.4 | 1,917 | 51.1 |

Lot sizing, 6 instances x 10 seeds, 60.0 s CPU each, paired by instance and seed. Noise floor: default SCIP's interquartile range of the final dual bound across seeds, median over instances = 32.1.
