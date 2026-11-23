| Cut family | Cuts | Not implied by SCIP's root LP | Median max violation | Largest max violation | Violated at SCIP's LP optimum | Violated on the optimal face | Violated within 10 of the optimum | Violated within 100 of the optimum |
|---|---|---|---|---|---|---|---|---|
| (l,S) | 11459 | 10803 (94.3%) | 183.4 | 437.2 | 99 (max 0.18) | 3786 (max 0.32) | 5489 (max 105.63) | 7538 (max 196.21) |
| Window (agent runs) | 78 | 72 (92.3%) | 487.0 | 2,595.0 | 0 (max 0.00) | 0 (max 0.00) | 0 (max 0.00) | 0 (max 0.00) |
| Window (fresh) | 7 | 7 (100.0%) | 1,891.6 | 7,305.9 | 0 (max 0.00) | 0 (max 0.00) | 0 (max 0.00) | 0 (max 0.00) |

Instance ls_15_30_s1. Violations are in units of the cut's right-hand side (demand units for (l,S), cost for window cuts). 'Within d of the optimum': points of SCIP's root LP whose cost is at most its optimum + d. SCIP's final root LP bound 122,618.79; + all (l,S) to convergence 122,618.86; + all window cuts 122,618.86.
