| Instance | Cuts | Method | Checked | Proved valid | Refuted | Undecided | Max violation bound |
|---|---|---|---|---|---|---|---|
| ls_15_30_s1 | lS | single-item MIP (all cuts) | 11459 | 11459 | 0 | 0 | 0.000000 |
| ls_15_30_s1 | window_logged | subproblem re-solve | 78 | 78 | 0 | 0 | -0.015 |
| ls_15_30_s1 | lS | full-model MIP (sample, 30 s) | 10 | 9 | 0 | 1 | 19.598 |
| ls_15_30_s1 | window_fresh | full-model MIP (sample, 30 s) | 7 | 7 | 0 | 0 | -137.400 |
| ls_15_30_s1 | window_logged | full-model MIP (sample, 30 s) | 10 | 10 | 0 | 0 | -0.025 |
| ls_15_30_s1 | lS | known solutions (18) | 11459 | - | 0 | - | 0.000 |
| ls_15_30_s1 | window_fresh | known solutions (18) | 7 | - | 0 | - | -1,736.344 |
| ls_15_30_s1 | window_logged | known solutions (18) | 78 | - | 0 | - | -2,502.900 |
| ls_15_30_s1 | harness_log_A | single-item MIP (all cuts) | 921 | 921 | 0 | 0 | 0.000000 |
| ls_15_30_s1 | harness_log_B | single-item MIP (all cuts) | 2638 | 2638 | 0 | 0 | 0.000000 |
| ls_15_30_s1 | harness_log_A | full-model MIP (sample, 30 s) | 5 | 5 | 0 | 0 | 0.000 |
| ls_15_30_s1 | harness_log_B | full-model MIP (sample, 30 s) | 5 | 5 | 0 | 0 | 0.000 |
| ls_15_30_s1 | harness_log_A | known solutions (18) | 921 | - | 0 | - | 0.000 |
| ls_15_30_s1 | harness_log_B | known solutions (18) | 2638 | - | 0 | - | 0.000 |

Proved valid: SCIP (feasibility tolerance 1e-9) proved max violation <= 1e-6. Refuted: a feasible point violates the cut by more than 1e-5 x max(1, |rhs|). Undecided includes violations below that (numerical noise). Known solutions: cuts that cut off a known feasible solution (an objective-preservation check, not a proof).
