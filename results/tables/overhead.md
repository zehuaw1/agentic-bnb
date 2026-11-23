| Arm | Hook CPU s (median) | Hook CPU % of budget | Nodes vs default % | Agent cuts added (median) |
|---|---|---|---|---|
| Default SCIP | 0.01 | 0.0 | - | 0 |
| + (l,S) at root | 0.18 | 0.3 | -4.5 | 1,366 |
| + (l,S) at every node | 1.70 | 2.8 | -24.3 | 13,950 |
| + window cuts | 6.19 | 10.3 | -15.1 | 7 |

Hook CPU is inside SCIP's CPU budget. LLM time per pause is separate and not in this table (docs/OVERHEAD.md).
