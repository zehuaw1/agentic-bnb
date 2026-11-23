# NOTES (session A)

## Pause 1 (15.0 s CPU, 76 nodes)
Seen: capacitated multi-item lot sizing, 15 items x 30 periods (x=c0..449, y=c450..899, s=c900..1349),
setup times in 30 capacity rows r900..r929. Dual 122598, primal 125587 (RENS at 4.5 s), gap 2.44%.
Root LP 36790 -> 122594 after SCIP cuts (cmir/flowcover). Strong branching ate ~9 of 15 s; only 76 nodes.
Diagnostic: (l,S) cuts alone on the plain LP reach ~122268, i.e. SCIP's root cuts already dominate them;
they are added mainly to keep node LPs tight (cheap, exact separation).
A fix-and-optimize test from the incumbent (time windows of setups freed, HiGHS sub-MIP) improved the
primal a lot, so the primal side is where the gain is.
Changed (v1): (l,S) separator; fix-and-optimize heuristic (rolling period windows, HiGHS 1 thread,
1.5 s per sub-MIP, total capped at 40% of solving time); branching left to SCIP.
Prediction at pause 2 (80%): dual in [122600, 122800]; primal in [123600, 124800].

## Pause 2 (30.05 s CPU, 163 nodes)
Seen: primal 125587 -> 124132, all from the fix-and-optimize heuristic (6/6 submissions accepted,
12.3 s CPU). Dual did not move at all (122598.49): the min open node is node 6 (depth 3) and SCIP has been
plunging to depth 13-35; ~110 of 131 open nodes sit 600-1200 (transformed) above the dual bound. Strong
branching still the main SCIP cost (10.2 s). Prediction check: primal in interval; dual at the bottom edge.
(l,S) cuts: 177 accepted at nodes, negligible CPU.
Changed (v2): heuristic neighbourhoods diversified (random 8-period windows / 8 items x 10 periods / 4 items x
all periods; offline test from the pause-2 incumbent showed the mixed one slightly best); budget 40% -> 45%.
Cuts and branching unchanged (cannot affect the dual bound before SCIP returns to the shallow nodes).
Prediction at pause 3 (80%): dual in [122598, 122750]; primal in [123700, 124132].

## Pause 3 (45.01 s CPU, 577 nodes)
Seen: primal only 124132 -> 124130 (1 improvement in 7 runs: the small neighbourhoods are exhausted);
dual 122598 -> 122604 (SCIP finally touched a shallow node); 414 nodes this interval vs 87 before.
Heuristic CPU 20.3 s total. Both predictions inside their intervals (dual at the low end again).
Offline check from the pause-3 incumbent: 12-period windows over all items with 3 s found 124130 -> 123988 in 4
runs; 7-item neighbourhoods 124130 -> 124091.
Changed (v3): neighbourhoods 12-period windows (2/3) and 7 random items x all periods (1/3), 2.5 s each,
clipped so no sub-MIP runs past the 60 s limit; budget 45% unchanged; cuts/branching unchanged.
Prediction at end (60 s), 80%: dual in [122604, 122680]; primal in [123850, 124130].

## Final (60.0 s CPU, 1030 nodes)
primal 124068.24 (v3 12-period window at 58.7 s), dual 122642.17, gap 1.163%, primal-dual integral 257.16.
Both inside the end-of-run 80% intervals. Policy CPU 28.0 s (heuristic 27.8 s, separator 0.2 s); 0 policy errors;
8/8 agent solutions accepted; 870 (l,S) cuts.
