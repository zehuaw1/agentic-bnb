# NOTES (session B)

## Pause 1 (15.0 s CPU)
Seen: model is a capacitated multi-item lot-sizing problem, 15 items x 30 periods: flow rows
x_it + s_i,t-1 - s_it = d_it, setup rows x_it <= M_it y_it (M already tightened to min(remaining demand, cap)),
30 capacity rows with setup times + processing times. Objective = setup costs (y) + holding costs (s).
State: 81 nodes, dual 122598, primal 125587 (RENS, found at 4.4 s), gap 2.44%. relpscost strong branching
took 9.5 of 15 s. Root: first LP 36790 -> 122594 after SCIP cuts (cmir/flowcover). Diagnostic: (l,S)-closure
of the plain LP (HiGHS, offline) reaches only 122268, so SCIP's root cuts already exceed the uncapacitated
single-item hull; dual-side headroom from (l,S) is small, but they are cheap and global, and help at nodes
where SCIP separates rarely.
Changes (v1): (l,S) separator (exact, <=40 most efficacious per round, <=3 rounds per non-root node);
fix-and-optimize heuristic on SCIP's incumbent with HiGHS sub-MIPs (period windows of 8, step 4, and item
groups of 4), 0.8 s each, capped at 40% of solving time and 9 s total. Branching: SCIP default.
Prediction at pause 2 (30 s): dual in [122600, 122850] (80%); primal in [123900, 125300] (80%).

## Pause 2 (30.0 s CPU)
Seen: primal 125587 -> 124105 (6 improvements, all from the fix-and-optimize windows, every period window
improved once; the 2 item-group neighbourhoods tried found nothing). Dual 122598 -> 122626 only; gap 1.21%.
490 nodes, 451 open, open-node bounds spread over the whole gap (node bounds are in the transformed space,
offset ~ +2405 vs the original objective). relpscost/strong branching still ~12 of 30 s. Heuristic used 7.2 s
for 9 sub-MIPs (~0.8 s each, i.e. every sub-MIP ran to its time limit). (l,S): 1301 returned, 224 applied.
Prediction check: dual 122626 in [122600,122850] yes (low end); primal 124105 in [123900,125300] yes.
Changes (v2): the dual moves ~2 units/s, so the primal side is where gap and integral can still improve:
heuristic share 0.4 -> 0.6 of solving time, total cap 9 -> 30 s, sub-MIP limit 1.0 s, window boundaries
shifted by 2 periods on alternate cycles, one item-group neighbourhood per cycle; sub-MIP status logged.
Cuts and branching unchanged.
Prediction at pause 3 (45 s): dual in [122630, 122700]; primal in [123500, 124050].

## Pause 3 (45.0 s CPU)
Seen: only one more improvement (124105 -> 124091, window 8-16) in 15 s although the heuristic spent ~12 s
there (19.3 s total). Sub-MIP log: the 8-period windows and the item group all hit the 1.0 s limit; the
6-period windows solved to optimality (0.5-0.7 s) with no improvement, so the incumbent looks locally optimal
for period windows; W had grown to 12 (fail-streak rule). Dual did not move at all (122626.34), 652 nodes.
Prediction check: dual 122626 below my [122630,122700] interval (miss); primal 124091 in [123500,124050]? no,
slightly above (miss) - I overestimated what further windows would give.
Changes (v3): diversify the neighbourhood: random rectangles of 7 random items x 12 consecutive periods (84
free binaries, so different cross-item capacity trades than whole-period windows), 1.5 s per sub-MIP, share
0.7. Cuts and branching unchanged.
Prediction at the end (60 s): dual in [122626, 122660]; primal in [123850, 124091].

## Final (60 s)
primal 124004.66 (random rectangles gave 124091 -> 124028 at 52.2 s -> 124005 at 55.0 s), dual 122678.30,
gap 1.08%, PD integral 250.15, 895 nodes, 0 policy errors. Heuristic hit its 30 s total cap.
Prediction check: primal 124005 in [123850,124091] yes; dual 122678 above [122626,122660] (miss, the dual
moved more in the last segment than in the previous one).
