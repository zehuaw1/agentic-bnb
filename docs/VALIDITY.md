# How we know the agent's cuts are valid

The TA asked how we prove a cut is valid and how we certify it. This note is the answer, and the source
for the report's validity section.

A cut is **valid** if every integer-feasible solution of the original model satisfies it. Validity matters
because SCIP certifies optimality relative to the model *plus every cut we add*. If one cut removed a
feasible solution, SCIP could report a wrong optimum and a wrong bound. If all cuts are valid, SCIP's
optimality proof holds for the original problem.

We use three levels of evidence, in decreasing strength:

1. **A written proof** for each cut family (below). This is what establishes validity.
2. **A computational certificate**, produced by `analysis/certify/certify_cuts.py`. For each cut, SCIP proves
   that no feasible point violates it. This checks the proof and the code that implements it.
3. **An empirical check** against every feasible solution we know, including the optimum. This alone shows
   only that a cut is *objective-preserving* (it keeps the solutions we found), not that it is valid. We
   never use it as the validity argument.

## The model

Multi-item capacitated lot sizing with setup times (`generators/lot_sizing.py`), items i = 1..N and periods
t = 1..T:

- balance: s_{i,t-1} + x_{it} - s_{it} = d_{it}, with s_{i,0} = 0;
- setup forcing: x_{it} <= M_{it} y_{it};
- capacity: sum_i (a_i x_{it} + st_i y_{it}) <= C_t;
- x, s >= 0, y binary.

Write D_{k,l} = d_{ik} + ... + d_{il} for item i.

## Family 1: (l,S) inequalities (`policies/lot_sizing/ls_root_only.py`, `ls_all_nodes.py`)

For an item i, periods 1 <= k <= l <= T and any subset S of {k,...,l}:

  s_{i,k-1} + sum_{t in S} x_{it} + sum_{t in [k,l] \ S} D_{t,l} y_{it} >= D_{k,l}.

**Proof** (Barany, Van Roy and Wolsey, 1984). Take any feasible solution and fix item i.

- If y_{it} = 0 for every t in [k,l] \ S, then x_{it} = 0 there (setup forcing). Summing the balance rows
  from k to l gives s_{i,k-1} + sum_{t in [k,l]} x_{it} = D_{k,l} + s_{il} >= D_{k,l}, and the left side
  only has nonzero x in S.
- Otherwise, let p be the first period in [k,l] \ S with y_{ip} = 1. Then the y-term contributes at least
  D_{p,l}. Periods k..p-1 outside S have x = 0, so summing the balance rows from k to p-1 gives
  s_{i,k-1} + sum_{t in S, t < p} x_{it} >= D_{k,p-1}. Adding the two gives at least D_{k,p-1} + D_{p,l} = D_{k,l}.

The proof uses only item i's balance rows, x <= M y, x, s >= 0 and y binary. It holds for any M and
ignores capacity, so it holds in the full model. The agent's separation picks S as {t : x*_t < D_{t,l} y*_t}
(the most violated member); validity does not depend on that choice. D_{t,l} comes from the instance's
demand data, which `policies/lot_sizing/lsp_struct.py` reads from the matrix and checks row by row.

**Certificate.** A cut that uses only item i's variables is valid if its maximum violation over item i's
single-item set (balance rows, x <= M y, y binary, x, s >= 0, all T periods) is <= 0. That set contains the
projection of every feasible solution, so this is a relaxation, and SCIP solves the 90-variable MIP to
optimality in milliseconds. `certify_cuts.py` runs this on every (l,S) cut (11,070 on `ls_15_30_s1`).

## Family 2: Lagrangian time-window cuts (`policies/lot_sizing/window_v3.py`, `window_v4.py`)

For a window [k,l] and any real multipliers pi_i, rho_i:

  sum_i sum_{t=k..l} (sc_i y_{it} + hc_i s_{it}) + sum_i pi_i s_{i,k-1} - sum_i rho_i s_{il} >= z(k,l,pi,rho),

where z is a lower bound on the **window subproblem**: minimize the left-hand side over all items, periods
k..l, with the full balance, setup-forcing and capacity rows, entry stock s_{i,k-1} >= 0 free (0 if k = 1)
and exit stock s_{il} >= 0.

**Proof.** Take any feasible solution of the full model and keep only its variables for periods k..l and
its entry stocks s_{i,k-1}. They satisfy every row of the subproblem, because the subproblem's rows are a
subset of the full model's rows, with the entry stock left free. So the left-hand side evaluated at that
solution is at least the subproblem's minimum, which is at least z. The multipliers can be anything,
including the LP duals the agent used, so their choice affects the cut's strength, not its validity.

**Implementation details that matter for validity:**

- z is SCIP's **dual bound** for the subproblem, not its best solution. With a 0.5 s time limit the
  subproblem is not always solved to optimality (some logged windows stopped at the time limit), and the
  dual bound is still a valid lower bound. A window whose subproblem is unbounded, infeasible or has no
  finite bound produces no cut.
- The right-hand side is z - 1e-6 |z| - 1e-4, a safety margin against floating-point error.
- The agent's code adds the exit stock s_{il} twice, once with hc_i and once with -rho_i. SCIP sums
  duplicate coefficients, so the row SCIP uses is exactly the cut above. HiGHS rejects such rows, so our
  analysis code merges them first.

**Certificate.** `certify_cuts.py` re-solves each logged window subproblem with a long time limit and
checks right-hand side <= the re-solved proven lower bound. That confirms the logged z really was a valid
lower bound. The relaxation argument above does the rest.

## Generic certificate for any cut the agent writes

An agent may write cut families that come with no textbook proof. The general test is one MIP per cut:

  maximize rhs - a.x  subject to the full original model.

If SCIP's dual bound on this maximum is <= 0, SCIP has proved the cut valid. If it finds a feasible point
with violation > 0, the cut is invalid, and that point is a counterexample. Otherwise the time limit ran out
and the cut is undecided. This costs as much as a MIP solve per cut, so `certify_cuts.py` runs it on a
random sample of each family (`--full-sample`, `--full-tl`). In an agent loop it could run on each new cut
family once, before the family is trusted.

## What the harness enforces

- Agent cuts are added as **global** rows (`local=False`) built only from problem data, never from node
  bounds. A cut that depended on the branching decisions at a node would be valid only in that subtree,
  so it is a bug if one is added globally.
- With `--log-cuts`, every cut the policy returns is logged with its node, depth and LP violation, so any
  run's cuts can be certified afterwards (`certify_cuts.py --cut-logs runs/.../cuts.jsonl`).
- Policy exceptions are caught and logged (`policy_errors`). A crashing policy can therefore lose cuts,
  but it cannot inject a half-built row.

## Results

See `results/certification_<instance>.json`. They are summarized in the final report and in
`docs/FINDINGS.md` section 9.
