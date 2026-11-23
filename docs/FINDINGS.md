# Findings so far (pilots, Nov 3-4, 2026)

Everything here comes from small pilot runs on a laptop (Apple M4 Pro, 48 GB).
Each section gives the setup, the numbers, the script that produced them, and
what we concluded. `results/pilot_runs.csv` has one row per solver run.

Some `pilot_runs.csv` rows have gaps:
- live sessions have no recorded seed;
- runs from the old facility-location harness have no dual bound (they all
  finished optimal);
- `clock` says whether a run used wall or CPU time.

Treat the numbers as pilot evidence. Most are one instance and 1-5 seeds.
Runs before §7 used a wall clock on a loaded machine, which adds large timing
noise (§5).

## 0. Where the idea came from

Earlier, outside this repo, we tried *learned* accelerants: small neural
networks trained on solver trajectories, for simulated annealing, Langevin
dynamics, restarted PDHG and population annealing.

Every exact or oracle version gave a large speedup, and that speedup matched
theory. Every learned version failed for one of three reasons:
- errors amplified;
- the test instances had active sets never seen in training;
- payoffs depended on history.

That motivated a different tool. An LLM agent reasons about *this* instance
zero-shot, so it does not have to generalize from training data. Two
inspirations:
- OPAL, "reactive optimizers": an agent rewrites a neural-network optimizer
  during a training run.
- "Weight-space programming": an LLM reads and writes network weights
  directly.

## 1. LP warm starts with HiGHS (`pilots/lp_warmstart/`)

**Instance.** A blind-generated production-distribution LP: 12,552 rows,
39,036 columns, 112,014 nonzeros. A separate agent generated it; the solving
agent saw only the MPS file. Generator: `generators/lp_production_distribution.py`.

| Run | Time | Pivots |
|---|---|---|
| HiGHS default (dual simplex) | 3.41 s | 26,859 |
| `solver=ipm` + crossover | **1.61 s** | 57 IPM iterations |
| `solver=pdlp` (looser tolerance) | 47.2 s | 173,880 PDLP iterations |
| Agent: sifting, keep cheapest delivery arc | 4.3 s (0.85x) | Restricted LPs infeasible: a service-level row caps lost sales |
| Agent: certified sifting, keep 2 of 3 arcs | 8.0 s (0.42x) | 4 rounds; final certificate **0 pivots**; 3,008 of the 6,348 dropped arcs were needed |
| Optimal basis given (oracle) | **0.008 s** | 0 |
| Optimal basis, 10% of basic columns corrupted | **18.0 s** | 51,347 |
| Optimal basis, 30% corrupted | 9.0 s | 38,837 |

**Conclusions:**
- **Propose-and-certify works mechanically.** Every run ended at the exact
  optimum.
- **Warm starts are brittle.** A slightly wrong basis is much worse than none:
  a warm start skips presolve, and a mostly-right basis can be both primal and
  dual infeasible.
- **The easy win is algorithm choice.** IPM was 2.1x faster than default, and
  the agent did not find this.
- This killed the registered project idea, learned warm starts for simplex.

## 2. Facility location cuts with HiGHS (`pilots/highs_facility_location/`)

**Instance.** Capacitated facility location, 60 sites × 200 customers, total
capacity / demand = 1.6, written with aggregated capacity rows. HiGHS, 1
thread, 5 seeds, geometric means. Compute = solver CPU plus separation LPs.

| Variant | CPU | Nodes | LP iterations |
|---|---|---|---|
| Default | 5.58 s [4.8-6.5] | 78 [39-112] | 27.8k |
| + total-capacity cut | 4.84 s [4.4-5.7] | 90 | 26.5k |
| + linking cuts x ≤ y, separated in 5 root rounds (140 cuts) | 5.48 s [4.4-6.2] | **35** [27-43] | 25.5k |
| Both | 5.01 s [4.2-6.4] | 35 | 27.6k |
| All 12,000 linking cuts up front (seed 0) | 9.5 s | 45 | 29.8k |

**Conclusions:**
- Nodes fell 2.2x and the ranges don't overlap, but compute barely moved: the
  root LP dominates when the tree is small.
- Adding every valid cut up front is slower. Cut *selection* is what matters.
- This pilot was "level 1": the cuts were applied once, before
  branch-and-bound. It was not yet in the loop.

## 3. First in-solve agent loop with SCIP, facility location

An earlier version of the harness, since replaced by
`src/agentbnb/harness.py` (the old one is not in this repo). The solve paused
every 30 nodes and the main-thread agent edited the policy. Default SCIP: 183 nodes, 9.8 s.

What the agent saw at each pause:
- The incumbent was optimal at the root, so all remaining work was bound
  proving.
- Its capacity-cover cuts were never violated: the LP already implies total
  capacity.
- Three of five pauses went to fixing its own bugs: presolve-removed
  variables, a stale cache across hot reloads, a missing counter.

Replay of the final policy, `policies/facility_location/cfl_v2.py`, over 5
seeds: 150 vs 159 nodes (geometric mean), 14.4k vs 14.3k LP iterations. No
effect.

**Conclusion:** the agent's probes diagnosed the situation quickly, but there
was nothing to win on an instance SCIP closes in about 150 nodes.

## 4. Lot sizing, fresh-context agent, textbook round (`policies/lot_sizing/ls_*.py`)

**Instance:** multi-item capacitated lot sizing with setup times, 15 items × 30
periods, utilization 0.92, seed 1 (`generators/lot_sizing.py 15 30 1 0.92`).

**Default SCIP on this instance:**
- at 120 s: 21,273 nodes, 1.07% gap left;
- at a 60 s wall-clock budget, seeds 0/1/2: gap 1.16 / 1.09 / 1.06%, dual
  bound about 122,800-122,822, about 9-10k nodes.

**What the agent did.** A fresh-context Opus agent got only the MPS file, the
harness and the dumps.
- It inferred the structure from the matrix: production, setup and inventory
  columns, balance, big-M and capacity rows.
- It wrote exact (l,S) separation.

**Replay at 60 s (wall clock):**

| Seed | Default gap | v1: (l,S) at all nodes | v2: (l,S) at root only |
|---|---|---|---|
| 0 | 1.162% | 0.983% | 1.007% |
| 1 | 1.087% | 1.154% | 1.143% |
| 2 | 1.067% | 1.205% | 1.189% |

**Conclusions:**
- No effect: the agent wins seed 0 and loses seeds 1 and 2.
- The cuts were violated by up to 497 at the first root LP, but they moved
  SCIP's root bound by only +48.
- Running them at every node cut node throughput by 25-30%.

## 5. Lot sizing, data-driven round (`policies/lot_sizing/window_v3.py`, `window_v4.py`)

The agent was told to use the instance's numbers, and to charge any
precomputation to the 60 s budget.

What it found:
- **Item pairs don't interact.** Item-pair subproblems solved exactly give
  exactly the sum of their single-item optima.
- **Capacity is saturated.** The root LP uses 100% of capacity in 20 of 30
  periods, in long runs.

What it built: Lagrangian time-window cuts. It solved the window subproblem over
all items, priced inventory crossing the window boundaries with LP duals, and
added a cut on the window's cost.

| Seed | Default gap / dual | v3 gap / dual | v4 gap / dual |
|---|---|---|---|
| 0 | 1.160% / 122,803 | 1.184% / 122,771 | 0.908% / 122,789 |
| 1 | 1.086% / 122,822 | 1.028% / 122,796 | 1.197% / 122,848 |
| 2 | 1.347% / 122,775 | 1.374% / 122,736 | 1.229% / 122,767 |

**Conclusions:**
- The dual bound is tied: mean 122,800 vs 122,801 for v4.
- v4's better mean gap is one lucky primal solution on seed 0.
- Precomputation cost 6-8 s per run, which is 11-14% of the budget.
- **Machine load was about 9.** Default seed 2 reached only 5,599 nodes here, vs
  9,625 in round 1. Wall-clock budgets are unusable, which is why everything
  now uses the CPU clock.

## 6. Overlap analysis: are the agent's cuts already in SCIP? (`analysis/overlap/`)

Root node only, seed 0, same instance. z* = 123,903 (best known primal) is
used as an upper-bound proxy.

| Bound | Value | Gap left to z* |
|---|---|---|
| Plain LP | 36,790 | 87,113 |
| SCIP default root | **122,594** | 1,309 |
| Agent (l,S), separated to convergence (120 rounds, 11,070 cuts), plain LP | 122,268 | 1,635 |
| (l,S) + all 85 window cuts | 122,268 | 1,635 |
| SCIP final root LP + all agent cuts | +0.06 | about 0 change |
| SCIP with about 7,700 agent cuts forced in during the solve | 122,414 | **lower** than default |

Implication test: for each cut, maximize its violation over SCIP's final root
LP, which has 1,588 rows.
- **94% of the (l,S) cuts are not implied.** Median maximum violation is 181.
- Only 19 of them are violated *at SCIP's LP optimum*, by at most 0.18.

**Conclusions:**
- **"Valid, not redundant, useless for the bound."** The agent's cuts cut off
  real parts of SCIP's relaxation, but not in the objective direction. SCIP's
  generic flow cover and MIR cuts already exceed the full (l,S) closure.
- **Forcing many cuts into the solve can hurt.** It crowds the LP and changes
  SCIP's own separation.
- None of the 11,070 + 85 cuts cuts off any of the 24 feasible solutions SCIP
  found.
- **Resolved (Nov 22): three root numbers.** They measure different things:
  - 122,593.5 is SCIP's root dual bound with default settings.
  - 122,640.6 is SCIP's root dual bound with presolve aggregation off. The
    implication test needs this setting so the original variables stay LP columns.
  - 122,618.8 is the optimum of that run's *final* root LP, re-solved in HiGHS.
    SCIP's root bound is the best bound over all separation rounds, and SCIP
    drops some cuts from the LP before the root ends, so the final LP is 21.8
    weaker. The implication test uses this final LP, which makes it slightly
    conservative: a few cuts may count as "not implied" that the stronger
    mid-root LP implied.
  The report uses 122,593.5 (default settings) for every root-bound comparison
  and the final LP only inside the implication test.

## 7. Absorption: why the window cuts fail (`analysis/absorb/`)

**Bug found** in the agent's window cuts: exit inventory s_{i,l} appears
twice. SCIP sums the duplicates, but HiGHS rejects such rows.

| Start | Round 1 bound | Round 2 |
|---|---|---|
| Plain LP, multipliers = LP duals, exact window optima | 113,606 (+76,815) | +0, stops |
| LP + (l,S) closure (122,268) | +0, stops | |
| Plain LP, best multipliers via column generation | 54,120 (+17,330) | 55,597 (+1,477) |

**Mechanism:**
- Round 1 works because the LP holds almost no stock at the window boundaries.
  The cut forces the full window cost, and the LP responds by carrying 200-640
  units of stock across each boundary.
- After the cuts enter, the balance-row duals at every boundary are **exactly
  0**. The value of boundary stock has moved into the cut duals.
- So the agent's pricing rule (LP duals of the balance rows) prices boundary
  inventory at zero, and its window bounds become weak.
- The correct price adds the cut duals times their coefficients, as in proper
  Lagrangian or Benders pricing.
- Even with better prices, each cut removes only one configuration of the
  30-dimensional boundary inventory, and the LP shifts stock around it.
- Starting from the (l,S) closure, no violated window cut was found.

**Conclusion:** the absorption is mostly structural, not a near-miss
decomposition. It is a clean LP-duality case study for the report.

**Correction (Nov 22).** The column-generation row of the table above is not
"best multipliers". That run boxed the multipliers at |u| <= 50 and the box was
binding (sum of pi = 15 x 50 in most windows), and CG stopped at 25 iterations
before converging (master violation still up to 23,482 above the priced
violation when starting from the (l,S) closure). So "no violated window cut from
the (l,S) closure" is not established by CG either. `iterate_cg.py` now boxes at
10,000, runs up to 80-200 iterations, and records per window whether CG
converged and whether the box was active. The rerun is step 3 of
`experiments/run_overnight.sh`. A 4-iteration check run already shows the effect
the report is about: early CG multipliers run into even the 10,000 box, and the
resulting cuts are violated by up to 3.7 million at the LP point yet raise the
bound by only 3,263. A cut's violation and its bound gain are different things.

## 8. Frozen-policy replay on fresh instances (`experiments/replay.sh`)

Lot sizing, 15 × 30, utilization 0.92, generator seeds 2/3/4 (the agent never
saw these). 60 s on the **CPU clock**, solver seeds 0/1, 3 runs in parallel.
Dual bounds:

| Instance | Default | v2: (l,S) root | v4: windows |
|---|---|---|---|
| s2 (gap 2.5-3%) | 122,903 / 122,892 | 122,873 / 122,848 | 122,840 / 122,885 |
| s3 (gap about 0.5%) | 112,337 / 112,353 | 112,384 / 112,359 | 112,335 / 112,394 |
| s4 (gap about 0.5%) | 127,111 / 127,205 | 127,129 / 127,132 | 127,098 / 127,162 |

**Conclusions:**
- No consistent effect, and zero policy errors: the policies run fine on new
  instances, they just don't help.
- Instances from the same generator differ a lot in difficulty.

## 9. Final-week analyses (Nov 22): root closure, implication, certification

Deterministic, root node only, seed 0, 1 thread. Scripts and outputs are listed with each result. z* in the
gap-closed numbers is the best available reference optimum (`analysis/report/zstar.py`); until
`experiments/run_overnight.sh` has run it is the best primal SCIP found at the root, which overstates the gap
left. The ratios between methods do not depend on z*.

**Root closure on six instances** (`analysis/overlap/root_closure.py` -> `results/root_closure.csv`):

- With SCIP's own cuts off, the agent's (l,S) cuts recover **99.6-99.8%** of the root gap closure that SCIP's
  generic cuts achieve, on every instance (s1-s6).
- Forcing every violated agent cut in on top of SCIP's cuts **lowers** SCIP's root bound on all six
  instances. On s1: 122,414 vs 122,594.
- After SCIP's root, exact separation still finds violated (l,S) inequalities for 1-87 (item, horizon) pairs
  per instance, by at most 9.8 (s2) and usually under 2.

**Implication test on s1** (`analysis/overlap/implication.py` -> `results/overlap/implication.json`,
`implication_cuts.csv`). It uses 11,459 (l,S) cuts: the 11,070 of the pure-LP closure plus those added when
re-converging after window cuts. The closure itself is deterministic; the extra ones depend on the window
subproblems' time limits.

| | (l,S) | Window, agent runs | Window, fresh |
|---|---|---|---|
| Cuts | 11,459 | 78 | 7 |
| Not implied by SCIP's final root LP | 10,803 (94.3%) | 72 | 7 |
| Median / largest max violation | 183 / 437 | 487 / 2,595 | 1,892 / 7,306 |
| Violated at SCIP's LP optimum | 99 (max 0.18) | 0 | 0 |
| Violated somewhere on the optimal face | 3,786 (max 0.32) | 0 | 0 |
| ... within cost +10 of the optimum | 5,489 (max 106) | 0 | 0 |
| ... within cost +100 | 7,538 (max 196) | 0 | 0 |

- Adding every cut to SCIP's final root LP moves its optimum from 122,618.79 to 122,618.86 (+0.06).
- **Reading:** SCIP's root LP is degenerate, so many points share its optimal cost. The agent's cuts remove
  large regions of the relaxation. Near the optimum, though, they remove only points that cost slightly more,
  or that violate them by tiny amounts, and the LP can always reach an equally cheap point that satisfies all
  of them. Hence "valid, not implied, useless for the bound". Window cuts are not violated anywhere within
  +100 of the optimum.
- Worked examples for the slides are in `implication.json` -> `examples`. For instance, cut (l,S) for item
  10, periods 5-15 reaches 392 outside SCIP's relaxation but is satisfied with slack 150 at its optimum.

**Validity certification on s1** (`analysis/certify/certify_cuts.py` -> `results/certification_ls_15_30_s1.json`;
method in `docs/VALIDITY.md`):

- **(l,S) cuts, single-item MIP: 11,459 of 11,459 proved valid.** The largest bound on any violation is 8e-11.
  With SCIP's default tolerances, 9 cuts first came out "violated" by up to 4e-4. Each such point had a binary
  setup variable at 4-8e-7, inside SCIP's integrality tolerance, which with a big-M of ~900 lets production
  through without a setup. With feasibility tolerance 1e-9 every one is proved. The certificate MIPs now use
  that tolerance.
- **Window cuts, subproblem re-solved to optimality: 78 of 78 certified.** Every right-hand side is at least
  0.015 below the re-solved proven bound.
- **Generic full-model check on a sample** (30 s each): 9 of 10 (l,S) proved (1 hit the time limit), 7 of 7
  fresh window cuts and 10 of 10 logged window cuts proved.
- **Known solutions:** no cut removes any of the 18 feasible solutions SCIP found in 30 s.

**Harness fixes found while building the benchmark:**

- SCIP aborted the whole solve ("branchexecps() is a fundamental callback") whenever it had to branch without
  an LP solution while the agent's branching rule was installed. It happened with window cuts on s2. The
  agent's rule now steps aside in that case.
- The harness now records hook CPU time, wall time per pause, and (with `--log-cuts`) every cut.

## 9b. Agent sessions with a heuristic hook (Nov 22)

**Setup.** The harness gained a `heuristic` hook (candidate solutions go through SCIP's `trySol`) and pauses at
25/50/75% of the CPU budget (`--pause-at`). Two fresh-context agents (Claude, general-purpose subagents) each ran
one in-loop session on `ls_15_30_s1`, seed 0, 60 s CPU, starting from plain SCIP. Both got the same fixed
prompt (`experiments/sessions/agent_prompt.md`): the model is not named, work on **both** the primal and the dual
side, write a validity argument for every cut, run anything that affects the solve inside a hook, and read
nothing else in the repo but `harness.py`. Asked afterwards, both said their context had no notes on this
project's earlier results. They saw only a CLAUDE.md line pointing to AGENTS.md, without its contents, and
one-line memory descriptions. Records: `results/sessions/{A,B}/` (prompt, notes with forecasts, every policy
version, per-pause `head.json` and SCIP statistics, cut logs). The final policies are in
`policies/sessions/`.

**What the agents did.** Both followed the same arc:
- **Pause 1.** Each recognized capacitated lot sizing from the matrix. Each added exact (l,S) separation and a
  fix-and-optimize heuristic: keep SCIP's incumbent, free the setups of a period window or a group of items,
  and solve that sub-MIP with HiGHS inside the hook under a CPU cap.
- Both also found on their own that SCIP's root cuts already beat the (l,S) closure (122,268), our pilot
  finding.
- **Pauses 2 and 3.** Both shifted CPU toward the heuristic and to larger neighbourhoods as the small ones ran
  dry.

| Session | Final gap | Primal | Dual | Primal-dual integral | Nodes | Agent solutions accepted | Cuts accepted (logged) | Hook CPU (of 60 s) |
|---|---|---|---|---|---|---|---|---|
| A | 1.163% | 124,068 | 122,642 | 257.2 | 1,030 | 8 of 8 | 870 (921) | 28.0 s (heuristic 27.8) |
| B | 1.081% | 124,005 | 122,678 | 250.2 | 895 | 9 of 9 | 2,454 (2,638) | 30.2 s (heuristic 30.1) |

- At pause 1 both gaps were 2.44%: the same solve up to then. Almost all of the improvement is primal; the dual
  bound moved by at most 80.
- **Validity:** all 3,559 logged cuts (921 + 2,638) proved valid by the single-item certificate, 10 of 10
  sampled in the full model, and none removes a known solution (`results/certification_ls_15_30_s1_sessions.json`).
- **LLM overhead:** the solve waited 407 s (A: 240 / 101 / 67 per pause) and 315 s (B: 210 / 67 / 39) for the
  agent, against a 60 s CPU budget. Each agent used about 120k tokens (117,487 and 121,274) and 24-26 tool
  calls. The first pause is the longest: the agent has to understand the model.

**Frozen final policies, one seed, this machine** (2 solves at a time; a smoke test, not evidence):

| Arm, ls_15_30_s1 seed 0 | Gap | Primal | Dual | Primal-dual integral | Nodes |
|---|---|---|---|---|---|
| Default SCIP | 1.334% | 124,370 | 122,732 | 262.3 | 3,645 |
| A final policy | 1.275% | 124,269 | 122,704 | 360.7 | 874 |
| B final policy | 1.251% | 124,198 | 122,664 | 362.5 | 727 |

- The frozen policies end with a better solution but a *worse* primal-dual integral and about 4x fewer nodes.
  The final versions run the large, expensive neighbourhoods from the start, which the sessions only switched to
  at 45 s. **A session is an adaptive schedule; its final policy is not.** Replaying the final policy measures
  something different from the session.
- The real evidence is the replay over 10 seeds x 6 instances (`experiments/engaging/from_mac.sh launch
  sessions` -> `results/bench_sessions.csv`).

**The example heuristic** (`policies/examples/heur_refit.py`, ours): re-optimizing production and inventory for
the incumbent's setup pattern never improved SCIP's incumbents (3 tries, each one already optimal for its
setups). The useful primal moves change the setups, which is what the agents' fix-and-optimize did.

## 10. Cross-cutting lessons

1. **The agent reliably diagnoses structure** from an unlabeled matrix and
   writes valid code. In every pilot, what it found was already exploited by
   the solver: HiGHS presolve and IPM, SCIP's generic cuts.
2. **The interesting results are explanations:** non-implied but bound-useless
   cuts (§6), and duality-driven absorption (§7). They are not speedups.
3. **The primal side is where the agent moved the needle** (section 9b): given a heuristic hook, both
   session agents wrote fix-and-optimize and improved the incumbent repeatedly, while the bound barely
   moved. Whether that holds over seeds and instances is the session replay.
4. **Measurement:**
   - Use the CPU clock or deterministic counts.
   - Run compared arms with the same parallelism.
   - Replay frozen policies over seeds and fresh instances, because one agent
     session is an anecdote.
5. **Agents spend a lot of their pauses fixing their own bugs.** The harness
   must survive policy exceptions. It does: `guarded()` logs them to
   `policy_errors` in `head.json`.
