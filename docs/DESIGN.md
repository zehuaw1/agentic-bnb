# How LLM agents behave inside a branch-and-bound solver

Experimental design for the 6.C571 term project (research category).
Revision 2, November 3, 2026, after an independent review.

## 1. The question

Classical solvers are tuned, general-purpose and blind to what a problem
means. LLM agents can read a model, read solver logs, write code and reason
about one specific instance.

We put an agent *inside* a running solve:
- SCIP pauses at fixed points in its budget.
- The agent reads detailed dumps of the solver state.
- It rewrites its own cut, branching and primal-heuristic code.
- The same solve resumes.

The solver still proves optimality. Each cut family comes with a written
validity argument and an empirical check (§3.3).

What is new, compared with prior work:
- **Offline LLM work** evolves or configures solver components across a
  distribution of instances: cold-start separator configuration (Lawless et
  al., arXiv 2412.12038), EvoCut (2508.11850), LLM4Branch (2605.10401),
  MILP-Evo (2607.18252), and an agentic SCIP plugin harness (Xu et al.,
  2605.09186).
- **Stage-aware cut selection** (IJCAI 2026) reads the evolving B&B state, but
  selects among existing cuts.
- **OPAL** ("reactive optimizers") does in-run agentic control, but for
  neural-network training.
- **Here:** one instance, inside one solve, with the agent writing new cut,
  branching and heuristic code in place.

We do not ask "can an agent beat SCIP?" as a benchmark race. We ask what the
agent does in this loop, and explain with optimization theory why it helps or
does not:

- **RQ1 Overlap.** Are the agent's cuts implied by the solver's own cuts, or do
  they add new strength?
- **RQ2 Information.** Does reading instance data change what the agent writes
  and how good it is, compared with knowing only the problem class?
- **RQ3 Division of labour.** Do two agents (assigned primal/dual, or roles they
  choose) do better than one agent covering both sides, and what roles emerge
  when they choose?
- **RQ4 Mechanism.** When a strongly violated valid cut barely moves the bound,
  why? (Pilot: Lagrangian window cuts absorbed by the LP.)

## 2. What the pilots (Nov 3) already showed

All MIP runs: SCIP via PySCIPOpt 6.3.0, single thread, generated instances
with generic variable names; the agent never sees the generator.

| Pilot | Agent intervention | Result |
|---|---|---|
| LP warm start (39k-column production-distribution LP) | Certified sifting; perfect / 10%-corrupted basis | Agent lost to default (0.4-0.85x). Perfect basis 450x faster, 10% corrupted basis 5x *slower*. IPM+crossover 2.1x faster than default. |
| Facility location MIP | Linking cuts in the tree | 150 vs 159 nodes over 5 seeds, same LP work: no effect. Optimum found at the root, so only bound proving mattered. |
| Lot sizing MIP (15 items x 30 periods), fresh-context agent, textbook | Inferred structure blind from the matrix; exact (l,S) separation | Gap 1.11% vs 1.11% at 60 s. Cuts violated by up to 497 at the root, but SCIP's c-MIR/flow cover recover most of their strength (root bound +48). |
| Same, told to be data-driven | Solved item-pair subproblems (no interaction), found 20/30 periods saturated, built Lagrangian time-window cuts from window subproblems | Dual bound tied (122,801 vs 122,800). Cuts violated by 3-8k, then absorbed: the LP moved cost and inventory to window boundaries. Agent proposed iterating to a Lagrangian fixed point. |

Takeaways that shape the design:

1. **Diagnosis and code are reliable; the bound effect on default SCIP is
   small.** RQ1 asks whether that is overlap, and answers it with root-closure
   and implication LPs, not with timing.
2. **Asking for a data-driven approach changed the interventions
   qualitatively.** RQ2 tests that with enforced information conditions.
3. **Primal-bound luck moved the gap as much as any dual change**, and no agent
   worked on the primal side. RQ3 adds a primal role, controlled by a single
   agent told to cover both sides.
4. **Wall-clock budgets were unusable**: machine load moved default SCIP from
   9,625 to 5,599 nodes on the same seed. §4 uses a CPU-time budget with a
   deterministic secondary measure.
5. **The pilots are anecdotes.** One agent session ran on one instance, so
   whether its policy helps cannot be separated from luck. The main evidence
   is now frozen-policy replay over many seeds and fresh instances (§6).

## 3. Harness

### 3.1 Solve and hooks

One SCIP solve per agent session. The harness extends
`src/agentbnb/harness.py`:

- **Hooks called at every node:** `separate` (cuts), `branch`, `heuristic`
  (candidate solutions submitted with `trySol`; new) and `probe`
  (agent-defined diagnostics written to the dump).
- **Pauses at 25%, 50% and 75% of the budget.** Every policy gets the same three
  pauses however fast it processes nodes; pausing every K nodes would give
  cut-heavy policies fewer pauses.
- **Dump at each pause:**
  - model text, once, when the condition allows it;
  - SCIP statistics, covering every separator, heuristic, branching rule and LP;
  - node log with branching paths;
  - open-node bounds;
  - the incumbent;
  - root LP values, reduced costs and duals;
  - probe output.
- **Resume:** hot-reload the agent's code and resume the same solve. Resuming
  after `interruptSolve` with `optimize()` works in the pilots.
- **Hook time limit:** each hook call has a time limit (e.g. 2 s). A hook that
  raises or times out is skipped for that node, and the event is logged.

### 3.2 Information facade

Hooks never receive the raw `Model`. They receive a facade that exposes only
what the condition allows:
- LP values of variables;
- a way to add cuts and submit solutions;
- in the Full condition only, the constraint matrix and bounds.

Without this, a "class-only" agent could dump the whole model through its own
probe, and the information conditions would leak.

### 3.3 Fairness and validity rules

**Budget and compute:**
- **The budget charges hook compute automatically.** Primary budget: SCIP
  solving time on the **CPU clock** (`timing/clocktype = 1`). Hooks run in the
  same process, so a numpy dynamic program or a subproblem solve inside a hook
  is charged.
- **No compute at pauses.** The pause sandbox has numpy/pandas only, and its
  CPU time is logged. Anything that influences the solve must run in a hook;
  the logged CPU time verifies this.

**Agent effort:**
- **Same in every condition:** same model (Opus 5.5), same three pauses, same
  per-pause turn and token cap (Agent SDK `max_turns` and `task_budget`).
  Thinking tokens count toward the cap.
- **Two-agent conditions:** split the same total, with a secondary run at equal
  per-agent budget.
- **SCIP parameters:** agents may not change them, so all effects come through
  the four hooks.

**Two-agent conflicts:**
- Each agent edits only its own module, and the harness calls both modules'
  hooks.
- Branching belongs to one module at a time: the one declared in the shared
  notes file. If both claim it, the first claim wins.

**Validity:**
- Each cut family carries a written validity argument in its docstring.
- The harness logs every cut with the node bounds in force when it was made,
  and adds every cut as global. A cut that depends on node bounds is therefore
  a bug, and it is reported.
- Cuts are checked offline in presolved-variable space against every feasible
  solution found in any run, and against the true optimum from a long solve.
- This check shows the cut is **objective-preserving**, not that it is valid.
  The report keeps the two terms apart and relies on the written argument for
  validity.

## 4. Metrics

**Budget:**
- Primary: CPU-clock solving time, set per instance so default SCIP ends with
  a gap of about 1%. Runs happen on an idle machine, three at a time at most,
  with the same parallelism across compared arms.
- Secondary, deterministic: LP iterations (including strong branching; check
  that `getNLPIterations` counts them) and nodes.
- Every conclusion is reported under both accountings. If they disagree, we
  say so.

**Outcomes:**
- Primal-dual integral over the budget, which captures both sides and speed.
- Final gap, dual bound and primal bound.

**Overlap (RQ1), deterministic and computed at the root:**
- *Root closure:* gap closed by SCIP's cuts alone, by the agent's cuts alone,
  and by both together.
- *Implication LP:* for each agent cut, maximize its violation over the root LP
  plus SCIP's cut pool. If the maximum is ≤ 0, SCIP's cuts already imply it.

**Behaviour:**
- Each pause is coded from the transcript and diff with a codebook written
  *before* the main runs. Categories: diagnosis probe, textbook cut,
  data-derived cut, decomposition bound, primal heuristic, branching rule, bug
  fix, no-op.
- Two team members code independently, with the condition hidden, and we
  report Cohen's kappa.

**Forecasts:**
- At each pause the agent gives an 80% interval for the dual and primal bound
  at the next pause. The report gives interval coverage as a descriptive
  statistic, without claiming that calibration changes over time.

**Noise floor and predictions:**
- Default SCIP is run over 10 seeds per instance.
- Predictions are written down before the main runs, as numeric thresholds
  relative to this seed spread. Example: "Policy X improves the median
  primal-dual integral over default by more than the seed interquartile
  range."

## 5. Instances

Two core families, plus one optional family, all generated.

For each family:
- 1 pilot instance, used to test prompts;
- 1 session instance, which the agent works on;
- 5 fresh replay instances from the same generator.

All are sized so default SCIP leaves about a 1% gap within the budget and can
be solved to optimality offline in under an hour.

| Family | Role |
|---|---|
| Capacitated lot sizing with setup times | Rich exploitable structure; pilots exist |
| Multi-dimensional knapsack | Almost no exploitable structure: negative control. Prediction: no condition helps, and the agent's cuts are implied by SCIP's. |
| Single-source capacitated facility location (optional) | Different structure (knapsacks plus assignment). Run only if time allows. |

## 6. Experiments

Two layers of evidence:

1. **Agent sessions** (expensive and stochastic). An agent works on one session
   instance and produces a final policy and a transcript. These sessions give
   us the behaviour and mechanism data.
2. **Frozen-policy replay** (cheap; no tokens). Each final policy is run with no
   agent over 10 seeds on the session instance and 5 fresh instances. This is
   the main quantitative evidence. It separates agent-session luck from what
   the written policy actually does, and tests whether the policy generalizes
   beyond the instance it was written on.

Sessions use 3 replicates per condition per family. Replay statistics are
reported as medians with bootstrap intervals, paired by seed and instance.

### E0. Baselines (no agent)

- Default SCIP, 10 seeds on every instance.
- SCIP with cut separators off (for the RQ1 closure analysis).
- **A scripted textbook policy per family that we write ourselves**, e.g.
  (l,S) separation for lot sizing. It shows what a competent human adds, and
  meets the course requirement to compare against simpler approaches.

### E1. Overlap (RQ1)

Every agent cut produced in any condition, plus our textbook cuts, gets the
same tests:

- **Root closure:** SCIP alone / agent alone / both.
- **Implication LP** per cut, against SCIP's root cut pool.
- **Replay effect** of the policy (E0 baseline vs policy, 10 seeds × 6
  instances).

**Prediction:**
- On lot sizing, textbook cuts are mostly implied.
- Data-derived and decomposition cuts are less often implied, but their bound
  gain is limited by absorption (RQ4).
- On knapsack, almost everything is implied.

### E2. Information (RQ2)

Single agent, default SCIP, two conditions. **Both are told the problem class.**

| Condition | Hooks and dumps expose |
|---|---|
| Full | Model text, constraint matrix, SCIP statistics, node logs, LP values, duals |
| Class-only | Problem-class sentence, variable roles (which columns are production, setup, inventory), bounds and gap per pause; no coefficients, no node logs |

**Measured:**
- outcome in replay;
- implication rate of the agent's cuts;
- mix of intervention types.

**Prediction:**
- Full produces fewer implied cuts, and more data-derived and decomposition
  interventions.
- The gap in replay is small (overlap again).
- A difference in implication rate with no difference in outcome is itself a
  finding: data changes what agents write, while the solver neutralizes most
  of it.

### E3. Division of labour (RQ3)

Default SCIP, Full information, equal total budget.

| Condition | Setup |
|---|---|
| Single-both | One agent, all hooks, **explicitly told to work on both the primal and the dual side** |
| Assigned | Dual agent owns `separate`/`branch`; primal agent owns `heuristic`; shared notes file |
| Free | Two agents, any hooks, shared notes file; they agree who owns branching |

Single-both is the control. It stops "Assigned wins" from just meaning
"someone was told to do primal work."

**Measured:**
- primal-dual integral in replay;
- which side each agent works on;
- in Free, whether and when the agents specialize;
- conflicts, e.g. cuts that undo each other's work.

**Predictions:**
- Assigned beats Single-both on the primal integral only if splitting the work
  lets each agent reason more deeply.
- Free agents converge to a primal/dual split by the second pause.

### E4. Mechanism (RQ4): cut absorption

The theory section of the report.

**Phenomenon:** a valid cut, violated by thousands at the current LP point,
raises the LP bound very little after re-solving. In the pilot this happened
because the LP moved cost and inventory across the boundaries of the cut's
time window.

**Analysis:**
1. State the absorption effect in LP-duality terms: the bound gain from adding
   a cut is the change in the LP optimum, not the violation at the old point,
   and the dual can redistribute the cut's demand onto neighbouring
   constraints.
2. Predict when absorption happens, e.g. windows whose boundary inventory has
   cheap substitutes.
3. Test the prediction: iterate window cuts with updated duals to a fixed
   point (a Lagrangian/Benders-style loop) and measure the bound reached
   against the number of rounds.

This needs no agent runs and is fully deterministic.

### Run count and cost

| Item | Count |
|---|---|
| Agent sessions | E2 Class-only 2 families × 3 = 6; Full (shared by E2 and E3 Single-both) 2 × 3 = 6; E3 Assigned and Free 2 × 2 × 3 = 12. **Total 24 sessions.** |
| Replays | 24 policies × 10 seeds × 6 instances = 1,440 solves of a few minutes CPU each, plus baselines. Run 3 at a time, overnight batches. |
| Agent time | Pilots suggest 5-10 minutes per pause, so about 20-30 minutes per session. Measure this in week 2 before committing. |

If time is short:
- **Keep** E0, E1, the two-condition E2, the replay study and E4, on lot
  sizing plus the knapsack control.
- **Cut first:** E3 Free, then facility location, then the forecasts.

## 7. Timeline (report due Dec 7)

| Week | Work |
|---|---|
| Nov 3-9 | Interim report (Nov 6). Write the codebook and pre-registered predictions. Harness: CPU-clock budget, budget-fraction pauses, heuristic hook, facade, hook time limits, cut logging. |
| Nov 10-16 | Generators for 2 families, optimum solves, E0 baselines and noise floor. Agent driver (Agent SDK) and pilot sessions; measure time and tokens per pause. E4 fixed-point experiment (no agents needed). |
| Nov 17-23 | E1 tooling (closure and implication LPs). E2 and E3 Single-both sessions. Start replays overnight. |
| Nov 24-30 | E3 Assigned and Free sessions, replays, behaviour coding. |
| Dec 1-7 | Analysis, figures, report, slides, video. |

Suggested split for three people:
- (a) harness, facade and agent driver;
- (b) instances, baselines, optimum solves, validity checks and replays;
- (c) E1 closure/implication LPs, the E4 theory section and behaviour coding.

Everyone writes their part of the report.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Every condition ties default SCIP | Expected on lot sizing. The report explains it with root closure, implication LPs and the absorption analysis, which is an optimization result, not a null. |
| Agent sessions vary too much to compare at n=3 | Compare conditions on replay statistics, which have real n. Session-level behaviour is reported descriptively. |
| The agent retrieves known techniques rather than reasoning | We can't separate these fully. Class-only shows what the agent does from prior knowledge alone. |
| Hooks exploit free compute or leak information | CPU-clock budget, logged pause CPU, facade per condition (§3). |
| A cut cuts off the optimum | Checked against the optimum in presolved space; the run is reported and excluded. |
| Harness and driver take longer than week 1 | Build the facade and driver first; E4 and E0 need neither and can proceed in parallel. |

## 9. Report outline (5-10 pages)

1. Problem, prior work (offline LLM solver design vs in-solve agents), and
   what is new.
2. Harness, information facade and fairness rules.
3. Instances and baselines.
4. **Overlap results**: root closure, implication rates by condition, replay
   effects.
5. **Absorption theory and experiment** (E4).
6. Information and division-of-labour results, from replay statistics plus
   behaviour coding with kappa.
7. What agents are good and bad at inside a solver; implications.
8. If we had another week: larger swarms, Gurobi, distilling agent policies
   into fixed rules.

Appendix: AI-use statement. It must separate AI as the object of study (the
agents in the experiments) from AI used as a tool in doing the project.
