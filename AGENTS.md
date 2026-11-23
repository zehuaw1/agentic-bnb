# AGENTS.md: orientation for agents working on this repo

This repo studies **how an LLM agent behaves when placed inside a running
branch-and-bound solve**, and when it helps.
- SCIP pauses at fixed points.
- The agent reads rich dumps of the solver state and edits a Python policy
  (cuts, branching, primal heuristics, probes).
- The same solve resumes with the new policy hot-reloaded.

It is a 6.C571 (MIT, Optimization, Fall 2026) term project in the research
category. The final report is due December 7, 2026.

## Status (November 22, 2026)

- **Scope for the final report (due Dec 7) is fixed.** The plan in `docs/DESIGN.md`
  was cut back after the interim, following the TA's feedback
  (`docs/TA_FEEDBACK.md`): explain the pilot observations in depth, with numbers,
  rather than run the full set of agent conditions. The to-do list lives in a
  shared spreadsheet; ask Avril for the link.
- **Done:**
  - harness overhead timing (`hook_cpu_s`, `pause_wall_s` in `final.json`), a
    per-cut log (`--log-cuts`), and a fix for a crash when SCIP branches without
    an LP solution;
  - the batch runner (`python -m agentbnb.runner`) and the overnight script
    (`experiments/run_overnight.sh`: benchmark, then optima, then tables);
  - root closure on six instances (`results/root_closure.csv`);
  - the implication test with near-optimal faces and worked examples;
  - cut certification (`analysis/certify/certify_cuts.py`, `docs/VALIDITY.md`);
  - the column-generation fix for the absorption analysis;
  - the table and figure builders (`analysis/report/`).
- **Also done (Nov 22 evening):** a `heuristic` hook (candidate solutions submitted with `trySol`), pauses at
  fractions of the CPU budget (`--pause-at 0.25,0.5,0.75`), and two agent sessions on `ls_15_30_s1`
  (`experiments/sessions/`, records in `results/sessions/`, final policies in `policies/sessions/`).
- **Still to run:** `experiments/run_overnight.sh` on an idle machine, or on Engaging with
  `experiments/engaging/from_mac.sh launch`, then `launch sessions` for the session replays.
- **Not planned for the final report:** the information facade, the Agent SDK
  driver, knapsack, the two-agent conditions.

## Read in this order

1. `README.md`: layout and quickstart.
2. `docs/FINDINGS.md`: what each pilot did, the numbers, and which script made
   them.
3. `docs/DESIGN.md`: research questions, experiments, metrics, fairness rules,
   timeline. **This is the plan to follow.**
4. `src/agentbnb/harness.py`: the in-solve loop and the dump format.
5. One example policy: `policies/lot_sizing/ls_root_only.py`.

## Core concepts

- **Session.** One SCIP solve with an agent in the loop.
- **Pause.** The harness interrupts the solve and writes `OUT/dump_k/`:
  - `head.json`: bounds, gap, nodes, policy errors, probe output;
  - `stats.txt`: full SCIP statistics;
  - `nodes.tsv`: node log with branching paths;
  - `open.tsv`: open-node bounds;
  - `incumbent.tsv`;
  - written once: `model.lp`, `rootlp.tsv`, `rootduals.tsv`.

  The harness then blocks until the file `OUT/go_k` exists, reloads the policy
  file and resumes the same solve.
- **Policy.** A Python file that may define:
  - `separate(model, stats) -> [(coefs, lhs, rhs)]`, where `coefs` is a list of
    `(transformed_var, coef)`;
  - `branch(model, stats, cands, sols) -> var | None`;
  - `probe(model, stats) -> dict`;
  - `heuristic(model, stats) -> [solution dict, ...]` (submitted with `trySol`).

  `stats` is a dict that persists across reloads. Policies find the instance
  through the environment variable `AGENTBNB_INSTANCE`.
- **Replay.** Run a frozen policy with no pauses over many seeds and fresh
  instances (`python -m agentbnb.runner`). This is the main quantitative evidence; single sessions are
  anecdotes.

## Rules that must hold in any experiment

**Validity.**
- Every cut must be valid for **all** integer-feasible solutions, not just
  good ones.
- Write the validity argument in the policy docstring, and check cuts against
  every feasible solution found and against the true optimum.
- An empirical check shows a cut is objective-preserving, not that it is
  valid. Do not confuse the two.

**Budget.**
- Default: SCIP's **CPU clock** (`--clock cpu`). Hooks run in the same process,
  so their compute is charged automatically.
- Do not use wall-clock comparisons from a loaded machine.
- Report LP iterations and nodes as deterministic secondary measures.

**No free compute.** Anything that affects the solve, such as subproblem solves
or heuristics, must run inside a hook. Do not solve subproblems at pause time
and paste the results in.

**Fair comparisons.**
- Compared arms run with the same parallelism (at most 3 solver processes at
  a time on the laptop) and paired seeds.
- Default SCIP's spread across seeds is the noise floor. Claim nothing inside
  it.

**Artifacts.**
- Agent-written policies are research artifacts. Don't edit them in place:
  copy to a new version.
- Agents may not change SCIP parameters unless the design says so.

## Running things

```bash
# make instances (see experiments/make_instances.sh for every instance used so far)
python generators/lot_sizing.py 15 30 1 0.92 instances/ls_15_30_s1.mps

# plain solve with a policy, no pauses, 60 s CPU budget
PYTHONPATH=src python -m agentbnb.harness instances/ls_15_30_s1.mps \
  --policy policies/noop.py --out runs/test --pause-every 0 --seed 0 --time-limit 60

# replay a frozen policy
experiments/replay.sh policies/lot_sizing/ls_root_only.py instances/ls_15_30_s1.mps 0 60
```

Use `uv` for Python (`uv sync`, `uv run`). Keep each solver process under
about 6 GB of memory.

## Being the in-loop agent

1. Start the harness in the background with `--pause-every N`.
2. Wait for `OUT/dump_k/head.json`, using a small Python wait loop.
3. Read the dumps. The agent's advantage is reading a lot, so read the model,
   `stats.txt` and the node log, not just `head.json`.
4. Write a new policy version. Save each version, e.g. `policy_v3.py`, and
   make the live policy file point to it.
5. `touch OUT/go_k`.
6. Check `head.json` `policy_errors` at the next pause. Exceptions in hooks are
   caught and logged silently.

## Known pitfalls

These were all hit in pilots.

**Variables.**
- Presolve removes or aggregates variables. Use
  `model.getTransformedVar(orig)`; `getSolVal(None, orig)` works for values.
- Don't assume every original variable is an active column.

**Policy state.**
- `stats` survives reloads. A cache built by an older policy version can hide
  new code: version your cache keys.
- Initialize every counter you increment. A fresh replay starts with an empty
  `stats`.

**Cuts.**
- Forcing thousands of cuts in during the solve can *lower* SCIP's root bound,
  by crowding the LP. Let SCIP's efficacy filter and cut selector act. Measure
  before assuming more cuts help.
- HiGHS `addRow` rejects rows with duplicate column indices; SCIP sums them.
  The window cuts in `policies/lot_sizing/window_v3.py` and `window_v4.py`
  have this bug (exit inventory appears twice).
- After cuts enter the LP, balance-row duals can drop to 0 because the value
  moves to the cut duals. Price with all duals, not just the original rows'.

**Running processes.**
- Wait loops that launch processes can run away (one pilot started 9 solvers
  at once). Cap parallelism with `xargs -P`.
- Policies loaded by path need their own directory on `sys.path` for sibling
  imports.

## Where things go

| Content | Location |
|---|---|
| New run outputs | `runs/` (git-ignored) |
| Summaries worth keeping | `results/`, as small CSV/JSON |
| Report tables and figures | built by `analysis/report/make_tables.py` and `make_figures.py` into `results/tables/` and `results/figures/`; never edit them by hand |
| A new finding | A new section in `docs/FINDINGS.md`: setup, numbers, script, conclusion |
| Changes to the plan | `docs/DESIGN.md`, with the reason |

## Next steps

See the to-do spreadsheet. In short: run `experiments/run_overnight.sh`, then
write the final report from `results/tables/` and `results/figures/`.
