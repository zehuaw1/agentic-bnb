# agentic-bnb: an AI agent inside branch-and-bound

What happens when an LLM agent works *inside* a running MIP solve?

SCIP pauses a few times during the solve. At each pause the agent reads detailed dumps of the solver state
(the model, full statistics, node logs, LP values and duals) and rewrites its own cut, branching and probe
code. The same solve then continues with the new code. Every cut must be provably valid, so SCIP still
certifies the optimum (see [`docs/VALIDITY.md`](docs/VALIDITY.md)).

The goal is to understand what the agent does in this loop and **when and why it helps**, more than to win
a benchmark against SCIP. Term project for MIT 6.C571 (Optimization), Fall 2026, by Avril Cui, Zehua Wang
and Yibo Cheng.

## Main findings

On capacitated lot sizing (15 items x 30 periods, six generated instances):

- **The agent finds the structure.** Given only an unlabeled matrix, it recognized the lot-sizing structure
  and wrote exact separation for the textbook (l,S) inequalities. Every cut it wrote has a validity proof,
  and SCIP certifies them computationally (`results/certification_ls_15_30_s1.json`).
- **Its cuts nearly match SCIP's, but add nothing on top.** With SCIP's own cuts switched off, the agent's
  cuts recover 99.6-99.8% of the root gap that SCIP's generic cuts close, on all six instances. Added on top
  of SCIP's cuts they move the root LP bound by 0.06 on about 122,600, and forcing them all in *lowers*
  SCIP's root bound on every instance (`results/root_closure.csv`).
- **Not implied, yet useless for the bound.** 94% of the agent's 11,459 (l,S) cuts are not implied by SCIP's
  root relaxation (median: they reach 183 units outside it), but on the LP's optimal face none is violated by
  more than 0.32. They cut off parts of the relaxation that are too expensive to matter
  (`results/overlap/implication.json`).
- **Data-driven window cuts are absorbed by the LP,** for a reason LP duality explains: after one round the
  value of boundary inventory moves into the cut duals (`docs/FINDINGS.md` section 7).
- **In the pilots, replays of the agent's frozen policies stayed within seed noise.** The full incremental
  benchmark (6 instances x 10 seeds per arm) is `results/bench_ls.csv`.

Full details and every number's source: [`docs/FINDINGS.md`](docs/FINDINGS.md). The experimental design is
in [`docs/DESIGN.md`](docs/DESIGN.md), the LLM-overhead accounting in [`docs/OVERHEAD.md`](docs/OVERHEAD.md),
and the TA's interim feedback in [`docs/TA_FEEDBACK.md`](docs/TA_FEEDBACK.md).

## Setup

Python >= 3.12 and [uv](https://docs.astral.sh/uv/). SCIP comes with the `pyscipopt` wheel.

```bash
uv sync --extra report                                  # solver + matplotlib for figures
PYTHON=.venv/bin/python SKIP_LP=1 experiments/make_instances.sh   # regenerate instances from fixed seeds
```

Instances are not committed; the generators are deterministic, so the same seeds give the same files.

## Reproduce the report

Run on an otherwise idle machine. Times are for an Apple M-series laptop.

| Report item | Command | Output | Time |
|---|---|---|---|
| Proven optima (z*) | `.venv/bin/python experiments/solve_optima.py instances/ls_15_30_s{1..6}.mps --time-limit 7200` | `results/optima.json`, `results/optima/*.sol` | up to 2 h per instance |
| Incremental benchmark and noise floor (Tables bench_ls, bench_ls_inst, bench_cfl, overhead; Figure bench_dual) | `experiments/run_benchmark.sh 3` | `results/bench_ls.csv`, `results/bench_cfl.csv` | ~95 min |
| Root closure (Table root_closure; Figure root_closure) | `.venv/bin/python analysis/overlap/root_closure.py instances/ls_15_30_s{1..6}.mps` | `results/root_closure.csv` | ~10 min |
| Implication test (Table implication; Figure implication_hist) | see "Implication test" below | `results/overlap/implication.json`, `implication_cuts.csv` | ~40 min |
| Cut certification (Table certification) | `.venv/bin/python analysis/certify/certify_cuts.py --instance instances/ls_15_30_s1.mps` | `results/certification_ls_15_30_s1.json` | ~15 min |
| Absorption (Table absorption; Figure absorption) | `cd analysis/absorb && ../../.venv/bin/python iterate.py --instance ../../instances/ls_15_30_s1.mps --out ../../results/absorb plain` (and `ls`; `iterate_cg.py` the same) | `results/absorb/*.json` | ~30 min |
| All tables and figures | `.venv/bin/python analysis/report/make_tables.py && .venv/bin/python analysis/report/make_figures.py` | `results/tables/`, `results/figures/` | seconds |

On MIT's Engaging cluster, run the long steps from your Mac with one command per stage. Everything runs as
one Slurm job on a single node, so every arm uses the same CPU:

```bash
bash experiments/engaging/from_mac.sh launch   # sync code, create the conda env and instances once, submit
bash experiments/engaging/from_mac.sh status   # queue, progress, end of the log
bash experiments/engaging/from_mac.sh fetch    # copy results/ back here, then make_tables / make_figures
bash experiments/engaging/from_mac.sh launch sessions   # replays of the agent sessions' final policies
```

Launch the sessions job only after the overnight job's benchmark stage has finished (`status` shows 240/240 and
40/40): `launch` re-syncs the code, and the benchmark's later runs must use the same harness as its earlier ones.

The CPU model is written to `results/machine.txt`; report it.

Implication test (needs the root-closure run first, for `lp_loop.json`):

```bash
cd analysis/overlap
O=../../runs/overlap/ls_15_30_s1; I=../../instances/ls_15_30_s1.mps
../../.venv/bin/python scip_root.py default_noaggr --instance $I --out $O
../../.venv/bin/python implication.py --instance $I --out $O
cp $O/implication.json $O/implication_cuts.csv ../../results/overlap/
```

## Running the agent loop

```bash
# one solve with a frozen policy, no pauses, 60 s CPU budget
PYTHONPATH=src .venv/bin/python -m agentbnb.harness instances/ls_15_30_s1.mps \
  --policy policies/lot_sizing/ls_root_only.py --out runs/demo --pause-every 0 --seed 0 --time-limit 60

# interactive: pause at 25/50/75% of the CPU budget, edit the policy, then `touch runs/live/go_1` (and go_2, go_3)
PYTHONPATH=src .venv/bin/python -m agentbnb.harness instances/ls_15_30_s1.mps \
  --policy my_policy.py --out runs/live --pause-at 0.25,0.5,0.75 --time-limit 60 --log-cuts

# an agent session: start the solve, give a fresh agent the generated PROMPT.md, archive when it is done
experiments/sessions/start_session.sh /tmp/sessions/A &      # then: agent follows /tmp/sessions/A/PROMPT.md
experiments/sessions/archive_session.sh /tmp/sessions/A A    # -> results/sessions/A/, policies/sessions/A_final.py

# a batch: policies x instances x seeds, 3 at a time, collected into results/EXP.csv
.venv/bin/python -m agentbnb.runner EXP --policies policies/noop.py my_policy.py \
  --instances instances/ls_15_30_s{1..6}.mps --seeds 0-9 --jobs 3
```

A policy can define `separate` (cuts), `branch`, `heuristic` (candidate solutions, checked by SCIP before it
keeps them) and `probe` (diagnostics); see the docstring of `src/agentbnb/harness.py`. `final.json` records the
overhead of every run: CPU time inside the policy's hooks (charged to SCIP's budget) and wall time spent at each
pause (the LLM's time, outside it), plus every new incumbent and the primal-dual integral. If you are an AI agent working on
this repo, start with [`AGENTS.md`](AGENTS.md).

## Layout

| Path | Contents |
|---|---|
| `src/agentbnb/harness.py` | In-solve agent loop: SCIP hooks, pauses, dumps, hot reload, overhead timing, cut log |
| `src/agentbnb/runner.py` | Batch replays (policies x instances x seeds) into `results/<exp>.csv` |
| `src/agentbnb/baseline.py` | A plain default-SCIP solve |
| `generators/` | Instance generators: lot sizing, facility location, a production-distribution LP |
| `policies/` | Agent-written policies, kept unedited as research artifacts: pilots (`lot_sizing/`, `facility_location/`) and the Nov 22 sessions (`sessions/`); `noop.py` is plain SCIP; `examples/` are ours, not an agent's |
| `experiments/` | Entry points: instances, optima, the benchmark, single replays, agent sessions (`sessions/`), Engaging jobs (`engaging/`) |
| `analysis/overlap/` | Root closure and implication LPs (are the agent's cuts implied by SCIP's?) |
| `analysis/absorb/` | Window cuts iterated to a fixed point; the absorption mechanism |
| `analysis/certify/` | Validity certificates and checks against known solutions |
| `analysis/report/` | Every table and figure in the report, built from `results/` |
| `results/` | Small CSV/JSON results, tables and figures, agent session records (`sessions/`) (committed) |
| `pilots/` | Earlier pilots with HiGHS: LP warm starts (the registered topic) and facility-location cuts |
| `docs/` | Findings, design, validity, overhead, TA feedback |
| `writeups/` | Interim report; final report and slides |

## AI use

LLM agents are the object of study here. They were also used as a tool in building and running the
project, including writing parts of this code and documentation. The final report includes a statement
separating the two.
