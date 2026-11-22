# What the LLM adds in computation

The TA asked how much computation the LLM adds: compute, or just extra run time. There are three
separate costs, measured in different places. Keep them apart in the report.

| Cost | What it is | Inside SCIP's budget? | Where it is measured |
|---|---|---|---|
| **Hook CPU** | Time the agent-written *code* spends inside SCIP: separating cuts, solving window subproblems, choosing branches | **Yes.** Hooks run in SCIP's process, and the budget is SCIP's CPU clock | `final.json` -> `hook_cpu_s` / `hook_cpu_total_s`; the `hook_cpu_total_s` column of `results/bench_*.csv` |
| **Throughput loss** | Hooks slow down every node, so fewer nodes fit in the budget | Yes (it is the hook CPU's effect) | nodes per run, arm vs `noop`, in `results/bench_*.csv` |
| **LLM time** | Wall-clock time the solve waits at each pause while the agent reads dumps and edits the policy | **No.** The solve is paused; SCIP's clock is stopped | `final.json` -> `pause_wall_s`, one entry per pause |
| **Tokens** | The LLM's own compute, as API usage | No | the agent transcript (Claude Code `/cost`, or the SDK's usage fields) |

## What we have measured

From the pilots (docs/FINDINGS.md sections 4, 5 and 8) and the benchmark replays (`results/bench_ls.csv`
once `experiments/run_benchmark.sh` has run):

- (l,S) separation at the root costs well under 1 s of hook CPU per run. In a 10 s smoke test it was
  0.19 s, about 2% of the budget.
- (l,S) separation at every node cut node throughput by 25-30% in the pilots. The benchmark gives the
  exact figure per instance.
- Window cuts: the in-solve window subproblems cost 6-8 s of a 60 s budget in the pilots (11-14%), and
  6.2 s of a 10 s smoke run.
- LLM time per pause, measured in the two Nov 22 sessions (`results/sessions/*/final.json` -> `pause_wall_s`):
  A 240 / 101 / 67 s, B 210 / 67 / 39 s. In total 407 s and 315 s against a 60 s CPU budget, so the solve
  waited 5-7 times longer than it ran. The first pause is the longest, because the agent has to understand the
  model. The pilot sessions took 5-10 minutes per pause (from notes; not logged then).
- Tokens: about 120k per session (117,487 and 121,274), 24-26 tool calls each.
- Session hook CPU: the agents' fix-and-optimize heuristics used 28-30 s of the 60 s budget, by their own caps,
  so half of SCIP's budget went to agent-written code.

## How to state the assumption

The TA suggested assuming that LLM inference time is negligible compared with solving time. On our
60-second instances it is not: a 5-10 minute pause is 5-10 times the whole solve. Say instead:

> The LLM's time is a fixed cost per pause, 1-4 minutes in our sessions, independent of the
> instance's size. It is outside the solver's CPU budget, which we report separately. What the agent
> produces is ordinary code: every replay in our benchmark runs it with no LLM calls at all. So the LLM's
> cost is paid once per instance family and amortized over every solve that reuses the policy, and in an
> in-loop session it becomes small relative to solves that take hours. For the in-solver comparison we
> therefore assume LLM time is negligible next to solving time and charge only the hook CPU, which is
> measured inside the budget. On our small instances this assumption does not hold, and our results do
> not show that larger instances would benefit; we list that as the next experiment.

Do not claim that larger problems *will* show a benefit. The pilots give no evidence either way. It is a
hypothesis, and the "if we had another week" section is the right place for it.
