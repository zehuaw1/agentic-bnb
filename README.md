# agentic-bnb: an AI agent inside branch-and-bound

What happens when an LLM agent works *inside* a running MIP solve?

SCIP pauses a few times during the solve. At each pause, the agent:
- reads detailed dumps of the solver state (the model, full statistics, node
  logs, LP values and duals);
- rewrites its own cut, branching and probe code.

The same solve then continues with the new code. Every cut must be provably
valid, so SCIP still certifies the optimum.

The goal is to understand what the agent does in this loop and **when and why
it helps**, more than to win a benchmark against SCIP. Questions:

1. **Overlap.** Are the agent's cuts implied by SCIP's own cuts?
2. **Information.** Does reading the instance data change what the agent
   writes?
3. **Division of labour.** Do primal and dual agents, or two agents choosing
   their own roles, beat one agent with the same budget?
4. **Mechanism.** Why do strongly violated valid cuts sometimes barely move the
   bound?

This is a term project for MIT 6.C571 (Optimization), Fall 2026, by Avril Cui,
Zehua Wang and Yibo Cheng.

## Status

Pilots are done; the main experiments are being built. The short version of
the pilots, on capacitated lot sizing:
- The agent inferred the problem structure from an unlabeled matrix and wrote
  valid (l,S) and Lagrangian time-window cuts.
- SCIP's generic cuts already exceed the agent's full (l,S) closure. Adding all
  of the agent's cuts moves SCIP's root bound by 0.06 on about 122,600.
- 94% of those cuts are *not* implied by SCIP's relaxation. They cut off parts
  that don't matter for the objective.
- The window cuts are absorbed by the LP for a reason LP duality explains.

Details: [`docs/FINDINGS.md`](docs/FINDINGS.md). Plan:
[`docs/DESIGN.md`](docs/DESIGN.md). If you are an AI agent, start with
[`AGENTS.md`](AGENTS.md).

## Quickstart

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). SCIP comes with
the `pyscipopt` wheel.

```bash
uv sync
uv run python generators/lot_sizing.py 15 30 1 0.92 instances/ls_15_30_s1.mps

# 60 s CPU-budget solve with an agent-written policy, no pauses
PYTHONPATH=src uv run python -m agentbnb.harness instances/ls_15_30_s1.mps \
  --policy policies/lot_sizing/ls_root_only.py --out runs/demo \
  --pause-every 0 --seed 0 --time-limit 60

# interactive: pause every 2000 nodes, edit the policy, then `touch runs/live/go_1`
PYTHONPATH=src uv run python -m agentbnb.harness instances/ls_15_30_s1.mps \
  --policy my_policy.py --out runs/live --pause-every 2000 --time-limit 60
```

## Layout

| Path | Contents |
|---|---|
| `src/agentbnb/harness.py` | In-solve agent loop: SCIP hooks, pauses, dumps, hot reload |
| `src/agentbnb/baseline.py` | Default-SCIP baseline runs |
| `generators/` | Instance generators: lot sizing, facility location, a production-distribution LP |
| `policies/` | Agent-written policies from the pilots, kept as artifacts, plus `noop.py` |
| `analysis/overlap/` | Root closure and implication LPs (are the agent's cuts implied by SCIP's?) |
| `analysis/absorb/` | Iterated window cuts and the absorption mechanism |
| `pilots/` | Earlier pilots: LP warm starts with HiGHS, HiGHS facility-location cuts |
| `scripts/` | Instance regeneration, frozen-policy replay |
| `results/` | Small summaries of every pilot run (`pilot_runs.csv`) and analysis outputs |
| `docs/` | Findings and the experimental design |

Instances are not committed. `scripts/make_instances.sh` regenerates every
instance used so far from fixed seeds.

## AI use

LLM agents are the object of study here. They are also used as a tool in
building and running the project, including writing parts of this code and
documentation. The final report will include a statement separating the two,
as the course requires.
