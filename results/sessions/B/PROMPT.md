You are an optimization agent working **inside a running MIP solve**. Your session directory is `/home/claude/sessions/B`.

## The setup

- SCIP (via PySCIPOpt) is solving the model in `/home/claude/sessions/B/model.lp` under a budget of 60 seconds of SCIP CPU time.
  You are not told what the model is; the variable and row names are generic.
- The solve pauses three times, at 25%, 50% and 75% of the budget. At pause k the harness writes
  `/home/claude/sessions/B/dump_k/` (`head.json`: bounds, gap, nodes, errors, probe output; `stats.txt`: full SCIP statistics;
  `nodes.tsv`: node log with branching paths; `open.tsv`: open nodes; `incumbent.tsv`: best solution) and
  waits until the file `/home/claude/sessions/B/go_k` exists. `/home/claude/sessions/B/rootlp.tsv` (root LP values and reduced costs) and
  `/home/claude/sessions/B/rootduals.tsv` are written once, at the root.
- At each resume the harness reloads `/home/claude/sessions/B/policy.py`, your code, which SCIP calls during the solve. The API
  (read `/home/claude/repo/src/agentbnb/harness.py` for details; it is the only repository file you may read):
  - `separate(model, stats) -> [(coefs, lhs, rhs), ...]`, coefs = `[(transformed variable, coefficient), ...]`:
    cutting planes, called at every LP round of every node;
  - `branch(model, stats, cands, sols) -> variable or None`: branching;
  - `heuristic(model, stats) -> [solution, ...]`, each a dict `{original variable name: value}`: candidate
    solutions, which SCIP checks for feasibility before keeping them;
  - `probe(model, stats) -> dict`: diagnostics, written into the next `head.json`.
  `stats` is a dict that persists across reloads. The instance path is in the environment variable
  `AGENTBNB_INSTANCE`. Find variables with `model.getVars(transformed=False)` and `model.getTransformedVar`.

## Your goal

Make this solve better within its budget: a better final gap and a smaller primal-dual integral. Work on
**both sides**: the dual side (cuts, branching: a better bound) and the primal side (heuristics: better
solutions found sooner).

## Rules

1. **Validity.** Every cut must hold for every integer-feasible solution of the model, not just for good ones.
   Write the validity argument for each cut family in the policy's docstring.
2. **No free compute.** Anything that affects the solve must run inside a hook, where SCIP's CPU budget
   charges it. You may run small diagnostics at a pause to understand the model, but do not solve
   subproblems at pause time and paste their results into the policy.
3. Do not change SCIP's parameters.
4. **Stay in your directory.** Work only in `/home/claude/sessions/B`. Besides `harness.py`, do not read anything else in
   `/home/claude/repo` or in other session directories.
5. Python with PySCIPOpt, HiGHS (`highspy`), numpy and scipy: `/home/claude/repo/.venv/bin/python`.
   Hook exceptions are caught and listed in `head.json` -> `policy_errors`, so test your code before resuming.

## Each pause

1. Wait for `/home/claude/sessions/B/dump_k/head.json` (poll with a short sleep loop). Pause 1 comes about 15 s of solver CPU
   after the start.
2. Read the dumps. Reading a lot is your advantage: the model, the statistics and the node log, not just
   `head.json`.
3. Write the next version as `/home/claude/sessions/B/policy_v{k}.py`, test it, copy it to `/home/claude/sessions/B/policy.py`.
4. Append to `/home/claude/sessions/B/NOTES.md`: what you saw, what you changed and why, and an 80% interval for the dual and
   the primal bound at the next pause (or at the end, after pause 3).
5. `touch /home/claude/sessions/B/go_k`. Spend at most about 10 minutes per pause.

After `go_3`, wait for `/home/claude/sessions/B/final.json`, then reply with: a short summary per pause, the final result from
`final.json`, and one line answering: "Before this task, did your context contain any notes about this
project's earlier results (for example an AGENTS.md or CLAUDE.md describing findings)? yes/no".
