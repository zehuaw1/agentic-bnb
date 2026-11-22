"""No-op policy: never adds cuts or branches, so the run is default SCIP plus harness overhead.
Written as v0 of the lot-sizing pilot session.

Agent-written policy, hot-reloaded at each pause. v0: do nothing (pure SCIP default)."""


def separate(model, stats):
    return []


def branch(model, stats, cands, sols):
    return None
