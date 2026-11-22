"""Solve instances to proven optimality (or as far as a time limit allows) with default SCIP.

The analyses measure "gap closed" against z*. Earlier pilots used the best solution found (123,903 on
ls_15_30_s1) as a stand-in; this script replaces it with SCIP's proven bounds.

Writes results/optima.json (one entry per instance: status, primal, dual, gap, time, nodes) and the best
solution to results/optima/<instance>.sol, which the cut certification uses.

Usage:
  python experiments/solve_optima.py instances/ls_15_30_s1.mps [more.mps ...] [--time-limit 7200] [--threads 1]
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from pyscipopt import Model

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "optima.json"


def solve(path, time_limit, seed=0):
    m = Model()
    m.hideOutput()
    m.readProblem(str(path))
    m.setParam("limits/time", time_limit)
    m.setParam("timing/clocktype", 1)  # CPU clock
    m.setParam("randomization/randomseedshift", seed)
    t0 = time.time()
    m.optimize()
    res = dict(status=m.getStatus(), primal=m.getPrimalbound(), dual=m.getDualbound(), gap=m.getGap(),
               nodes=m.getNTotalNodes(), cpu_time=round(m.getSolvingTime(), 1), wall_time=round(time.time() - t0, 1),
               time_limit=time_limit, scip_version=m.version() if hasattr(m, "version") else None)
    if m.getNSols():
        sol_dir = REPO / "results" / "optima"
        sol_dir.mkdir(parents=True, exist_ok=True)
        m.writeBestSol(str(sol_dir / f"{Path(path).stem}.sol"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--time-limit", type=float, default=7200.0)
    a = ap.parse_args()
    for p in a.instances:
        res = solve(p, a.time_limit)
        OUT.parent.mkdir(exist_ok=True)
        with open(OUT.with_suffix(".lock"), "w") as lock:  # several solves may run side by side
            fcntl.flock(lock, fcntl.LOCK_EX)
            allres = json.loads(OUT.read_text()) if OUT.exists() else {}
            allres[Path(p).stem] = res
            OUT.write_text(json.dumps(allres, indent=1, sort_keys=True))
        print(Path(p).stem, res, flush=True)


if __name__ == "__main__":
    main()
