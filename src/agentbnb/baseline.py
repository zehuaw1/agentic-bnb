"""Default SCIP baseline: status, objective, gap, total nodes, LP iterations, solving time.

Usage: python -m agentbnb.baseline INSTANCE [--seed S] [--time-limit T] [--clock cpu|wall]
"""
import argparse
import json

from pyscipopt import Model


def base(path, seed=0, limit=300.0, clock="cpu"):
    m = Model()
    m.hideOutput()
    m.readProblem(path)
    m.setParam("randomization/randomseedshift", seed)
    m.setParam("limits/time", limit)
    m.setParam("timing/clocktype", 1 if clock == "cpu" else 2)
    m.optimize()
    return dict(status=m.getStatus(), obj=m.getObjVal() if m.getNSols() else None, dual=m.getDualbound(), gap=m.getGap(),
                nodes=m.getNTotalNodes(), lp_iters=m.getNLPIterations(), time=round(m.getSolvingTime(), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m agentbnb.baseline", description=__doc__.split("\n")[0])
    ap.add_argument("instance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--clock", choices=["cpu", "wall"], default="cpu")
    a = ap.parse_args(argv)
    print(json.dumps(base(a.instance, a.seed, a.time_limit, a.clock)))


if __name__ == "__main__":
    main()
