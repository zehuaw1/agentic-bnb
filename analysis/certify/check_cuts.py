"""Empirical cut checks against known feasible solutions (incumbent.tsv files from harness dumps).

  ls      max violation of the strongest (l,S) inequality over every solution; must be <= 0 (up to tolerance)
  window  min slack of every logged window cut (v3_cuts.json from window_v3/v4) over every solution; must be >= 0

Passing shows the cuts keep these solutions, not that they are valid for all integer-feasible points.

Usage:
  python analysis/certify/check_cuts.py --instance MPS ls     INC.tsv [INC.tsv ...]
  python analysis/certify/check_cuts.py --instance MPS window CUTLOG.json[,CUTLOG.json...] INC.tsv [INC.tsv ...]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_sol(path):
    return {ln.split()[0]: float(ln.split()[1]) for ln in open(path).read().split("\n")[1:] if ln}


def ls_maxviol(P, val):
    N, T = P["N"], P["T"]
    D = np.array(P["d"]); CUM = np.concatenate([np.zeros((N, 1)), D.cumsum(1)], 1); worst = -1e9
    for i in range(N):
        x = np.array([val.get(P["x"](i, t), 0) for t in range(T)])
        y = np.array([val.get(P["y"](i, t), 0) for t in range(T)])
        s = np.array([val.get(P["s"](i, t), 0) for t in range(T)])
        for l in range(T):
            Dtl = CUM[i, l + 1] - CUM[i, :l + 1]; term = np.minimum(x[:l + 1], Dtl * y[:l + 1])
            suf = np.cumsum(term[::-1])[::-1]
            worst = max(worst, float(np.max(Dtl - (np.concatenate([[0], s[:l]]) + suf))))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instance", default=os.environ.get("AGENTBNB_INSTANCE"))
    ap.add_argument("kind", choices=["ls", "window"])
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if not a.instance:
        sys.exit("need --instance PATH or AGENTBNB_INSTANCE")
    os.environ["AGENTBNB_INSTANCE"] = os.path.abspath(a.instance)
    sys.path.insert(0, os.path.join(REPO, "policies", "lot_sizing"))
    import lsp_struct
    P = lsp_struct.parse()
    if a.kind == "ls":
        worst = max(ls_maxviol(P, read_sol(f)) for f in a.files)
        print("max (l,S) violation over incumbents:", worst, "n_inc", len(a.files))
        return
    import subprob
    cutfiles, incs = a.files[0].split(","), a.files[1:]
    sols = [read_sol(f) for f in incs]
    worst = 1e18
    for cf in cutfiles:
        for d in json.load(open(cf))["log"]:
            for val in sols:
                worst = min(worst, subprob.window_cost(val, d["k"], d["l"], d["pi"], d["rho"]) - d["z"])
    print("min slack over cuts x incumbents:", worst, "n_inc", len(incs))


if __name__ == "__main__":
    main()
