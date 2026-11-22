"""Certify the agent's cuts: prove each one valid with SCIP, and check it against every known feasible solution.

A cut  sum_j a_j v_j >= rhs  is valid if no integer-feasible point violates it, i.e. if
    max { rhs - a.v : v feasible for the MIP } <= 0.
SCIP can prove that bound (its dual bound on the maximization). Three ways, from cheapest to most general:

1. single-item  The cut only uses the variables of one item i (every (l,S) cut does). Any feasible plan,
                restricted to item i, satisfies item i's balance rows, x <= M y, y binary, x, s >= 0; that
                single-item set is a relaxation, so a max violation <= 0 over it proves the cut valid for the
                full model. 90 variables, solved in milliseconds.
2. window       A Lagrangian time-window cut has rhs = (SCIP's dual bound for the window subproblem) - margin.
                It is valid because any feasible plan restricted to the window is feasible for that subproblem
                (written proof in docs/VALIDITY.md). The certificate re-solves the subproblem with a long time
                limit and checks rhs <= its proven lower bound.
3. full         Generic, for any cut: maximize the violation over the whole model with a time limit. The result
                is "proved valid" (dual bound <= tol), "refuted" (a feasible point violates it: the cut is
                invalid) or "undecided" (time limit). Expensive, so it runs on a sample.

Also, every cut is evaluated at every known feasible solution (the optimum from results/optima/ and the
solutions SCIP finds in a short run). That check alone shows a cut is objective-preserving, not valid.

Cut sources: runs/overlap/<instance>/lp_loop.json ((l,S) closure and fresh window cuts, from
analysis/overlap/lp_loop.py), the logged window cuts (ls_15_30_s1 only), and any harness cut logs
(cuts.jsonl from `harness --log-cuts`).

Writes results/certification_<instance>.json.

Usage:
  python analysis/certify/certify_cuts.py --instance instances/ls_15_30_s1.mps
         [--cut-logs runs/x/cuts.jsonl ...] [--full-sample 20] [--full-tl 30] [--window-tl 120] [--max-lS N]
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from pyscipopt import Model, quicksum

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "policies" / "lot_sizing"))
TOL = 1e-6        # "proved valid": SCIP's bound on the max violation is at most this
NOISE = 1e-5      # a point violating by less than NOISE * max(1, |rhs|) is numerical noise, not a counterexample
FEASTOL = 1e-9    # SCIP's feasibility/integrality tolerance in the certificate MIPs (default 1e-6). With the
                  # default, a binary y can sit at ~1e-6 and x <= M y then lets ~1e-3 of production through
                  # without a setup, which "violates" a valid (l,S) cut by ~1e-4 (seen on 9 of 11,459 cuts).


def refuted(lb, rhs):
    return lb > NOISE * max(1.0, abs(rhs))


def item_of(name, N, T):
    j = int(name[1:])
    return (j % (N * T)) // T  # x: 0..N*T-1, y: N*T.., s: 2*N*T.. ; all laid out item-major


class SingleItem:
    """Item i's single-item relaxation with all T periods; the objective is set per cut."""

    def __init__(self, P, i):
        N, T = P["N"], P["T"]
        m = Model()
        m.hideOutput()
        m.setParam("limits/time", 10)
        m.setParam("numerics/feastol", FEASTOL)
        self.v = {}
        for t in range(T):
            x = m.addVar(lb=0, name=P["x"](i, t))
            y = m.addVar(vtype="B", name=P["y"](i, t))
            s = m.addVar(lb=0, name=P["s"](i, t))
            self.v.update({x.name: x, y.name: y, s.name: s})
            m.addCons(x + (self.v[P["s"](i, t - 1)] if t else 0) - s == P["d"][i][t])
            m.addCons(x <= P["M"][i][t] * y)
        self.m = m

    def max_violation(self, co, rhs):
        m = self.m
        m.freeTransform()
        m.setObjective(rhs - quicksum(a * self.v[n] for n, a in co.items()), "maximize")
        m.optimize()
        return m.getStatus(), m.getDualbound(), m.getPrimalbound()


def full_check(mps, co, rhs, tl):
    m = Model()
    m.hideOutput()
    m.readProblem(mps)
    m.setParam("limits/time", tl)
    m.setParam("numerics/feastol", FEASTOL)
    v = {x.name: x for x in m.getVars()}
    m.setObjective(rhs - quicksum(a * v[n] for n, a in co.items()), "maximize")
    m.optimize()
    ub, lb = m.getDualbound(), (m.getPrimalbound() if m.getNSols() else -np.inf)
    verdict = "proved valid" if ub <= TOL else ("refuted" if refuted(lb, rhs) else "undecided")
    return dict(verdict=verdict, max_violation_upper=ub, max_violation_found=lb, status=m.getStatus())


def read_sol(path):
    val = {}
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2 and p[0][0] == "c":
            try:
                val[p[0]] = float(p[1])
            except ValueError:
                pass
    return val


def known_solutions(mps, opt_sol, tl=30):
    sols = []
    if opt_sol and os.path.exists(opt_sol):
        sols.append(("optimum", read_sol(opt_sol)))
    m = Model()
    m.hideOutput()
    m.readProblem(mps)
    m.setParam("limits/time", tl)
    m.optimize()
    names = [x.name for x in m.getVars()]
    for k, s in enumerate(m.getSols()):
        sols.append((f"scip_{tl}s_sol{k}", {n: m.getSolVal(s, x) for n, x in zip(names, m.getVars())}))
    return sols


def slack(co, rhs, val):
    return sum(a * val.get(n, 0.0) for n, a in co.items()) - rhs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instance", required=True)
    ap.add_argument("--cut-logs", nargs="*", default=[])
    ap.add_argument("--full-sample", type=int, default=20, help="cuts per family for the generic full-model check")
    ap.add_argument("--full-tl", type=float, default=30.0)
    ap.add_argument("--window-tl", type=float, default=120.0)
    ap.add_argument("--max-lS", type=int, default=0, help="certify only a random sample of this many (l,S) cuts (0 = all)")
    ap.add_argument("--only-logs", action="store_true", help="certify only the cuts in --cut-logs")
    ap.add_argument("--tag", default="", help="suffix for the output file: results/certification_<instance><tag>.json")
    a = ap.parse_args()
    mps = str(Path(a.instance).resolve())
    stem = Path(mps).stem
    os.environ["AGENTBNB_INSTANCE"] = mps
    import lsp_struct
    import subprob
    P = lsp_struct.parse(mps)
    N, T = P["N"], P["T"]
    rng = random.Random(0)

    # ---- collect cuts: (family, coefs, rhs, label)
    cuts = []
    lp_loop = REPO / "runs" / "overlap" / stem / "lp_loop.json"
    if a.only_logs:
        pass
    elif lp_loop.exists():
        J = json.loads(lp_loop.read_text())
        cuts += [("lS", c[0], c[1], c[2]) for c in J["cuts"]]
        cuts += [("window_fresh", c[0], c[1], c[2]) for c in J["freshwin"]]
    else:
        print(f"note: {lp_loop} missing; run analysis/overlap/lp_loop.py (or root_closure.py) first")
    win_logs = []
    if stem == "ls_15_30_s1" and not a.only_logs:
        for f in sorted(glob.glob(str(REPO / "results" / "overlap" / "window_cut_logs" / "*.json"))):
            for e in json.load(open(f))["log"]:
                win_logs.append((Path(f).stem, e))
                co = {}
                for i in range(N):
                    for t in range(e["k"], e["l"] + 1):
                        co[P["y"](i, t)] = co.get(P["y"](i, t), 0) + P["sc"][i]
                        co[P["s"](i, t)] = co.get(P["s"](i, t), 0) + P["hc"][i]
                    if e["pi"]:
                        co[P["s"](i, e["k"] - 1)] = co.get(P["s"](i, e["k"] - 1), 0) + e["pi"][i]
                    if e["rho"]:
                        co[P["s"](i, e["l"])] = co.get(P["s"](i, e["l"]), 0) - e["rho"][i]
                cuts.append(("window_logged", co, e["z"] - 1e-6 * abs(e["z"]) - 1e-4, [Path(f).stem, e["k"], e["l"]]))
    for f in a.cut_logs:
        for ln in open(f):
            r = json.loads(ln)
            fam = f"harness_log_{Path(f).parent.name}"
            if r["lhs"] is not None:  # a.x >= lhs
                cuts.append((fam, r["coefs"], r["lhs"], [Path(f).parent.name, r["node"]]))
            if r["rhs"] is not None:  # a.x <= rhs  is  (-a).x >= -rhs
                cuts.append((fam, {k: -v for k, v in r["coefs"].items()}, -r["rhs"], [Path(f).parent.name, r["node"]]))
    fams = sorted({c[0] for c in cuts})
    print({f: sum(c[0] == f for c in cuts) for f in fams}, flush=True)
    report = dict(instance=stem, tol=TOL, noise=NOISE, feastol=FEASTOL)

    # ---- 1. single-item certificate for every cut that touches one item
    single = {}
    lS_like = [c for c in cuts if len({item_of(n, N, T) for n in c[1]}) == 1]
    if a.max_lS and len(lS_like) > a.max_lS:
        lS_like = rng.sample(lS_like, a.max_lS)
    t0 = time.time()
    by_item = {}
    for fam, co, rhs, lab in lS_like:
        i = item_of(next(iter(co)), N, T)
        if i not in by_item:
            by_item[i] = SingleItem(P, i)
        st, ub, lb = by_item[i].max_violation(co, rhs)
        r = single.setdefault(fam, dict(n=0, proved=0, within_noise=0, refuted=0, undecided=0, max_ub=-np.inf,
                                        worst=None, refuted_cuts=[]))
        r["n"] += 1
        if ub <= TOL:
            r["proved"] += 1
        elif refuted(lb, rhs):
            r["refuted"] += 1
            r["refuted_cuts"].append(dict(label=[str(x) for x in lab], rhs=rhs, violation=lb))
        elif lb > -np.inf and ub <= NOISE * max(1.0, abs(rhs)):
            r["within_noise"] += 1
        else:
            r["undecided"] += 1
        if ub > r["max_ub"]:
            r["max_ub"], r["worst"] = ub, [str(x) for x in lab]
    for fam, r in single.items():
        r["max_ub"] = float(r["max_ub"])
        print(f"single-item {fam}: {r}  ({time.time() - t0:.0f}s)", flush=True)
    report["single_item"] = single

    # ---- 2. window cuts: re-solve each subproblem to optimality
    wres = []
    seen = {}
    for src, e in win_logs:
        key = (e["k"], e["l"], tuple(e["pi"] or []), tuple(e["rho"] or []))
        if key not in seen:
            z, zp, st, nn = subprob.solve_window(e["k"], e["l"], pi=e["pi"], rho=e["rho"], tlim=a.window_tl)
            seen[key] = (z, zp, st)
        z, zp, st = seen[key]
        rhs = e["z"] - 1e-6 * abs(e["z"]) - 1e-4
        wres.append(dict(log=src, k=e["k"], l=e["l"], logged_status=e["status"], rhs=rhs, resolved_dual=z,
                         resolved_primal=zp, resolved_status=st, certified=bool(rhs <= z + TOL), margin=z - rhs))
    if wres:
        report["window_resolve"] = dict(n=len(wres), certified=sum(w["certified"] for w in wres),
                                        min_margin=min(w["margin"] for w in wres),
                                        statuses=sorted({w["resolved_status"] for w in wres}), cuts=wres)
        print("window re-solve:", {k: v for k, v in report["window_resolve"].items() if k != "cuts"}, flush=True)

    # ---- 3. generic full-model check on a sample of each family
    full = {}
    for fam in fams:
        pool = [c for c in cuts if c[0] == fam]
        for fam_, co, rhs, lab in rng.sample(pool, min(a.full_sample, len(pool))):
            r = full_check(mps, co, rhs, a.full_tl)
            f = full.setdefault(fam, dict(n=0, proved=0, refuted=0, undecided=0, max_ub=-np.inf))
            f["n"] += 1
            f[{"proved valid": "proved", "refuted": "refuted", "undecided": "undecided"}[r["verdict"]]] += 1
            f["max_ub"] = float(max(f["max_ub"], r["max_violation_upper"]))
        print(f"full-model {fam}: {full.get(fam)}", flush=True)
    report["full_model_sample"] = dict(time_limit=a.full_tl, families=full)

    # ---- 4. every cut at every known feasible solution
    sols = known_solutions(mps, str(REPO / "results" / "optima" / f"{stem}.sol"))
    emp = {}
    for fam in fams:
        pool = [c for c in cuts if c[0] == fam]
        worst = min(slack(co, rhs, val) for _, co, rhs, _ in pool for _, val in sols)
        cut_off = sum(any(slack(co, rhs, val) < -1e-6 for _, val in sols) for _, co, rhs, _ in pool)
        emp[fam] = dict(n_cuts=len(pool), n_solutions=len(sols), min_slack=float(worst), cuts_cutting_off_a_solution=cut_off)
    report["known_solutions"] = dict(solutions=[s[0] for s in sols], families=emp)
    print("known solutions:", emp, flush=True)

    out = REPO / "results" / f"certification_{stem}{a.tag}.json"
    out.write_text(json.dumps(report, indent=1, default=float))
    print("wrote", out.relative_to(REPO))


if __name__ == "__main__":
    main()
