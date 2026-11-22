# Agent session A, final policy (policy_v3.py), archived unedited by experiments/sessions/archive_session.sh.
# Session record: results/sessions/A/
"""Policy v3 for a capacitated multi-item lot-sizing model (15 items x 30 periods, setup times, shared
per-period capacity rows). Structure is detected from the instance file, not hard-coded.

Detected structure, per item i and period t:
  balance  x_it + s_i,t-1 - s_it = d_it    (s_i,-1 absent: zero initial stock)
  setup    x_it <= M_it y_it,  y binary
  capacity sum_i (st_i y_it + a_i x_it) <= C_t   (left alone)

Cuts: (l,S) inequalities (Barany, Van Roy, Wolsey 1984). For one item, a period l and any S subset of {0..l}:
    sum_{t in S} x_t <= sum_{t in S} D(t,l) y_t + s_l,     D(t,l) = d_t + ... + d_l.
  Validity: take any feasible (x,y,s) of the model (integer y). For t in S with y_t = 0 we have x_t = 0, so
  the term holds trivially. Units produced in periods t in S either meet demand of periods t..l or are still in
  stock at the end of l (flow conservation with s >= 0, no initial stock and no backlog). Production in S that
  is consumed in periods <= l is at most D(t*,l) for t* = first producing period in S, and more sharply at most
  sum over t in S with y_t = 1 of the demand of [t, l] not yet covered, which is <= sum_{t in S} D(t,l) y_t;
  the rest is part of s_l. Hence the inequality holds for every point of the single-item uncapacitated
  relaxation (x>=0, s>=0, balance, x<=My) which contains every feasible point of this model; it does not
  depend on the objective or on any incumbent. Separated exactly: for each l take S = {t<=l: x*_t > D(t,l)y*_t}.
  Only variables that are active in the transformed problem are used (a cut touching a presolve-removed
  variable is skipped), so the transformed cut is the same inequality.

Heuristic: fix-and-optimize. Starting from the best known solution (SCIP's incumbent or our own), free the
  setup binaries of a neighbourhood (v2: rotating random 8-period windows over all items, 10-period windows
  over 8 random items, or all periods of 4 random items; v3: random 12-period windows over all items or all periods of
  7 random items, 2.5 s each, never past the time limit), fix all other setup binaries to their values, and solve
  that sub-MIP with HiGHS (1 thread, short time limit) inside the heuristic hook. Improved solutions are
  submitted to SCIP, which checks feasibility. CPU is capped at a fraction of SCIP's solving time.
"""
import os
import time

import numpy as np

_CACHE = {}


def _detect(path):
    from pyscipopt import Model
    m = Model(); m.hideOutput(); m.readProblem(path)
    obj = {v.name: v.getObj() for v in m.getVars()}
    bal, setupM = {}, {}
    for c in m.getConss():
        co = m.getValsLinear(c); lhs, rhs = m.getLhs(c), m.getRhs(c)
        if abs(lhs - rhs) < 1e-9 and len(co) <= 3:
            bal[c.name] = (co, rhs)
        elif len(co) <= 2 and rhs == 0 and lhs < -1e19:
            xs = [k for k, a in co.items() if a > 0]; ys = [k for k, a in co.items() if a < 0]
            if len(xs) == 1:
                setupM[xs[0]] = (ys[0] if ys else None, -co[ys[0]] if ys else 0.0)
    rows = {}
    for name, (co, d) in bal.items():
        x = [k for k in co if k in setupM]
        if len(x) != 1:
            continue
        x = x[0]
        sout = [k for k, a in co.items() if a == -1 and k != x]
        sin = [k for k, a in co.items() if a == 1 and k != x]
        rows[x] = dict(x=x, y=setupM[x][0], M=setupM[x][1], d=d, sin=sin[0] if sin else None,
                       sout=sout[0] if sout else None)
    by_sin = {r["sin"]: r for r in rows.values() if r["sin"]}
    items = []
    for r in rows.values():
        if r["sin"] is None:
            ch = [r]
            while ch[-1]["sout"] in by_sin:
                ch.append(by_sin[ch[-1]["sout"]])
            items.append(ch)
    return dict(items=items, obj=obj)


def _struct(model):
    if "S" not in _CACHE:
        path = os.environ["AGENTBNB_INSTANCE"]
        S = _detect(path)
        orig = {v.name: v for v in model.getVars(transformed=False)}
        tv = {}
        for n, v in orig.items():
            try:
                tv[n] = model.getTransformedVar(v)
            except Exception:
                tv[n] = None
        S["orig"] = orig
        S["tv"] = tv
        _CACHE["S"] = S
    return _CACHE["S"]


# ---------------------------------------------------------------- cuts
def separate(model, stats):
    S = _struct(model)
    tv = S["tv"]
    act = {}

    def val(n):
        if n not in act:
            v = tv.get(n)
            act[n] = (model.getSolVal(None, v), v.isActive()) if v is not None else (0.0, False)
        return act[n][0]

    out = []
    maxper = 3 if model.getDepth() > 0 else 6
    for ch in S["items"]:
        cand = []
        for l in range(len(ch)):
            if ch[l]["sout"] is None:
                continue
            D = 0.0; viol = -val(ch[l]["sout"]); Sset = []
            for t in range(l, -1, -1):
                r = ch[t]
                D += r["d"]
                xv = val(r["x"]); yv = val(r["y"]) if r["y"] else 0.0
                if xv > D * yv + 1e-9:
                    viol += xv - D * yv; Sset.append((t, D))
            if viol > 1e-3 and Sset:
                co = {ch[l]["sout"]: -1.0}
                for t, Dt in Sset:
                    co[ch[t]["x"]] = co.get(ch[t]["x"], 0.0) + 1.0
                    if ch[t]["y"]:
                        co[ch[t]["y"]] = co.get(ch[t]["y"], 0.0) - Dt
                if not all(act[n][1] for n in co):
                    continue
                norm = sum(a * a for a in co.values()) ** 0.5
                cand.append((viol / norm, co))
        cand.sort(key=lambda z: -z[0])
        for _, co in cand[:maxper]:
            out.append(([(tv[n], a) for n, a in co.items()], -model.infinity(), 0.0))
    stats["ls_found"] = stats.get("ls_found", 0) + len(out)
    return out


def branch(model, stats, cands, sols):
    return None


# ---------------------------------------------------------------- heuristic
HEUR_FRAC = 0.45       # heuristic CPU <= this fraction of SCIP solving time
SUB_TL = 2.5           # seconds per sub-MIP


def _highs(S):
    if "H" not in _CACHE:
        import highspy
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.readModel(os.environ["AGENTBNB_INSTANCE"])
        lp = h.getLp()
        names = list(lp.col_names_)
        idx = {n: i for i, n in enumerate(names)}
        ycols = [[idx[r["y"]] if r["y"] else None for r in ch] for ch in S["items"]]
        _CACHE["H"] = dict(h=h, names=names, idx=idx, ycols=ycols, lo=np.array(lp.col_lower_),
                           up=np.array(lp.col_upper_), allc=np.arange(len(names), dtype=np.int32),
                           cost=np.array(lp.col_cost_), off=lp.offset_)
    return _CACHE["H"]


def _windows(T):
    ws = []
    for W, st in [(6, 3), (5, 2), (8, 4)]:
        for w in list(range(0, T - W + 1, st)) + [T - W]:
            ws.append((w, W))
    return ws


def heuristic(model, stats):
    t0 = time.process_time()
    hs = stats.setdefault("fo", dict(cpu=0.0, runs=0, improved=0, k=0, best=None, sol=None, log=[]))
    if hs["cpu"] > HEUR_FRAC * model.getSolvingTime():
        return []
    if model.getNSols() == 0:
        return []
    if model.getParam("limits/time") - model.getSolvingTime() < 0.8:
        return []
    S = _struct(model); H = _highs(S); names = H["names"]
    # start point: our own best or SCIP's incumbent, whichever is better
    pb = model.getPrimalbound()
    if hs["sol"] is None or pb < hs["best"] - 1e-6:
        sol = model.getBestSol()
        hs["sol"] = np.array([model.getSolVal(sol, S["orig"][n]) for n in names])
        hs["best"] = pb
    cur = hs["sol"]
    T = len(S["items"][0]); I = len(S["items"])
    import random
    rng = hs.setdefault("rng", random.Random(12345))
    ws = _windows(T)
    if hs["k"] < len(ws) and hs.get("phase1", True) is False:
        pass
    kind = ("time12", "time12", "item7")[hs["k"] % 3]
    if kind == "time12":
        w = rng.randrange(0, T - 12 + 1); its = set(range(I)); W = 12
    elif kind == "item7":
        w = 0; W = T; its = set(rng.sample(range(I), min(7, I)))
    elif kind == "mix":
        w = rng.randrange(0, T - 10 + 1); its = set(rng.sample(range(I), min(8, I))); W = 10
    else:
        w = 0; W = T; its = set(rng.sample(range(I), min(4, I)))
    hs["k"] += 1
    lo = H["lo"].copy(); up = H["up"].copy()
    for i, ch in enumerate(S["items"]):
        for t in range(len(ch)):
            c = H["ycols"][i][t]
            if c is None or (i in its and w <= t < w + W):
                continue
            yv = float(round(cur[c]))
            lo[c] = up[c] = yv
    h = H["h"]
    h.changeColsBounds(len(names), H["allc"], lo, up)
    left = model.getParam("limits/time") - model.getSolvingTime()
    h.setOptionValue("time_limit", max(0.2, min(SUB_TL, left - 0.3)))
    h.setOptionValue("mip_rel_gap", 1e-4)
    h.setOptionValue("objective_bound", hs["best"])
    out = []
    try:
        h.run()
        info = h.getInfo()
        if info.primal_solution_status == 2 and info.objective_function_value < hs["best"] - 1e-6:
            x = np.array(h.getSolution().col_value)
            for i, ch in enumerate(S["items"]):
                for c in H["ycols"][i]:
                    if c is not None:
                        x[c] = float(round(x[c]))
            x = np.where(np.abs(x) < 1e-9, 0.0, x)
            hs["sol"] = x
            hs["best"] = info.objective_function_value
            hs["improved"] += 1
            hs["log"].append((round(model.getSolvingTime(), 2), kind, w, W, round(hs["best"], 2)))
            out = [{n: float(x[j]) for j, n in enumerate(names) if x[j] != 0.0}]
    finally:
        hs["runs"] += 1
        hs["cpu"] += time.process_time() - t0
    return out


def probe(model, stats):
    hs = stats.get("fo", {})
    return dict(ls_found=stats.get("ls_found", 0), fo_cpu=round(hs.get("cpu", 0), 2), fo_runs=hs.get("runs", 0),
                fo_improved=hs.get("improved", 0), fo_best=hs.get("best"), fo_log=hs.get("log", [])[-15:])
