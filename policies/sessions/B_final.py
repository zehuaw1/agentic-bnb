# Agent session B, final policy (policy_v3.py), archived unedited by experiments/sessions/archive_session.sh.
# Session record: results/sessions/B/
"""Policy v1 for the capacitated multi-item lot-sizing model (15 items x 30 periods, setup times).

Structure (detected from the matrix by lsdata.extract, not hard-coded):
  flow     x_it + s_i,t-1 - s_it = d_it   (s_i,-1 = 0),  x, s >= 0
  setup    x_it <= M_it y_it,  y binary
  capacity sum_i (st_i y_it + p_i x_it) <= C_t

DUAL SIDE - (l,S) inequalities, per item i, for l in periods, S subset of {0..l}:
      sum_{t in S} x_it  <=  sum_{t in S} D_i(t,l) y_it + s_il,      D_i(t,l) = d_it + ... + d_il.
  Validity (holds for every feasible point, uses only flow balance, s >= 0, x >= 0 and x_it = 0 when y_it = 0):
  if y_it = 0 for all t in S, LHS = 0 <= s_il. Otherwise let k = min{t in S : y_it = 1}; for t in S with t < k,
  x_it = 0, so  sum_{t in S} x_it <= sum_{t=k..l} x_it = D_i(k,l) + s_il - s_i,k-1 <= D_i(k,l) + s_il
  <= sum_{t in S} D_i(t,l) y_it + s_il  (the term t = k alone contributes D_i(k,l), all others are >= 0).
  The capacity rows are ignored (a relaxation), so the cut is valid for the full model. Exact separation:
  for each l, S* = {t <= l : x*_t > D(t,l) y*_t}. Global cuts.
  (For an x with no setup row, M = 0 and x is fixed to 0; such t never enter S.)

PRIMAL SIDE - fix-and-optimize: take SCIP's incumbent, free the setup variables of a neighbourhood (a window of
  periods, or a group of items), fix all other y to the incumbent, and solve the sub-MIP with HiGHS under a short
  time limit, inside the heuristic hook (charged to SCIP's CPU budget). Any solution found is handed to SCIP,
  which checks it. Total heuristic CPU is capped.
  v2: larger CPU share (60% of solving time since first call, 30 s total), 1.0 s per sub-MIP, window
  boundaries shifted by 2 periods on alternate cycles, one item-group neighbourhood per cycle.
  v3: neighbourhoods are random rectangles (7 random items x 12 consecutive periods), 1.5 s per sub-MIP,
  share 0.7 of solving time.

BRANCHING: SCIP default (returns None).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VERSION = "v3"
HEUR_BUDGET = 30.0       # CPU seconds of heuristic work allowed in total (this version)
SUB_TL = 1.5             # time limit per sub-MIP
MAX_CUTS = 40
HEUR_SHARE = 0.7         # at most this fraction of solving time (since first call) goes to the heuristic
MAX_ROUNDS_NODE = 3


def _data(model, stats):
    if "ls" not in stats:
        from lsdata import extract
        stats["ls"] = extract(os.environ["AGENTBNB_INSTANCE"])
    D = stats["ls"]
    if "tv" not in stats:
        orig = {v.name: v for v in model.getVars(transformed=False)}
        stats["tv"] = {n: model.getTransformedVar(v) for n, v in orig.items()}
    return D, stats["tv"]


# ---------------------------------------------------------------- separation
def separate(model, stats):
    D, tv = _data(model, stats)
    node = model.getCurrentNode().getNumber()
    key = stats.get("sep_node")
    if key == node:
        stats["sep_rounds_here"] += 1
        if stats["sep_rounds_here"] > (50 if model.getDepth() == 0 else MAX_ROUNDS_NODE):
            return []
    else:
        stats["sep_node"] = node
        stats["sep_rounds_here"] = 1
    val = lambda n: model.getSolVal(None, tv[n])
    found = []
    for it in D["items"]:
        T = len(it["x"])
        d = it["d"]
        x = [val(n) for n in it["x"]]
        y = [val(n) if n else 0.0 for n in it["y"]]
        s = [val(n) for n in it["s"]]
        for l in range(T):
            Dtl = 0.0
            S = []
            tot = 0.0
            for t in range(l, -1, -1):
                Dtl += d[t]
                if it["y"][t] is not None and x[t] > Dtl * y[t] + 1e-9:
                    S.append((t, Dtl))
                    tot += x[t] - Dtl * y[t]
            viol = tot - s[l]
            if viol > 1e-3:
                norm = (len(S) + sum(Dt * Dt for _, Dt in S) + 1) ** 0.5
                found.append((viol / norm, it, S, l))
    found.sort(key=lambda z: -z[0])
    cuts = []
    for eff, it, S, l in found[:MAX_CUTS]:
        coefs = []
        for t, Dt in S:
            coefs.append((tv[it["x"][t]], 1.0))
            coefs.append((tv[it["y"][t]], -Dt))
        coefs.append((tv[it["s"][l]], -1.0))
        cuts.append((coefs, -model.infinity(), 0.0))
    stats["ls_cuts_returned"] = stats.get("ls_cuts_returned", 0) + len(cuts)
    return cuts


# ---------------------------------------------------------------- branching
def branch(model, stats, cands, sols):
    return None


# ---------------------------------------------------------------- primal heuristic
def _build_highs(D):
    import highspy
    from pyscipopt import Model
    m = Model()
    m.hideOutput()
    m.readProblem(os.environ["AGENTBNB_INSTANCE"])
    names = [v.name for v in m.getVars()]
    idx = {n: i for i, n in enumerate(names)}
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    inf = highspy.kHighsInf
    n = len(names)
    lb = np.array([D["lb"][k] for k in names], dtype=float)
    ub = np.array([D["ub"][k] for k in names], dtype=float)
    h.addVars(n, lb, ub)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([D["obj"][k] for k in names], dtype=float))
    for c in m.getConss():
        vals = m.getValsLinear(c)
        lhs, rhs = m.getLhs(c), m.getRhs(c)
        ii = np.array([idx[k] for k in vals], dtype=np.int32)
        vv = np.array(list(vals.values()), dtype=float)
        h.addRow(lhs if lhs > -1e19 else -inf, rhs if rhs < 1e19 else inf, len(ii), ii, vv)
    integ = [highspy.HighsVarType.kInteger if D["vtype"][k] == "BINARY" else highspy.HighsVarType.kContinuous
             for k in names]
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array(integ))
    return dict(h=h, names=names, idx=idx, lb=lb, ub=ub)


def _neighbourhoods(D, W, shift=0):
    T = len(D["items"][0]["x"])
    I = len(D["items"])
    hoods = []
    step = max(1, W // 2)
    a = -shift
    while a < T - step:
        hoods.append(("win", max(0, a), min(T, a + W)))
        a += step
    hoods.append(("items", (3 * shift) % I, min(I, (3 * shift) % I + 5)))
    return hoods


def heuristic(model, stats):
    t0 = time.process_time()
    used = stats.get("heur_cpu", 0.0)
    if used > stats.get("heur_budget_total", HEUR_BUDGET):
        return []
    now = model.getSolvingTime()
    stats.setdefault("heur_t0", now)
    if used > 1.0 + HEUR_SHARE * (now - stats["heur_t0"]):
        return []
    if model.getNSols() == 0:
        return []
    # throttle: at most one sub-MIP per call, and not more than once every 3 calls
    stats["hcall"] = stats.get("hcall", 0) + 1

    D, tv = _data(model, stats)
    if "H" not in stats:
        stats["H"] = _build_highs(D)
    H = stats["H"]
    h, names, idx = H["h"], H["names"], H["idx"]
    best = model.getBestSol()
    inc_obj = model.getSolObjVal(best)
    inc = np.array([model.getSolVal(best, tv[k]) for k in names])
    W = stats.get("fo_W", 8)
    # v3: random rectangles (7 random items x 12 consecutive periods)
    import random
    stats["fo3"] = stats.get("fo3", 0) + 1
    rng = random.Random(1000 + stats["fo3"])
    I, T = len(D["items"]), len(D["items"][0]["x"])
    items_free = set(rng.sample(range(I), 7))
    p0 = rng.randrange(0, T - 12 + 1)
    rect = (items_free, p0, p0 + 12)
    cyc = stats.get("fo_cycle", 0)
    hoods = _neighbourhoods(D, W, shift=2 * (cyc % 2))
    k = stats.get("fo_pos", 0)
    if k >= len(hoods):
        k = 0
        stats["fo_cycle"] = cyc + 1
        hoods = _neighbourhoods(D, W, shift=2 * ((cyc + 1) % 2))
    kind, a, b = "rect", p0, p0 + 12
    stats["fo_pos"] = k + 1
    stats["fo_k"] = stats.get("fo_k", 0) + 1
    # bounds: fix y outside neighbourhood to incumbent
    lb = H["lb"].copy()
    ub = H["ub"].copy()
    for ii, it in enumerate(D["items"]):
        for t, yn in enumerate(it["y"]):
            if yn is None:
                continue
            free = (ii in rect[0]) and (rect[1] <= t < rect[2])
            if not free:
                j = idx[yn]
                v = round(inc[j])
                lb[j] = ub[j] = v
    n = len(names)
    h.changeColsBounds(n, np.arange(n, dtype=np.int32), lb, ub)
    h.setOptionValue("time_limit", SUB_TL)
    h.setOptionValue("objective_bound", inc_obj - 1e-6 * abs(inc_obj))
    h.setOptionValue("mip_rel_gap", 1e-4)
    try:
        import highspy
        sol = highspy.HighsSolution()
        sol.col_value = list(inc)
        sol.value_valid = True
        h.setSolution(sol)
    except Exception:
        pass
    ts = time.process_time()
    h.run()
    stats.setdefault("fo_runs", []).append((kind, a, b, str(h.getModelStatus()).split(".")[-1],
                                            round(time.process_time() - ts, 2)))
    out = []
    try:
        info = h.getInfo()
        if info.primal_solution_status == 2:
            obj = info.objective_function_value
            if obj < inc_obj - 1e-6 * abs(inc_obj):
                xv = h.getSolution().col_value
                cand = {names[j]: xv[j] for j in range(n)}
                for ii, it in enumerate(D["items"]):
                    for yn in it["y"]:
                        if yn is not None:
                            cand[yn] = round(cand[yn])
                out.append(cand)
                stats["fo_improve"] = stats.get("fo_improve", 0) + 1
                stats["fo_fail_streak"] = 0
                stats.setdefault("fo_log", []).append((round(model.getSolvingTime(), 2), kind, a, b, round(obj, 1)))
    except Exception as e:
        stats["policy_errors"].append("fo: " + repr(e))
    if not out:
        stats["fo_fail_streak"] = stats.get("fo_fail_streak", 0) + 1
        if stats["fo_fail_streak"] >= len(hoods):
            stats["fo_W"] = min(len(D["items"][0]["x"]), W + 4)
            stats["fo_fail_streak"] = 0
    h.clearSolver()
    stats["heur_cpu"] = used + time.process_time() - t0
    return out


def probe(model, stats):
    return dict(version=VERSION, heur_cpu=round(stats.get("heur_cpu", 0.0), 2), fo_k=stats.get("fo_k", 0),
                fo_W=stats.get("fo_W", 8), fo_improve=stats.get("fo_improve", 0), fo_log=stats.get("fo_log", [])[-15:],
                ls_cuts_returned=stats.get("ls_cuts_returned", 0), fo_runs=stats.get("fo_runs", [])[-25:],
                fo_cycle=stats.get("fo_cycle", 0))
