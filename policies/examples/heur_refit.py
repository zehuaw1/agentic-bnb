"""Example policy written by us (not an agent artifact): tests the harness's heuristic hook on lot sizing.

Refit heuristic: whenever SCIP has a new incumbent, keep its setup pattern y and re-optimize production x and
inventory s with an LP (HiGHS), y fixed: balance rows, x <= M y, capacity C_t - sum_i st_i y_it. The result is
feasible by construction and never worse than the incumbent, often slightly better. No cuts, no branching.
"""
import os as _os
import sys as _sys

_d = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "lot_sizing")
if _d not in _sys.path:
    _sys.path.insert(0, _d)  # lsp_struct lives with the lot-sizing policies
import highspy
import numpy as np

import lsp_struct

P = lsp_struct.parse()
N, T = P["N"], P["T"]
INF = highspy.kHighsInf
_lp = {}


def _build():
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    X = lambda i, t: i * T + t
    S = lambda i, t: N * T + i * T + t
    n = 2 * N * T
    cost = np.zeros(n)
    for i in range(N):
        for t in range(T):
            cost[S(i, t)] = P["hc"][i]
    h.addVars(n, np.zeros(n), np.full(n, INF))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)
    for i in range(N):
        for t in range(T):
            idx, val = [X(i, t), S(i, t)], [1.0, -1.0]
            if t:
                idx.append(S(i, t - 1))
                val.append(1.0)
            h.addRow(P["d"][i][t], P["d"][i][t], len(idx), np.array(idx, np.int32), np.array(val))
    caprow = []
    for t in range(T):
        caprow.append(h.getNumRow())
        idx = [X(i, t) for i in range(N)]
        h.addRow(-INF, P["cap"][t], N, np.array(idx, np.int32), np.array(P["a"], float))
    _lp.update(h=h, X=X, S=S, caprow=caprow)


def heuristic(model, stats):
    if not model.getNSols():
        return []
    best = model.getBestSol()
    obj = model.getSolObjVal(best)
    if stats.get("refit_last") is not None and obj >= stats["refit_last"] - 1e-6:
        return []  # only once per new incumbent
    stats["refit_last"] = obj
    if not _lp:
        _build()
    h, X, S = _lp["h"], _lp["X"], _lp["S"]
    y = np.array([[round(model.getSolVal(best, model.getTransformedVar(_orig(model)[P["y"](i, t)])))
                   for t in range(T)] for i in range(N)])
    ub = np.array([P["M"][i][t] * y[i, t] for i in range(N) for t in range(T)])
    h.changeColsBounds(N * T, np.arange(N * T, dtype=np.int32), np.zeros(N * T), ub)
    for t, r in enumerate(_lp["caprow"]):
        h.changeRowBounds(r, -INF, P["cap"][t] - float(np.dot(P["st"], y[:, t])))
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return []
    v = h.getSolution().col_value
    sol = {}
    for i in range(N):
        for t in range(T):
            sol[P["x"](i, t)] = v[X(i, t)]
            sol[P["s"](i, t)] = v[S(i, t)]
            sol[P["y"](i, t)] = float(y[i, t])
    stats["refit_calls"] = stats.get("refit_calls", 0) + 1
    return [sol]


def _orig(model):
    if "_orig" not in _lp:
        _lp["_orig"] = {v.name: v for v in model.getVars(transformed=False)}
    return _lp["_orig"]


def separate(model, stats):
    return []


def branch(model, stats, cands, sols):
    return None
