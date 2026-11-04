"""Written by an LLM agent during the lot-sizing in-loop pilot (session policy v2).
Result: tied default SCIP at 60 s on 3 seeds (ls_15_30_s1); replays on ls_15_30_s2..s4 also tied.

v2 (root-only): (l,S) inequalities for each item's uncapacitated lot-sizing relaxation.
For item i, 0<=k<=l<T, S subset of [k,l]:
   s_{k-1} + sum_{t in S} x_t + sum_{t in [k,l]\\S} D_{t,l} y_t >= D_{k,l}
(s_{-1} := 0, no initial stock). Exact separation: t in S iff x_t* < D_tl y_t*.
"""
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
if _d not in _sys.path:
    _sys.path.insert(0, _d)  # sibling imports when loaded by file path
import time
import numpy as np
import lsp_struct

_P = lsp_struct.parse()
N, T = _P["N"], _P["T"]
D = np.array(_P["d"])
CUM = np.concatenate([np.zeros((N, 1)), D.cumsum(1)], 1)  # CUM[i,t] = sum_{u<t} d
_cache = {}
MAXCUTS = 60


def _vars(model):
    key = id(model)
    if key not in _cache:
        orig = {v.name: v for v in model.getVars(transformed=False)}
        tv = lambda n: model.getTransformedVar(orig[n])
        X = [[tv(_P["x"](i, t)) for t in range(T)] for i in range(N)]
        Y = [[tv(_P["y"](i, t)) for t in range(T)] for i in range(N)]
        S = [[tv(_P["s"](i, t)) for t in range(T)] for i in range(N)]
        _cache.clear(); _cache[key] = (X, Y, S)
    return _cache[key]


def separate(model, stats):
    if model.getDepth() > 0:
        return []
    t0 = time.perf_counter()
    X, Y, S = _vars(model)
    gv = lambda v: model.getSolVal(None, v)
    xv = np.array([[gv(v) for v in r] for r in X]); yv = np.array([[gv(v) for v in r] for r in Y])
    sv = np.array([[gv(v) for v in r] for r in S])
    found = []
    for i in range(N):
        for l in range(T):
            Dtl = CUM[i, l + 1] - CUM[i, :l + 1]          # D_{t,l} for t=0..l
            term = np.minimum(xv[i, :l + 1], Dtl * yv[i, :l + 1])
            # lhs(k) = s_{k-1} + sum_{t=k}^{l} term_t
            suffix = np.cumsum(term[::-1])[::-1]
            sprev = np.concatenate([[0.0], sv[i, :l]])
            viol = Dtl - (sprev + suffix)                  # D_{k,l} = Dtl[k]
            k = int(np.argmax(viol))
            if Dtl[k] > 0 and viol[k] > 1e-3 * max(1.0, Dtl[k]):
                found.append((viol[k] / (1 + Dtl[k]), i, k, l))
    found.sort(reverse=True)
    cuts = []
    seen = set()
    for _, i, k, l in found:
        if len(cuts) >= MAXCUTS:
            break
        coefs = []
        if k > 0:
            coefs.append((S[i][k - 1], 1.0))
        for t in range(k, l + 1):
            dtl = CUM[i, l + 1] - CUM[i, t]
            if xv[i, t] < dtl * yv[i, t]:
                coefs.append((X[i][t], 1.0))
            elif dtl > 0:
                coefs.append((Y[i][t], dtl))
        sig = (i, k, l, tuple(id(c[0]) for c in coefs))
        if sig in seen:
            continue
        seen.add(sig)
        cuts.append((coefs, CUM[i, l + 1] - CUM[i, k], model.infinity()))
    stats["py_time"] = stats.get("py_time", 0.0) + time.perf_counter() - t0
    return cuts


def branch(model, stats, cands, sols):
    return None


def probe(model, stats):
    return dict(py_time=stats.get("py_time", 0.0))
