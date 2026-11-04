"""Written by an LLM agent during the lot-sizing in-loop pilot (session policy v4).
Result: tied default SCIP on the dual bound at 60 s on 3 seeds (ls_15_30_s1); replays on s2..s4 also tied.
KNOWN BUG (kept as written): the exit inventory s_{i,l} appears twice in the cut, once with the holding
cost hc_i and once with -rho_i. SCIP sums duplicate coefficients, so the cut is as intended there;
HiGHS addRow rejects duplicate indices.

v4 (v3 + 2 dual-update iterations, decade windows, 0.5 s per subproblem): Lagrangian time-window cuts, computed in-solve at the root.
For window [k,l] and any multipliers pi, rho (reals):
  sum_{i,t in [k,l]} (sc_i y_it + hc_i s_it) + sum_i pi_i s_{i,k-1} - sum_i rho_i s_{i,l} >= z(k,l,pi,rho)
where z = SCIP dual bound of the window subproblem (all 15 items, periods k..l, full balance/vbound/capacity
rows, s_{i,k-1}>=0 free, s_{i,-1}=0). Valid: every feasible solution restricted to [k,l] is feasible there.
pi_i, rho_i := root-LP duals of balance rows (i,k) and (i,l+1) (data-driven choice; validity does not depend on it)."""
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
if _d not in _sys.path:
    _sys.path.insert(0, _d)  # sibling imports when loaded by file path
import json, time
import lsp_struct, subprob
P = lsp_struct.parse(); N, T = P["N"], P["T"]
WINDOWS = [(0, 9), (10, 19), (20, 29), (5, 14), (15, 24), (2, 8), (15, 20)]
TLIM = 0.5
ITERS = (3, 7)
_done = {}

def separate(model, stats):
    if model.getDepth() > 0:
        return []
    stats["root_calls"] = stats.get("root_calls", 0) + 1
    if stats["root_calls"] not in ITERS or _done.get(stats["root_calls"]):
        return []
    t0 = time.perf_counter()
    _done[stats["root_calls"]] = True
    cons = {c.name: c for c in model.getConss()}
    lam = [[None]*T for _ in range(N)]
    for i in range(N):
        for t in range(T):
            c = cons.get(f"r{2*(30*i+t)}")
            if c is not None:
                try: lam[i][t] = model.getDualsolLinear(c)
                except Exception: pass
    vals = [v for r in lam for v in r if v]
    sign = 1.0 if sum(vals) >= 0 else -1.0
    L = lambda i, t: (sign*lam[i][t] if (t < T and lam[i][t] is not None) else 0.0)
    orig = {v.name: v for v in model.getVars(transformed=False)}
    tv = lambda n: model.getTransformedVar(orig[n])
    g = lambda n: model.getSolVal(None, tv(n))
    cuts, log = [], []
    for k, l in WINDOWS:
        pi = [L(i, k) for i in range(N)] if k > 0 else None
        rho = [L(i, l + 1) for i in range(N)] if l < T - 1 else None
        z, zp, st, nn = subprob.solve_window(k, l, pi=pi, rho=rho, tlim=TLIM)
        if st in ("unbounded", "infeasible", "inforunbd") or z < -1e19:
            continue
        coefs = []
        for i in range(N):
            for t in range(k, l + 1):
                coefs += [(tv(P["y"](i, t)), P["sc"][i]), (tv(P["s"](i, t)), P["hc"][i])]
            if pi: coefs.append((tv(P["s"](i, k - 1)), pi[i]))
            if rho: coefs.append((tv(P["s"](i, l)), -rho[i]))
        lpv = sum(a*model.getSolVal(None, v) for v, a in coefs)
        rhs = z - 1e-6*abs(z) - 1e-4
        log.append(dict(k=k, l=l, pi=pi, rho=rho, z=z, zp=zp, status=st, lp=lpv))
        cuts.append((coefs, rhs, model.infinity()))
    stats["v3_log"] = stats.get("v3_log", []) + log
    stats["precompute"] = stats.get("precompute", 0.0) + time.perf_counter() - t0
    try: json.dump(dict(log=stats["v3_log"], precompute=stats["precompute"]), open("v3_cuts.json", "w"))
    except Exception: pass
    return cuts

def branch(model, stats, cands, sols):
    return None

def probe(model, stats):
    return dict(precompute=stats.get("precompute"), cuts=[(d["k"], d["l"], round(d["z"]), round(d["lp"]), d["status"]) for d in stats.get("v3_log", [])])
