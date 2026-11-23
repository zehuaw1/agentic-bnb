"""[CG variant] Iterate Lagrangian time-window cuts on the LP (outside SCIP's tree) to a fixed point.
usage: python iterate_cg.py --instance MPS [--out DIR] {plain|ls} [rounds] [tlim] [cg_iters]
Defaults (Nov 22 fix): multipliers boxed at |u| <= BIG=10000 (env BIG), far above any cost in the instance
(setup costs <= 1200, holding <= 5 per period), and up to 200 CG iterations per window. The Nov 3 pilot used
BIG=50 and 25 iterations; the box was binding (sum pi = 15 x 50) and CG had not converged, so its cuts were
not the best Lagrangian cuts. Each window now records whether CG converged and whether the box was active.
Multipliers (pi,rho) chosen by exact separation: column generation over window-MIP solutions
(Dantzig-Wolfe master on boundary inventories), i.e. the best Lagrangian cut for this window at x*.
plain: start from the LP relaxation.  ls: LP + (l,S) cuts separated to convergence first."""
import sys, os, time, json
import numpy as np, highspy
import argparse
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ap = argparse.ArgumentParser()
_ap.add_argument("--instance", default=os.environ.get("AGENTBNB_INSTANCE"), help="lot-sizing MPS (default $AGENTBNB_INSTANCE)")
_ap.add_argument("--out", default=os.path.join(REPO, "runs", "absorb"), help="directory for the JSON log")
_ap.add_argument("args", nargs="*")
_a = _ap.parse_args()
if not _a.instance: sys.exit("need --instance PATH or AGENTBNB_INSTANCE")
os.environ["AGENTBNB_INSTANCE"] = os.path.abspath(_a.instance); HERE = os.path.abspath(_a.out); os.makedirs(HERE, exist_ok=True)
sys.argv = sys.argv[:1] + _a.args
sys.path.insert(0, os.path.join(REPO, "policies", "lot_sizing"))
import lsp_struct, subprob
P = lsp_struct.parse(); N, T = P["N"], P["T"]
D = np.array(P["d"]); CUM = np.concatenate([np.zeros((N, 1)), D.cumsum(1)], 1)
X = lambda i, t: 30*i+t; Y = lambda i, t: 450+30*i+t; S = lambda i, t: 900+30*i+t
WINDOWS = [(0, 9), (10, 19), (20, 29), (5, 14), (15, 24)]
mode = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 20; TL = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
CGI = int(sys.argv[4]) if len(sys.argv) > 4 else 200
INF = highspy.kHighsInf

h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("solver", "simplex")
cost = np.zeros(1350); ub = np.full(1350, INF)
for i in range(N):
    for t in range(T):
        cost[Y(i, t)] = P["sc"][i]; cost[S(i, t)] = P["hc"][i]; ub[Y(i, t)] = 1.0
h.addVars(1350, np.zeros(1350), ub); h.changeColsCost(1350, np.arange(1350, dtype=np.int32), cost)
def addrow(lo, hi, idx, val):
    acc = {}
    for j, a in zip(idx, val): acc[j] = acc.get(j, 0.0) + a   # merge duplicates (exit stock s_l: hc - rho)
    st = h.addRow(lo, hi, len(acc), np.array(list(acc), dtype=np.int32), np.array(list(acc.values()), dtype=float))
    assert st != highspy.HighsStatus.kError, st
bal = {}
for i in range(N):
    for t in range(T):
        idx, val = [X(i, t), S(i, t)], [1.0, -1.0]
        if t: idx.append(S(i, t-1)); val.append(1.0)
        bal[i, t] = h.getNumRow(); addrow(D[i, t], D[i, t], idx, val)
        addrow(-INF, 0.0, [X(i, t), Y(i, t)], [1.0, -P["M"][i][t]])
for t in range(T):
    addrow(-INF, P["cap"][t], [X(i, t) for i in range(N)] + [Y(i, t) for i in range(N)], P["a"] + P["st"])

def solve():
    h.run(); assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    sol = h.getSolution(); return h.getInfo().objective_function_value, np.array(sol.col_value), np.array(sol.row_dual)

def ls_round(v):
    xv = v[:450].reshape(N, T); yv = v[450:900].reshape(N, T); sv = v[900:].reshape(N, T); n = 0
    for i in range(N):
        for l in range(T):
            Dtl = CUM[i, l+1] - CUM[i, :l+1]
            term = np.minimum(xv[i, :l+1], Dtl*yv[i, :l+1])
            suffix = np.cumsum(term[::-1])[::-1]; sprev = np.concatenate([[0.0], sv[i, :l]])
            viol = Dtl - (sprev + suffix)
            for k in range(l+1):  # add all violated k for faster convergence
                if Dtl[k] > 0 and viol[k] > 1e-4*max(1.0, Dtl[k]):
                    idx, val = ([S(i, k-1)], [1.0]) if k else ([], [])
                    for t in range(k, l+1):
                        dtl = CUM[i, l+1] - CUM[i, t]
                        if xv[i, t] < dtl*yv[i, t]: idx.append(X(i, t)); val.append(1.0)
                        elif dtl > 0: idx.append(Y(i, t)); val.append(dtl)
                    addrow(Dtl[k], INF, idx, val); n += 1
    return n

from pyscipopt import Model, quicksum
def price(k, l, pi, rho):
    """min window cost + pi.s_{k-1} - rho.s_l; returns (dualbound, primal, cost, s_entry, s_exit, status)."""
    m = Model(); m.hideOutput(); m.setParam("limits/time", TL); m.setParam("randomization/randomseedshift", 0)
    obj, XY, ent, ext, cst = [], {}, [], [], []
    for i in range(N):
        prev = None
        if k > 0: prev = m.addVar(lb=0); ent.append(prev); obj.append(pi[i]*prev)
        for t in range(k, l+1):
            x = m.addVar(lb=0); y = m.addVar(vtype="B"); s = m.addVar(lb=0)
            m.addCons(x + (prev if prev is not None else 0) - s == D[i, t]); m.addCons(x <= P["M"][i][t]*y)
            cst += [P["sc"][i]*y, P["hc"][i]*s]; XY[i, t] = (x, y); prev = s
        if l < T-1: ext.append(prev); obj.append(-rho[i]*prev)
    for t in range(k, l+1):
        m.addCons(quicksum(P["a"][i]*XY[i, t][0] + P["st"][i]*XY[i, t][1] for i in range(N)) <= P["cap"][t])
    m.setObjective(quicksum(cst) + quicksum(obj)); m.optimize()
    if m.getNSols() == 0: return m.getDualbound(), None, None, None, None, m.getStatus(), None, m, cst
    sol = m.getBestSol(); g = lambda v: m.getSolVal(sol, v)
    return (m.getDualbound(), m.getPrimalbound(), None,
            np.array([g(e) for e in ent]), np.array([g(e) for e in ext]), m.getStatus(), sol, m, cst)

def separate(k, l, v, pool, big=float(os.environ.get('BIG', 1e4))):
    """Exact Lagrangian separation at x* for window [k,l] by column generation. Returns best (viol, pi, rho, z)."""
    se = np.array([v[S(i, k-1)] for i in range(N)]) if k else np.zeros(0)
    sx = np.array([v[S(i, l)] for i in range(N)]) if l < T-1 else np.zeros(0)
    wc = sum(P["sc"][i]*v[Y(i, t)] + P["hc"][i]*v[S(i, t)] for i in range(N) for t in range(k, l+1))
    rhs = np.concatenate([se, sx, [1.0]]); nr = len(rhs)
    best = (-np.inf, None, None, None); it = 0
    if not pool:   # seed with the unpriced window optimum
        _, _, _, e, x, _, sol, m, _ = price(k, l, [0.0]*N, [0.0]*N); pool.append((float(m.getSolObjVal(sol)), np.concatenate([e, x])))
    for it in range(CGI):
        mm = highspy.Highs(); mm.setOptionValue("output_flag", False)
        mm.addRows(nr, rhs, rhs, 0, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0))
        for r in range(nr - 1):   # +/- slacks so the master is always feasible
            for sg in (1.0, -1.0): mm.addCol(big, 0, INF, 1, np.array([r], np.int32), np.array([sg]))
        if k:   # recession rays of the window set: carry extra entry stock of item i through the whole window
            for i in range(N):
                a = np.zeros(nr); a[i] = 1.0
                if l < T-1: a[len(se)+i] = 1.0
                nz = np.nonzero(a)[0]; mm.addCol(P["hc"][i]*(l-k+1), 0, INF, len(nz), nz.astype(np.int32), a[nz])
        for c, a in pool: mm.addCol(c, 0, INF, nr, np.arange(nr, dtype=np.int32), np.append(a, 1.0))
        mm.run(); mval = mm.getInfo().objective_function_value; du = np.array(mm.getSolution().row_dual)
        if abs(du @ rhs - mval) > abs(np.dot(-du, rhs) - mval): du = -du      # sign convention: obj = du.rhs
        u, w = du[:len(se)], du[len(se):nr-1]
        pi, rho = list(-u), list(w)
        zb, zp, _, e, x, st, sol, m, cst = price(k, l, pi, rho)
        if sol is not None: cost = float(m.getSolObjVal(sol)) - float(np.dot(pi, e) if k else 0) + float(np.dot(rho, x) if l < T-1 else 0)
        lb = zb - (np.dot(pi, se) if k else 0) + (np.dot(rho, sx) if l < T-1 else 0)   # Lagrangian lower bound on window cost at x*
        print(f"   [{k},{l}] it{it} master {mval:.1f} lb {lb:.1f} wc {wc:.1f} st {st}", flush=True) if os.environ.get("VERB") else None
        if lb - wc > best[0]: best = (lb - wc, pi, rho, zb)
        if sol is not None: pool.append((cost, np.concatenate([e, x])))
        box_active = bool(np.any(np.abs(du[:nr-1]) >= big*(1 - 1e-9)))
        if mval - lb <= 1e-5*max(1.0, abs(mval)): break
    converged = bool(mval - lb <= 1e-5*max(1.0, abs(mval)))
    return best, mval - wc, it + 1, converged, box_active

log = dict(mode=mode, tlim=TL, cgi=CGI, big=float(os.environ.get("BIG", 1e4)), windows=WINDOWS, rounds=[]); t0 = time.process_time(); w0 = time.time()
z, v, dual = solve(); log["lp0"] = z; print(f"LP {z:.1f}", flush=True)
if mode == "ls":
    for itl in range(200):
        if ls_round(v) == 0: break
        z, v, dual = solve()
    log["ls_bound"] = z; print(f"LP+(l,S) {z:.1f}", flush=True)
pools = {w: [] for w in WINDOWS}; small = 0
for r in range(1, R+1):
    tot, maxv, n, wl = 0.0, 0.0, 0, []
    for k, l in WINDOWS:
        (viol, pi, rho, zb), mgap, its, conv, box = separate(k, l, v, pools[(k, l)])
        wl.append(dict(k=k, l=l, viol=viol, master_viol=mgap, cg_iters=its, converged=conv, box_active=box,
                       pi_sum=float(sum(pi)) if pi else None, rho_sum=float(sum(rho)) if rho else None))
        if viol > 1e-6*max(1, abs(zb)):
            idx, val = [], []
            for i in range(N):
                for t in range(k, l+1): idx += [Y(i, t), S(i, t)]; val += [P["sc"][i], P["hc"][i]]
                if k: idx.append(S(i, k-1)); val.append(pi[i])
                if l < T-1: idx.append(S(i, l)); val.append(-rho[i])
            addrow(zb - 1e-6*abs(zb) - 1e-4, INF, idx, val); tot += viol; maxv = max(maxv, viol); n += 1
    zold = z
    if n: z, v, dual = solve()
    inc = z - zold; ratio = inc/tot if tot > 0 else float("nan")
    log["rounds"].append(dict(r=r, bound=z, ncuts=n, tot_viol=tot, max_viol=maxv, inc=inc, ratio=ratio, windows=wl,
                              cpu=time.process_time() - t0))
    print(f"r{r:2d} bound {z:10.1f} cuts {n} viol {tot:9.1f} max {maxv:8.1f} inc {inc:8.1f} ratio {ratio:.3f} "
          f"cg {[w['cg_iters'] for w in wl]} cpu {time.process_time()-t0:.0f}", flush=True)
    json.dump(log, open(os.path.join(HERE, f"logcg_{mode}.json"), "w"), indent=1)
    small = small + 1 if inc < 1e-4*abs(z) else 0
    if not n or small >= 3: break
log["cpu_total"] = time.process_time() - t0; log["wall"] = time.time() - w0
json.dump(log, open(os.path.join(HERE, f"logcg_{mode}.json"), "w"), indent=1)
print("cpu", log["cpu_total"], "wall", log["wall"])
