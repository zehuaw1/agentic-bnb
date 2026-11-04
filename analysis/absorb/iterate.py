"""Iterate Lagrangian time-window cuts on the LP (outside SCIP's tree) to a fixed point.
usage: python iterate.py --instance MPS [--out DIR] {plain|ls} [rounds] [tlim]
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
    assert st == highspy.HighsStatus.kOk, st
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

log = dict(mode=mode, tlim=TL, windows=WINDOWS, rounds=[]); t0 = time.process_time(); w0 = time.time()
z, v, dual = solve(); log["lp0"] = z; print(f"LP {z:.1f}", flush=True)
if mode == "ls":
    for it in range(200):
        n = ls_round(v)
        if n == 0: break
        z, v, dual = solve()
    log["ls_rounds"] = it; log["ls_bound"] = z; print(f"LP+(l,S) {z:.1f} after {it} rounds, rows {h.getNumRow()}", flush=True)
# sign of balance duals: d(obj)/d(demand) should be >= 0
lam = np.array([[dual[bal[i, t]] for t in range(T)] for i in range(N)])
SIGN = 1.0 if lam.sum() >= 0 else -1.0; log["dual_sign"] = SIGN
sub_cpu = 0.0; small = 0
for r in range(1, R+1):
    lam = SIGN*np.array([[dual[bal[i, t]] for t in range(T)] for i in range(N)])
    cuts, tot_viol, maxv, wl = [], 0.0, 0.0, []
    for k, l in WINDOWS:
        pi = [float(lam[i, k]) for i in range(N)] if k > 0 else None
        rho = [float(lam[i, l+1]) for i in range(N)] if l < T-1 else None
        c0 = time.process_time()
        zb, zp, st, nn = subprob.solve_window(k, l, pi=pi, rho=rho, tlim=TL)
        sub_cpu += time.process_time() - c0
        idx, val = [], []
        for i in range(N):
            for t in range(k, l+1): idx += [Y(i, t), S(i, t)]; val += [P["sc"][i], P["hc"][i]]
            if pi: idx.append(S(i, k-1)); val.append(pi[i])
            if rho: idx.append(S(i, l)); val.append(-rho[i])
        lhs = float(np.dot(v[idx], val)); viol = zb - lhs
        gap = (zp - zb)/max(1, abs(zp))
        wl.append(dict(k=k, l=l, z=zb, zp=zp, gap=gap, status=st, lhs=lhs, viol=viol,
                       ent=[float(v[S(i, k-1)]) for i in range(N)] if k else None,
                       ext=[float(v[S(i, l)]) for i in range(N)] if l < T-1 else None))
        if viol > 1e-6*max(1, abs(zb)):
            addrow(zb - 1e-6*abs(zb) - 1e-4, INF, idx, val); tot_viol += viol; maxv = max(maxv, viol); cuts.append((k, l))
    zold = z
    if cuts: z, v, dual = solve()
    inc = z - zold; ratio = inc/tot_viol if tot_viol > 0 else float("nan")
    # boundary inventory shift
    bshift = {f"{k}-{l}": [round(float(sum(v[S(i, k-1)] for i in range(N)) - sum(w["ent"])), 1) if k else None,
                           round(float(sum(v[S(i, l)] for i in range(N)) - sum(w["ext"])), 1) if l < T-1 else None,
                           round(float(np.dot(v[[q for i in range(N) for t in range(k, l+1) for q in (Y(i, t), S(i, t))]],
                                 [c for i in range(N) for t in range(k, l+1) for c in (P["sc"][i], P["hc"][i])])), 0)]
              for (k, l), w in zip(WINDOWS, wl)}
    log["rounds"].append(dict(r=r, bound=z, ncuts=len(cuts), tot_viol=tot_viol, max_viol=maxv, inc=inc, ratio=ratio,
                              windows=wl, entry_stock_shift=bshift,
                              lam_boundary={f"{k}": float(lam[:, k].sum()) for k in (5, 10, 15, 20, 25)}))
    print(f"r{r:2d} bound {z:10.1f} cuts {len(cuts)} viol {tot_viol:9.1f} max {maxv:8.1f} inc {inc:8.1f} ratio {ratio:.3f} "
          f"maxgap {max(w['gap'] for w in wl):.4f} shift {bshift}", flush=True)
    json.dump(log, open(os.path.join(HERE, f"log_{mode}.json"), "w"), indent=1)
    small = small + 1 if inc < 1e-4*abs(z) else 0
    if not cuts or small >= 3: break
log["cpu_total"] = time.process_time() - t0; log["sub_cpu"] = sub_cpu; log["wall"] = time.time() - w0
json.dump(log, open(os.path.join(HERE, f"log_{mode}.json"), "w"), indent=1)
print("cpu", log["cpu_total"], "wall", log["wall"])
