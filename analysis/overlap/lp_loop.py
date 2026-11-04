"""Pure-LP (no presolve, no SCIP cuts): z_LP, then (l,S) separated to convergence, then + logged window cuts.
Uses highspy on the original MPS with integrality relaxed."""
import json, time, highspy, numpy as np
from common import *

h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
h.readModel(MPS)
lp = h.getLp(); nc = lp.num_col_
names = [h.getColName(j)[1] for j in range(nc)]; idx = {n: j for j, n in enumerate(names)}
h.changeColsIntegrality(nc, np.arange(nc, dtype=np.int32), np.zeros(nc, dtype=np.uint8))
def solve():
    h.run(); assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
    v = h.getSolution().col_value; return h.getInfo().objective_function_value, {n: v[j] for j, n in enumerate(names)}
def add(cut):
    co, rhs, _ = cut; js = np.array([idx[n] for n in co], dtype=np.int32); a = np.array(list(co.values()))
    h.addRow(rhs, highspy.kHighsInf, len(js), js, a)
zlp, val = solve(); print("z_LP", zlp)
allcuts, hist = [], [zlp]; t0 = time.time()
for r in range(200):
    found = sep_lS(val)
    if not found: break
    for _, c in found: add(c); allcuts.append(c)
    z, val = solve(); hist.append(z)
print("rounds", r, "cuts", len(allcuts), "z_lS", z, "time", round(time.time() - t0, 1), "max remaining viol", max([v for v, _ in sep_lS(val, -1)] + [0]))
zlS = z
W = window_cuts(); viol_w = [act(c, val) for c in W]
for c in W: add(c)
z, val = solve(); print("z_lS+win (logged)", z, "n win", len(W), "win slack at lS-opt (neg = violated):", np.round(sorted(viol_w)[:5], 1))
# re-converge (l,S) with windows in
for r2 in range(200):
    found = sep_lS(val)
    if not found: break
    for _, c in found: add(c); allcuts.append(c)
    z, val = solve()
print("z_lS+win reconverged", z, "extra rounds", r2)
# fresh window cuts: duals of the converged (l,S) LP, policy_v4 windows, 4 s each (cap ~30 s)
import subprob
rowd = h.getSolution().row_dual; lam = [[rowd[2*(30*i+t)] for t in range(T)] for i in range(N)]
sg = 1.0 if sum(map(sum, lam)) >= 0 else -1.0
L = lambda i, t: sg * lam[i][t] if t < T else 0.0
FW = []; t1 = time.time()
for k, l in [(0, 9), (10, 19), (20, 29), (5, 14), (15, 24), (2, 8), (15, 20)]:
    pi = [L(i, k) for i in range(N)] if k > 0 else None; rho = [L(i, l + 1) for i in range(N)] if l < T - 1 else None
    zw, zp, st, nn = subprob.solve_window(k, l, pi=pi, rho=rho, tlim=4.0)
    co = {}
    for i in range(N):
        for t in range(k, l + 1): co[Y(i, t)] = P["sc"][i]; co[S(i, t)] = P["hc"][i]
        if pi: co[S(i, k - 1)] = co.get(S(i, k - 1), 0) + pi[i]
        if rho: co[S(i, l)] = co.get(S(i, l), 0) - rho[i]
    c = (co, zw - 1e-6 * abs(zw) - 1e-4, ("winfresh", k, l)); FW.append(c)
    print("window", k, l, "z", round(zw, 1), "primal", round(zp, 1), st, "viol at LP", round(-act(c, val), 2))
for c in FW: add(c)
for r3 in range(200):
    z, val = solve(); found = sep_lS(val)
    if not found: break
    for _, c in found: add(c); allcuts.append(c)
print("z_lS+freshwin reconverged", z, "rounds", r3, "window time", round(time.time() - t1, 1))
FWv = [-act(c, val) for c in FW]
json.dump(dict(z_LP=zlp, z_lS=zlS, z_lS_win=z, hist=hist, n_lS=len(allcuts),
               cuts=[(c[0], c[1], c[2]) for c in allcuts], freshwin=[(c[0], c[1], c[2]) for c in FW]), open(os.path.join(OUT, "lp_loop.json"), "w"))
