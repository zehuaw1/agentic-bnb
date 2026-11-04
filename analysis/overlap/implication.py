"""Implication test: polyhedron = SCIP's final root LP (default settings, aggregation off so original vars are columns).
For each agent cut: max violation = rhs - min lhs over polyhedron. Then z_both = this LP + (l,S) to convergence."""
import json, highspy, numpy as np
from common import *
R = json.load(open(os.path.join(OUT, "scip_rootlp.json"))); INF = R["inf"]
n = len(R["lb"]); h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
cv = lambda b: highspy.kHighsInf if b >= INF else (-highspy.kHighsInf if b <= -INF else b)
h.addVars(n, np.array([cv(b) for b in R["lb"]]), np.array([cv(b) for b in R["ub"]]))
for js, a, lo, hi, nm in R["rows"]:
    h.addRow(cv(lo), cv(hi), len(js), np.array(js, dtype=np.int32), np.array(a))
mp = R["map"]
def setobj(co):
    c = np.zeros(n); const = 0.0
    for nm, a in co.items():
        j, fx = mp[nm]
        if j is None: const += a * fx
        else: c[j] += a
    h.changeColsCost(n, np.arange(n, dtype=np.int32), c); return const
def minimize(co):
    const = setobj(co); h.run(); assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
    return h.getInfo().objective_function_value + const
objco = {nm: v for nm, v in zip([], [])}
# objective check: original objective in original names
from pyscipopt import Model
m0 = Model(); m0.hideOutput(); m0.readProblem(MPS); objco = {v.name: v.getObj() for v in m0.getVars() if v.getObj()}
zlp_scip = minimize(objco); print("root-LP polyhedron min obj", zlp_scip, "SCIP dual bound", R["res"]["dual"])
J = json.load(open(os.path.join(OUT, "lp_loop.json")))
fams = dict(lS=[tuple(c) for c in J["cuts"]], win_logged=window_cuts(), win_fresh=[tuple(c) for c in J["freshwin"]])
out = {}
for f, cuts in fams.items():
    mv = np.array([c[1] - minimize(c[0]) for c in cuts]); rel = mv / np.maximum(1.0, np.abs([c[1] for c in cuts]))
    out[f] = dict(n=len(cuts), implied=int((mv <= 1e-6).sum()), notimpl=int((mv > 1e-6).sum()), notimpl_rel1e3=int((rel > 1e-3).sum()),
                  q=np.round(np.quantile(mv, [0, .5, .9, .99, 1]), 4).tolist(), relq=np.round(np.quantile(rel, [.5, .9, .99, 1]), 5).tolist())
    print(f, out[f])
# violated at SCIP's LP optimum itself
setobj(objco); h.run(); xs = h.getSolution().col_value
val = {nm: (xs[j] if j is not None else fx) for nm, (j, fx) in mp.items()}
print("lS violated at SCIP root-LP optimum (fresh sep):", len(sep_lS(val)))
# z_both: SCIP root LP + (l,S) to convergence
ncut = 0
for r in range(200):
    found = sep_lS(val)
    if not found: break
    for _, (co, rhs, _) in found:
        js, a, const = [], [], 0.0
        for nm, c in co.items():
            j, fx = mp[nm]
            if j is None: const += c * fx
            else: js.append(j); a.append(c)
        h.addRow(rhs - const, highspy.kHighsInf, len(js), np.array(js, dtype=np.int32), np.array(a)); ncut += 1
    zb = minimize(objco); xs = h.getSolution().col_value
    val = {nm: (xs[j] if j is not None else fx) for nm, (j, fx) in mp.items()}
print("z_both (SCIP root LP + lS closure)", zb if ncut else zlp_scip, "cuts", ncut, "rounds", r)
out["z_both"] = zb if ncut else zlp_scip; out["z_rootlp"] = zlp_scip
json.dump(out, open(os.path.join(OUT, "implication.json"), "w"))
# window cuts on top of SCIP root LP + lS closure: bound change
for co, rhs, _ in fams["win_logged"] + fams["win_fresh"]:
    js, a, const = [], [], 0.0
    for nm, c in co.items():
        j, fx = mp[nm]
        if j is None: const += c * fx
        else: js.append(j); a.append(c)
    h.addRow(rhs - const, highspy.kHighsInf, len(js), np.array(js, dtype=np.int32), np.array(a))
zbw = minimize(objco); print("z_both + all window cuts", zbw); out["z_both_win"] = zbw
json.dump(out, open(os.path.join(OUT, "implication.json"), "w"))
