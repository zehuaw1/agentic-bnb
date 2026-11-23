"""Implication test: are the agent's cuts already implied by SCIP's root relaxation, and do they matter?

Polyhedron R = SCIP's final root LP with default cuts (presolve aggregation off, so the original variables are
LP columns), dumped by `scip_root.py default_noaggr` to OUT/scip_rootlp.json. For each agent cut a.x >= b:

  max violation over R            b - min{a.x : x in R}.  <= 0 means SCIP's relaxation already implies the cut.
  max violation on the near-optimal face R_delta = R and {c.x <= z_R + delta}
                                  the same, restricted to points of R whose cost is within delta of R's optimum.
                                  If a cut is violated somewhere in R but not on R_delta, it removes only
                                  points that are too expensive to matter for the bound.
  violation at R's optimum        what an LP solve actually sees.

Then z_both = R + (l,S) separated to convergence, and z_both + every window cut.

Outputs: OUT/implication.json (summary + worked examples) and OUT/implication_cuts.csv (one row per cut, for
figures). Run order: lp_loop.py -> scip_root.py default_noaggr -> implication.py.
Usage: python analysis/overlap/implication.py --instance I.mps --out runs/overlap/<instance> [--deltas 0 10 100]
"""
import csv
import json

import highspy
import numpy as np

from common import *  # noqa: F401,F403  (MPS, OUT, P, sep_lS, window_cuts, zstar, ...)

ap2 = argparse.ArgumentParser()
ap2.add_argument("--deltas", nargs="*", type=float, default=[0.0, 10.0, 100.0])
DELTAS = ap2.parse_args(sys.argv[1:]).deltas
TOL = 1e-6

R = json.load(open(os.path.join(OUT, "scip_rootlp.json")))
INF = R["inf"]
n = len(R["lb"])
h = highspy.Highs()
h.setOptionValue("output_flag", False)
h.setOptionValue("threads", 1)
cv = lambda b: highspy.kHighsInf if b >= INF else (-highspy.kHighsInf if b <= -INF else b)
h.addVars(n, np.array([cv(b) for b in R["lb"]]), np.array([cv(b) for b in R["ub"]]))
for js, a, lo, hi, nm in R["rows"]:
    h.addRow(cv(lo), cv(hi), len(js), np.array(js, dtype=np.int32), np.array(a))
mp = R["map"]


def to_cols(co):
    js, a, const = [], [], 0.0
    for nm, c in co.items():
        j, fx = mp[nm]
        if j is None:
            const += c * fx
        else:
            js.append(j)
            a.append(c)
    return js, a, const


def minimize(co):
    js, a, const = to_cols(co)
    c = np.zeros(n)
    for j, v in zip(js, a):
        c[j] += v
    h.changeColsCost(n, np.arange(n, dtype=np.int32), c)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getModelStatus()
    return h.getInfo().objective_function_value + const


def add_row(co, lo, hi):
    js, a, const = to_cols(co)
    h.addRow(lo - const, hi - const, len(js), np.array(js, dtype=np.int32), np.array(a))


from pyscipopt import Model  # noqa: E402

m0 = Model()
m0.hideOutput()
m0.readProblem(MPS)
objco = {v.name: v.getObj() for v in m0.getVars() if v.getObj()}
z_R = minimize(objco)
xs = h.getSolution().col_value
val_opt = {nm: (xs[j] if j is not None else fx) for nm, (j, fx) in mp.items()}
print("min obj over R", z_R, "SCIP root dual bound", R["res"]["dual"], flush=True)

J = json.load(open(os.path.join(OUT, "lp_loop.json")))
fams = dict(lS=[tuple(c) for c in J["cuts"]], win_logged=window_cuts(), win_fresh=[tuple(c) for c in J["freshwin"]])
fams = {f: c for f, c in fams.items() if c}

# max violation over R
recs = []
for f, cuts in fams.items():
    for co, rhs, lab in cuts:
        recs.append(dict(family=f, label="/".join(map(str, lab)), rhs=rhs, max_viol=rhs - minimize(co),
                         viol_at_opt=rhs - act((co, 0.0, None), val_opt)))
# near-optimal faces: one extra row c.x <= z_R + delta, its bound changed per delta
face_row = h.getNumRow()
add_row(objco, -highspy.kHighsInf, z_R)
allcuts = [c for f in fams for c in fams[f]]
for d in DELTAS:
    h.changeRowBounds(face_row, -highspy.kHighsInf, z_R + max(d, 1e-7 * abs(z_R)))
    for r, (co, rhs, lab) in zip(recs, allcuts):
        r[f"face_viol_{d:g}"] = rhs - minimize(co)
    print("face", d, "done", flush=True)
h.changeRowBounds(face_row, -highspy.kHighsInf, highspy.kHighsInf)

out = {}
for f in fams:
    rs = [r for r in recs if r["family"] == f]
    mv = np.array([r["max_viol"] for r in rs])
    rel = mv / np.maximum(1.0, np.abs([r["rhs"] for r in rs]))
    s = dict(n=len(rs), implied=int((mv <= TOL).sum()), not_implied=int((mv > TOL).sum()),
             not_implied_pct=round(100 * float((mv > TOL).mean()), 1),
             max_viol_quantiles_0_50_90_99_100=np.round(np.quantile(mv, [0, .5, .9, .99, 1]), 3).tolist(),
             rel_viol_quantiles_50_90_99_100=np.round(np.quantile(rel, [.5, .9, .99, 1]), 4).tolist(),
             violated_at_R_optimum=int(sum(r["viol_at_opt"] > TOL for r in rs)),
             max_viol_at_R_optimum=round(max(r["viol_at_opt"] for r in rs), 4))
    for d in DELTAS:
        fv = np.array([r[f"face_viol_{d:g}"] for r in rs])
        s[f"violated_on_face_delta_{d:g}"] = int((fv > TOL).sum())
        s[f"max_viol_on_face_delta_{d:g}"] = round(float(fv.max()), 4)
    out[f] = s
    print(f, s, flush=True)

# z_both: R + (l,S) to convergence, then + all window cuts
val = dict(val_opt)
ncut = 0
zb = z_R
for rnd in range(200):
    found = sep_lS(val)
    if not found:
        break
    for _, (co, rhs, _) in found:
        add_row(co, rhs, highspy.kHighsInf)
        ncut += 1
    zb = minimize(objco)
    xs = h.getSolution().col_value
    val = {nm: (xs[j] if j is not None else fx) for nm, (j, fx) in mp.items()}
for co, rhs, _ in fams.get("win_logged", []) + fams.get("win_fresh", []):
    add_row(co, rhs, highspy.kHighsInf)
zbw = minimize(objco)
out.update(z_R=z_R, scip_root_dual=R["res"]["dual"], z_both=zb, z_both_cuts=ncut, z_both_win=zbw, zstar=zstar())
print("z_R", z_R, "z_both", zb, "z_both_win", zbw, flush=True)

# worked examples for the report and slides
def example(r, why):
    co, rhs, lab = allcuts[recs.index(r)]
    return dict(why=why, family=r["family"], label=r["label"], rhs=round(rhs, 3), n_terms=len(co),
                terms={k: round(v, 3) for k, v in list(co.items())[:12]}, max_viol_over_R=round(r["max_viol"], 3),
                viol_at_R_optimum=round(r["viol_at_opt"], 4),
                **{k: round(v, 3) for k, v in r.items() if k.startswith("face_viol")})


ls = [r for r in recs if r["family"] == "lS"]
dmax = f"face_viol_{max(DELTAS):g}"
ex = []
if ls:
    big = max(ls, key=lambda r: r["max_viol"] if r[dmax] <= TOL else -1)
    ex.append(example(big, "largest max violation among (l,S) cuts that are never violated near the optimum"))
    at_opt = [r for r in ls if r["viol_at_opt"] > TOL]
    if at_opt:
        ex.append(example(max(at_opt, key=lambda r: r["viol_at_opt"]), "most violated (l,S) cut at SCIP's LP optimum"))
    med = sorted(ls, key=lambda r: r["max_viol"])[len(ls) // 2]
    ex.append(example(med, "median (l,S) cut by max violation"))
for f in ("win_logged", "win_fresh"):
    ws = [r for r in recs if r["family"] == f]
    if ws:
        ex.append(example(max(ws, key=lambda r: r["max_viol"]), f"most violated {f} window cut over R"))
out["examples"] = ex
json.dump(out, open(os.path.join(OUT, "implication.json"), "w"), indent=1, default=float)
with open(os.path.join(OUT, "implication_cuts.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, list(recs[0].keys()))
    w.writeheader()
    w.writerows(recs)
print("wrote", os.path.join(OUT, "implication.json"))
