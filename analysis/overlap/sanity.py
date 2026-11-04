"""Check all agent cuts (lp_loop.json (l,S) + logged/fresh window cuts) against every feasible solution SCIP finds in 30 s."""
import json
from pyscipopt import Model
from common import *
m = Model(); m.hideOutput(); m.readProblem(MPS); m.setParam("limits/time", 30); m.setParam("parallel/maxnthreads", 1)
m.optimize()
J = json.load(open(os.path.join(OUT, "lp_loop.json")))
cuts = [tuple(c) for c in J["cuts"]] + window_cuts() + [tuple(c) for c in J["freshwin"]]
orig = m.getVars(transformed=False)
worst = []
for s in m.getSols():
    val = {v.name: m.getSolVal(s, v) for v in orig}
    a = [act(c, val) for c in cuts]; j = int(np.argmin(a)); worst.append((m.getSolObjVal(s), a[j], cuts[j][2]))
print("nsols", len(worst), "best", m.getPrimalbound(), "dual", m.getDualbound())
print("min slack over cuts per sol (neg = cut off):", [(round(o), round(x, 6), str(t)) for o, x, t in worst[:10]])
print("any cut-off:", any(x < -1e-6 for _, x, _ in worst))
