"""SCIP root-node runs (limits/nodes=1, 1 thread, seed 0). Usage: scip_root.py MODE [--instance P] [--out D]
MODE: default | off_lS | default_lS | off_lS_win | default_noaggr (dumps final root LP for implication test)."""
import json, sys, time
import numpy as np
from pyscipopt import Model, Sepa, SCIP_RESULT, SCIP_PARAMSETTING
from common import *
MODE = sys.argv[1]
m = Model(); m.hideOutput(); m.readProblem(MPS)
m.setParam("limits/nodes", 1); m.setParam("parallel/maxnthreads", 1); m.setParam("randomization/randomseedshift", 0)
if MODE.startswith("off"): m.setSeparating(SCIP_PARAMSETTING.OFF)
if MODE == "default_noaggr": m.setParam("presolving/donotaggr", True); m.setParam("presolving/donotmultaggr", True)
orig = {v.name: v for v in m.getVars(transformed=False)}
st = dict(rounds=0, cuts=0, hist=[])

class LS(Sepa):
    def sepaexeclp(self):
        mm = self.model
        if mm.getDepth() > 0: return {"result": SCIP_RESULT.DIDNOTRUN}
        tv = {n: mm.getTransformedVar(v) for n, v in orig.items()}
        val = {n: mm.getSolVal(None, v) for n, v in tv.items()}
        found = [c for _, c in sep_lS(val)]
        if MODE.endswith("win") and st["rounds"] == 0: found += window_cuts()
        st["rounds"] += 1; st["hist"].append(mm.getLPObjVal()); added = 0
        for co, rhs, _ in found:
            row = mm.createEmptyRowSepa(self, "agent", lhs=rhs, rhs=mm.infinity(), local=False, removable=False)
            mm.cacheRowExtensions(row)
            for n, a in co.items(): mm.addVarToRow(row, tv[n], a)
            mm.flushRowExtensions(row); mm.addCut(row, forcecut=True); mm.releaseRow(row); added += 1
        st["cuts"] += added
        return {"result": SCIP_RESULT.SEPARATED if added else SCIP_RESULT.DIDNOTFIND}

if "lS" in MODE:
    m.includeSepa(LS(), "agentlS", "exact (l,S)", priority=100000, freq=1, maxbounddist=0.0)
t0 = time.time(); m.optimize()
tvf = {n: m.getTransformedVar(v) for n, v in orig.items()}
val = {n: m.getSolVal(None, v) for n, v in tvf.items()}
rem = sep_lS(val)
res = dict(mode=MODE, dual=m.getDualbound(), primal=m.getPrimalbound(), time=round(time.time() - t0, 1),
           lp_rows=m.getNLPRows(), agent_rounds=st["rounds"], agent_cuts=st["cuts"],
           remaining_lS_violated=len(rem), max_remaining_viol=max([v for v, _ in rem] + [0]))
print(res)
if MODE == "default_noaggr":
    cols = m.getLPColsData(); cidx = {c.getVar().name: j for j, c in enumerate(cols)}
    lb = [c.getLb() for c in cols]; ub = [c.getUb() for c in cols]; obj = [c.getVar().getObj() for c in cols]
    rows = []
    for r in m.getLPRowsData():
        rows.append(([cidx[c.getVar().name] for c in r.getCols()], list(r.getVals()), r.getLhs() - r.getConstant(), r.getRhs() - r.getConstant(), r.name))
    # orig name -> (col index or None, fixed value)
    mp = {}
    for n, v in tvf.items():
        if v.name in cidx: mp[n] = (cidx[v.name], None)
        else: assert v.getLbGlobal() == v.getUbGlobal(), (n, v.getStatus()); mp[n] = (None, v.getLbGlobal())
    json.dump(dict(res=res, lb=lb, ub=ub, obj=obj, rows=rows, map=mp, objoffset=m.getTransObjOffset() if hasattr(m, "getTransObjOffset") else 0,
                   lpval=val, inf=m.infinity()), open(os.path.join(OUT, "scip_rootlp.json"), "w"))
json.dump(res, open(os.path.join(OUT, f"scip_{MODE}.json"), "w"))
