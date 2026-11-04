"""Helper written by an LLM agent during the lot-sizing pilot; imported by window_v3/v4 and analysis/.
Reads the instance from AGENTBNB_INSTANCE.

Exact relaxation subproblems: items subset I with full capacity rows restricted to I."""
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
if _d not in _sys.path:
    _sys.path.insert(0, _d)  # sibling imports when loaded by file path
import time
from pyscipopt import Model, quicksum
import lsp_struct
P = lsp_struct.parse()
N, T = P["N"], P["T"]

def solve(I, tlim=5.0, periods=None):
    m = Model(); m.hideOutput(); m.setParam("limits/time", tlim)
    X, Y, S = {}, {}, {}
    for i in I:
        for t in range(T):
            X[i,t] = m.addVar(lb=0); Y[i,t] = m.addVar(vtype="B"); S[i,t] = m.addVar(lb=0)
            m.addCons(X[i,t] + (S[i,t-1] if t else 0) - S[i,t] == P["d"][i][t])
            m.addCons(X[i,t] <= P["M"][i][t]*Y[i,t])
    for t in range(T):
        m.addCons(quicksum(P["a"][i]*X[i,t] + P["st"][i]*Y[i,t] for i in I) <= P["cap"][t])
    m.setObjective(quicksum(P["sc"][i]*Y[i,t] + P["hc"][i]*S[i,t] for i in I for t in range(T)))
    m.optimize()
    return m.getDualbound(), m.getPrimalbound(), m.getStatus()

def item_cost(val, i):
    return sum(P["sc"][i]*val.get(P["y"](i,t),0) + P["hc"][i]*val.get(P["s"](i,t),0) for t in range(T))

def solve_window(k, l, pi=None, tlim=5.0, nodelim=None, rho=None):
    """min sum_{t in [k,l]} (sc y + hc s) + sum_i pi_i s_{i,k-1}  over all items, periods k..l,
    s_{i,k-1} >= 0 free (0 if k == 0). Returns (dualbound, primal, status, root_bound)."""
    m = Model(); m.hideOutput(); m.setParam("limits/time", tlim)
    if nodelim: m.setParam("limits/nodes", nodelim)
    obj = []
    for i in range(N):
        prev = None
        if k > 0:
            prev = m.addVar(lb=0); obj.append((pi[i] if pi else 0.0) * prev)
        for t in range(k, l + 1):
            x = m.addVar(lb=0); y = m.addVar(vtype="B"); s = m.addVar(lb=0)
            m.addCons(x + (prev if prev is not None else 0) - s == P["d"][i][t])
            m.addCons(x <= P["M"][i][t] * y)
            obj += [P["sc"][i] * y, P["hc"][i] * s]
            if t == l and rho: obj.append(-rho[i] * s)
            prev = s
            P.setdefault("_tmp", {})[i, t] = (x, y)
    for t in range(k, l + 1):
        m.addCons(quicksum(P["a"][i]*P["_tmp"][i, t][0] + P["st"][i]*P["_tmp"][i, t][1] for i in range(N)) <= P["cap"][t])
    m.setObjective(quicksum(obj)); m.optimize()
    return m.getDualbound(), m.getPrimalbound(), m.getStatus(), m.getNNodes()

def window_cost(val, k, l, pi=None, rho=None):
    c = sum(P["sc"][i]*val.get(P["y"](i,t),0) + P["hc"][i]*val.get(P["s"](i,t),0) for i in range(N) for t in range(k, l+1))
    if k > 0 and pi: c += sum(pi[i]*val.get(P["s"](i,k-1),0) for i in range(N))
    if rho: c -= sum(rho[i]*val.get(P["s"](i,l),0) for i in range(N))
    return c
