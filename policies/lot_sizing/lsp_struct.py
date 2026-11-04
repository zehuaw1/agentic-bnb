"""Helper written by an LLM agent during the lot-sizing pilot. Hard-codes N=15 items, T=30 periods
(generators/lot_sizing.py 15 30 SEED UTIL); asserts the row pattern. Default path: AGENTBNB_INSTANCE.

Parse the CLSP structure from the original model (by row pattern, verified)."""
import os

from pyscipopt import Model

def parse(path=None):
    path = path or os.environ["AGENTBNB_INSTANCE"]
    m = Model(); m.hideOutput(); m.readProblem(path)
    V = {v.name: v for v in m.getVars()}
    C = {c.name: c for c in m.getConss()}
    N, T = 15, 30
    x = lambda i, t: f"c{30*i+t}"
    y = lambda i, t: f"c{450+30*i+t}"
    s = lambda i, t: f"c{900+30*i+t}"
    d = [[0.0]*T for _ in range(N)]; M = [[0.0]*T for _ in range(N)]
    for i in range(N):
        for t in range(T):
            k = 30*i+t
            bal = C[f"r{2*k}"]; co = m.getValsLinear(bal)
            exp = {x(i,t): 1.0, s(i,t): -1.0}
            if t > 0: exp[s(i,t-1)] = 1.0
            assert co == exp, (i, t, co)
            assert m.getLhs(bal) == m.getRhs(bal); d[i][t] = m.getRhs(bal)
            vb = m.getValsLinear(C[f"r{2*k+1}"]); assert set(vb) <= {x(i,t), y(i,t)} and vb[x(i,t)] == 1
            M[i][t] = -vb.get(y(i,t), 0.0)
    a = [0.0]*N; st = [0.0]*N; cap = [0.0]*T
    for t in range(T):
        c = C[f"r{900+t}"]; co = m.getValsLinear(c); cap[t] = m.getRhs(c)
        for i in range(N):
            a[i] = co[x(i,t)]; st[i] = co[y(i,t)]
            assert len(co) == 2*N
    hc = [V[s(i,0)].getObj() for i in range(N)]; sc = [V[y(i,0)].getObj() for i in range(N)]
    for i in range(N):
        for t in range(T):
            assert V[s(i,t)].getObj() == hc[i] and V[y(i,t)].getObj() == sc[i] and V[x(i,t)].getObj() == 0
    return dict(N=N, T=T, d=d, M=M, a=a, st=st, cap=cap, hc=hc, sc=sc, x=x, y=y, s=s)

if __name__ == "__main__":
    P = parse()
    import numpy as np
    d = np.array(P["d"]); print("demand per item tot", d.sum(1)); print("zeros", (d==0).sum(1))
    print("a", np.round(P["a"],2)); print("st", np.round(P["st"],1)); print("cap", P["cap"][:3])
    print("hc", np.round(P["hc"],2)); print("sc", np.round(P["sc"],1))
    use = (np.array(P["a"])[:,None]*d).sum(0)
    print("cap usage w/o setups per period (frac):", np.round(use/np.array(P["cap"]),2))
    print("M vs remaining demand:", [ (P["M"][0][t], d[0,t:].sum()) for t in range(0,30,6)])
