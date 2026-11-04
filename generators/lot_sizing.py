"""Multi-item capacitated lot sizing with setup times, generic names (c#, r#).

min sum s_it y_it + h_i I_it
  I_{i,t-1} + x_it - I_it = d_it
  sum_i a_i x_it + st_i y_it <= C_t
  x_it <= M_it y_it,  y binary, x, I >= 0, I_{i,0} = 0

Usage: python generators/lot_sizing.py N T SEED UTIL OUT.mps   (e.g. 15 30 1 0.92)
"""
import sys

import numpy as np
from pyscipopt import Model, quicksum

N, T, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
util = float(sys.argv[4])  # capacity utilisation
out = sys.argv[5]
rng = np.random.default_rng(seed)
d = rng.integers(0, 120, (N, T)).astype(float)
d[rng.random((N, T)) < 0.2] = 0
d[:, :2] = 0
a = rng.uniform(1, 2, N)
st = rng.uniform(20, 60, N)
s = rng.uniform(200, 1200, N)
h = rng.uniform(1, 5, N)
load = (a[:, None] * d).sum(0)
cum = np.cumsum(load + 0.5 * st.sum())
C = np.full(T, max(load.mean() / util, (cum / np.arange(1, T + 1)).max() * 1.02))
m = Model()
ids = iter(range(10**6))
nm = lambda: f"c{next(ids)}"
x = {(i, t): m.addVar(nm(), lb=0) for i in range(N) for t in range(T)}
y = {(i, t): m.addVar(nm(), vtype="B") for i in range(N) for t in range(T)}
I = {(i, t): m.addVar(nm(), lb=0) for i in range(N) for t in range(T)}
perm = rng.permutation(3 * N * T)  # shuffle nothing structurally, names already generic
rid = iter(range(10**6))
rn = lambda: f"r{next(rid)}"
for i in range(N):
    for t in range(T):
        prev = I[i, t - 1] if t else 0
        m.addCons(prev + x[i, t] - I[i, t] == d[i, t], name=rn())
        M = min(d[i, t:].sum(), (C[t] - st[i]) / a[i])
        m.addCons(x[i, t] <= M * y[i, t], name=rn())
for t in range(T):
    m.addCons(quicksum(a[i] * x[i, t] + st[i] * y[i, t] for i in range(N)) <= C[t], name=rn())
m.setObjective(quicksum(s[i] * y[i, t] + h[i] * I[i, t] for i in range(N) for t in range(T)))
m.writeProblem(out)
print("wrote", out, "vars", 3 * N * T)
