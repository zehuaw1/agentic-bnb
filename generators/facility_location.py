"""Capacitated facility location, written the way a quick modeler would (aggregated linking rows).

min sum_i f_i y_i + sum_ij c_ij d_j x_ij
s.t. sum_i x_ij = 1                       (assign_j)
     sum_j d_j x_ij <= cap_i y_i          (cap_i)
     0 <= x_ij <= 1, y_i binary

Usage: python generators/facility_location.py I J SEED OUT.mps [CAP_RATIO=3.0]   (e.g. 60 200 1 OUT 1.6)
"""
import sys

import highspy
import numpy as np

I, J, seed = (int(a) for a in sys.argv[1:4]); RATIO = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
out = sys.argv[4]
rng = np.random.default_rng(seed)
fp, cp = rng.random((I, 2)), rng.random((J, 2))
d = rng.integers(5, 36, J).astype(float)
cap = rng.integers(10, 160, I).astype(float)
cap *= RATIO * d.sum() / cap.sum()  # total capacity / demand ratio
f = rng.integers(0, 90, I) + rng.integers(100, 110, I) * np.sqrt(cap) / 10
dist = np.linalg.norm(fp[:, None] - cp[None], axis=2) * 10

h = highspy.Highs()
h.setOptionValue("output_flag", False)
inf = highspy.kHighsInf
# columns: y_0..y_{I-1}, then x_ij row-major
nx = I * J
h.addVars(I + nx, np.zeros(I + nx), np.ones(I + nx))
h.changeColsCost(I + nx, np.arange(I + nx), np.concatenate([f, (dist * d[None]).ravel()]))
h.changeColsIntegrality(I, np.arange(I), np.full(I, highspy.HighsVarType.kInteger))
for j in range(J):
    idx = I + np.arange(I) * J + j
    h.addRow(1, 1, I, idx, np.ones(I))
for i in range(I):
    idx = np.concatenate([[i], I + i * J + np.arange(J)])
    h.addRow(-inf, 0, J + 1, idx, np.concatenate([[-cap[i]], d]))
for i in range(I):
    h.passColName(i, f"y{i}")
    for j in range(J):
        h.passColName(I + i * J + j, f"x{i}_{j}")
h.writeModel(out)
print("wrote", out, "cols", I + nx, "rows", I + J)
