"""Agent attempt (HiGHS facility-location cut pilot): derive valid cuts from matrix structure, add them, solve.
Usage: python pilots/highs_facility_location/agent.py INSTANCE.mps {none|all|loop} [cap]   (env SEED = HiGHS random_seed)

Structure detected generically: "VUB rows" with exactly one integer column
(negative coef) and nonnegative continuous columns, rhs 0.
  cut 1: x <= min(ub_x, -a_y / a_x) * y          (if y = 0 the row forces x = 0)
  cut 2: sum of VUB rows + equality rows sum_i x_ij = 1 with column-constant
         coefficients => sum_i (-a_y_i) y_i >= sum_j d_j
Modes: none | all (every cut 1 upfront) | loop (separate violated cut 1 on the
root LP for a few rounds) ; flag +cap adds cut 2. Separation LP cost is counted.
"""
import sys
import time

import highspy
import numpy as np
import scipy.sparse as sp

from solve import solve

PATH, MODE = sys.argv[1], sys.argv[2]
CAP = len(sys.argv) > 3 and sys.argv[3] == "cap"
INF = highspy.kHighsInf


def arrays(h):
    lp = h.getLp()
    a = lp.a_matrix_
    A = sp.csc_matrix((a.value_, a.index_, a.start_), shape=(lp.num_row_, lp.num_col_)).tocsr()
    integ = np.array([int(v) for v in lp.integrality_]) if len(lp.integrality_) else np.zeros(lp.num_col_)
    return A, np.array(lp.col_upper_), np.array(lp.row_lower_), np.array(lp.row_upper_), integ == 1


t0 = time.process_time()
h0 = highspy.Highs(); h0.setOptionValue("output_flag", False); h0.readModel(PATH)
A, ub, rl, ru, isint = arrays(h0)
cuts = []  # (x, y, coef): x - coef*y <= 0
cap_terms, eq_ok = {}, True
for r in range(A.shape[0]):
    s, e = A.indptr[r], A.indptr[r + 1]
    cols, vals = A.indices[s:e], A.data[s:e]
    ints = isint[cols]
    if ru[r] == 0 and rl[r] == -INF and ints.sum() == 1 and vals[ints][0] < 0 and (vals[~ints] > 0).all():
        y, ay = cols[ints][0], -vals[ints][0]
        for x, ax in zip(cols[~ints], vals[~ints]):
            cuts.append((x, y, min(ub[x], ay / ax)))
        cap_terms[y] = ay
cuts = np.array(cuts)
print(f"detected {len(cap_terms)} VUB rows -> {len(cuts)} linking cuts")

# cut 2: total demand implied by equality rows sum x = 1 whose x's share a column-constant VUB coefficient
coef_x = {}
for r in range(A.shape[0]):
    s, e = A.indptr[r], A.indptr[r + 1]
    if r in () or not (rl[r] == ru[r] == 1):
        continue
coef_of = {}
At = A.tocsc()
dem = 0.0
for r in range(A.shape[0]):
    if not (rl[r] == ru[r] == 1):
        continue
    s, e = A.indptr[r], A.indptr[r + 1]
    xs = A.indices[s:e]
    if isint[xs].any() or not np.allclose(A.data[s:e], 1):
        eq_ok = False; break
    # VUB coefficient of each x in this row
    dx = []
    for x in xs:
        cs, ce = At.indptr[x], At.indptr[x + 1]
        rows, vals = At.indices[cs:ce], At.data[cs:ce]
        dx.append(vals[rows != r].min())
    if not np.allclose(dx, dx[0]):
        eq_ok = False; break
    dem += dx[0]
t_detect = time.process_time() - t0
print(f"cap cut valid: {eq_ok}, total demand {dem:.1f}, detection cpu {t_detect:.2f}s")


def add_link(h, sel):
    n = len(sel)
    starts = np.arange(0, 2 * n, 2)
    idx = np.empty(2 * n, int); val = np.empty(2 * n)
    idx[0::2], idx[1::2] = cuts[sel, 0].astype(int), cuts[sel, 1].astype(int)
    val[0::2], val[1::2] = 1.0, -cuts[sel, 2]
    h.addRows(n, np.full(n, -INF), np.zeros(n), 2 * n, starts, idx, val)


def add_cap(h):
    ys = np.array(sorted(cap_terms)); h.addRow(dem, INF, len(ys), ys, np.array([cap_terms[y] for y in ys]))


sep_cpu, sep_iters, chosen = 0.0, 0, np.zeros(len(cuts), bool)
if MODE == "all":
    chosen[:] = True
elif MODE == "loop":
    hl = highspy.Highs(); hl.setOptionValue("output_flag", False); hl.setOptionValue("threads", 1)
    hl.readModel(PATH)
    hl.changeColsIntegrality(A.shape[1], np.arange(A.shape[1]), np.zeros(A.shape[1], dtype=np.uint8))  # LP relaxation
    if CAP:
        add_cap(hl)
    for rnd in range(15):
        t1 = time.process_time(); hl.run(); sep_cpu += time.process_time() - t1
        sep_iters += hl.getInfo().simplex_iteration_count
        xv = np.array(hl.getSolution().col_value)
        viol = (xv[cuts[:, 0].astype(int)] - cuts[:, 2] * xv[cuts[:, 1].astype(int)] > 1e-6) & ~chosen
        print(f"  root round {rnd}: LP obj {hl.getInfo().objective_function_value:.2f}, violated {viol.sum()}")
        if not viol.any():
            break
        new = np.flatnonzero(viol); chosen[new] = True; add_link(hl, new)


def extra(h):
    if chosen.any():
        add_link(h, np.flatnonzero(chosen))
    if CAP and eq_ok:
        add_cap(h)


import os
res = solve(PATH, extra=extra, opts={"random_seed": int(os.environ.get("SEED", 0))})
res["cuts_added"] = int(chosen.sum()) + int(CAP)
res["sep_cpu"] = round(sep_cpu + t_detect, 2)
res["sep_lp_iters"] = sep_iters
res["total_cpu"] = round(res["cpu"] + res["sep_cpu"], 2)
res["total_lp_iters"] = res["lp_iters"] + sep_iters
print(f"MODE={MODE} cap={CAP}:", res)
