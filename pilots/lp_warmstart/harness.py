"""Solver-agent harness: load the LP, profile its structure, run HiGHS from a warm start.

LP warm-start pilot: the agent saw only the instance (generators/lp_production_distribution.py output),
never the generator. Instance path: $AGENTBNB_INSTANCE, else ./instance.mps.
"""
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import highspy
import numpy as np
import scipy.sparse as sp

INSTANCE = Path(os.environ.get("AGENTBNB_INSTANCE", "instance.mps"))
BS = highspy.HighsBasisStatus


def load(path=None, quiet=True):
    path = path or INSTANCE
    h = highspy.Highs()
    if quiet:
        h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    return h


def to_arrays(h):
    """LP as numpy/scipy objects: A (csr), c, column bounds, row bounds, names."""
    lp = h.getLp()
    a = lp.a_matrix_
    m, n = lp.num_row_, lp.num_col_
    A = sp.csc_matrix((np.array(a.value_), np.array(a.index_), np.array(a.start_)), shape=(m, n)).tocsr()
    return dict(
        A=A, c=np.array(lp.col_cost_), lb=np.array(lp.col_lower_), ub=np.array(lp.col_upper_),
        rl=np.array(lp.row_lower_), ru=np.array(lp.row_upper_),
        cols=list(lp.col_names_), rows=list(lp.row_names_), sense=lp.sense_, offset=lp.offset_,
    )


def family(name):
    """Group names by their alphabetic prefix, e.g. 'x_p03_c117_k2' -> 'x'."""
    return re.split(r"[_\[\(\.\d]", name, maxsplit=1)[0] or name[:2]


def index_fields(name):
    """Split 'x_p03_c117_k2_t05' -> {'p': 3, 'c': 117, 'k': 2, 't': 5}."""
    out = {}
    for tok in name.split("_")[1:]:
        mm = re.fullmatch(r"([A-Za-z]+)(\d+)", tok)
        if mm:
            out[mm.group(1)] = int(mm.group(2))
    return out


def profile(d):
    A, inf = d["A"], highspy.kHighsInf
    fam_c = Counter(family(s) for s in d["cols"])
    fam_r = Counter(family(s) for s in d["rows"])
    eq = np.isclose(d["rl"], d["ru"])
    print(f"rows {A.shape[0]}  cols {A.shape[1]}  nnz {A.nnz}")
    print("col families:", dict(fam_c))
    print("row families:", dict(fam_r))
    print(f"equality rows {eq.sum()}, ranged/ineq {(~eq).sum()}")
    print(f"finite col ub {np.isfinite(d['ub']).sum()}, nonzero lb {(d['lb'] != 0).sum()}")
    # Which column families appear in which row families, and with what coefficients.
    Ac = A.tocoo()
    cf = np.array([family(s) for s in d["cols"]])
    rf = np.array([family(s) for s in d["rows"]])
    pair = defaultdict(list)
    for r, cidx, v in zip(rf[Ac.row], cf[Ac.col], Ac.data):
        if len(pair[(r, cidx)]) < 20000:
            pair[(r, cidx)].append(v)
    print("row-family x col-family: count, coef min/median/max")
    for (r, cidx), vs in sorted(pair.items()):
        vs = np.array(vs)
        print(f"  {r:>8} x {cidx:<8} n~{len(vs):>6}  {vs.min():9.3g} {np.median(vs):9.3g} {vs.max():9.3g}")
    for fam in fam_c:
        mask = cf == fam
        print(f"cost[{fam}]: min {d['c'][mask].min():.3g} med {np.median(d['c'][mask]):.3g} max {d['c'][mask].max():.3g}")
    print("sample col names:", d["cols"][:3], d["cols"][-3:])
    print("sample row names:", d["rows"][:3], d["rows"][-3:])


def run(h=None, basis=None, options=None, label=""):
    """Solve, optionally from a basis given as (col_status, row_status) arrays of HighsBasisStatus."""
    h = h or load()
    for k, v in (options or {}).items():
        h.setOptionValue(k, v)
    t0 = time.perf_counter()
    if basis is not None:
        b = highspy.HighsBasis()
        b.col_status = list(basis[0])
        b.row_status = list(basis[1])
        b.valid = True
        st = h.setBasis(b)
        assert st != highspy.HighsStatus.kError, "setBasis failed"
    t_set = time.perf_counter() - t0
    h.run()
    t = time.perf_counter() - t0
    info = h.getInfo()
    res = dict(label=label, status=h.modelStatusToString(h.getModelStatus()), time=t, t_setbasis=t_set,
               obj=info.objective_function_value, simplex_iters=info.simplex_iteration_count,
               ipm_iters=info.ipm_iteration_count)
    print(res)
    return h, res
