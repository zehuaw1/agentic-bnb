"""Agent attempt 1: certified sifting on delivery arcs.

Keep the K cheapest delivery arcs per (customer, product, period), solve the
restricted LP, price out dropped arcs with the duals, add the negatives back,
repeat, then restore all bounds and let HiGHS re-solve the full LP from the
current basis (that final solve is the optimality certificate).

Usage: python pilots/lp_warmstart/sift.py INSTANCE.mps [K]   (written by the agent during the LP pilot)
"""
import sys
import time

import numpy as np

import harness
from harness import BS, family, index_fields, load, to_arrays

if len(sys.argv) > 1:
    harness.INSTANCE = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 1
REPEATS = 2


def default_time():
    ts = []
    for _ in range(REPEATS):
        h = load()
        t0 = time.perf_counter(); h.run(); ts.append(time.perf_counter() - t0)
    info = h.getInfo()
    return min(ts), np.median(ts), info.objective_function_value, info.simplex_iteration_count


def sift():
    t0 = time.perf_counter()
    h = load()
    d = to_arrays(h)
    c, cols = d["c"], d["cols"]
    # Group delivery arcs by (customer, product, period) and keep the K cheapest.
    groups = {}
    for j, s in enumerate(cols):
        if family(s) == "dl":
            f = index_fields(s)
            groups.setdefault((f["c"], f["k"], f["t"]), []).append(j)
    dropped = []
    for js in groups.values():
        js.sort(key=lambda j: c[j])
        dropped += js[K:]
    dropped = np.array(sorted(dropped))
    ub = d["ub"]
    h.changeColsBounds(len(dropped), dropped, d["lb"][dropped], np.zeros(len(dropped)))
    t_prep = time.perf_counter() - t0

    AT = d["A"].T.tocsr()
    rounds, iters = 0, 0
    active = np.ones(len(dropped), bool)  # still fixed to zero
    while True:
        rounds += 1
        h.run()
        info = h.getInfo()
        iters += info.simplex_iteration_count
        print("  status", h.modelStatusToString(h.getModelStatus()))
        y = np.array(h.getSolution().row_dual)
        idx = dropped[active]
        rc = c[idx] - AT[idx] @ y
        neg = rc < -1e-7
        print(f"  round {rounds}: obj {info.objective_function_value:.6f} iters {info.simplex_iteration_count} "
              f"dropped still {active.sum()} negative rc {neg.sum()}")
        if not neg.any() or rounds >= 6:
            break
        add = idx[neg]
        h.changeColsBounds(len(add), add, d["lb"][add], ub[add])
        active[np.isin(dropped, add)] = False
    # Certificate: restore every bound, re-solve full LP from current basis.
    rest = dropped[active]
    h.changeColsBounds(len(rest), rest, d["lb"][rest], ub[rest])
    h.run()
    info = h.getInfo()
    iters += info.simplex_iteration_count
    total = time.perf_counter() - t0
    status = h.modelStatusToString(h.getModelStatus())
    return dict(K=K, total=total, prep=t_prep, rounds=rounds, final_iters=info.simplex_iteration_count,
                all_iters=iters, obj=info.objective_function_value, status=status, n_dropped=len(dropped))


if __name__ == "__main__":
    tmin, tmed, obj0, it0 = default_time()
    print(f"default: min {tmin:.2f}s median {tmed:.2f}s obj {obj0:.6f} iters {it0}")
    res = [sift() for _ in range(REPEATS)]
    r = res[0]
    ts = [x["total"] for x in res]
    print(r)
    print(f"sift K={K}: min {min(ts):.2f}s median {np.median(ts):.2f}s  | rel obj err {abs(r['obj'] - obj0) / abs(obj0):.2e}")
    print(f"speedup (median): {tmed / np.median(ts):.2f}x")
