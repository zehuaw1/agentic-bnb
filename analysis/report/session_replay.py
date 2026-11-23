"""Summary of the session-policy replay (results/bench_sessions.csv) for the final report.

Paired by instance and seed against default SCIP (noop) in the same run. Prints, per arm: median gap, median paired
change in dual bound, primal bound and primal-dual integral with bootstrap 95% intervals, wins, nodes, hook CPU and
heuristic solutions accepted; then the same per instance.
Usage: python analysis/report/session_replay.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
rng = np.random.default_rng(0)


def boot(x, n=5000):
    x = np.asarray(x, float)
    return np.percentile([np.median(rng.choice(x, len(x))) for _ in range(n)], [2.5, 97.5])


def f(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "", "None") else np.nan


def main():
    rows = list(csv.DictReader(open(RES / "bench_sessions.csv")))
    opt = json.load(open(RES / "optima.json")) if (RES / "optima.json").exists() else {}
    by = defaultdict(dict)
    for r in rows:
        by[(r["instance"], int(r["seed"]))][r["policy"]] = r
    arms = sorted({r["policy"] for r in rows} - {"noop"})
    print(f"{len(rows)} runs; policies {sorted({r['policy'] for r in rows})}; "
          f"errors {sum(int(r['policy_errors'] or 0) for r in rows)}")
    insts = sorted({r["instance"] for r in rows})
    iqr = [np.subtract(*np.percentile([f(by[(i, s)]['noop'], 'dual') for s in range(10) if 'noop' in by[(i, s)]],
                                      [75, 25])) for i in insts]
    print("noise floor (median IQR of default dual):", round(float(np.median(iqr)), 1),
          "per instance", [round(float(x), 1) for x in iqr])
    for a in ["noop"] + arms:
        rs = [r for r in rows if r["policy"] == a]
        line = (f"\n{a:10s} gap {np.median([100 * f(r, 'gap') for r in rs]):.3f}%  nodes {np.median([f(r, 'nodes') for r in rs]):,.0f}"
                f"  hook {np.median([f(r, 'hook_cpu_total_s') for r in rs]):.1f}s"
                f"  PDI {np.nanmedian([f(r, 'primal_dual_integral') for r in rs]):.1f}")
        if opt:
            line += "  primal vs best known " + \
                    f"{np.median([100 * (f(r, 'primal') - opt[r['instance']]['primal']) / opt[r['instance']]['primal'] for r in rs]):.3f}%"
        print(line)
        if a == "noop":
            continue
        print(f"{'':10s} heur accepted/submitted {sum(int(f(r, 'heur_accepted') or 0) for r in rs)}/"
              f"{sum(int(f(r, 'heur_submitted') or 0) for r in rs)}")
        for k, better in [("dual", +1), ("primal", -1), ("gap", -1), ("primal_dual_integral", -1)]:
            d = [f(v[a], k) - f(v["noop"], k) for v in by.values() if a in v and "noop" in v]
            d = [x for x in d if not np.isnan(x)]
            if not d:
                continue
            if k == "gap":
                d = [100 * x for x in d]
            lo, hi = boot(d)
            wins = sum((x * better) > 0 for x in d)
            print(f"{'':10s} d{k:22s} median {np.median(d):9.3f}  CI [{lo:9.3f}, {hi:9.3f}]  better {wins}/{len(d)}")
    print("\nper instance: median paired change (primal, dual, PDI)")
    for i in insts:
        out = [i]
        for a in arms:
            ds = [[f(by[(i, s)][a], k) - f(by[(i, s)]["noop"], k) for s in range(10) if a in by[(i, s)]]
                  for k in ("primal", "dual", "primal_dual_integral")]
            out.append(f"{a}: " + ", ".join(f"{np.nanmedian(x):.1f}" for x in ds))
        print("  " + " | ".join(out))


if __name__ == "__main__":
    main()
