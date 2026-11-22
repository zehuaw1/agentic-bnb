"""Best available reference optimum z* per instance, with where it came from.

Order: results/optima.json (experiments/solve_optima.py; proven if status is optimal), then the best primal
of any run in results/bench_ls.csv, then the best primal SCIP found in the root-closure runs.
"""
import csv
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"


def zstar(instance, fallback=None):
    f = RES / "optima.json"
    if f.exists():
        r = json.loads(f.read_text()).get(instance)
        if r and r.get("primal") is not None:
            return r["primal"], ("proven optimum" if r["status"] == "optimal" else f"best known (gap {100 * r['gap']:.2f}%)")
    f = RES / "bench_ls.csv"
    if f.exists():
        vals = [float(r["primal"]) for r in csv.DictReader(open(f)) if r["instance"] == instance and r["primal"] not in ("", "None")]
        if vals:
            return min(vals), "best primal over all benchmark runs"
    return fallback, "best primal found at the root"
