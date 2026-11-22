"""Root-closure table across instances: how much of the LP-to-optimum gap each kind of cut closes at the root.

For each instance it runs (each as its own process, reusing the tested scripts):
  lp_loop.py               plain LP (HiGHS, no presolve) and the agent's (l,S) closure on it
  scip_root.py off         SCIP root with presolve but no cuts
  scip_root.py off_lS      SCIP root, SCIP's cuts off, agent (l,S) cuts separated to convergence
  scip_root.py default     SCIP root, default settings (its own cuts)
  scip_root.py default_lS  SCIP root, default settings plus every violated agent (l,S) cut forced in
and writes results/root_closure.csv. Gap closed = (bound - z_LP) / (z* - z_LP), with z* the best primal from
results/optima.json (experiments/solve_optima.py), or the best primal any of these runs found if missing.
Deterministic (seed 0, 1 thread); about 1-2 min per instance.

Usage: python analysis/overlap/root_closure.py instances/ls_15_30_s1.mps [more.mps ...]
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODES = ["off", "off_lS", "default", "default_lS"]


def run(script, args, inst, out):
    cmd = [sys.executable, str(HERE / script), *args, "--instance", str(inst), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout}\n{r.stderr}")


def main():
    insts = [Path(p).resolve() for p in sys.argv[1:]]
    optima = json.loads((REPO / "results" / "optima.json").read_text()) if (REPO / "results" / "optima.json").exists() else {}
    rows = []
    for inst in insts:
        out = REPO / "runs" / "overlap" / inst.stem
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "lp_loop.json").exists():
            run("lp_loop.py", [], inst, out)
        for mode in MODES:
            if not (out / f"scip_{mode}.json").exists():
                run("scip_root.py", [mode], inst, out)
        lp = json.loads((out / "lp_loop.json").read_text())
        res = {m: json.loads((out / f"scip_{m}.json").read_text()) for m in MODES}
        opt = optima.get(inst.stem)
        if opt:
            zs, zs_dual, src = opt["primal"], opt["dual"], "optima.json" + (" (proven)" if opt["status"] == "optimal" else " (best known)")
        else:
            zs, zs_dual, src = min(r["primal"] for r in res.values()), None, "best root primal"
        z0 = lp["z_LP"]
        bounds = {"lp": z0, "lp_agent_lS": lp["z_lS"], "scip_nocuts": res["off"]["dual"],
                  "scip_nocuts_agent_lS": res["off_lS"]["dual"], "scip_default": res["default"]["dual"],
                  "scip_default_plus_agent_lS_forced": res["default_lS"]["dual"]}
        row = dict(instance=inst.stem, z_star=zs, z_star_dual=zs_dual, z_star_source=src)
        for k, b in bounds.items():
            row[k] = round(b, 2)
            row[f"{k}_closed_pct"] = round(100 * (b - z0) / (zs - z0), 3)
        row["agent_recovers_pct_of_scip"] = round(100 * (res["off_lS"]["dual"] - z0) / (res["default"]["dual"] - z0), 2)
        row["agent_cuts_off_lS"] = res["off_lS"]["agent_cuts"]
        row["agent_cuts_default_lS"] = res["default_lS"]["agent_cuts"]
        row["lS_violated_after_scip_default"] = res["default"]["remaining_lS_violated"]
        row["max_lS_violation_after_scip_default"] = round(res["default"]["max_remaining_viol"], 4)
        rows.append(row)
        print(json.dumps(row), flush=True)
    dest = REPO / "results" / "root_closure.csv"
    old = list(csv.DictReader(open(dest))) if dest.exists() else []
    keep = [r for r in old if r["instance"] not in {x["instance"] for x in rows}]
    allrows = sorted(keep + rows, key=lambda r: r["instance"])
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()))
        w.writeheader()
        w.writerows(allrows)
    print("wrote", dest.relative_to(REPO))


if __name__ == "__main__":
    main()
