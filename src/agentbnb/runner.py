"""Batch runner: frozen policies x instances x seeds through the harness, a few solver processes at a time.

Every run uses the same harness (default SCIP plus the policy's hooks, no pauses, CPU clock), so the noop
policy is the default-SCIP baseline and differs from the other arms only by the policy. Each run writes
runs/<exp>/<policy>__<instance>__s<seed>/final.json; at the end all of them are collected into
results/<exp>.csv. Runs whose final.json already exists are skipped, so an interrupted batch can be resumed.

Usage:
  python -m agentbnb.runner EXP --policies P.py [P.py ...] --instances I.mps [I.mps ...]
                            [--seeds 0-9] [--time-limit 60] [--jobs 3] [--log-cuts]
  python -m agentbnb.runner EXP --collect          # only rebuild results/<exp>.csv

Keep --jobs at or below the number of idle cores, and the same for every arm you compare (AGENTS.md).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIELDS = ["policy", "instance", "seed", "status", "primal", "dual", "gap", "nodes", "lp_iters", "solve_time",
          "my_cuts", "my_branches", "policy_errors", "hook_cpu_total_s", "process_cpu_s", "total_wall_s",
          "time_limit", "clock", "primal_dual_integral", "heur_submitted", "heur_accepted"]


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds += list(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def run_one(exp, policy, instance, seed, time_limit, log_cuts):
    out = REPO / "runs" / exp / f"{policy.stem}__{instance.stem}__s{seed}"
    if (out / "final.json").exists():
        return out, "skipped"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "agentbnb.harness", str(instance), "--policy", str(policy), "--out", str(out),
           "--pause-every", "0", "--seed", str(seed), "--time-limit", str(time_limit), "--clock", "cpu"]
    if log_cuts:
        cmd.append("--log-cuts")
    env = dict(os.environ, PYTHONPATH=str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with open(out / "log.txt", "w") as log:
        # cwd = run dir: some agent policies write side files (window_v3/v4 write v3_cuts.json)
        rc = subprocess.call(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
    return out, "ok" if rc == 0 and (out / "final.json").exists() else f"failed (exit {rc}, see {out / 'log.txt'})"


def collect(exp):
    rows = []
    for f in sorted((REPO / "runs" / exp).glob("*/final.json")):
        d = json.loads(f.read_text())
        policy, instance, seed = f.parent.name.split("__")
        d.setdefault("policy", policy)
        d.setdefault("instance", instance)
        d.setdefault("seed", int(seed[1:]))
        rows.append({k: d.get(k) for k in FIELDS})
    dest = REPO / "results" / f"{exp}.csv"
    dest.parent.mkdir(exist_ok=True)
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"collected {len(rows)} runs into {dest.relative_to(REPO)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m agentbnb.runner", description=__doc__.split("\n")[0])
    ap.add_argument("exp", help="experiment name: output goes to runs/EXP/ and results/EXP.csv")
    ap.add_argument("--policies", nargs="+", default=[])
    ap.add_argument("--instances", nargs="+", default=[])
    ap.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 0,3,7 (default 0-9)")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--log-cuts", action="store_true")
    ap.add_argument("--collect", action="store_true", help="skip running; only rebuild the CSV")
    a = ap.parse_args(argv)
    if not a.collect:
        # Interleaved: all policies of one (seed, instance) are queued together, so with many solves in
        # parallel every arm meets the same machine load (memory bandwidth, cache, turbo) at the same time.
        jobs = [(Path(p).resolve(), Path(i).resolve(), s) for s in parse_seeds(a.seeds) for i in a.instances
                for p in a.policies]
        missing = [str(p) for p in {j[1] for j in jobs} if not p.exists()]
        if missing:
            sys.exit(f"missing instances (run experiments/make_instances.sh): {missing}")
        print(f"{len(jobs)} runs, {a.jobs} at a time, {a.time_limit:g} s CPU each "
              f"(about {len(jobs) * a.time_limit / a.jobs / 60:.0f} min)", flush=True)
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(a.jobs) as pool:
            futs = [pool.submit(run_one, a.exp, p, i, s, a.time_limit, a.log_cuts) for p, i, s in jobs]
            for fut in futs:
                out, status = fut.result()
                done += 1
                print(f"[{done}/{len(jobs)} {time.time() - t0:5.0f}s] {out.name}: {status}", flush=True)
    collect(a.exp)


if __name__ == "__main__":
    main()
