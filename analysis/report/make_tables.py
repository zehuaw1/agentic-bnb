"""Build every table in the final report from results/, as Markdown and LaTeX, into results/tables/.

Tables (each skipped with a note if its inputs are missing):
  root_closure     gap closed at the root by each kind of cut, per instance        results/root_closure.csv
  implication      are the agent's cuts implied by SCIP's root LP; near-optimal faces results/overlap/implication.json
  certification    validity certificates per cut family                          results/certification_*.json
  bench_ls         incremental benchmark on lot sizing, paired with default SCIP   results/bench_ls.csv
  bench_ls_inst    the same, per instance
  bench_cfl        facility location: time to optimality and nodes               results/bench_cfl.csv
  overhead         hook CPU and node throughput per arm                           results/bench_ls.csv
  absorption       window cuts iterated to a fixed point                         results/absorb/*.json

Usage: python analysis/report/make_tables.py [--bench bench_ls] [--bench-cfl bench_cfl]
"""
import argparse
import csv
import glob
import json
import statistics as st
from pathlib import Path

import numpy as np

from zstar import zstar

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "tables"
ARMS = ["noop", "ls_root_only", "ls_all_nodes", "window_v4"]
ARM_NAMES = {"noop": "Default SCIP", "ls_root_only": "+ (l,S) at root", "ls_all_nodes": "+ (l,S) at every node",
             "window_v4": "+ window cuts", "cfl_v2": "+ agent cuts (cfl_v2)", "A_final": "Session A final policy",
             "B_final": "Session B final policy", "heur_refit": "+ refit heuristic (example)"}


def write(name, header, rows, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if note:
        md += ["", note]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")
    tex = [r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", r"\toprule",
           " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print(f"--- {name}\n" + "\n".join(md))


def skip(name, why):
    print(f"--- {name}: skipped ({why})")


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


def boot_ci(x, n=2000, seed=0):
    """95% bootstrap interval of the median."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    med = np.median(rng.choice(x, (n, len(x))), axis=1)
    return tuple(np.percentile(med, [2.5, 97.5]))


def t_root_closure():
    f = RES / "root_closure.csv"
    if not f.exists():
        return skip("root_closure", "run analysis/overlap/root_closure.py")
    rows = list(csv.DictReader(open(f)))
    body, srcs = [], set()
    for r in rows:
        zs, src = zstar(r["instance"], float(r["z_star"]))
        srcs.add(src)
        z0 = float(r["lp"])
        g = lambda k: 100 * (zs - float(r[k])) / (zs - z0)
        body.append([r["instance"], fmt(z0, 0), fmt(zs, 0), fmt(g("scip_default"), 2), fmt(g("scip_nocuts_agent_lS"), 2),
                     fmt(g("lp_agent_lS"), 2), fmt(g("scip_default_plus_agent_lS_forced"), 2),
                     fmt(float(r["agent_recovers_pct_of_scip"]), 1)])
    srcs = sorted(srcs)
    write("root_closure",
          ["Instance", "z_LP", "z*", "SCIP cuts: gap left %", "Agent (l,S), SCIP cuts off: gap left %",
           "Agent (l,S) on plain LP: gap left %", "SCIP + agent forced: gap left %", "Agent recovers % of SCIP"],
          body, f"Gap left = 100 x (z* - bound) / (z* - z_LP) at the root, seed 0, 1 thread. z* source: {', '.join(srcs)}.")


def t_implication():
    f = RES / "overlap" / "implication.json"
    if not f.exists():
        return skip("implication", "run analysis/overlap/implication.py")
    J = json.loads(f.read_text())
    names = {"lS": "(l,S)", "win_logged": "Window (agent runs)", "win_fresh": "Window (fresh)"}
    deltas = sorted({float(k.split("_")[-1]) for fam in names if fam in J for k in J[fam] if k.startswith("violated_on_face")})
    body = []
    for fam, nm in names.items():
        if fam not in J:
            continue
        s = J[fam]
        q = s.get("max_viol_quantiles_0_50_90_99_100") or s.get("q")
        row = [nm, s["n"], f"{s.get('not_implied', s.get('notimpl'))} ({s.get('not_implied_pct', round(100 * s.get('notimpl', 0) / s['n'], 1))}%)",
               fmt(q[1], 1), fmt(q[4], 1),
               f"{s.get('violated_at_R_optimum', '-')} (max {fmt(max(0.0, s.get('max_viol_at_R_optimum', 0.0)), 2)})"]
        row += [f"{s.get(f'violated_on_face_delta_{d:g}', '-')} (max {fmt(max(0.0, s.get(f'max_viol_on_face_delta_{d:g}', 0.0)), 2)})"
                for d in deltas]
        body.append(row)
    write("implication", ["Cut family", "Cuts", "Not implied by SCIP's root LP", "Median max violation",
                          "Largest max violation", "Violated at SCIP's LP optimum"]
          + [("Violated on the optimal face" if d == 0 else f"Violated within {d:g} of the optimum") for d in deltas], body,
          f"Instance ls_15_30_s1. Violations are in units of the cut's right-hand side (demand units for (l,S), cost for "
          f"window cuts). 'Within d of the optimum': points of SCIP's root LP whose cost is at most its optimum + d. "
          f"SCIP's final root LP bound {fmt(J.get('z_R', J.get('z_rootlp')), 2)}; + all (l,S) to convergence "
          f"{fmt(J.get('z_both'), 2)}; + all window cuts {fmt(J.get('z_both_win'), 2)}.")


def t_certification():
    files = sorted(RES.glob("certification_*.json"))
    if not files:
        return skip("certification", "run analysis/certify/certify_cuts.py")
    body = []
    for f in files:
        J = json.loads(f.read_text())
        inst = J["instance"]
        for fam, r in J.get("single_item", {}).items():
            body.append([inst, fam, "single-item MIP (all cuts)", r["n"], r["proved"], r["refuted"],
                         r["undecided"] + r.get("within_noise", 0), fmt(r["max_ub"], 6)])
        w = J.get("window_resolve")
        if w:
            body.append([inst, "window_logged", "subproblem re-solve", w["n"], w["certified"], 0, w["n"] - w["certified"], fmt(-w["min_margin"], 3)])
        for fam, r in J.get("full_model_sample", {}).get("families", {}).items():
            body.append([inst, fam, f"full-model MIP (sample, {J['full_model_sample']['time_limit']:g} s)", r["n"], r["proved"], r["refuted"], r["undecided"], fmt(r["max_ub"], 3)])
        for fam, r in J.get("known_solutions", {}).get("families", {}).items():
            body.append([inst, fam, f"known solutions ({r['n_solutions']})", r["n_cuts"], "-", r["cuts_cutting_off_a_solution"], "-", fmt(-r["min_slack"], 3)])
    write("certification", ["Instance", "Cuts", "Method", "Checked", "Proved valid", "Refuted", "Undecided", "Max violation bound"],
          body, "Proved valid: SCIP (feasibility tolerance 1e-9) proved max violation <= 1e-6. Refuted: a feasible point "
          "violates the cut by more than 1e-5 x max(1, |rhs|). Undecided includes violations below that (numerical noise). "
          "Known solutions: cuts that cut off a known feasible solution (an objective-preservation check, not a proof).")


def load_bench(name):
    f = RES / f"{name}.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    for r in rows:
        for k in ("primal", "dual", "gap", "nodes", "lp_iters", "solve_time", "hook_cpu_total_s", "my_cuts",
                  "primal_dual_integral", "heur_accepted"):
            r[k] = float(r[k]) if r.get(k) not in ("", "None", None) else np.nan
        r["seed"] = int(r["seed"])
    return rows


def paired(rows, arm, key):
    base = {(r["instance"], r["seed"]): r[key] for r in rows if r["policy"] == "noop"}
    return [r[key] - base[(r["instance"], r["seed"])] for r in rows if r["policy"] == arm and (r["instance"], r["seed"]) in base]


def t_bench(name):
    rows = load_bench(name)
    if rows is None:
        return skip(name, f"needs results/{name}.csv (experiments/run_benchmark.sh or the Engaging sessions job)")
    present = sorted({r["policy"] for r in rows})
    arms = [a for a in ARMS if a in present] + [a for a in present if a not in ARMS]
    has_pdi = not all(np.isnan(r["primal_dual_integral"]) for r in rows)
    n_inst = len({r["instance"] for r in rows})
    n_seed = len({r["seed"] for r in rows})
    # noise floor: default SCIP's spread across seeds, per instance
    noise = []
    for inst in sorted({r["instance"] for r in rows}):
        d = [r["dual"] for r in rows if r["policy"] == "noop" and r["instance"] == inst]
        if len(d) > 1:
            noise.append(np.subtract(*np.percentile(d, [75, 25])))
    body = []
    for a in arms:
        R = [r for r in rows if r["policy"] == a]
        row = [ARM_NAMES.get(a, a), len(R), fmt(100 * np.median([r["gap"] for r in R]), 3)]
        if a == "noop":
            row += ["-", "-", "-", "-"]
        else:
            dd = paired(rows, a, "dual")
            dg = [100 * x for x in paired(rows, a, "gap")]
            lo, hi = boot_ci(dd)
            row += [f"{fmt(np.median(dd), 1)} [{fmt(lo, 1)}, {fmt(hi, 1)}]", f"{sum(x > 0 for x in dd)}/{len(dd)}",
                    fmt(np.median(dg), 3), f"{sum(x < 0 for x in dg)}/{len(dg)}"]
        if has_pdi:
            if a == "noop":
                row += ["-", "-"]
            else:
                dp = paired(rows, a, "primal")
                di = paired(rows, a, "primal_dual_integral")
                row += [fmt(np.median(dp), 1), fmt(np.median(di), 1)]
        row += [fmt(np.median([r["nodes"] for r in R]), 0), fmt(np.median([100 * r["hook_cpu_total_s"] / r["solve_time"] for r in R]), 1)]
        body.append(row)
    write(name, ["Arm", "Runs", "Median final gap %", "Dual bound vs default: median [95% CI]",
                 "Dual bound higher", "Gap vs default: median (pp)", "Gap smaller"]
          + (["Primal bound vs default: median (lower is better)", "Primal-dual integral vs default: median"] if has_pdi else [])
          + ["Median nodes", "Hook CPU % of budget"],
          body, f"Lot sizing, {n_inst} instances x {n_seed} seeds, {rows[0]['time_limit']} s CPU each, paired by instance and seed. "
                f"Noise floor: default SCIP's interquartile range of the final dual bound across seeds, median over instances = "
                f"{fmt(float(np.median(noise)) if noise else np.nan, 1)}.")
    body = []
    for inst in sorted({r["instance"] for r in rows}):
        for a in arms:
            R = [r for r in rows if r["policy"] == a and r["instance"] == inst]
            dd = paired([r for r in rows if r["instance"] == inst], a, "dual") if a != "noop" else []
            body.append([inst, ARM_NAMES.get(a, a), fmt(np.median([r["dual"] for r in R]), 1),
                         fmt(np.median(dd), 1) if dd else "-", fmt(100 * np.median([r["gap"] for r in R]), 3),
                         fmt(np.median([r["nodes"] for r in R]), 0)])
    write(f"{name}_inst", ["Instance", "Arm", "Median dual bound", "Median paired change", "Median gap %", "Median nodes"], body)
    # overhead
    body = []
    base_nodes = {(r["instance"], r["seed"]): r["nodes"] for r in rows if r["policy"] == "noop"}
    for a in arms:
        R = [r for r in rows if r["policy"] == a]
        thr = [r["nodes"] / base_nodes[(r["instance"], r["seed"])] for r in R if base_nodes.get((r["instance"], r["seed"]))]
        body.append([ARM_NAMES.get(a, a), fmt(np.median([r["hook_cpu_total_s"] for r in R]), 2),
                     fmt(np.median([100 * r["hook_cpu_total_s"] / r["solve_time"] for r in R]), 1),
                     fmt(100 * (np.median(thr) - 1), 1) if a != "noop" else "-", fmt(np.median([r["my_cuts"] for r in R]), 0)])
    write("overhead" if name == "bench_ls" else f"overhead_{name}", ["Arm", "Hook CPU s (median)", "Hook CPU % of budget", "Nodes vs default %", "Agent cuts added (median)"], body,
          "Hook CPU is inside SCIP's CPU budget. LLM time per pause is separate and not in this table (docs/OVERHEAD.md).")


def t_cfl(name):
    rows = load_bench(name)
    if rows is None:
        return skip("bench_cfl", f"run experiments/run_benchmark.sh (needs results/{name}.csv)")
    body = []
    for inst in sorted({r["instance"] for r in rows}):
        for a in ("noop", "cfl_v2"):
            R = [r for r in rows if r["policy"] == a and r["instance"] == inst]
            if not R:
                continue
            opt = sum(r["status"] == "optimal" for r in R)
            dt = paired([r for r in rows if r["instance"] == inst], a, "solve_time") if a != "noop" else []
            body.append([inst, ARM_NAMES.get(a, a), f"{opt}/{len(R)}", fmt(st.median(r["solve_time"] for r in R), 2),
                         fmt(np.median(dt), 2) if dt else "-", fmt(st.median(r["nodes"] for r in R), 0),
                         fmt(np.median([r["hook_cpu_total_s"] for r in R]), 2)])
    write("bench_cfl", ["Instance", "Arm", "Solved to optimality", "Median CPU s", "Median paired change (s)", "Median nodes", "Hook CPU s"], body)


def t_absorption():
    files = sorted(glob.glob(str(RES / "absorb" / "*.json")))
    if not files:
        return skip("absorption", "run analysis/absorb/iterate*.py")
    body = []
    for f in files:
        J = json.loads(Path(f).read_text())
        method = "CG multipliers" if Path(f).stem.startswith("logcg") else "LP-dual multipliers"
        start = J.get("ls_bound", J["lp0"])
        for r in J["rounds"]:
            conv = [w.get("converged") for w in r["windows"] if "converged" in w]
            box = [w.get("box_active") for w in r["windows"] if "box_active" in w]
            body.append([f"{method}, start {J['mode']}", r["r"], fmt(start, 1), fmt(r["bound"], 1), fmt(r["inc"], 1), r["ncuts"],
                         fmt(r["tot_viol"], 1), f"{sum(conv)}/{len(conv)}" if conv else "-", f"{sum(box)}/{len(box)}" if box else "-"])
    write("absorption", ["Run", "Round", "Start bound", "Bound after round", "Increase", "Cuts", "Total violation",
                         "CG converged", "Multiplier box active"], body,
          "Window cuts on the LP relaxation, iterated: each round adds the window cuts violated at the current LP point.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="bench_ls")
    ap.add_argument("--bench-cfl", default="bench_cfl")
    ap.add_argument("--bench-sessions", default="bench_sessions")
    a = ap.parse_args()
    t_root_closure()
    t_implication()
    t_certification()
    t_bench(a.bench)
    t_bench(a.bench_sessions)
    t_cfl(a.bench_cfl)
    t_absorption()


if __name__ == "__main__":
    main()
