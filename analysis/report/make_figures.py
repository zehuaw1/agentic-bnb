"""Build the report's figures from results/ into results/figures/ (PDF for LaTeX, PNG for slides).

  root_closure.pdf      gap left at the root per instance: SCIP's cuts vs the agent's (l,S) cuts
  implication_hist.pdf  how far each (l,S) cut reaches outside SCIP's root LP, vs at its optimum
  bench_dual.pdf        incremental benchmark: change in final dual bound vs default SCIP, per arm
  absorption.pdf        window cuts iterated on the LP: bound per round, LP-dual vs CG multipliers

Each figure is skipped with a note if its inputs are missing.
Usage: python analysis/report/make_figures.py   (needs the report extra: uv sync --extra report)
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from zstar import zstar  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = RES / "figures"
# Categorical slots in fixed order (validated palette, light mode); text in ink tokens, never series colors.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ARM_NAMES = {"ls_root_only": "+ (l,S) at root", "ls_all_nodes": "+ (l,S) at every node", "window_v4": "+ window cuts",
             "A_final": "Session A final policy", "B_final": "Session B final policy"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(REPO), "(.pdf, .png)")


def fig_root_closure():
    f = RES / "root_closure.csv"
    if not f.exists():
        return print("root_closure: skipped (run analysis/overlap/root_closure.py)")
    rows = list(csv.DictReader(open(f)))
    series = [("scip_default_closed_pct", "SCIP's own cuts"),
              ("scip_nocuts_agent_lS_closed_pct", "Agent (l,S) cuts, SCIP's cuts off"),
              ("scip_default_plus_agent_lS_forced_closed_pct", "SCIP's cuts + all agent cuts forced in")]
    inst = [r["instance"].replace("ls_15_30_", "") for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    def left(r, key):
        zs, _ = zstar(r["instance"], float(r["z_star"]))
        z0 = float(r["lp"])
        return 100 * (zs - float(r[key.replace("_closed_pct", "")])) / (zs - z0)

    for k, (key, lab) in enumerate(series):
        ax.scatter([left(r, key) for r in rows], y + (k - 1) * 0.22, s=36, color=C[k], label=lab, zorder=3,
                   edgecolors="white", linewidths=1.5)
    ax.set_yticks(y, inst)
    ax.invert_yaxis()
    ax.set_xlabel("Gap left at the root (% of the LP-to-z* gap; lower is better)")
    ax.set_ylabel("Instance")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, handletextpad=0.3)
    ax.set_title("The agent's cuts alone nearly match SCIP's; forced in on top, they make the root bound worse",
                 loc="left", fontsize=9.5)
    save(fig, "root_closure")


def fig_implication():
    f = RES / "overlap" / "implication_cuts.csv"
    if not f.exists():
        return print("implication_hist: skipped (run analysis/overlap/implication.py)")
    rows = [r for r in csv.DictReader(open(f)) if r["family"] == "lS"]
    mv = np.array([float(r["max_viol"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    bins = np.linspace(min(0, mv.min()), mv.max(), 45)
    ax.hist(mv, bins=bins, color=C[0], edgecolor="white", linewidth=0.8)
    implied = int((mv <= 1e-6).sum())
    at_opt = sum(float(r["viol_at_opt"]) > 1e-6 for r in rows)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.annotate(f"{implied:,} implied (max violation <= 0)", xy=(0, ax.get_ylim()[1] * 0.92), xytext=(8, 0),
                textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xlabel("Largest violation of the cut anywhere in SCIP's root LP relaxation")
    ax.set_ylabel("(l,S) cuts")
    ax.set_title(f"{100 * (mv > 1e-6).mean():.0f}% of the agent's {len(mv):,} (l,S) cuts are not implied by SCIP's root LP,\n"
                 f"but only {at_opt} are violated at its optimum (by at most {max(float(r['viol_at_opt']) for r in rows):.2f})",
                 loc="left", fontsize=9.5)
    save(fig, "implication_hist")


def fig_bench(name="bench_ls", out="bench_dual"):
    f = RES / f"{name}.csv"
    if not f.exists():
        return print(f"{out}: skipped (needs results/{name}.csv)")
    rows = list(csv.DictReader(open(f)))
    base = {(r["instance"], r["seed"]): float(r["dual"]) for r in rows if r["policy"] == "noop"}
    insts = sorted({r["instance"] for r in rows})
    noise = []
    for i in insts:
        d = [float(r["dual"]) for r in rows if r["policy"] == "noop" and r["instance"] == i]
        noise.append(np.subtract(*np.percentile(d, [75, 25])) if len(d) > 1 else np.nan)
    present = {r["policy"] for r in rows} - {"noop"}
    arms = [a for a in ARM_NAMES if a in present] + sorted(present - set(ARM_NAMES))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    width = 0.8 / max(1, len(arms))
    for k, a in enumerate(arms):
        for j, inst in enumerate(insts):
            d = [float(r["dual"]) - base[(r["instance"], r["seed"])] for r in rows
                 if r["policy"] == a and r["instance"] == inst and (r["instance"], r["seed"]) in base]
            x = j + (k - (len(arms) - 1) / 2) * width
            ax.scatter(np.full(len(d), x) + np.linspace(-width * 0.25, width * 0.25, len(d)), d, s=10, color=C[k + 1],
                       alpha=0.75, linewidths=0, label=ARM_NAMES.get(a, a) if j == 0 else None, zorder=3)
            if d:
                ax.plot([x - width * 0.38, x + width * 0.38], [np.median(d)] * 2, color=INK, linewidth=1.5, zorder=4)
    for j, nz in enumerate(noise):
        if not np.isnan(nz):
            ax.add_patch(plt.Rectangle((j - 0.45, -nz / 2), 0.9, nz, color=GRID, zorder=1, linewidth=0))
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(range(len(insts)), [i.replace("ls_15_30_", "") for i in insts])
    ax.set_xlabel("Instance (gray band: default SCIP's seed-to-seed interquartile range)")
    ax.set_ylabel("Final dual bound minus default SCIP\n(same seed; higher is better)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8, handletextpad=0.2)
    ax.set_title("Replaying the agent's policies: final dual bound vs default SCIP, paired by seed", loc="left", fontsize=9.5)
    save(fig, out)


def fig_absorption():
    files = {Path(f).stem: json.loads(Path(f).read_text()) for f in glob.glob(str(RES / "absorb" / "log*_plain.json"))}
    if not files:
        return print("absorption: skipped (run analysis/absorb/iterate*.py plain)")
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    labels = {"log_plain": "LP-dual multipliers (the agent's rule)", "logcg_plain": "Best multipliers (column generation)"}
    for k, (stem, lab) in enumerate(labels.items()):
        if stem not in files:
            continue
        J = files[stem]
        ys = [J["lp0"]] + [r["bound"] for r in J["rounds"]]
        ax.plot(range(len(ys)), ys, color=C[k], linewidth=2, marker="o", markersize=5, label=lab,
                markeredgecolor="white", markeredgewidth=1.5)
    ls = json.loads((RES / "overlap" / "lp_loop_summary.json").read_text())["z_lS"] if (RES / "overlap" / "lp_loop_summary.json").exists() else None
    if ls:
        ax.axhline(ls, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("(l,S) closure", xy=(0, ls), xytext=(2, -11), textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xticks(range(max(len(J["rounds"]) + 1 for J in files.values())))
    ax.set_xlabel("Round of window cuts (0 = plain LP)")
    ax.set_ylabel("LP bound")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Window cuts iterated on the plain LP relaxation of ls_15_30_s1", loc="left", fontsize=9.5)
    save(fig, "absorption")


if __name__ == "__main__":
    fig_root_closure()
    fig_implication()
    fig_bench()
    fig_bench("bench_sessions", "bench_sessions_dual")
    fig_absorption()
