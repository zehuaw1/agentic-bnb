"""Column-width figures for the final report (writeups/final/figures/), two-column layout.

  implication_survival.pdf  share of the agent's (l,S) cuts violated by more than v, over SCIP's whole
                            root LP relaxation and over the parts of it near its optimum
  session_primal.pdf        incumbent value over CPU time: default SCIP vs the two agent sessions

No titles inside the figures: the LaTeX captions carry them.
Usage: python analysis/report/paper_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = REPO / "writeups" / "final" / "figures"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # same fixed categorical order as make_figures.py
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
W = 3.45  # IEEEtran column width in inches

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "font.serif": ["STIXGeneral", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 1.5, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(REPO), "(.pdf, .png)")


def fig_implication():
    rows = [r for r in csv.DictReader(open(RES / "overlap" / "implication_cuts.csv")) if r["family"] == "lS"]
    n = len(rows)
    series = [("max_viol", "anywhere in the root LP relaxation"),
              ("face_viol_100", "within cost +100 of its optimum"),
              ("face_viol_10", "within cost +10"),
              ("face_viol_0", "on the optimal face")]
    v = np.logspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(W, 1.95))
    for k, (key, label) in enumerate(series):
        x = np.array([float(r[key]) for r in rows])
        share = [(x > t).mean() * 100 for t in v]
        ax.plot(v, share, color=C[k], label=label)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Violation $v$ (demand units)")
    ax.set_ylabel(f"% of {n:,} cuts violated by $> v$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, fontsize=6.5, handlelength=1.6,
              columnspacing=1.0)
    save(fig, "implication_survival")


def fig_sessions():
    runs = [("Default SCIP", RES / "sessions/default_s0/final.json"),
            ("Session A", RES / "sessions/A/final.json"),
            ("Session B", RES / "sessions/B/final.json")]
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for k, (label, f) in enumerate(runs):
        if not f.exists():
            print("session_primal: missing", f)
            continue
        d = json.load(open(f))
        inc = [(t, z) for t, z in d["incumbents"]]
        t = [p[0] for p in inc] + [60.0]
        z = [p[1] for p in inc] + [inc[-1][1]]
        ax.step(t, z, where="post", color=C[k], label=f"{label} (ends {z[-1]:,.0f})")
    for p in (15, 30, 45):
        ax.axvline(p, color=INK2, lw=0.6, ls=(0, (2, 2)))
    for p in (15, 30, 45):
        ax.text(p, 1.01, f"pause", transform=ax.get_xaxis_transform(), color=INK2, fontsize=6, ha="center",
                va="bottom")
    ax.set_xlim(0, 61)
    ax.set_ylim(123_900, 125_700)
    ax.set_xlabel("Solving time (CPU s)")
    ax.set_ylabel("Best solution (cost)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.6, borderaxespad=0.2)
    save(fig, "session_primal")


if __name__ == "__main__":
    fig_implication()
    fig_sessions()
