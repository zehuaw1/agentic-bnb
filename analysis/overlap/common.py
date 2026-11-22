"""Shared: instance structure, exact (l,S) separation, logged window cuts. Cuts are in ORIGINAL
column names: (dict name->coef, rhs) meaning sum coef*var >= rhs.

Common options (stripped from sys.argv before the importing script reads its own arguments):
  --instance PATH     lot-sizing instance (default: $AGENTBNB_INSTANCE); the pilot used ls_15_30_s1.mps
  --out DIR           where JSON outputs are written/read (default: <repo>/runs/overlap)
  --window-logs GLOB  logged window-cut files (v3_cuts.json written by window_v3/v4 runs;
                      default: <repo>/results/overlap/window_cut_logs/*.json)
Run order: lp_loop.py -> scip_root.py default_noaggr -> implication.py; sanity.py after lp_loop.py.
"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--instance", default=os.environ.get("AGENTBNB_INSTANCE"))
_ap.add_argument("--out", default=os.path.join(REPO, "runs", "overlap"))
_ap.add_argument("--window-logs", default=os.path.join(REPO, "results", "overlap", "window_cut_logs", "*.json"))
_args, _rest = _ap.parse_known_args(sys.argv[1:]); sys.argv = sys.argv[:1] + _rest
if not _args.instance: sys.exit("need --instance PATH or AGENTBNB_INSTANCE")
MPS = os.path.abspath(_args.instance); os.environ["AGENTBNB_INSTANCE"] = MPS
OUT = os.path.abspath(_args.out); os.makedirs(OUT, exist_ok=True); WINDOW_LOGS = _args.window_logs
sys.path.insert(0, os.path.join(REPO, "policies", "lot_sizing"))
import lsp_struct
P = lsp_struct.parse(MPS)
N, T = P["N"], P["T"]; D = np.array(P["d"])
CUM = np.concatenate([np.zeros((N, 1)), D.cumsum(1)], 1)
X, Y, S = P["x"], P["y"], P["s"]

def zstar():
    """Proven bounds on the optimum of this instance from results/optima.json (experiments/solve_optima.py):
    (best primal, best dual). None if the instance has not been solved there. The pilots used the best
    solution then known, 123,903 on ls_15_30_s1, as a stand-in for z*."""
    f = os.path.join(REPO, "results", "optima.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f)).get(os.path.splitext(os.path.basename(MPS))[0])
    return (r["primal"], r["dual"]) if r else None

def sep_lS(val, tol=1e-6):
    """Exact separation (as policy_v2) but returning, for every (i,l), the most violated k; no cap.
    val: dict name->value. Returns list of (viol, cut)."""
    xv = np.array([[val[X(i, t)] for t in range(T)] for i in range(N)])
    yv = np.array([[val[Y(i, t)] for t in range(T)] for i in range(N)])
    sv = np.array([[val[S(i, t)] for t in range(T)] for i in range(N)])
    out = []
    for i in range(N):
        for l in range(T):
            Dtl = CUM[i, l + 1] - CUM[i, :l + 1]
            term = np.minimum(xv[i, :l + 1], Dtl * yv[i, :l + 1])
            suffix = np.cumsum(term[::-1])[::-1]
            sprev = np.concatenate([[0.0], sv[i, :l]])
            viol = Dtl - (sprev + suffix)
            k = int(np.argmax(viol))
            if Dtl[k] > 0 and viol[k] > tol:
                co = {}
                if k > 0: co[S(i, k - 1)] = 1.0
                for t in range(k, l + 1):
                    dtl = CUM[i, l + 1] - CUM[i, t]
                    if xv[i, t] < dtl * yv[i, t]: co[X(i, t)] = 1.0
                    elif dtl > 0: co[Y(i, t)] = dtl
                out.append((viol[k], (co, CUM[i, l + 1] - CUM[i, k], ("lS", i, k, l))))
    return out

def window_cuts():
    """All window cuts logged by the agent runs (A3 = window_v3, A4 = window_v4), same formula as window_v3/v4.
    The default logs were made on ls_15_30_s1 and their right-hand sides are only valid for that instance,
    so on any other instance this returns no cuts unless --window-logs is given."""
    cuts = []
    if WINDOW_LOGS == _ap.get_default("window_logs") and os.path.splitext(os.path.basename(MPS))[0] != "ls_15_30_s1":
        return cuts
    for f in sorted(glob.glob(WINDOW_LOGS)):
        for e in json.load(open(f))["log"]:
            k, l, pi, rho, z = e["k"], e["l"], e["pi"], e["rho"], e["z"]
            co = {}
            for i in range(N):
                for t in range(k, l + 1):
                    co[Y(i, t)] = co.get(Y(i, t), 0) + P["sc"][i]; co[S(i, t)] = co.get(S(i, t), 0) + P["hc"][i]
                if pi: co[S(i, k - 1)] = co.get(S(i, k - 1), 0) + pi[i]
                if rho: co[S(i, l)] = co.get(S(i, l), 0) - rho[i]
            cuts.append((co, z - 1e-6 * abs(z) - 1e-4, ("win", os.path.splitext(os.path.basename(f))[0], k, l)))
    return cuts

def act(cut, val):
    co, rhs, _ = cut
    return sum(a * val[n] for n, a in co.items()) - rhs
