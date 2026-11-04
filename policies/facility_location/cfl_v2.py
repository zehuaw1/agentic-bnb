"""Written by an LLM agent during the facility-location in-loop pilot (older harness, session policy v2;
run on cfl_60_200_1.6). Result: tied default SCIP over 5 seeds (142-168 vs 152-183 nodes; the root incumbent
was already optimal, so all work was bound proving). Instance path read from AGENTBNB_INSTANCE.

Agent policy v1 (written at pause 1).

Observation: incumbent already optimal at root; all work is bound proving on y.
Cuts (valid for every integer-feasible solution; derived from aggregating rows):
  K:  sum_i y_i >= k_min, k_min = fewest facilities whose largest caps reach total demand D
  C:  capacity cover: if cap(S) < D then sum_{i not in S} y_i >= 1  (greedy separation on LP y*)
  L:  linking x_ij <= y_i (probe only: are they violated in SCIP's LP?)
"""
import os

import highspy
import numpy as np

PATH = os.environ["AGENTBNB_INSTANCE"]


def _data(model, stats):
    if "data" in stats and "xs" in stats["data"]:
        return stats["data"]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.readModel(PATH)
    lp = h.getLp(); names = list(lp.col_names_)
    a = lp.a_matrix_; start, index, value = np.array(a.start_), np.array(a.index_), np.array(a.value_)
    I = sum(1 for s in names if s.startswith("y"))
    cap = np.zeros(I); dem = {}
    for col in range(lp.num_col_):
        for k in range(start[col], start[col + 1]):
            r, v = index[k], value[k]
            if col < I and v < 0:
                cap[col] = -v
            if col >= I and v > 1 + 1e-9:
                dem[(col - I) % (lp.num_col_ - I) // 1] = v
    J = (lp.num_col_ - I) // I
    d = np.array([dem.get(j, 0) for j in range(J)])  # x_ij at column I + i*J + j has coef d_j in cap row
    # fix: recover d_j from first facility's columns
    d = np.zeros(J)
    for j in range(J):
        col = I + j
        for k in range(start[col], start[col + 1]):
            if value[k] != 1:
                d[j] = value[k]
    D = d.sum()
    caps_sorted = np.sort(cap)[::-1]
    k_min = int(np.searchsorted(np.cumsum(caps_sorted), D) + 1)
    tv = {v.name.removeprefix("t_"): v for v in model.getVars(transformed=True)}
    orig = {v.name: v for v in model.getVars(transformed=False)}
    ys = [tv.get(f"y{i}") for i in range(I)]  # None if presolve removed it
    yorig = [orig[f"y{i}"] for i in range(I)]
    stats["data"] = dict(I=I, J=J, cap=cap, d=d, D=D, k_min=k_min, ys=ys, yorig=yorig, tv=tv)
    stats.setdefault("fam", {}); [stats["fam"].setdefault(k, 0) for k in "KCL"]
    xs = {}
    for i in range(I):
        for j in range(J):
            v = tv.get(f"x{i}_{j}")
            if v is not None:
                xs[(i, j)] = v
    stats["data"]["xs"] = xs
    return stats["data"]


def separate(model, stats):
    dd = _data(model, stats)
    ys, cap, D = dd["ys"], dd["cap"], dd["D"]
    y = np.array([model.getSolVal(None, v) for v in dd["yorig"]])
    act = np.array([v is not None for v in ys])
    cuts = []

    def cut(idx, rhs):  # sum_{i in idx} y_i >= rhs, fixed y's moved to the right-hand side
        idx = np.asarray(idx)
        const = y[idx[~act[idx]]].sum()
        return ([(ys[i], 1.0) for i in idx if act[i]], rhs - const, 1e20)

    if y.sum() < dd["k_min"] - 1e-6:
        cuts.append(cut(np.arange(len(ys)), dd["k_min"])); stats["fam"]["K"] += 1
    # cover separation: build S greedily from facilities with largest y (cheap to keep in S), stop before cap(S) >= D;
    # cut says at least one outside S must open: violated if sum_{not S} y < 1
    order = np.argsort(-y)
    capS, S = 0.0, []
    for i in order:
        if capS + cap[i] < D:
            S.append(i); capS += cap[i]
    out = np.setdiff1d(np.arange(len(ys)), S)
    if y[out].sum() < 1 - 1e-6:
        cuts.append(cut(out, 1.0)); stats["fam"]["C"] += 1
    # L: linking cuts x_ij <= y_i (only for active vars), add the most violated up to 200 per round
    viol = []
    for (i, j), xv in dd["xs"].items():
        if act[i]:
            g = model.getSolVal(None, xv) - y[i]
            if g > 1e-4:
                viol.append((g, i, xv))
    viol.sort(key=lambda t: -t[0])
    stats["last_L_violated"] = len(viol)
    for g, i, xv in viol[:200]:
        cuts.append(([(xv, 1.0), (ys[i], -1.0)], -1e20, 0.0)); stats["fam"]["L"] += 1
    return cuts


def branch(model, stats, cands, sols):
    return None


def probe(model, stats):
    dd = _data(model, stats)
    out = dict(k_min=dd["k_min"], D=float(dd["D"]), total_cap=float(dd["cap"].sum()),
               fam_added=dict(stats.get("fam", {})), my_cuts_efficacious=stats["my_cuts"])
    out["sepa_calls"] = stats["my_cut_rounds"]
    out["last_node_L_violated"] = stats.get("last_L_violated")
    if model.getNSols():
        s = model.getBestSol()
        yv = np.array([model.getSolVal(s, v) for v in dd["yorig"]])
        out["n_y_removed_by_presolve"] = int(sum(v is None for v in dd["ys"]))
        open_ = yv > 0.5
        out["incumbent_open"] = int(open_.sum())
        out["incumbent_cap_slack"] = float(dd["cap"][open_].sum() - dd["D"])
    return out
