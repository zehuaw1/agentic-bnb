"""Generator: multi-period multi-commodity production-distribution LP.

Usage: python generators/lp_production_distribution.py P W C K T M SEED OUT.mps
(pilot instance: 6 14 70 22 12 4 1; 12552 rows, 39036 cols)
"""
import sys, numpy as np, scipy.sparse as sp, highspy, json, time

def build(P, W, C, K, T, M, seed, deg_pw=4, deg_wc=3):
    rng = np.random.default_rng(seed)
    # geography
    pp = rng.uniform(0, 1000, (P, 2)); wp = rng.uniform(0, 1000, (W, 2))
    # customers clustered around cities
    centers = rng.uniform(0, 1000, (25, 2))
    cc = centers[rng.integers(0, 25, C)] + rng.normal(0, 60, (C, 2))
    d_pw = np.linalg.norm(pp[:, None] - wp[None], axis=2)
    d_wc = np.linalg.norm(wp[:, None] - cc[None], axis=2)
    pw_arcs = [(p, w) for p in range(P) for w in np.argsort(d_pw[p])[:deg_pw]]
    # make sure every DC has an inbound arc
    have = {w for _, w in pw_arcs}
    for w in range(W):
        if w not in have: pw_arcs.append((int(np.argmin(d_pw[:, w])), w))
    wc_arcs_tmp = None
    wc_arcs = [(w, c) for c in range(C) for w in np.argsort(d_wc[:, c])[:deg_wc]]
    weight = rng.uniform(0.5, 3.0, K).round(2)          # product weight/volume
    value = rng.uniform(5, 40, K).round(1)
    # product families made in subset of plants
    makes = rng.random((P, K)) < 0.55
    for k in range(K):
        if not makes[:, k].any(): makes[rng.integers(P), k] = True
    arcset = set(pw_arcs)
    for w in range(W):
        for k in range(K):
            if not any(makes[p, k] for (p, ww) in arcset if ww == w):
                ps = [p for p in np.argsort(d_pw[:, w]) if makes[p, k]]
                arcset.add((int(ps[0]), w))
    pw_arcs = sorted(arcset)
    # demand: customer x product sparse, seasonal
    active = rng.random((C, K)) < 0.35
    base = rng.gamma(2.0, 20.0, (C, K)).round() * active
    season = 1 + 0.25 * np.sin(2 * np.pi * (np.arange(T) / 12.0) + rng.uniform(0, 6.28, K)[:, None])  # K x T
    dem = np.round(base[:, :, None] * season[None]).astype(float)  # C,K,T
    totdem_kt = dem.sum(0)
    # resources: M machine groups per plant; usage a[p,m,k]
    use = (rng.random((P, M, K)) < 0.4) * rng.choice([0.5, 1, 1.5, 2, 3], (P, M, K))
    use[:, 0, :] = np.maximum(use[:, 0, :], 1.0)  # every product uses assembly
    use *= makes[:, None, :]
    # capacity: total required ~ 0.8x of aggregate demand-share
    share = makes / makes.sum(0, keepdims=True)
    req = np.einsum('pmk,pk,kt->pmt', use, share, totdem_kt)
    capf = rng.uniform(0.85, 1.25, (P, M, 1))
    cap = np.ceil(req.mean(2, keepdims=True) * capf * np.ones((1, 1, T)))
    prodcost = (value[None] * rng.uniform(0.4, 0.7, (P, K))).round(2)
    # raw materials shared across plants
    R = 6
    bom = (rng.random((R, K)) < 0.5) * rng.choice([1, 2, 4], (R, K))
    rawsup = np.ceil((bom @ totdem_kt) * rng.uniform(0.9, 1.05, (R, 1)))
    # DC storage, handling
    dshare = np.zeros(W)
    for w, c in wc_arcs: dshare[w] += (dem[c] * weight[:, None]).sum() / T / deg_wc
    stor = np.ceil(dshare * rng.uniform(0.8, 1.6, W))
    thru = np.ceil(dshare * rng.uniform(1.05, 1.4, W))
    holdc = (0.02 * value).round(3)
    lanecap = {}
    rc_pw = 0.004; rc_wc = 0.011
    pen = (3 * value + 50).round(1)

    cols_lb, cols_ub, cols_c, names = [], [], [], []
    def addvar(n, c, lb=0.0, ub=np.inf):
        names.append(n); cols_c.append(c); cols_lb.append(lb); cols_ub.append(ub); return len(names) - 1
    rows_i, rows_j, rows_v = [], [], []
    rlb, rub, rnames = [], [], []
    def addrow(n, idx, vals, lo, hi):
        r = len(rnames); rnames.append(n); rlb.append(lo); rub.append(hi)
        rows_i.extend([r] * len(idx)); rows_j.extend(idx); rows_v.extend(vals)

    prod = {}; ovt = {}
    for p in range(P):
        for k in range(K):
            if not makes[p, k]: continue
            for t in range(T):
                prod[p, k, t] = addvar(f"mk_p{p:02d}_k{k:03d}_t{t:02d}", prodcost[p, k] * (1 + 0.01 * t))
    for p in range(P):
        for t in range(T):
            ovt[p, t] = addvar(f"ovt_p{p:02d}_t{t:02d}", 35.0 + p % 4, 0.0, 0.12 * cap[p, 0, t])
    pinv = {}
    for p in range(P):
        for k in range(K):
            if makes[p, k]:
                for t in range(T):
                    pinv[p, k, t] = addvar(f"pinv_p{p:02d}_k{k:03d}_t{t:02d}", holdc[k] * 1.2)
    x = {}
    for (p, w) in pw_arcs:
        dist = d_pw[p, w]
        for k in range(K):
            if not makes[p, k]: continue
            for t in range(T):
                x[p, w, k, t] = addvar(f"sh_p{p:02d}_w{w:02d}_k{k:03d}_t{t:02d}", round(10 + rc_pw * dist * weight[k] * 10, 3))
    winv = {}
    for w in range(W):
        for k in range(K):
            for t in range(T):
                winv[w, k, t] = addvar(f"inv_w{w:02d}_k{k:03d}_t{t:02d}", holdc[k])
    y = {}
    for (w, c) in wc_arcs:
        for k in range(K):
            if not active[c, k]: continue
            for t in range(T):
                y[w, c, k, t] = addvar(f"dl_w{w:02d}_c{c:04d}_k{k:03d}_t{t:02d}", round(2 + rc_wc * d_wc[w, c] * weight[k], 3))
    u = {}
    for c in range(C):
        for k in range(K):
            if not active[c, k]: continue
            for t in range(T):
                u[c, k, t] = addvar(f"ls_c{c:04d}_k{k:03d}_t{t:02d}", pen[k])
    # rows
    for p in range(P):
        for m in range(M):
            for t in range(T):
                idx = [prod[p, k, t] for k in range(K) if makes[p, k] and use[p, m, k] > 0]
                vals = [use[p, m, k] for k in range(K) if makes[p, k] and use[p, m, k] > 0]
                if m == 0: idx.append(ovt[p, t]); vals.append(-1.0)
                if idx: addrow(f"cap_p{p:02d}_m{m}_t{t:02d}", idx, vals, -np.inf, cap[p, m, t])
    for r in range(R):
        for t in range(T):
            idx, vals = [], []
            for (p, k, tt), j in prod.items():
                if tt == t and bom[r, k] > 0: idx.append(j); vals.append(float(bom[r, k]))
            addrow(f"raw_r{r}_t{t:02d}", idx, vals, -np.inf, rawsup[r, t])
    out_pw = {}
    for (p, w) in pw_arcs: out_pw.setdefault(p, []).append(w)
    for p in range(P):
        for k in range(K):
            if not makes[p, k]: continue
            for t in range(T):
                idx = [prod[p, k, t], pinv[p, k, t]]; vals = [1.0, -1.0]
                if t > 0: idx.append(pinv[p, k, t - 1]); vals.append(1.0)
                for w in out_pw[p]: idx.append(x[p, w, k, t]); vals.append(-1.0)
                addrow(f"bp_p{p:02d}_k{k:03d}_t{t:02d}", idx, vals, 0.0, 0.0)
    in_w = {}; out_w = {}
    for (p, w) in pw_arcs: in_w.setdefault(w, []).append(p)
    for (w, c) in wc_arcs: out_w.setdefault(w, []).append(c)
    for w in range(W):
        for k in range(K):
            for t in range(T):
                idx = [winv[w, k, t]]; vals = [-1.0]
                if t > 0: idx.append(winv[w, k, t - 1]); vals.append(1.0)
                for p in in_w.get(w, []):
                    if makes[p, k]: idx.append(x[p, w, k, t]); vals.append(1.0)
                for c in out_w.get(w, []):
                    if active[c, k]: idx.append(y[w, c, k, t]); vals.append(-1.0)
                init = 0.0
                addrow(f"bw_w{w:02d}_k{k:03d}_t{t:02d}", idx, vals, -init, -init)
    for c in range(C):
        ws = [w for w in np.argsort(d_wc[:, c])[:deg_wc]]
        for k in range(K):
            if not active[c, k]: continue
            for t in range(T):
                idx = [y[w, c, k, t] for w in ws] + [u[c, k, t]]
                addrow(f"dm_c{c:04d}_k{k:03d}_t{t:02d}", idx, [1.0] * len(idx), dem[c, k, t], dem[c, k, t])
    for w in range(W):
        for t in range(T):
            idx = [winv[w, k, t] for k in range(K)]; vals = [float(weight[k]) for k in range(K)]
            addrow(f"stor_w{w:02d}_t{t:02d}", idx, vals, -np.inf, stor[w])
            idx, vals = [], []
            for c in out_w.get(w, []):
                for k in range(K):
                    if active[c, k]: idx.append(y[w, c, k, t]); vals.append(float(weight[k]))
            addrow(f"thru_w{w:02d}_t{t:02d}", idx, vals, -np.inf, thru[w])
    # lane capacities (truck), plant->DC
    for (p, w) in pw_arcs:
        lc = np.ceil(rng.uniform(0.3, 0.7) * cap[p, 0, 0] * 1.5)
        for t in range(T):
            idx = [x[p, w, k, t] for k in range(K) if makes[p, k]]
            vals = [float(weight[k]) for k in range(K) if makes[p, k]]
            addrow(f"lane_p{p:02d}_w{w:02d}_t{t:02d}", idx, vals, -np.inf, lc)
    # min service level per product per period (aggregate fill rate >= 85%)
    for k in range(K):
        for t in range(T):
            idx = [j for (c, kk, tt), j in u.items() if kk == k and tt == t]
            addrow(f"svc_k{k:03d}_t{t:02d}", idx, [1.0] * len(idx), -np.inf, np.floor(0.15 * totdem_kt[k, t]))
    n = len(names); m = len(rnames)
    A = sp.csc_matrix((rows_v, (rows_i, rows_j)), shape=(m, n))
    lp = highspy.HighsLp()
    lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = np.array(cols_c); lp.col_lower_ = np.array(cols_lb); lp.col_upper_ = np.array(cols_ub)
    lp.row_lower_ = np.array(rlb); lp.row_upper_ = np.array(rub)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    lp.col_names_ = names; lp.row_names_ = rnames
    return lp

if __name__ == "__main__":
    P, W, C, K, T, M, seed = map(int, sys.argv[1:8]); out = sys.argv[8]
    t0 = time.time(); lp = build(P, W, C, K, T, M, seed)
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.passModel(lp); h.writeModel(out)
    print("built", lp.num_row_, lp.num_col_, round(time.time() - t0, 1), "s")
