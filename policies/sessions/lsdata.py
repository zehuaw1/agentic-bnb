"""Structure extraction for the multi-item capacitated lot-sizing model (generic names).

Detects, from the constraint matrix only:
  flow rows   x_it + s_i,t-1 - s_it = d_it       (s_i,-1 absent)
  setup rows  x_it - M_it y_it <= 0
  capacity    sum_i (st_i y_it + p_i x_it) <= C_t
Returns per item: lists of names x[t], y[t], s[t], demand d[t], bigM[t]; capacity rows.
"""
from pyscipopt import Model


def extract(path):
    m = Model()
    m.hideOutput()
    m.readProblem(path)
    vars_ = {v.name: v for v in m.getVars()}
    vtype = {n: v.vtype() for n, v in vars_.items()}
    obj = {n: v.getObj() for n, v in vars_.items()}
    lb = {n: v.getLbOriginal() for n, v in vars_.items()}
    ub = {n: v.getUbOriginal() for n, v in vars_.items()}
    flows, setups, caps = [], [], []
    for c in m.getConss():
        vals = m.getValsLinear(c)
        lhs, rhs = m.getLhs(c), m.getRhs(c)
        names = list(vals)
        nb = sum(vtype[n] == "BINARY" for n in names)
        if abs(lhs - rhs) < 1e-9 and nb == 0:
            flows.append((vals, rhs))
        elif len(names) <= 2 and nb <= 1 and lhs < -1e19 and abs(rhs) < 1e-12:
            setups.append((vals, rhs))
        else:
            caps.append((vals, lhs, rhs))
    # flow row: x has coef +1 and appears in a setup row; s_out has -1; s_in +1
    xset = {}
    for vals, rhs in setups:
        yb = ([n for n in vals if vtype[n] == "BINARY"] + [None])[0]
        xs = [n for n in vals if vtype[n] != "BINARY"]
        if xs:
            xset[xs[0]] = (yb, -vals[yb] / vals[xs[0]] if yb else 0.0)
        else:
            pass
    ybin_alone = {}
    # build items by chaining flows on inventory variables
    rows = []
    for vals, rhs in flows:
        x = [n for n in vals if n in xset]
        if len(x) != 1:
            return None
        x = x[0]
        sout = [n for n in vals if n != x and vals[n] < 0]
        sin = [n for n in vals if n != x and vals[n] > 0]
        rows.append(dict(x=x, sout=sout[0] if sout else None, sin=sin[0] if sin else None, d=rhs))
    by_sin = {r["sin"]: r for r in rows if r["sin"]}
    starts = [r for r in rows if r["sin"] is None]
    items = []
    for r in starts:
        chain = [r]
        while chain[-1]["sout"] in by_sin:
            chain.append(by_sin[chain[-1]["sout"]])
        items.append(dict(x=[c["x"] for c in chain], y=[xset[c["x"]][0] for c in chain],
                          M=[xset[c["x"]][1] for c in chain], s=[c["sout"] for c in chain],
                          d=[c["d"] for c in chain]))
    return dict(items=items, caps=caps, obj=obj, lb=lb, ub=ub, vtype=vtype)


if __name__ == "__main__":
    import sys
    D = extract(sys.argv[1])
    print(len(D["items"]), [len(it["x"]) for it in D["items"]], len(D["caps"]))
    it = D["items"][0]
    print(it["x"][:3], it["y"][:3], it["s"][:3], it["d"][:10], it["M"][:5])
    print(sum(sum(i["d"]) for i in D["items"]))
