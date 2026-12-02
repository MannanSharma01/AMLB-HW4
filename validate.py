"""
validate.py - historical (2025) versions of the three tests, run through the
same code path as make_vectors.py. Every fold sees only holdings whose filing
date is on or before its simulated decision date.

    python validate.py

Folds
  Tests 1-2, fold A: decision 2025-11-17 (Q1-Q3 public). Score the listings of
                     Oct-Dec 2025 on who held them at 2025-12-31.
  Tests 1-2, fold B: decision 2025-08-14 (Q1-Q2 public, no listing history at
                     all). Score the listings of Jul-Sep 2025 at 2025-09-30.
  Test 3, folds a/b/c: base quarter Jun / Sep / Mar 2025 (decision 2025-08-14 /
                     2025-11-17 / 2025-05-15); outcome = new positions at
                     Dec / Dec / Sep 2025.
"""
import numpy as np
import pandas as pd

import make_vectors as mv

ALLQ = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
hold_all = pd.read_csv(mv.os.path.join(mv.DATA, "holdings.csv"))
fil_all = pd.read_csv(mv.os.path.join(mv.DATA, "filings.csv"))
mgr = pd.read_csv(mv.os.path.join(mv.DATA, "manager_info.csv"), dtype={"manager_id": str})
comp = pd.read_csv(mv.os.path.join(mv.DATA, "companies.csv"), dtype={"stock_id": str})
ext = mv.read_parquet(mv.os.path.join(mv.HERE, "external.parquet")).set_index("stock_id").loc[comp.stock_id]
MIDS = mgr.manager_id.tolist(); SIDS = comp.stock_id.tolist()
mi = {m: i for i, m in enumerate(MIDS)}; si = {s: j for j, s in enumerate(SIDS)}
LIST = comp.listing_date.fillna("").values; STATUS = comp.status.values


def holdings(q):
    h = hold_all[hold_all.quarter_end == q]
    Y = np.zeros((len(MIDS), len(SIDS)))
    Y[h.manager_id.map(mi).values, h.stock_id.map(si).values] = 1
    return Y


def filed(q):
    v = np.zeros(len(MIDS), bool)
    v[fil_all[fil_all.quarter_end == q].manager_id.map(mi).values] = True
    return v


def build(cutoff, quarters, observable, new_listing):
    """Vectors as make_vectors.py would build them on date `cutoff`."""
    mv.QUARTERS = quarters
    hold = hold_all[hold_all.filing_date <= cutoff]
    fil = fil_all[fil_all.filing_date <= cutoff]
    status = np.where(new_listing, "listing", "established")
    obs_ids = [SIDS[j] for j in np.where(observable)[0]]
    Y = mv.training_matrix(hold, fil, MIDS, obs_ids, status[observable])
    W = np.where(Y > 0, mv.W_POS, 1.0)
    ipo_obs = new_listing[observable].astype(float)
    U, V, a, b, c = mv.fit(Y, W, ipo_obs)
    sic = ext.sic.values.astype(int); foreign = ext.foreign.values.astype(int)
    V_all = np.zeros((len(SIDS), mv.K)); ipo_all = np.zeros(len(SIDS)); c_all = np.zeros(len(SIDS))
    V_all[observable] = V; ipo_all[observable] = ipo_obs; c_all[observable] = c
    cmean = c[ipo_obs == 1].mean() if (ipo_obs == 1).any() else c.mean()
    for j in np.where(~observable)[0]:
        V_all[j] = mv.cold_start(V, sic[observable], foreign[observable], ipo_obs == 1, sic[j], foreign[j])
        ipo_all[j] = 1.0; c_all[j] = cmean
    return mv.layout(U, a, b, V_all, ipo_all, c_all)


def auc(s, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().values
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def tests12(Mv, Sv, listings, Yout, fm):
    S = Mv @ Sv.T
    scored = [j for j in listings if Yout[fm, j].sum() >= 3]
    t1 = np.mean([auc(S[fm, j], Yout[fm, j]) for j in scored])
    f = np.where(fm)[0]; pairs = []
    for x in range(len(scored)):
        for z in range(x + 1, len(scored)):
            A, B = scored[x], scored[z]
            I = f[(Yout[f, A] > 0) & (Yout[f, B] == 0)]; J = f[(Yout[f, B] > 0) & (Yout[f, A] == 0)]
            if len(I) and len(J):
                d = (S[I, A][:, None] + S[J, B][None, :]) - (S[I, B][:, None] + S[J, A][None, :])
                pairs.append(np.where(np.abs(d) < 1e-12, 0.5, d > 0).mean())
    return t1, np.mean(pairs), len(scored)


def test3(Mv, Sv, Ybase, Yout, cands, fm):
    S = Mv @ Sv.T
    new = (Yout == 1) & (Ybase == 0)
    cands = np.array([j for j in cands if new[fm, j].sum() >= 3])
    pop = Ybase.sum(0)[cands]
    g = np.searchsorted(np.quantile(pop, [0.25, 0.5, 0.75]), pop, side="right")
    per = []
    for i in np.where(fm)[0]:
        ok = Ybase[i, cands] == 0; vals = []
        for k in range(4):
            sel = ok & (g == k)
            if sel.sum() >= 3:
                a = auc(S[i, cands[sel]], new[i, cands[sel]])
                if not np.isnan(a):
                    vals.append(a)
        if vals:
            per.append(np.mean(vals))
    return np.mean(per)


def run(verbose=True):
    est = STATUS == "established"
    in25 = STATUS == "ipo_2025H2"
    q3 = in25 & (LIST <= "2025-09-30"); q4 = in25 & (LIST > "2025-09-30")
    out = {}
    # Tests 1-2
    Mv, Sv = build("2025-11-17", ALLQ[:3], est | q3, q3 | q4)
    out["A"] = tests12(Mv, Sv, np.where(q4)[0], holdings(ALLQ[3]), filed(ALLQ[3]))
    Mv, Sv = build("2025-08-14", ALLQ[:2], est, q3)
    out["B"] = tests12(Mv, Sv, np.where(q3)[0], holdings(ALLQ[2]), filed(ALLQ[2]))
    # Test 3
    t3 = []
    for cut, qs, base, outq, obs in [("2025-08-14", ALLQ[:2], ALLQ[1], ALLQ[3], est),
                                     ("2025-11-17", ALLQ[:3], ALLQ[2], ALLQ[3], est | q3),
                                     ("2025-05-15", ALLQ[:1], ALLQ[0], ALLQ[2], est)]:
        Mv, Sv = build(cut, qs, obs, in25)
        fm = filed(outq) & filed(base)
        t3.append(test3(Mv, Sv, holdings(base), holdings(outq), np.where(obs)[0], fm))
    out["T3"] = t3
    if verbose:
        print(f"Test 1  fold A {out['A'][0]:.3f} ({out['A'][2]} listings)  fold B {out['B'][0]:.3f} ({out['B'][2]} listings)")
        print(f"Test 2  fold A {out['A'][1]:.3f}  fold B {out['B'][1]:.3f}")
        print(f"Test 3  folds a/b/c " + " ".join(f"{x:.3f}" for x in t3))
    return out


if __name__ == "__main__":
    run()
