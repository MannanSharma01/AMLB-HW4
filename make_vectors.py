"""
make_vectors.py - AMLB HW4 "Who Should Be in the Room"
Mannan Sharma (U20230035)

Builds one shared 16-dimensional embedding space for the 197 stocks and the
200 investors and writes stocks.csv and managers.csv.

Run from the folder that holds data/ and external.parquet:
    python make_vectors.py

Inputs : data/holdings.csv, data/filings.csv, data/manager_info.csv,
         data/companies.csv, external.parquet (SIC code and foreign-issuer flag
         per stock, taken from dated SEC EDGAR filings; see fetch_external.py)
Output : stocks.csv, managers.csv (header stock_id/manager_id,d1,...,d16)
Needs  : numpy, pandas (pyarrow for pd.read_parquet; a small built-in reader
         is used if no parquet engine is installed). Fully deterministic.

Method in one paragraph
-----------------------
A weighted logistic matrix factorisation of the investor x stock holdings
matrix (the bipartite holdings graph as an adjacency matrix):
    logit P(i holds j) = u_i . v_j + a_i * ipo_j + b_i * (1 - ipo_j) + c_j
with 11 latent dimensions, an investor intercept for recent listings (a_i,
"appetite for new issues"), an investor intercept for established stocks
(b_i) and a stock intercept (c_j, popularity). The 44 stocks that list in
2026 have no holdings, so their latent vector is a SIC-similarity weighted
average of the latent vectors of stocks we can already observe (mostly the
2025 listings), shrunk towards zero. The terms are then laid out in 16
coordinates, with two padding coordinates that give every investor vector
the same length and every stock vector the same length, so the cosine the
bank computes is exactly the model score divided by a constant.
"""
import os
import struct

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CUTOFF = "2026-03-02"            # only holdings public by this date are used
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]

# hyperparameters (chosen on the 2025 historical tests, see design.md)
K = 11            # latent dimensions; 11 + 3 intercept terms + 2 padding = 16
LAM = 12.0        # L2 penalty on latent vectors
LAM_A = 10.0      # L2 penalty pulling a_i towards its mean
W_POS = 3.0       # weight on observed positions in the loss
DECAY = 0.6       # weight of a position seen one quarter earlier (0.6^2 two quarters, ...)
ITERS = 600
LR = 0.05
SEED = 0
W_EST = 0.2       # cold start: weight of established stocks relative to listings
W_FOREIGN = 1.0   # cold start: bonus similarity when both issuers are foreign
LAM0 = 0.5        # cold start: shrinkage towards the generic new-listing vector


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def read_parquet(path):
    try:
        return pd.read_parquet(path)
    except ImportError:
        return _read_parquet_plain(path)


def _read_parquet_plain(path):
    """Fallback reader for a single-row-group, PLAIN, uncompressed parquet file."""
    b = open(path, "rb").read()
    pos = [0]

    def byte():
        v = b[pos[0]]; pos[0] += 1; return v

    def varint():
        s = r = 0
        while True:
            x = byte(); r |= (x & 0x7F) << s; s += 7
            if not x & 0x80:
                return r

    def zz():
        v = varint(); return (v >> 1) ^ -(v & 1)

    def val(t):
        if t in (1, 2):
            return t == 1
        if t == 3:
            return byte()
        if t in (4, 5, 6):
            return zz()
        if t == 7:
            v = struct.unpack("<d", b[pos[0]:pos[0] + 8])[0]; pos[0] += 8; return v
        if t == 8:
            n = varint(); v = b[pos[0]:pos[0] + n]; pos[0] += n; return v
        if t in (9, 10):
            h = byte(); n, et = h >> 4, h & 15
            if n == 15:
                n = varint()
            return [val(et) for _ in range(n)]
        if t == 12:
            return struc()
        raise ValueError("unsupported thrift type")

    def struc():
        d, last = {}, 0
        while True:
            h = byte()
            if h == 0:
                return d
            fid = last + (h >> 4) if h >> 4 else zz()
            d[fid] = val(h & 15); last = fid

    n = struct.unpack("<i", b[-8:-4])[0]
    pos[0] = len(b) - 8 - n
    fm = struc()
    nrows, out = fm[3], {}
    for el, cc in zip(fm[2][1:], fm[4][0][1]):
        md = cc[3]; pos[0] = md[9]; ph = struc(); data = b[pos[0]:pos[0] + ph[2]]
        if md[1] == 2:
            col = list(struct.unpack(f"<{nrows}q", data))
        elif md[1] == 5:
            col = list(struct.unpack(f"<{nrows}d", data))
        else:
            col, q = [], 0
            for _ in range(nrows):
                L = struct.unpack("<i", data[q:q + 4])[0]
                col.append(data[q + 4:q + 4 + L].decode("utf-8")); q += 4 + L
        out[el[4].decode()] = col
    return pd.DataFrame(out)


def load():
    hold = pd.read_csv(os.path.join(DATA, "holdings.csv"))
    fil = pd.read_csv(os.path.join(DATA, "filings.csv"))
    mgr = pd.read_csv(os.path.join(DATA, "manager_info.csv"), dtype={"manager_id": str})
    comp = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype={"stock_id": str})
    ext = read_parquet(os.path.join(HERE, "external.parquet"))
    hold = hold[hold.filing_date <= CUTOFF]
    fil = fil[fil.filing_date <= CUTOFF]
    ext = ext.set_index("stock_id").loc[comp.stock_id]
    return hold, fil, mgr, comp, ext


def training_matrix(hold, fil, mids, sids, status):
    """Target matrix over investors x observable stocks.
    Latest quarter each investor filed for = 1; a position seen only in an
    earlier quarter keeps DECAY^(quarters back). For a 2025 listing, any
    position since it listed counts as 1 (these are its first holders)."""
    mi = {m: i for i, m in enumerate(mids)}
    si = {s: j for j, s in enumerate(sids)}
    nm, ns = len(mids), len(sids)

    def mat(q):
        h = hold[hold.quarter_end == q]
        Y = np.zeros((nm, ns))
        Y[h.manager_id.map(mi).values, h.stock_id.map(si).values] = 1.0
        return Y

    def filed(q):
        v = np.zeros(nm, bool)
        v[fil[fil.quarter_end == q].manager_id.map(mi).values] = True
        return v

    Y = np.zeros((nm, ns)); got = np.zeros(nm, bool)
    for q in reversed(QUARTERS):
        f = filed(q) & ~got
        Y[f] = mat(q)[f]; got |= filed(q)
    for back, q in enumerate(reversed(QUARTERS[:-1])):
        Y = np.maximum(Y, DECAY ** (back + 1) * mat(q))
    new = status != "established"
    for q in QUARTERS:
        Y[:, new] = np.maximum(Y[:, new], mat(q)[:, new])
    return Y


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def fit(Y, W, ipo):
    """Weighted logistic matrix factorisation, full-batch Adam."""
    rng = np.random.RandomState(SEED)
    n, m = Y.shape
    U = 0.1 * rng.randn(n, K); V = 0.1 * rng.randn(m, K)
    a = np.zeros(n); b = np.zeros(n); c = np.zeros(m)
    P = [U, V, a, b, c]
    m1 = [np.zeros_like(p) for p in P]; m2 = [np.zeros_like(p) for p in P]
    for t in range(1, ITERS + 1):
        Z = U @ V.T + np.outer(a, ipo) + np.outer(b, 1 - ipo) + c[None, :]
        G = W * (1.0 / (1.0 + np.exp(-Z)) - Y)
        grads = [G @ V + LAM * U, G.T @ U + LAM * V,
                 G @ ipo + LAM_A * (a - a.mean()), G @ (1 - ipo), G.sum(0)]
        for k, g in enumerate(grads):
            m1[k] = 0.9 * m1[k] + 0.1 * g
            m2[k] = 0.999 * m2[k] + 0.001 * g * g
            P[k] -= LR * (m1[k] / (1 - 0.9 ** t)) / (np.sqrt(m2[k] / (1 - 0.999 ** t)) + 1e-8)
    return U, V, a, b, c


def sic_similarity(x, y):
    x, y = f"{int(x):04d}", f"{int(y):04d}"
    if x == y:
        return 1.0
    if x[:3] == y[:3]:
        return 0.6
    if x[:2] == y[:2]:
        return 0.35
    return 0.0


def cold_start(V, known_sic, known_foreign, known_new, sic, foreign):
    """Latent vector for a stock with no holdings: SIC-weighted average of the
    latent vectors of observable stocks, recent listings weighted 1 and
    established stocks W_EST, shrunk towards 0 by LAM0."""
    s = np.array([sic_similarity(sic, k) for k in known_sic])
    s = s + W_FOREIGN * ((known_foreign == 1) & (foreign == 1))
    w = np.where(known_new, 1.0, W_EST) * s
    return (w[:, None] * V).sum(0) / (w.sum() + LAM0)


def layout(U, a, b, V, ipo, c):
    """16 coordinates: cos(m_i, s_j) = (u.v + a*ipo + b*(1-ipo) + c) / (Rm*Rs)."""
    Mi = np.column_stack([U, a, b, np.ones(len(U))])
    Sj = np.column_stack([V, ipo, 1 - ipo, c])
    Rm = 1.05 * np.linalg.norm(Mi, axis=1).max()
    Rs = 1.05 * np.linalg.norm(Sj, axis=1).max()
    Mv = np.column_stack([Mi, np.sqrt(Rm ** 2 - (Mi ** 2).sum(1)), np.zeros(len(Mi))])
    Sv = np.column_stack([Sj, np.zeros(len(Sj)), np.sqrt(Rs ** 2 - (Sj ** 2).sum(1))])
    return Mv / Rm, Sv / Rs


def main():
    hold, fil, mgr, comp, ext = load()
    mids = mgr.manager_id.tolist()
    status = comp.status.values
    obs = status != "ipo_2026"                      # stocks with holdings history
    obs_ids = comp.stock_id[obs].tolist()

    Y = training_matrix(hold, fil, mids, obs_ids, status[obs])
    W = np.where(Y > 0, W_POS, 1.0)
    ipo_obs = (status[obs] != "established").astype(float)
    U, V, a, b, c = fit(Y, W, ipo_obs)

    sic = ext.sic.values.astype(int); foreign = ext.foreign.values.astype(int)
    new_idx = np.where(~obs)[0]
    Vnew = np.array([cold_start(V, sic[obs], foreign[obs], ipo_obs == 1, sic[j], foreign[j])
                     for j in new_idx])

    V_all = np.zeros((len(comp), K)); ipo_all = np.zeros(len(comp)); c_all = np.zeros(len(comp))
    V_all[obs] = V; ipo_all[obs] = ipo_obs; c_all[obs] = c
    V_all[~obs] = Vnew; ipo_all[~obs] = 1.0; c_all[~obs] = c[ipo_obs == 1].mean()

    Mv, Sv = layout(U, a, b, V_all, ipo_all, c_all)
    cols = [f"d{j}" for j in range(1, 17)]
    sdf = pd.DataFrame(Sv, columns=cols); sdf.insert(0, "stock_id", comp.stock_id.values)
    mdf = pd.DataFrame(Mv, columns=cols); mdf.insert(0, "manager_id", mids)
    sdf.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10f", encoding="utf-8")
    mdf.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10f", encoding="utf-8")
    print(f"wrote stocks.csv ({len(sdf)} rows) and managers.csv ({len(mdf)} rows), 16 dimensions")


if __name__ == "__main__":
    main()
