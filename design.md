Mannan Sharma (U20230035)

# HW4 design: one space for investors and stocks

## 1. Data and cutoffs

I treat 13F holdings as a bipartite graph whose adjacency matrix Y (200 investors x 153 stocks with history) is the only behavioural input. Every holdings row was filed by 27 February 2026, so all four quarters pass the 2 March cutoff.

The one outside source is SEC EDGAR, stored in `external.parquet`: a 4-digit SIC code and a foreign-issuer flag per stock, each tied to a dated filing with its accession number. For a listing, the SIC comes from the header of its first S-1 or F-1, filed before the IPO. For an established stock, it comes from its latest 10-K or 20-F filed before 2 March 2026. "Foreign" means it registered on F-1 or files 20-F. Dating matters: Gemini and Exzeo carry different codes today. No text or language models are used.

## 2. Target

Each investor's latest filed quarter counts as 1. A position held only earlier keeps 0.6 per quarter back, because recently sold stocks are often bought again. For a 2025 listing, any position since listing counts as 1: these first holders are exactly what Test 1 asks about.

## 3. Model

A weighted logistic matrix factorisation:

logit P(i holds j) = u_i.v_j + a_i ipo_j + b_i (1 - ipo_j) + c_j

- u_i, v_j: 11 latent coordinates; investors sit near the stocks they hold.
- a_i: appetite for new listings, learned from who bought 2025 IPOs. b_i: intercept for established stocks.
- c_j: popularity (degree, after controlling for who holds the stock).

Positions get weight 3; L2 penalties are 12 on latent vectors and 10 pulling a_i to its mean; full-batch Adam with a fixed seed. A missing holding is a soft negative, since a 13F lists every reportable position.

I started from truncated SVD (PCA of the holdings matrix), but its components describe mega-cap breadth with no "buys new issues" term: historical Test 1 AUC 0.58 against 0.90.

## 4. Cold start for the 2026 listings

A 2026 listing gets ipo = 1, the mean c of 2025 listings, and a latent vector

v_new = sum_k w_k v_k / (sum_k w_k + 0.5),

a weighted average over stocks with holdings. w_k = sim(SIC) x (1 for a 2025 listing, 0.2 for an established stock). sim is 1 for the same 4-digit code, 0.6 for three digits and 0.35 for two, plus 1 if both issuers are foreign. The 0.5 shrinks thin sectors towards the generic new-listing direction. A biotech IPO thus points at buyers of 2025 biotech IPOs, and every listing inherits the a_i appetite.

## 5. Sixteen numbers whose cosine is the model

- investor = [u_i (11), a_i, b_i, 1, p_i, 0]
- stock = [v_j (11), ipo_j, 1 - ipo_j, c_j, 0, q_j]

The dot product is the logit above. Padding p_i gives all investor vectors one length, q_j does the same for stocks, and everything is scaled to unit length. Cosine is therefore exactly the score divided by a constant, so vector norms never distort a ranking. In Test 2 the intercepts cancel, so only the latent and sector part decides.

## 6. Testing and choosing dimensions

`validate.py` reruns the tests on 2025 through the same code. Each fold refits everything using only filings public on its decision date.

- Tests 1-2, fold A: decision 17 Nov 2025; Oct-Dec listings scored at 31 Dec.
- Fold B: decision 14 Aug 2025, no listing history; Jul-Sep listings at 30 Sep.
- Test 3: bases Mar, Jun, Sep 2025; new positions one or two quarters later, same popularity groups.

| Variant | T1 A/B | T2 A/B | T3 |
|---|---|---|---|
| Final, 11 latent | 0.90/0.66 | 0.75/0.74 | 0.655 |
| 8 latent | 0.90/0.67 | 0.77/0.75 | 0.651 |
| 4 latent | 0.89/0.66 | 0.75/0.72 | 0.641 |
| SVD (PCA) | 0.58/0.53 | 0.69/0.71 | 0.642 |
| No SIC cold start | 0.82/0.50 | 0.50/0.50 | 0.655 |
| No foreign flag | 0.90/0.60 | 0.75/0.69 | 0.655 |
| Latest quarter only | 0.90/0.66 | 0.72/0.72 | 0.643 |

Three coordinates hold intercepts and two hold padding, leaving at most 11 latent. Moving from 4 to 11 helped Test 3 and left Tests 1-2 roughly flat, so I use all 11. Fold A has only six scorable listings, so I picked values from flat regions of the grid, not single peaks. The SIC cold start is what makes Test 2 work.

## 7. Limits

SIC is coarse: defence software and payroll software look alike. Deal size, which shapes allocations, is unused. One year of holdings gives a noisy a_i for investors who bought only one or two IPOs.
