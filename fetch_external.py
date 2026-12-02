"""
fetch_external.py - builds external.parquet from SEC EDGAR.
Mannan Sharma (U20230035)

Needs internet, requests, pandas and pyarrow. Not needed to reproduce the
tables: make_vectors.py only reads the saved external.parquet.

For each of the 197 stocks in data/companies.csv it records the 4-digit SIC
code from the header of one dated filing:
  * 2025 and 2026 listings: the company's first registration statement
    (S-1, F-1, S-11 or an amendment), always filed before the IPO date;
  * established stocks: the latest annual report (10-K, 20-F or 40-F)
    filed before the 2 March 2026 cutoff.
foreign = 1 if that filing is an F-1, 20-F or 40-F.

SEC fair-access rules: every request carries a User-Agent with name and
email, and requests are spaced to stay well below 10 per second.
"""
import re
import time

import pandas as pd
import requests

UA = {"User-Agent": "Mannan Sharma mannansharma32@gmail.com"}
CUTOFF = "2026-03-02"
REG_FORMS = {"S-1", "F-1", "S-11", "S-1/A", "F-1/A"}
ANNUAL_FORMS = {"10-K", "20-F", "40-F"}


def get(url):
    time.sleep(0.15)
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return r


def main():
    comp = pd.read_csv("data/companies.csv", dtype={"stock_id": str})
    rows = []
    for _, c in comp.iterrows():
        cik = int(c.sec_cik)
        rec = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
        filings = list(zip(rec["form"], rec["filingDate"], rec["accessionNumber"]))
        if c.status == "established":
            cand = [f for f in filings if f[0] in ANNUAL_FORMS and f[1] < CUTOFF]
            form, date, acc = max(cand, key=lambda f: f[1])
        else:
            cand = [f for f in filings if f[0] in REG_FORMS]
            form, date, acc = min(cand, key=lambda f: f[1])
            assert date < c.listing_date
        hdr = get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}.hdr.sgml").text
        sic = int(re.search(r"<ASSIGNED-SIC>\s*(\d+)", hdr).group(1))
        rows.append(dict(stock_id=c.stock_id, sec_cik=cik, sic=sic,
                         foreign=int(form.split("/")[0] in {"F-1", "20-F", "40-F"}),
                         source_form=form, source_filing_date=date, source_accession=acc))
        print(c.stock_id, c.ticker, form, date, sic)
    pd.DataFrame(rows).to_parquet("external.parquet", index=False)


if __name__ == "__main__":
    main()
