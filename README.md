# AMLB HW4: Who Should Be in the Room

Mannan Sharma (U20230035)

One shared 16-dimensional embedding space for the 197 stocks and 200 investors of HW4.

## Files

- `make_vectors.py` reproduces `stocks.csv` and `managers.csv` offline from the four course data files and `external.parquet`.
- `external.parquet` holds the only outside data: a SIC code and a foreign-issuer flag per stock, each from a dated SEC EDGAR filing (form, filing date and accession number included).
- `fetch_external.py` shows how `external.parquet` was built from EDGAR (not needed to reproduce the tables).
- `validate.py` runs the 2025 historical versions of the three tests through the same code.
- `stocks.csv`, `managers.csv` are the submitted vectors.

## Reproduce

Put the course `data/` folder (holdings.csv, filings.csv, manager_info.csv, companies.csv) next to `make_vectors.py`, then:

```
python make_vectors.py
python check_tables.py stocks.csv managers.csv
```

Requires numpy and pandas (pyarrow is used for the parquet file if installed). The run is deterministic.
