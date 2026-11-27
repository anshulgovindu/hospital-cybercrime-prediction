"""
Step 2 - Hospital finances and health-system membership from the cost reports.

Inputs : data/raw/cms cost reports/HOSP10FY<YYYY>/HOSP10_<YYYY>_{rpt,nmrc,alpha}.csv
Outputs: data/interim/hcris/hcris_<YYYY>.parquet   (cache, one per year)
         data/processed/hcris_financials.parquet  (one row per cost report, with the
                                                   date it became public = 'available_date')

The NMRC files are ~700 MB each; they are read in chunks and filtered to the
handful of worksheet cells listed in config.HCRIS_NUMERIC. Delete
data/interim/hcris/ to force a rebuild.
"""
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from common import parse_mdy, write_report
from config import (HCRIS_ALPHA, HCRIS_DATA_COLS, HCRIS_DIR, HCRIS_FALLBACK_LAG_DAYS,
                    HCRIS_FLOW_VARS, HCRIS_NUMERIC, HCRIS_PUBLIC_LAG_DAYS,
                    HCRIS_RPT_COLS, INTERIM, PROCESSED)

CACHE = INTERIM / "hcris"
CACHE.mkdir(exist_ok=True)


def _cells(spec: dict) -> pd.DataFrame:
    return pd.DataFrame([(k, *v) for k, v in spec.items()],
                        columns=["var", "wksht_cd", "line_num", "clmn_num"])


def read_cells(path, spec: dict, numeric: bool) -> pd.DataFrame:
    """Stream a NMRC/ALPHA file (pyarrow, in blocks) and keep only the requested
    (worksheet, line, column) cells. Memory use stays small even for 700 MB files."""
    want = _cells(spec)
    sheets = pa.array(sorted(set(want.wksht_cd)))
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=HCRIS_DATA_COLS, encoding="latin1",
                                       block_size=64 << 20),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in HCRIS_DATA_COLS}),
        parse_options=pacsv.ParseOptions(newlines_in_values=False),
    )
    keep = []
    for batch in reader:
        mask = pc.is_in(batch.column("wksht_cd"), value_set=sheets)
        sub = batch.filter(mask)
        if sub.num_rows:
            chunk = sub.select(["rpt_rec_num", "wksht_cd", "line_num", "clmn_num", "value"]).to_pandas()
            keep.append(chunk.merge(want, on=["wksht_cd", "line_num", "clmn_num"]))
    if not keep:
        return pd.DataFrame(columns=["rpt_rec_num"])
    long = pd.concat(keep, ignore_index=True)
    long["rpt_rec_num"] = long["rpt_rec_num"].astype("int64")
    n_bad = 0
    if numeric:
        coerced = pd.to_numeric(long["value"], errors="coerce")
        n_bad = int((coerced.isna() & long["value"].notna() & long["value"].str.strip().ne("")).sum())
        long["value"] = coerced
    wide = long.pivot_table(index="rpt_rec_num", columns="var", values="value",
                            aggfunc="first")
    return wide.reset_index()


def process_year(year_dir) -> pd.DataFrame:
    year = year_dir.name[-4:]
    cache = CACHE / f"hcris_{year}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    print(f"  reading {year_dir.name} ...", flush=True)
    rpt = pd.read_csv(next(year_dir.glob("*_rpt.csv")), header=None, names=HCRIS_RPT_COLS,
                      dtype=str, encoding="latin1")
    rpt["rpt_rec_num"] = rpt["rpt_rec_num"].astype("int64")
    nmrc = read_cells(next(year_dir.glob("*_nmrc.csv")), HCRIS_NUMERIC, numeric=True)
    alpha = read_cells(next(year_dir.glob("*_alpha.csv")), HCRIS_ALPHA, numeric=False)
    df = (rpt.merge(nmrc, on="rpt_rec_num", how="left")
             .merge(alpha, on="rpt_rec_num", how="left"))
    df["file_year"] = int(year)
    df.to_parquet(cache, index=False)
    return df


def main():
    years = sorted(p for p in HCRIS_DIR.iterdir() if p.is_dir() and p.name.startswith("HOSP10FY"))
    if not years:
        sys.exit(f"No HOSP10FY<year> folders found in {HCRIS_DIR}")
    df = pd.concat([process_year(y) for y in years], ignore_index=True)
    df = df.drop_duplicates("rpt_rec_num", keep="last")

    df["ccn"] = df["prvdr_num"].str.strip().str.zfill(6)
    for c in ["fy_bgn_dt", "fy_end_dt", "proc_dt", "fi_rcpt_dt", "fi_creat_dt", "npr_dt"]:
        df[c] = parse_mdy(df[c])
    for v in HCRIS_NUMERIC:
        if v not in df:
            df[v] = np.nan
    for v in HCRIS_ALPHA:
        if v not in df:
            df[v] = pd.NA

    # ---- derived variables ------------------------------------------------
    df["period_days"] = (df["fy_end_dt"] - df["fy_bgn_dt"]).dt.days + 1
    scale = 365 / df["period_days"].where(df["period_days"] > 0)
    for v in HCRIS_FLOW_VARS:
        df[v + "_annual"] = df[v] * scale
    npr = df["net_patient_revenue"].where(df["net_patient_revenue"] > 0)
    opex = df["total_operating_expenses"].where(df["total_operating_expenses"] > 0)
    df["operating_margin"] = df["net_income_patient_services"] / npr
    df["total_margin"] = df["net_income"] / (npr + df["other_income"].fillna(0))
    liquid = df["cash"].fillna(0) + df["temporary_investments"].fillna(0)
    liquid = liquid.where(df["cash"].notna() | df["temporary_investments"].notna())
    df["days_cash_on_hand"] = liquid / (opex / df["period_days"])
    df["current_ratio"] = df["total_current_assets"] / df["total_current_liabilities"].where(
        df["total_current_liabilities"] > 0)
    df["debt_to_assets"] = df["total_liabilities"] / df["total_assets"].where(df["total_assets"] > 0)
    df["occupancy"] = df["inpatient_days"] / df["bed_days_available"].where(df["bed_days_available"] > 0)
    for c in ["operating_margin", "total_margin"]:
        df[c] = df[c].where(df[c].between(-1, 1)) # guard against tiny denominators
    df["days_cash_on_hand"] = df["days_cash_on_hand"].where(df["days_cash_on_hand"].between(-365, 3650))

    df["system_id"] = df["home_office_chain"].str.strip().str.upper().replace("", pd.NA)
    df["system_name"] = df["home_office_name"].str.strip().str.upper()
    df.loc[df["system_id"].isna(), "system_name"] = pd.NA

    # ---- when could an analyst have seen this report? ---------------------
    df["available_date"] = df["fi_rcpt_dt"] + pd.Timedelta(days=HCRIS_PUBLIC_LAG_DAYS)
    fallback = df["fy_end_dt"] + pd.Timedelta(days=HCRIS_FALLBACK_LAG_DAYS)
    df["available_date"] = df["available_date"].fillna(fallback)

    # If a hospital filed more than one report for the same fiscal-year end
    # (e.g. change of ownership), keep the one covering the longest period.
    df = (df.sort_values(["ccn", "fy_end_dt", "period_days"])
            .drop_duplicates(["ccn", "fy_end_dt"], keep="last"))

    keep = (["rpt_rec_num", "ccn", "fy_bgn_dt", "fy_end_dt", "period_days", "rpt_stus_cd",
             "fi_rcpt_dt", "available_date", "prvdr_ctrl_type_cd", "system_id", "system_name",
             "home_office_flag"]
            + list(HCRIS_NUMERIC) + [v + "_annual" for v in HCRIS_FLOW_VARS]
            + ["operating_margin", "total_margin", "days_cash_on_hand", "current_ratio",
               "debt_to_assets", "occupancy"])
    out = df[keep].sort_values(["ccn", "fy_end_dt"]).reset_index(drop=True)
    out.to_parquet(PROCESSED / "hcris_financials.parquet", index=False)

    q = out[out.fy_end_dt.dt.year.between(2016, 2024)]
    rep = [
        "STEP 2  Cost reports (HCRIS)",
        f"year folders: {years[0].name} .. {years[-1].name}",
        f"cost reports kept: {len(out):,}   hospitals (CCNs): {out.ccn.nunique():,}",
        "reports by fiscal-year end:",
        out.fy_end_dt.dt.year.value_counts().sort_index().to_string(),
        "",
        "sanity check, medians for FY ending 2016-2024 (should look like a typical US hospital):",
        q[["beds_hcris", "discharges_annual", "fte_employees", "net_patient_revenue_annual",
           "total_operating_expenses_annual", "operating_margin", "days_cash_on_hand",
           "total_assets"]].median().round(3).to_string(),
        "",
        f"share of reports with a health-system (home office) id: {out.system_id.notna().mean():.1%}",
        f"distinct systems: {out.system_id.nunique():,}",
    ]
    write_report("s02_hcris.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
