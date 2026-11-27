"""
Step 1 - Hospital universe from the CMS Provider of Services (POS) files.

Inputs : data/raw/cms providers/<YYYY-QN>/*.csv
Outputs: data/interim/pos_hospital_snapshots.parquet  (one row per hospital per quarterly snapshot)
         data/processed/hospitals.parquet              (one row per hospital: identity + open/close dates)
"""
import re

import pandas as pd

from common import normalize_name, parse_ymd, write_report
from config import (HOSPITAL_SUBTYPES, INTERIM, OWNERSHIP_GROUP, OWNERSHIP_MAP,
                    PANEL_START, POS_DIR, POS_HOSPITAL_CATEGORY, PROCESSED,
                    TEACHING_MAP)

POS_COLS = {
    "PRVDR_NUM": "ccn",
    "PRVDR_CTGRY_CD": "category",
    "PRVDR_CTGRY_SBTYP_CD": "subtype_cd",
    "FAC_NAME": "fac_name",
    "ST_ADR": "address",
    "CITY_NAME": "city",
    "STATE_CD": "state",
    "ZIP_CD": "zip",
    "FIPS_STATE_CD": "fips_state",
    "FIPS_CNTY_CD": "fips_county",
    "CBSA_CD": "cbsa",
    "CBSA_URBN_RRL_IND": "urban_rural",
    "GNRL_CNTL_TYPE_CD": "control_cd",
    "MDCL_SCHL_AFLTN_CD": "teaching_cd",
    "CRTFD_BED_CNT": "beds_certified",
    "BED_CNT": "beds_total",
    "RSDNT_PHYSN_CNT": "resident_physicians",
    "PGM_TRMNTN_CD": "termination_cd",
    "TRMNTN_EXPRTN_DT": "termination_dt",
    "ORGNL_PRTCPTN_DT": "participation_dt",
    "CHOW_CNT": "chow_count",
    "CHOW_DT": "chow_dt",
    "CROSS_REF_PROVIDER_NUMBER": "cross_ref_ccn",
}


def snapshot_date(folder_name: str) -> pd.Timestamp:
    m = re.fullmatch(r"(\d{4})-Q([1-4])", folder_name)
    if not m:
        raise ValueError(f"Unexpected POS folder name: {folder_name} (expected YYYY-QN)")
    return pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q").end_time.normalize()


def read_snapshot(folder) -> pd.DataFrame:
    csvs = [p for p in folder.glob("*.csv")]
    if len(csvs) != 1:
        raise ValueError(f"{folder}: expected exactly one CSV, found {len(csvs)}")
    df = pd.read_csv(csvs[0], usecols=lambda c: c in POS_COLS, dtype=str, encoding="latin1")
    df = df.rename(columns=POS_COLS).reindex(columns=list(POS_COLS.values()))
    df["category"] = df["category"].str.strip().str.zfill(2)
    df["subtype_cd"] = df["subtype_cd"].str.strip().str.zfill(2)
    df = df[(df.category == POS_HOSPITAL_CATEGORY) & df.subtype_cd.isin(HOSPITAL_SUBTYPES)].copy()
    df["snapshot"] = folder.name
    df["snapshot_date"] = snapshot_date(folder.name)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df["ccn"] = df["ccn"].str.strip().str.zfill(6)
    df["subtype"] = df["subtype_cd"].map(HOSPITAL_SUBTYPES)
    df["termination_cd"] = df["termination_cd"].str.strip().str.zfill(2)
    df["control_cd"] = df["control_cd"].str.strip().str.zfill(2)
    df["ownership"] = df["control_cd"].map(OWNERSHIP_MAP)
    df["ownership_group"] = df["ownership"].map(OWNERSHIP_GROUP)
    df["teaching"] = df["teaching_cd"].str.strip().map(TEACHING_MAP)
    df["rural"] = df["urban_rural"].str.strip().map({"R": 1, "U": 0}).astype("Int8")
    for c in ["beds_certified", "beds_total", "resident_physicians", "chow_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["termination_dt", "participation_dt", "chow_dt"]:
        df[c] = parse_ymd(df[c])
    df["zip"] = df["zip"].str.strip().str.slice(0, 5)
    df["name_norm"] = df["fac_name"].map(normalize_name)
    return df


def main():
    folders = sorted(p for p in POS_DIR.iterdir() if p.is_dir())
    snaps = []
    for f in folders:
        s = read_snapshot(f)
        print(f"{f.name}: {len(s):,} hospital rows")
        snaps.append(s)
    snap = clean(pd.concat(snaps, ignore_index=True))
    snap.to_parquet(INTERIM / "pos_hospital_snapshots.parquet", index=False)

    # ---- one row per CCN -------------------------------------------------
    snap = snap.sort_values(["ccn", "snapshot_date"])
    last = snap.groupby("ccn").tail(1).set_index("ccn")
    first_seen = snap.groupby("ccn")["snapshot_date"].min()
    last_active = snap[snap.termination_cd == "00"].groupby("ccn")["snapshot_date"].max()

    hosp = last[["fac_name", "name_norm", "address", "city", "state", "zip",
                 "fips_state", "fips_county", "subtype", "ownership", "ownership_group",
                 "termination_cd", "termination_dt", "participation_dt",
                 "cross_ref_ccn"]].copy()
    hosp["first_snapshot"] = first_seen
    hosp["last_snapshot"] = last["snapshot_date"]
    hosp["open_date"] = hosp["participation_dt"].fillna(hosp["first_snapshot"])
    # Close date: termination date if the latest snapshot shows the hospital
    # as terminated; if the date is missing use the last snapshot where it
    # was still active (or its first snapshot if it never was).
    terminated = hosp["termination_cd"].notna() & (hosp["termination_cd"] != "00")
    fallback = last_active.reindex(hosp.index).fillna(hosp["first_snapshot"])
    hosp["close_date"] = pd.NaT
    hosp.loc[terminated, "close_date"] = hosp.loc[terminated, "termination_dt"].fillna(
        fallback[terminated])
    hosp["close_date"] = pd.to_datetime(hosp["close_date"])

    # Keep hospitals open at some point during the study window
    hosp = hosp[hosp["close_date"].isna() | (hosp["close_date"] >= pd.Timestamp(PANEL_START + "-01"))]
    hosp = hosp.reset_index()
    hosp.to_parquet(PROCESSED / "hospitals.parquet", index=False)

    # All names a hospital has used (for matching)
    names = (snap[snap.ccn.isin(hosp.ccn)][["ccn", "fac_name", "name_norm", "state", "city"]]
             .drop_duplicates(["ccn", "name_norm"]))
    names.to_parquet(INTERIM / "hospital_names.parquet", index=False)

    rep = [
        "STEP 1  Hospital universe (CMS POS)",
        f"snapshots read: {len(folders)}  ({folders[0].name} .. {folders[-1].name})",
        f"hospitals in study window: {len(hosp):,}",
        f"  by subtype: {hosp.subtype.value_counts().to_dict()}",
        f"  closed/terminated during window: {hosp.close_date.notna().sum():,}",
        f"  open at latest snapshot: {hosp.close_date.isna().sum():,}",
        f"distinct names used for matching: {len(names):,}",
        f"",
        f"missing termination code: {hosp.termination_cd.isna().sum():,}",
        f"missing urban/rural indicator: {last.loc[hosp.ccn, 'rural'].isna().sum():,}",
        f"missing participation date (open_date from first snapshot): {hosp.participation_dt.isna().sum():,}",
    ]
    write_report("s01_hospitals.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
