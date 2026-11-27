"""
Step 6 - Analysis panel: one row per hospital per month, features as of the
start of the month, labels for the following 1/3/6 months.

Inputs : outputs of steps 1-5
Outputs: data/processed/panel_hospital_month.parquet
         data/processed/panel_columns.csv   (data dictionary)

Timing rules (no look-ahead):
  * POS characteristics: latest quarterly snapshot dated BEFORE the month.
  * Cost-report finances: latest report whose available_date is BEFORE the month.
  * Attack history / peer / threat features: incidents whose PUBLIC date is
    in earlier months only.
  * Labels: estimated ATTACK date in months t+1 .. t+h.
"""
import numpy as np
import pandas as pd

from common import write_report
from config import (INTERIM, LABEL_HORIZONS, PANEL_END, PANEL_START, PROCESSED,
                    RECOVERY_MONTHS, TRAIN_END, VALID_END)

STATS = {}

def month_start(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


# --------------------------------------------------------------------------
def base_panel(hosp: pd.DataFrame) -> pd.DataFrame:
    months = pd.date_range(PANEL_START, PANEL_END, freq="MS")
    p = hosp[["ccn", "state", "open_date", "close_date"]].merge(
        pd.DataFrame({"month": months}), how="cross")
    month_end = p["month"] + pd.offsets.MonthEnd(0)
    active = (p.open_date.isna() | (p.open_date <= month_end)) & \
             (p.close_date.isna() | (p.close_date >= p.month))
    return p[active].drop(columns=["open_date", "close_date"]).reset_index(drop=True)


def add_pos(p: pd.DataFrame) -> pd.DataFrame:
    snap = pd.read_parquet(INTERIM / "pos_hospital_snapshots.parquet")
    cols = ["ccn", "snapshot_date", "subtype", "ownership", "ownership_group", "teaching",
            "rural", "beds_certified", "beds_total", "resident_physicians", "chow_count",
            "cbsa", "fips_state", "fips_county"]
    snap = snap[cols].sort_values("snapshot_date")
    p = p.sort_values("month")
    back = pd.merge_asof(p, snap, left_on="month", right_on="snapshot_date", by="ccn",
                         direction="backward", allow_exact_matches=False)
    # months before a hospital's first snapshot (e.g. 2016 before the Dec-2016
    # file): use the first later snapshot and flag it
    miss = back["snapshot_date"].isna()
    if miss.any():
        fwd = pd.merge_asof(p[miss.values], snap, left_on="month", right_on="snapshot_date",
                            by="ccn", direction="forward")
        back.loc[miss.values, cols[1:]] = fwd[cols[1:]].values
    back["pos_backfilled"] = miss.astype("int8").values
    back = back.rename(columns={"snapshot_date": "pos_snapshot_date"})
    return back


def add_hcris(p: pd.DataFrame) -> pd.DataFrame:
    h = pd.read_parquet(PROCESSED / "hcris_financials.parquet")
    h = h.drop(columns=["rpt_rec_num", "fy_bgn_dt", "rpt_stus_cd", "fi_rcpt_dt",
                        "home_office_flag"]).sort_values("available_date")
    h = h.rename(columns={"fy_end_dt": "hcris_fy_end"})
    p = p.sort_values("month")
    p = pd.merge_asof(p, h, left_on="month", right_on="available_date", by="ccn",
                      direction="backward", allow_exact_matches=False)
    p["hcris_age_months"] = months_between(p["month"], p["hcris_fy_end"])
    p = p.drop(columns=["available_date"])
    # system size in that month = panel hospitals sharing the system id
    p["in_system"] = p["system_id"].notna().astype("int8")
    p["system_size"] = p.groupby(["month", "system_id"])["ccn"].transform("nunique")
    p.loc[p.system_id.isna(), "system_size"] = 1
    return p


# --------------------------------------------------------------------------
def event_keys(ev: pd.DataFrame, date_col: str) -> pd.DataFrame:
    return pd.DataFrame({"ccn": ev.ccn, "ev_month": month_start(ev[date_col])}).drop_duplicates()


def label_within(p: pd.DataFrame, keys: pd.DataFrame, h: int) -> np.ndarray:
    """1 if the hospital has an event in months t+1..t+h."""
    hit = np.zeros(len(p), dtype=bool)
    k = keys.assign(_hit=True)
    for j in range(1, h + 1):
        target = p[["ccn"]].assign(ev_month=p["month"] + pd.DateOffset(months=j))
        hit |= target.merge(k, on=["ccn", "ev_month"], how="left")["_hit"].notna().values
    return hit.astype("int8")


def add_labels(p: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    defs = {
        "hack": ev,                                     # any hacking/IT or ransomware event
        "ransom": ev[ev.is_ransomware],                 # ransomware / extortion (primary)
        "hack_facility": ev[ev.facility_level],         # facility-level matches only
        "ransom_facility": ev[ev.is_ransomware & ev.facility_level],
    }
    for name, sub in defs.items():
        keys = event_keys(sub, "event_date_est")
        horizons = LABEL_HORIZONS if name in ("hack", "ransom") else [3]
        base, _, suffix = name.partition("_")
        for h in horizons:
            col = f"y_{base}_{h}m" + (f"_{suffix}" if suffix else "")
            p[col] = label_within(p, keys, h)
        if name in ("hack", "ransom"):
            cur = p[["ccn", "month"]].merge(keys.rename(columns={"ev_month": "month"})
                                            .assign(_x=1), how="left", on=["ccn", "month"])
            p[f"attack_this_month_{name}"] = cur["_x"].fillna(0).astype("int8").values
    return p


def add_recovery(p: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    keys = event_keys(ev, "event_date_est").sort_values("ev_month")
    p = p.sort_values("month")
    m = pd.merge_asof(p[["ccn", "month"]], keys, left_on="month", right_on="ev_month",
                      by="ccn", direction="backward", allow_exact_matches=True)
    since = months_between(m["month"], m["ev_month"])
    p["in_recovery"] = ((since >= 0) & (since < RECOVERY_MONTHS)).astype("int8").values
    return p


def add_history(p: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Hospital's own attack history, using public dates of earlier months only."""
    e = ev.assign(pub_month=month_start(ev.public_date)).sort_values(["ccn", "pub_month"])
    e["n_cum"] = e.groupby("ccn").cumcount() + 1
    e = e.sort_values("pub_month")[["ccn", "pub_month", "n_cum"]]
    p = p.sort_values("month")
    m = pd.merge_asof(p[["ccn", "month"]], e, left_on="month", right_on="pub_month", by="ccn",
                      direction="backward", allow_exact_matches=False)
    p["prior_attacks_self"] = m["n_cum"].fillna(0).astype("int16").values
    p["months_since_prior_attack"] = months_between(m["month"], m["pub_month"]).values
    p["ever_attacked_before"] = (p["prior_attacks_self"] > 0).astype("int8")
    return p


def rolling_lag_sum(p_keys: pd.DataFrame, counts: pd.DataFrame, key, col: str,
                    lags: range) -> np.ndarray:
    """Sum of counts[col] for the same key(s) over months t-lag for lag in lags."""
    keys = [key] if isinstance(key, str) else list(key)
    total = np.zeros(len(p_keys))
    for j in lags:
        tgt = p_keys[keys].assign(month=p_keys["month"] - pd.DateOffset(months=j))
        total += tgt.merge(counts[keys + ["month", col]], on=keys + ["month"], how="left")[col] \
            .fillna(0).values
    return total


def add_peer(p: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Attacks made public in the previous 6 months at OTHER hospitals in the
    same state / same health system."""
    e = ev.assign(month=month_start(ev.public_date))[["ccn", "month"]]
    e = e.merge(p[["ccn", "month", "state", "system_id"]], on=["ccn", "month"], how="left")
    st = p.drop_duplicates("ccn").set_index("ccn")["state"]
    e["state"] = e["state"].fillna(e["ccn"].map(st))
    lags = range(1, 7)

    self_c = e.groupby(["ccn", "month"]).size().rename("n").reset_index()
    self6 = rolling_lag_sum(p[["ccn", "month"]], self_c, "ccn", "n", lags)

    st_c = e.groupby(["state", "month"]).size().rename("n").reset_index()
    p["state_peer_attacks_6m"] = rolling_lag_sum(p[["state", "month"]], st_c, "state", "n", lags) - self6

        # system totals per month (all hospitals in the system)
    sys_c = e.dropna(subset=["system_id"]).groupby(["system_id", "month"]).size() \
             .rename("n").reset_index()
    # the hospital's OWN attacks, counted in the same system buckets as sys_c
    self_sys_c = e.dropna(subset=["system_id"]).groupby(["ccn", "system_id", "month"]).size() \
                  .rename("n").reset_index()
    # "__none__" keeps hospitals with no system from matching NaN keys
    p_sys = p[["ccn", "system_id", "month"]].fillna({"system_id": "__none__"})
    self_sys6 = rolling_lag_sum(p_sys, self_sys_c, ["ccn", "system_id"], "n", lags)
    sysv = rolling_lag_sum(p_sys, sys_c, "system_id", "n", lags) - self_sys6
    STATS["n_neg_sys"] = int((sysv < 0).sum()) 
    p["system_peer_attacks_6m"] = np.where(p.system_id.notna(), np.clip(sysv, 0, None), 0)
    p["state_peer_attacks_6m"] = np.clip(p["state_peer_attacks_6m"], 0, None)
    return p


def add_threat_env(p: pd.DataFrame) -> pd.DataFrame:
    nat = pd.read_parquet(PROCESSED / "threat_env_national_monthly.parquet")
    st = pd.read_parquet(PROCESSED / "threat_env_state_monthly.parquet")
    keys = p[["month"]].assign(_k=1)
    nat = nat.assign(_k=1)
    feats = {
        "rl_posts_us_hc": (range(1, 4), "rl_us_hc_posts_3m"),
        "rl_posts_us_all": (range(1, 4), "rl_us_all_posts_3m"),
        "rl_active_groups_us_hc": (range(1, 2), "rl_active_groups_us_hc_1m"),
        "ocr_hacking_providers": (range(1, 4), "ocr_hacking_providers_3m"),
        "ocr_hacking_vendor": (range(1, 4), "ocr_hacking_vendor_3m"),
        "kev_new": (range(1, 2), "kev_new_1m"),
        "kev_new_edge": (range(1, 4), "kev_new_edge_3m"),
        "kev_new_edge_ransomware": (range(1, 4), "kev_new_edge_ransomware_3m"),
    }
    for src, (lags, name) in feats.items():
        p[name] = rolling_lag_sum(keys, nat, "_k", src, lags)
    kev_cols = [c for c in p if c.startswith("kev_")]
    p.loc[p.month < "2022-01-01", kev_cols] = np.nan   # KEV catalogue began Nov 2021
    for src, name in [("ocr_hacking_providers_state", "state_ocr_hacking_6m"),
                      ("rl_posts_us_hc_state", "state_rl_hc_posts_6m")]:
        p[name] = rolling_lag_sum(p[["state", "month"]], st, "state", src, range(1, 7))
    return p


def finalize(p: pd.DataFrame) -> pd.DataFrame:
    p["log_beds"] = np.log1p(p["beds_hcris"].fillna(p["beds_certified"]))
    p["log_net_patient_revenue"] = np.log(p["net_patient_revenue_annual"].where(
        p["net_patient_revenue_annual"] > 0))
    p["year"] = p["month"].dt.year.astype("int16")
    p["calendar_month"] = p["month"].dt.month.astype("int8")
    p["split"] = np.select([p.month <= TRAIN_END, p.month <= VALID_END],
                           ["train", "valid"], "test")
    front = ["ccn", "month", "year", "calendar_month", "split", "state", "in_recovery"]
    labels = sorted(c for c in p if c.startswith("y_") or c.startswith("attack_this_month"))
    rest = [c for c in p if c not in front + labels]
    return p[front + labels + rest].sort_values(["ccn", "month"]).reset_index(drop=True)


DESCRIPTIONS = {
    "ccn": "CMS Certification Number (hospital id)",
    "month": "prediction month (first day); features use information available before this date",
    "split": "time split: train <= TRAIN_END < valid <= VALID_END < test",
    "in_recovery": "1 if the hospital was attacked in this month or the previous RECOVERY_MONTHS-1 months (exclude when training)",
    "y_ransom_3m": "PRIMARY LABEL: ransomware/extortion attack starts in months t+1..t+3",
    "y_hack_3m": "any hacking/IT or ransomware attack starts in months t+1..t+3",
    "y_ransom_3m_facility": "as y_ransom_3m but only facility-level matches (no system-wide assignment)",
    "pos_backfilled": "1 if POS characteristics come from a LATER snapshot (only early 2016)",
    "hcris_age_months": "months between the fiscal-year end of the cost report used and the prediction month",
    "system_id": "home-office chain number from the cost report (health system id)",
    "system_size": "number of panel hospitals in the same system that month",
    "prior_attacks_self": "attacks on this hospital made public before this month",
    "months_since_prior_attack": "months since the most recent publicly known attack (NaN = never)",
    "state_peer_attacks_6m": "attacks made public in the previous 6 months at other hospitals in the state",
    "system_peer_attacks_6m": "attacks made public in the previous 6 months at other hospitals in the same system",
    "rl_us_hc_posts_3m": "US healthcare leak-site posts, previous 3 months (all healthcare orgs)",
    "ocr_hacking_providers_3m": "OCR hacking/IT breaches by healthcare providers, previous 3 months",
    "kev_new_edge_ransomware_3m": "KEV entries added in previous 3 months for edge products with known ransomware use (NaN before 2022)",
    "state_ocr_hacking_6m": "OCR provider hacking/IT breaches in the state, previous 6 months",
    "state_rl_hc_posts_6m": "US healthcare leak-site posts with this inferred state, previous 6 months",
}


def main():
    hosp = pd.read_parquet(PROCESSED / "hospitals.parquet")
    ev = pd.read_parquet(PROCESSED / "hospital_attack_events.parquet")
    ev["is_ransomware"] = ev["is_ransomware"].astype(bool)
    ev["facility_level"] = ev["facility_level"].astype(bool)

    p = base_panel(hosp)
    print(f"base panel: {len(p):,} hospital-months")
    p = add_pos(p)
    p = add_hcris(p)
    p = add_labels(p, ev)
    p = add_recovery(p, ev)
    p = add_history(p, ev)
    p = add_peer(p, ev)
    p = add_threat_env(p)
    p = finalize(p)
    p.to_parquet(PROCESSED / "panel_hospital_month.parquet", index=False)

    dd = pd.DataFrame({"column": p.columns, "dtype": p.dtypes.astype(str).values,
                       "non_missing_share": p.notna().mean().round(3).values,
                       "description": [DESCRIPTIONS.get(c, "") for c in p.columns]})
    dd.to_csv(PROCESSED / "panel_columns.csv", index=False)

    elig = p[p.in_recovery == 0]
    by_year = elig.groupby("year")[["y_ransom_3m", "y_hack_3m", "y_ransom_3m_facility"]].agg(["sum", "mean"])
    rep = [
        "STEP 6  Hospital-month panel",
        f"rows: {len(p):,}   hospitals: {p.ccn.nunique():,}   months: {p.month.min():%Y-%m} .. {p.month.max():%Y-%m}",
        f"rows in recovery (exclude from training): {int(p.in_recovery.sum()):,}",
        f"split sizes: {p.split.value_counts().to_dict()}",
        f"rows with cost-report finances: {p.net_patient_revenue.notna().mean():.1%}",
        "",
        "positive labels among eligible rows (sum, rate) by year:",
        by_year.to_string(),
        "",
        "overall positive rate (eligible rows):",
        elig[[c for c in p if c.startswith("y_")]].mean().round(5).to_string(),
        "",
        f"system peer counts that were negative before clipping: {STATS.get('n_neg_sys', 0):,}",
    ]
    write_report("s06_panel.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
