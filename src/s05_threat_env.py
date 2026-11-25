"""
Step 5 - Monthly threat-environment series (same value for every hospital in a
month, or in a state-month).

Inputs : data/interim/ocr_breaches.parquet, data/interim/ransomware_live.parquet,
         data/raw/KEV_catalog.csv
Outputs: data/processed/threat_env_national_monthly.parquet  (one row per month)
         data/processed/threat_env_state_monthly.parquet     (one row per state x month)
         data/interim/kev_clean.parquet

All counts are by the month the information became PUBLIC. The panel step
lags them so a month-t prediction only uses months < t.

Note: the KEV catalogue started in Nov 2021 with a large back-fill of older
vulnerabilities, so KEV counts before 2022 are not comparable; use the
'kev_' features only for 2022 onward or treat them as missing earlier.
"""
import pandas as pd

from common import write_report
from config import INTERIM, KEV_EDGE_PRODUCT_KEYWORDS, KEV_EDGE_VENDORS, KEV_FILE, PROCESSED


def kev_monthly() -> pd.DataFrame:
    k = pd.read_csv(KEV_FILE, dtype=str, encoding="utf-8", encoding_errors="replace")
    k["date_added"] = pd.to_datetime(k["dateAdded"], errors="coerce")
    vend = k["vendorProject"].str.lower().fillna("")
    prod = k["product"].str.lower().fillna("")
    k["is_edge"] = vend.apply(lambda v: any(e in v for e in KEV_EDGE_VENDORS)) | \
        prod.apply(lambda p: any(e in p for e in KEV_EDGE_PRODUCT_KEYWORDS))
    k["is_ransomware_known"] = k["knownRansomwareCampaignUse"].str.strip().str.lower().eq("known")
    k["is_edge_ransomware"] = k["is_edge"] & k["is_ransomware_known"]
    k.to_parquet(INTERIM / "kev_clean.parquet", index=False)
    k["month"] = k["date_added"].dt.to_period("M")
    g = k.groupby("month").agg(
        kev_new=("cveID", "size"),
        kev_new_ransomware=("is_ransomware_known", "sum"),
        kev_new_edge=("is_edge", "sum"),
        kev_new_edge_ransomware=("is_edge_ransomware", "sum"),
    )
    return g


def main():
    ocr = pd.read_parquet(INTERIM / "ocr_breaches.parquet")
    rl = pd.read_parquet(INTERIM / "ransomware_live.parquet")
    ocr["month"] = ocr.public_date.dt.to_period("M")
    rl["month"] = rl.public_date.dt.to_period("M")
    prov_hack = ocr[ocr.is_provider & ocr.is_hacking]

    nat = pd.concat([
        ocr[ocr.is_hacking].groupby("month").size().rename("ocr_hacking_all"),
        prov_hack.groupby("month").size().rename("ocr_hacking_providers"),
        ocr[ocr.is_ransomware].groupby("month").size().rename("ocr_ransomware_all"),
        ocr[ocr.is_hacking & ocr.ba_present].groupby("month").size().rename("ocr_hacking_vendor"),
        rl.groupby("month").size().rename("rl_posts_global_all"),
        rl[rl.is_healthcare].groupby("month").size().rename("rl_posts_global_hc"),
        rl[rl.country == "US"].groupby("month").size().rename("rl_posts_us_all"),
        rl[(rl.country == "US") & rl.is_healthcare].groupby("month").size().rename("rl_posts_us_hc"),
        rl[(rl.country == "US") & rl.is_healthcare].groupby("month")["group_name"].nunique()
          .rename("rl_active_groups_us_hc"),
        kev_monthly(),
    ], axis=1)
    full = pd.period_range("2009-10", max(nat.index.max(), pd.Period("2026-11", "M")), freq="M")
    nat = nat.reindex(full).fillna(0)
    nat.index.name = "month"
    nat = nat.reset_index()
    nat["month"] = nat["month"].dt.to_timestamp()       # month start date
    nat.to_parquet(PROCESSED / "threat_env_national_monthly.parquet", index=False)

    st = pd.concat([
        prov_hack.groupby(["state", "month"]).size().rename("ocr_hacking_providers_state"),
        ocr[ocr.is_ransomware].groupby(["state", "month"]).size().rename("ocr_ransomware_state"),
        rl[(rl.country == "US") & rl.is_healthcare & rl.state.notna()]
          .groupby(["state", "month"]).size().rename("rl_posts_us_hc_state"),
    ], axis=1).fillna(0).reset_index()
    st["month"] = st["month"].dt.to_timestamp()
    st.to_parquet(PROCESSED / "threat_env_state_monthly.parquet", index=False)

    yearly = nat.assign(year=nat["month"].dt.year).groupby("year")[
        ["ocr_hacking_providers", "rl_posts_us_hc", "kev_new", "kev_new_edge_ransomware"]].sum()
    rep = ["STEP 5  Threat environment",
           "yearly totals:", yearly.loc[2016:].astype(int).to_string(),
           "", f"state-month rows: {len(st):,}"]
    write_report("s05_threat_env.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
