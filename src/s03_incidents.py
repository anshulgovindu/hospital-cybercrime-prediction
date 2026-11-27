"""
Step 3 - Clean the incident sources (HHS OCR breaches, ransomware.live posts).

Inputs : data/raw/breach_report.csv, data/raw/victims.csv
Outputs: data/interim/ocr_breaches.parquet      (all OCR breaches, all entity types)
         data/interim/ransomware_live.parquet   (all leak-site posts, all sectors/countries)

Two dates are kept for every incident:
  public_date    - when the incident became publicly known (OCR submission /
                   leak-site post). Used for FEATURES (no look-ahead).
  event_date_est - estimated attack start = public_date - configured lag.
                   Used for LABELS.
"""
import pandas as pd

from common import extract_states, name_variants, parse_mdy, write_report
from config import (INTERIM, OCR_FILE, OCR_REPORT_LAG_DAYS, RANSOM_REGEX, RL_FILE,
                    RL_HEALTH_NAME_REGEX, RL_POST_LAG_DAYS)

# Compute name_variants once per distinct name, then map back to every row.
def cached_name_variants(names: pd.Series) -> pd.Series:
    uniq = names.dropna().unique()
    lookup = dict(zip(uniq, map(name_variants, uniq)))
    return names.map(lookup)


def load_ocr() -> pd.DataFrame:
    df = pd.read_csv(OCR_FILE, dtype=str)
    if df.shape[1] != 9:
        raise ValueError(f"OCR file has {df.shape[1]} columns, expected 9; check the export")
    # The portal export has two columns with JSF component names as headers
    df.columns = ["entity_name", "state", "entity_type", "individuals_affected",
                  "submission_date", "breach_type", "breach_location",
                  "business_associate_present", "description"]
    df["incident_id"] = ["ocr_" + str(i).zfill(5) for i in range(len(df))]
    df["source"] = "ocr"
    df["state"] = df["state"].str.strip().str.upper()
    df["individuals_affected"] = pd.to_numeric(df["individuals_affected"], errors="coerce")
    df["public_date"] = parse_mdy(df["submission_date"])
    df["event_date_est"] = df["public_date"] - pd.Timedelta(days=OCR_REPORT_LAG_DAYS)
    df["is_hacking"] = df["breach_type"].str.contains("Hacking/IT", na=False)
    df["is_ransomware"] = df["is_hacking"] & df["description"].str.contains(
        RANSOM_REGEX, case=False, na=False)
    df["is_provider"] = df["entity_type"].eq("Healthcare Provider")
    df["ba_present"] = df["business_associate_present"].eq("Yes")
    df["name_variants"] = cached_name_variants(df["entity_name"])
    return df.drop(columns=["submission_date", "business_associate_present"])


def load_rl() -> pd.DataFrame:
    df = pd.read_csv(RL_FILE, dtype=str)
    df["incident_id"] = ["rl_" + str(i).zfill(6) for i in range(len(df))]
    df["source"] = "ransomware_live"
    pub = pd.to_datetime(df["published"], errors="coerce", utc=True, format="ISO8601")
    disc = pd.to_datetime(df["discovered"], errors="coerce", utc=True, format="ISO8601")
    df["public_date"] = pd.concat([pub, disc], axis=1).min(axis=1).dt.tz_localize(None).dt.normalize()
    df["event_date_est"] = df["public_date"] - pd.Timedelta(days=RL_POST_LAG_DAYS)
    df["entity_name"] = df["post_title"]
    df["country"] = df["country"].str.strip().str.upper()
    df["sector"] = df["activity"].fillna("Not Found")
    df["is_healthcare_label"] = df["sector"].str.contains("Health", case=False)
    df["is_healthcare"] = df["is_healthcare_label"] | df["entity_name"].str.contains(
        RL_HEALTH_NAME_REGEX, case=False, na=False)
    # State is not a field; infer it from the (often AI-generated) description
    states = df["description"].map(extract_states)
    df["state"] = states.map(lambda s: s[0] if len(s) == 1 else pd.NA)
    df["state_candidates"] = states.map(lambda s: ",".join(s))
    df["name_variants"] = cached_name_variants(df["entity_name"])
    web = df["website"].fillna("").str.lower().str.replace(r"^https?://|^www\.|/.*$", "", regex=True)
    df["website"] = web.replace("", pd.NA)
    df["is_hacking"] = True
    df["is_ransomware"] = True
    keep = ["incident_id", "source", "entity_name", "group_name", "country", "state",
            "state_candidates", "sector", "is_healthcare", "is_healthcare_label", "website", "public_date",
            "event_date_est", "is_hacking", "is_ransomware", "name_variants", "description",
            "post_url"]
    return df[keep]


def main():
    ocr = load_ocr()
    rl = load_rl()
    ocr.to_parquet(INTERIM / "ocr_breaches.parquet", index=False)
    rl.to_parquet(INTERIM / "ransomware_live.parquet", index=False)

    prov = ocr[ocr.is_provider]
    rl_us_hc = rl[(rl.country == "US") & rl.is_healthcare]
    rep = [
        "STEP 3  Incident sources",
        f"OCR breaches: {len(ocr):,}  ({ocr.public_date.min():%Y-%m-%d} .. {ocr.public_date.max():%Y-%m-%d})",
        f"  healthcare providers: {len(prov):,}   of which hacking/IT: {prov.is_hacking.sum():,}"
        f"   mention ransomware/extortion: {prov.is_ransomware.sum():,}",
        "  provider hacking/IT breaches by submission year:",
        prov[prov.is_hacking].public_date.dt.year.value_counts().sort_index().to_string(),
        "",
        f"ransomware.live posts: {len(rl):,}  ({rl.public_date.min():%Y-%m-%d} .. {rl.public_date.max():%Y-%m-%d})",
        f"  US healthcare posts: {len(rl_us_hc):,}   with a single inferred state: {rl_us_hc.state.notna().sum():,}",
        "  US healthcare posts by year:",
        rl_us_hc.public_date.dt.year.value_counts().sort_index().to_string(),
        "",
        f"  OCR submission dates not parsed: {ocr.public_date.isna().sum():,}",
        f"  OCR individuals_affected not numeric or blank: {ocr.individuals_affected.isna().sum():,}",
    ]
    write_report("s03_incidents.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
