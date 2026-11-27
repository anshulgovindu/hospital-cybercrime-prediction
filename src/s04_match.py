"""
Step 4 - Link incidents to hospitals (CCNs) and build hospital attack events.

Inputs : data/interim/ocr_breaches.parquet, data/interim/ransomware_live.parquet,
         data/interim/hospital_names.parquet, data/processed/hospitals.parquet,
         data/processed/hcris_financials.parquet (health-system membership),
         data/manual/match_review.csv (your decisions; optional)
Outputs: data/interim/match_auto.csv                  (automatic matches, for auditing)
         data/manual/match_review.csv                 (uncertain matches for YOU to review)
         data/processed/hospital_incident_links.parquet (incident x hospital links)
         data/processed/hospital_attack_events.parquet  (de-duplicated attack events per hospital)

Manual review workflow
----------------------
1. Run this step. Uncertain candidates are written to data/manual/match_review.csv
   with an empty 'accept' column (up to 3 candidates per incident).
2. Put 1 in 'accept' for each correct candidate (several rows may be accepted
   if an incident hit several hospitals). Leave others blank or 0.
   To link a hospital that was not suggested, add a row with the incident_id,
   candidate_type=facility, candidate_id=<6-digit CCN>, accept=1.
3. To reject an automatic match, add a row with its incident_id and
   candidate_id and accept=0 (auto matches are listed in data/interim/match_auto.csv).
4. Re-run steps 4 and 6. Your file is never overwritten; new incidents are appended.
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from common import is_generic, normalize_name, write_report
from config import (DEDUP_WINDOW_DAYS, INTERIM, MANUAL, MATCH_AUTO_ACCEPT,
                    MATCH_AUTO_ACCEPT_NO_STATE, MATCH_MIN_MARGIN, MATCH_REVIEW_MIN, PROCESSED)

REVIEW_FILE = MANUAL / "match_review.csv"
REVIEW_COLS = ["incident_id", "source", "entity_name", "incident_state", "public_date",
               "breach_type", "is_ransomware", "individuals_affected", "candidate_rank",
               "candidate_type", "candidate_id", "candidate_name", "candidate_city",
               "candidate_state", "score", "accept", "note"]


# --------------------------------------------------------------------------
# Reference tables
# --------------------------------------------------------------------------
def load_reference():
    names = pd.read_parquet(INTERIM / "hospital_names.parquet")
    names = names[names.name_norm.str.len() > 0]
    hosp = pd.read_parquet(PROCESSED / "hospitals.parquet")
    hcris = pd.read_parquet(PROCESSED / "hcris_financials.parquet",
                            columns=["ccn", "fy_bgn_dt", "fy_end_dt", "system_id", "system_name"])
    members = hcris.dropna(subset=["system_id"])
    members = members[members.ccn.isin(hosp.ccn)].merge(hosp[["ccn", "state"]], on="ccn")
    
    sysn = members.dropna(subset=["system_name"]).copy()
    sysn["name_norm"] = sysn["system_name"].map(normalize_name)
    sys_names = (sysn.groupby(["system_id", "name_norm"])
                     .agg(system_name=("system_name", "first"),
                          states=("state", lambda s: set(s)))
                     .reset_index())
    sys_names = sys_names[sys_names.name_norm.str.len() > 0]
    return names, hosp, members, sys_names


def best_matches(variants, cand_names: pd.Series, cand_ids: pd.Series, k=3):
    """Score every name variant against every candidate name; best score per candidate id."""
    if len(variants) == 0 or len(cand_names) == 0:
        return []
    names = cand_names.tolist()
    m = process.cdist(variants, names, scorer=fuzz.token_sort_ratio, workers=-1)
    # second scorer ignores spacing ("NEWYORK PRESBYTERIAN" vs "NEW YORK PRESBYTERIAN")
    m2 = process.cdist([v.replace(" ", "") for v in variants],
                       [n.replace(" ", "") for n in names], scorer=fuzz.ratio, workers=-1)
    best = np.maximum(m, m2).max(axis=0)
    s = pd.DataFrame({"id": cand_ids.values, "name": cand_names.values, "score": best})
    s = s.sort_values("score", ascending=False, kind="stable").drop_duplicates("id").head(k)
    return list(s.itertuples(index=False, name=None))


def match_incidents(inc, names, sys_names):
    rows = []
    names_by_state = {st: g for st, g in names.groupby("state")}
    for r in inc.itertuples(index=False):
        variants = list(r.name_variants)
        st = r.state if isinstance(r.state, str) else None
        fac_pool = names_by_state.get(st, names.iloc[0:0]) if st else names
        sys_pool = sys_names[sys_names.states.map(lambda s: st in s)] if st else sys_names
        fac = best_matches(variants, fac_pool.name_norm, fac_pool.ccn)
        sysm = best_matches(variants, sys_pool.name_norm, sys_pool.system_id)

        f1 = fac[0][2] if fac else 0
        f2 = fac[1][2] if len(fac) > 1 else 0
        s1 = sysm[0][2] if sysm else 0
        s2 = sysm[1][2] if len(sysm) > 1 else 0
        decision, chosen = "none", []
        auto = MATCH_AUTO_ACCEPT if st else MATCH_AUTO_ACCEPT_NO_STATE
        generic_incident = all(is_generic(v) for v in variants) if variants else True
        ok = not generic_incident
        if ok and fac and f1 >= auto and f1 - f2 >= MATCH_MIN_MARGIN and not is_generic(fac[0][1]):
            decision, chosen = "auto_facility", [("facility", *fac[0])]
        elif ok and sysm and s1 >= auto and s1 - s2 >= MATCH_MIN_MARGIN and not is_generic(sysm[0][1]):
            decision, chosen = "auto_system", [("system", *sysm[0])]
        elif max(f1, s1) >= MATCH_REVIEW_MIN:
            decision = "review"
            chosen = [("facility", *c) for c in fac if c[2] >= MATCH_REVIEW_MIN - 10] + \
                     [("system", *c) for c in sysm if c[2] >= MATCH_REVIEW_MIN - 10]
        for rank, (ctype, cid, cname, score) in enumerate(chosen, 1):
            rows.append({"incident_id": r.incident_id, "decision": decision,
                         "candidate_rank": rank, "candidate_type": ctype,
                         "candidate_id": cid, "candidate_name": cname, "score": round(score, 1)})
        if decision == "none":
            rows.append({"incident_id": r.incident_id, "decision": "none",
                         "candidate_rank": 0, "candidate_type": None, "candidate_id": None,
                         "candidate_name": fac[0][1] if fac else None, "score": round(f1, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Manual review file
# --------------------------------------------------------------------------
def update_review_file(review_rows: pd.DataFrame) -> pd.DataFrame:
    if REVIEW_FILE.exists():
        old = pd.read_csv(REVIEW_FILE, dtype=str)
        new = review_rows[~review_rows.incident_id.isin(old.incident_id)]
        merged = pd.concat([old, new.astype(str).replace({"nan": "", "<NA>": "", "None": ""})],
                           ignore_index=True)
        print(f"review file: kept {old.incident_id.nunique():,} reviewed/pending incidents, "
              f"appended {new.incident_id.nunique():,} new ones")
    else:
        merged = review_rows
        print(f"review file created with {review_rows.incident_id.nunique():,} incidents")
    merged = merged.reindex(columns=REVIEW_COLS)
    merged.to_csv(REVIEW_FILE, index=False)
    return pd.read_csv(REVIEW_FILE, dtype=str)


def expand_system_links(links, members, hosp):
    """A system-level match links the incident to member hospitals at that date
    (OCR: members in the breach's state; ransomware.live: all members). 
    Incidents with no known state produce no system-level links, because expanding
    them to every member of a large system creates many false links."""
    sys_links = links[links.candidate_type == "system"]
    if sys_links.empty:
        return links.iloc[0:0].assign(ccn=pd.Series(dtype=str))
    m = sys_links.merge(members[["ccn", "system_id", "fy_bgn_dt", "fy_end_dt", "state"]],
                        left_on="candidate_id", right_on="system_id", suffixes=("", "_hosp"))
    year = pd.Timedelta(days=365)
    m = m[(m.event_date_est >= m.fy_bgn_dt - year) & (m.event_date_est <= m.fy_end_dt + year)]
    m = m[m.incident_state.notna() & (m.incident_state == m.state)]
    return m.drop_duplicates(["incident_id", "ccn"])


def build_events(links: pd.DataFrame) -> pd.DataFrame:
    """Merge links for the same hospital within DEDUP_WINDOW_DAYS into one attack event."""
    l = links[links.is_hacking | links.is_ransomware].sort_values(["ccn", "event_date_est"]).copy()
    window = pd.Timedelta(days=DEDUP_WINDOW_DAYS)
    ev_ids, cur_ccn, start, n = [], None, None, 0
    for ccn, d in zip(l.ccn, l.event_date_est):
        if ccn != cur_ccn or d - start > window:
            n += 1
            cur_ccn, start = ccn, d
        ev_ids.append(n)
    l["event_id"] = ev_ids
    ev = (l.groupby("event_id")
           .agg(ccn=("ccn", "first"),
                event_date_est=("event_date_est", "min"),
                public_date=("public_date", "min"),
                is_ransomware=("is_ransomware", "max"),
                is_hacking=("is_hacking", "max"),
                facility_level=("match_level", lambda s: (s == "facility").any()),
                sources=("source", lambda s: ",".join(sorted(set(s)))),
                incident_ids=("incident_id", lambda s: ",".join(s)),
                individuals_affected=("individuals_affected", "max"),
                n_records=("incident_id", "size"))
           .reset_index())
    return ev


def main():
    names, hosp, members, sys_names = load_reference()
    ocr = pd.read_parquet(INTERIM / "ocr_breaches.parquet")
    rl = pd.read_parquet(INTERIM / "ransomware_live.parquet")
    ocr = ocr[ocr.is_provider]
    # Many 2021-2023 posts have no country; keep them (non-US names rarely
    # reach the match threshold against US hospital names).
    rl = rl[((rl.country == "US") | rl.country.isna()) & rl.is_healthcare]
    cols = ["incident_id", "source", "entity_name", "state", "public_date", "event_date_est",
            "is_hacking", "is_ransomware", "name_variants"]
    inc = pd.concat([ocr[cols + ["breach_type", "individuals_affected"]],
                     rl[cols].assign(breach_type="ransomware leak-site post",
                                     individuals_affected=np.nan)], ignore_index=True)
    print(f"matching {len(inc):,} incidents against {names.ccn.nunique():,} hospitals "
          f"and {sys_names.system_id.nunique():,} health systems ...")
    res = match_incidents(inc, names, sys_names)
    info = inc.drop(columns="name_variants").rename(columns={"state": "incident_state"})
    res = res.merge(info, on="incident_id", how="left")

    # candidate details for the reviewer
    hinfo = hosp.set_index("ccn")[["city", "state"]]
    res["candidate_city"] = res.candidate_id.map(hinfo.city.to_dict())
    res["candidate_state"] = res.candidate_id.map(hinfo.state.to_dict())

    auto = res[res.decision.str.startswith("auto")]
    auto.drop(columns="decision").to_csv(INTERIM / "match_auto.csv", index=False)
    review = update_review_file(res[res.decision == "review"].assign(accept="", note=""))

    # ---- assemble accepted links ------------------------------------------
    accepted = auto[["incident_id", "candidate_type", "candidate_id", "score"]].assign(method="auto")
    rv = review.copy()
    rv["accept"] = pd.to_numeric(rv["accept"], errors="coerce")
    rejected = rv[rv.accept == 0][["incident_id", "candidate_id"]]
    accepted = accepted.merge(rejected.assign(_rej=1), on=["incident_id", "candidate_id"],
                              how="left")
    accepted = accepted[accepted._rej.isna()].drop(columns="_rej")
    manual_ok = rv[rv.accept == 1][["incident_id", "candidate_type", "candidate_id"]].assign(
        method="manual", score=np.nan)
    manual_ok["candidate_type"] = manual_ok["candidate_type"].replace("", "facility").fillna("facility")
    manual_ok.loc[manual_ok.candidate_type == "facility", "candidate_id"] = \
        manual_ok.loc[manual_ok.candidate_type == "facility", "candidate_id"].str.zfill(6)
    bad = manual_ok.candidate_id.isna() | manual_ok.candidate_id.str.strip().eq("")
    if bad.any():
        print(f"  warning: {int(bad.sum())} manual rows with no candidate_id were ignored")
    manual_ok = manual_ok[~bad]
    links = pd.concat([accepted, manual_ok], ignore_index=True).merge(info, on="incident_id")

    fac = links[links.candidate_type == "facility"].assign(ccn=lambda d: d.candidate_id,
                                                          match_level="facility")
    sysl = expand_system_links(links, members, hosp).assign(match_level="system")
    out_cols = ["ccn", "incident_id", "source", "match_level", "method", "score", "entity_name",
                "incident_state", "public_date", "event_date_est", "breach_type",
                "is_hacking", "is_ransomware", "individuals_affected"]
    all_links = pd.concat([fac[out_cols], sysl.reindex(columns=out_cols)], ignore_index=True)
    # a facility-level link beats a system-level link for the same incident & hospital
    all_links = (all_links.sort_values("match_level")
                          .drop_duplicates(["incident_id", "ccn"], keep="first"))
    all_links.to_parquet(PROCESSED / "hospital_incident_links.parquet", index=False)

    events = build_events(all_links)
    events.to_parquet(PROCESSED / "hospital_attack_events.parquet", index=False)

    dec = res.drop_duplicates("incident_id").groupby(["source", "decision"]).size().unstack(fill_value=0)
    pending = review[pd.to_numeric(review.accept, errors="coerce").isna()].incident_id.nunique()
    rep = [
        "STEP 4  Incident -> hospital matching",
        "decisions per incident (first candidate):",
        dec.to_string(),
        "",
        f"incidents awaiting manual review: {pending:,}  -> {REVIEW_FILE}",
        f"hospital-incident links: {len(all_links):,}  "
        f"(facility-level {int((all_links.match_level == 'facility').sum()):,}, "
        f"system-level {int((all_links.match_level == 'system').sum()):,})",
        f"attack events after de-duplication: {len(events):,} at {events.ccn.nunique():,} hospitals",
        f"  ransomware/extortion events: {int(events.is_ransomware.sum()):,}",
        "  events by estimated year:",
        events.event_date_est.dt.year.value_counts().sort_index().to_string(),
        "",
        f"system-level links expanded to more than one hospital: {int((sysl.groupby('incident_id').ccn.nunique() > 1).sum()):,}",
        "",
        "Matching is the main source of label error: spot-check data/interim/match_auto.csv",
        "and work through the review file before final models.",
    ]
    write_report("s04_match.txt", "\n".join(rep))


if __name__ == "__main__":
    main()
