# hospital-cybercrime-prediction

Predicting cyberattacks on US hospitals: a hospital-month panel built from CMS
Provider of Services files, CMS cost reports (HCRIS), the HHS OCR breach portal,
ransomware.live leak-site posts and the CISA KEV catalogue.

## Setup

```bash
pip install -r requirements.txt
python run_pipeline.py            # all steps, ~3 minutes
python run_pipeline.py --from 4   # re-run after editing data/manual/match_review.csv
```

## Raw data expected in `data/raw/`

| Path | Source |
|---|---|
| `cms providers/<YYYY-QN>/*.csv` | CMS POS "Hospital & Non-Hospital" quarterly files (one CSV per folder) |
| `cms cost reports/HOSP10FY<YYYY>/HOSP10_<YYYY>_{rpt,nmrc,alpha}.csv` | HCRIS hospital form 2552-10 |
| `breach_report.csv` | HHS OCR breach portal export (current + archive) |
| `victims.csv` | ransomware.live victims export |
| `KEV_catalog.csv` | CISA Known Exploited Vulnerabilities |

## Pipeline

| Step | Script | Main output |
|---|---|---|
| 1 | `src/s01_hospitals.py` | `data/processed/hospitals.parquet`: short-term, children's and critical access hospitals open at any time since 2016, with open/close dates |
| 2 | `src/s02_hcris.py` | `data/processed/hcris_financials.parquet`: finances, size and health-system id per cost report, with the date it became public |
| 3 | `src/s03_incidents.py` | `data/interim/ocr_breaches.parquet`, `data/interim/ransomware_live.parquet` |
| 4 | `src/s04_match.py` | `data/processed/hospital_attack_events.parquet`: incidents linked to hospitals (CCN) and de-duplicated; `data/manual/match_review.csv` |
| 5 | `src/s05_threat_env.py` | monthly national and state threat series (OCR, leak sites, KEV) |
| 6 | `src/s06_panel.py` | **`data/processed/panel_hospital_month.parquet`**, the analysis table, plus `panel_columns.csv` (data dictionary) |

QC summaries for every step are written to `reports/`. All assumptions (date
lags, thresholds, sample, cost-report cell locations) are in `src/config.py`.

## The analysis table

One row per hospital (`ccn`) per month (`month`, 2016-01 to 2025-12).

* **Labels**: `y_{hack,ransom}_{1,3,6}m` = attack *starts* in the next 1/3/6
  months; `*_facility` variants exclude system-wide assignments.
* **Features** use only information public **before** the month: POS
  characteristics (latest quarterly snapshot), cost-report finances (latest
  report past its public date), the hospital's own attack history, attacks on
  peers in the same state or system, and national/state threat activity.
* `in_recovery = 1` marks the attack month and the following 5 months; drop these rows when training.
* `split` gives a time split: train ≤ 2021, valid 2022, test 2023–2025.

## Manual review (important)

Step 4 matches incident names to hospitals automatically when the match is
clear. Uncertain cases go to `data/manual/match_review.csv`: put `1` in
`accept` for correct candidates, then re-run from step 4. This file is never
overwritten. Spot-check `data/interim/match_auto.csv` too. Matching is the
largest source of label error.

## Known limitations

* OCR gives only the report date; attack start is estimated as report date − 60 days.
* OCR descriptions rarely say "ransomware" before ~2019, and ransomware.live
  coverage of US healthcare is thin before 2024. `y_ransom_*` is therefore not
  comparable over time; `y_hack_*` is more consistent.
* ransomware.live has no state field; it is inferred from the description when possible.
* KEV features are missing before 2022 (the catalogue began in Nov 2021).
* THREAT database, AHA survey and internet-scan data are not included.
