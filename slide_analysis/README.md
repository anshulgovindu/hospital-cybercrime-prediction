# MED 264 monthly ranking analysis

The single script follows slides 5 and 7–12 of the MED 264 project deck.
The estimand is the chance of a linked hacking/IT or ransomware incident
with estimated onset in months t+1 through t+3, as scored at the start of
month t. The positive labels come from the bundled broad hacking/IT
column. The slide deck's counts and reported winner describe a reference
run. This analysis computes its own cohort and chooses its own winner.

## Run

From the fresh checkout with Python 3.12 and the packages in
../modeling/requirements.txt, run the command below. Use a new output
directory for each invocation.

    python slide_analysis/analysis.py --out slide_analysis/new_results

The completed run is in [results](results). No other project scripts are
imported. The script reads the checked-in panel, dictionary, manual
review decisions, OCR export, and leak-site export. Existing runs are
used only for context.

## Results

Validation selected **XGBoost A** (AP 1.67%), while the deck's reference
run selected A+B+C. On the 2023–2025 test set, 535 of 166,515 windows
were positive (0.32%). Restricting those windows to facility-only labels
leaves 327 positives. The archived panel has 5,510 hospitals and the
release guard yields 491,420 eligible hospital-months from May 2017.

| Model | Test AUROC | Test AP | Test Brier | Positive windows in monthly top 50 |
| --- | ---: | ---: | ---: | ---: |
| Prevalence baseline | 0.500 | 0.32% | 0.003203 | 5.75 expected |
| Logistic A | 0.644 | 0.60% | 0.003212 | 0.00 |
| XGBoost A | 0.694 | 1.28% | 0.003210 | 62.00 |
| XGBoost A+B | 0.686 | 0.88% | 0.003215 | 30.00 |
| XGBoost A+B+C | 0.688 | 0.69% | 0.003246 | 19.00 |
| XGBoost A+B+C+D | 0.664 | 0.53% | 0.003371 | 14.83 expected |

XGBoost A ranked positive windows better than the prevalence baseline.
It averaged 1.72 positive windows per monthly top 50 (3.44% precision),
versus 0.16 per month expected from random selection. Sixty of its 62
positive selections occurred in six test months. Overlapping labels
and system attribution can repeat a linked incident across windows.
Its mean predicted risk was 0.34%, versus 0.32% observed, and its Brier
score was slightly worse than the prevalence baseline. The incremental
boosting blocks each lowered test AP on this cohort. The cumulative
design measures each block's contribution given the earlier blocks.

## Method

- **A** uses hospital subtype, ownership, teaching, rural status, total
  beds, state, and estimated available system membership and size.
- **B** adds net patient revenue, total assets, operating margin, occupancy,
  annual inpatient days, and annual discharges.
- **C** adds count and recency of earlier linked reports and six-month
  state and system peer counts, excluding the hospital's own reports.
- **D** adds lagged national provider and business-associate OCR counts
  and state provider counts. These measure aggregate reporting activity.

POS uses a strict prior-snapshot check and the existing 120-day
publication guard. This moves the earliest US hospital landmarks from
the slide's February 2017 start to May 2017. Finance and system
membership use the later of 90 days after first panel appearance and one
year after fiscal year end. These assumptions do not establish actual
public release dates. Linked report months are recovered from changes
in the archived history count and receive an extra full-month buffer.
OCR aggregate counts impose a 30-day submission buffer and use
completed months. Attacks and recovery flags are excluded from the
predictors and eligibility rules. The leak-site records contribute
through the existing linked labels and history.

Each window must finish three outcome months and a 75-day reporting
buffer before the next freeze. Training ends June 2021, validation
covers January–June 2022, and testing covers January 2023–December
2025. Selection uses pooled validation average precision. Logistic
regression tries C of 0.1 and 1. XGBoost tries depth 2 and 3 with 120
rounds. Each block and family is refit with its selected setting on
all rows with labels estimated mature by January 2023, including
previously purged months that had since matured. The prevalence
baseline uses the refit cohort's positive rate. Test calibration is
measured on the refit probabilities.

Monthly top-50 yield counts linked positive windows among the 50
highest scores. Scores tied at rank 50 receive their expected share
under a random tie-break. The same hospital or incident may contribute
multiple monthly windows. The results are retrospective and
descriptive, and no threshold for deployment is selected.

## Outputs

- [Validation search](results/validation_search.csv) and [test metrics](results/test_metrics.csv)
- [Monthly top-50 detail](results/monthly_top50.csv) and [top-50 plot](results/monthly_top50.png)
- [Calibration bins](results/calibration.csv) and [calibration plot](results/calibration.png)
- [Input audit and cohort counts](results/audit.json) and [feature missingness](results/missingness.csv)

The original record-level match and event files were unavailable. The
audit covers the current checked-in panel and the review candidates.
The slide's direct, system, and organizational linkage counts need
those record-level files to reproduce. Facility-only positive windows
provide a check on system attribution. The reporting tail is used as a
follow-up bound and does not establish completeness.
