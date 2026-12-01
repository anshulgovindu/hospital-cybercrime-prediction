"""MED 264 slide analysis: three-month hospital risk ranking."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PANEL = DATA / "processed/panel_hospital_month.parquet"
DICTIONARY = DATA / "processed/panel_columns.csv"
OCR = DATA / "raw/breach_report.csv"
REVIEW = DATA / "manual/match_review.csv"
LEAK = DATA / "raw/victims.csv"
KEY = ["ccn", "month"]
POS = ["subtype", "ownership_group", "teaching", "rural", "beds_total", "fips_state"]
FINANCE = ["net_patient_revenue", "total_assets", "operating_margin", "occupancy",
           "inpatient_days_annual", "discharges_annual"]
HISTORY = ["prior_count", "months_since_report", "state_peers", "system_peers"]
THREAT = ["ocr_providers_national", "ocr_vendors_national", "ocr_providers_state"]
GROUPS = {"A": POS + ["in_system", "system_size"],
          "A+B": POS + ["in_system", "system_size"] + FINANCE,
          "A+B+C": POS + ["in_system", "system_size"] + FINANCE + HISTORY,
          "A+B+C+D": POS + ["in_system", "system_size"] + FINANCE + HISTORY + THREAT}
CATEGORICAL = ["subtype", "ownership_group", "teaching", "fips_state"]
VALID_FREEZE = pd.Timestamp("2022-01-01")
TEST_FREEZE = pd.Timestamp("2023-01-01")
POS_DELAY = pd.Timedelta(days=120)
OUTCOME_BUFFER = pd.Timedelta(days=75)
TOP_K = 50


def asof(panel, records, exact=False):
    return pd.merge_asof(panel.sort_values("month"), records.sort_values("available"),
                         left_on="month", right_on="available", by="ccn",
                         allow_exact_matches=exact).drop(columns="available")


def lagged_sum(frame, events, by, lags):
    event_counts = events.groupby([*by, "month"], dropna=True).size()
    totals = np.zeros(len(frame), dtype=int)
    for lag in lags:
        lookup = frame[by].assign(month=frame.month - pd.DateOffset(months=lag))
        totals += event_counts.reindex(pd.MultiIndex.from_frame(lookup), fill_value=0).to_numpy()
    return totals


def predictors(panel):
    eligible = panel.pos_backfilled.eq(0) & panel.pos_snapshot_date.lt(panel.month)
    snapshots = panel.loc[eligible, ["ccn", "pos_snapshot_date", *POS]].drop_duplicates(
        ["ccn", "pos_snapshot_date"]).copy()
    snapshots["available"] = snapshots.pos_snapshot_date + POS_DELAY
    fields = [*KEY, "state", "y_hack_3m", "y_hack_3m_facility", "attack_this_month_hack"]
    base = panel.loc[eligible & panel.month.ge("2017-02-01"), fields]
    frame = asof(base, snapshots).dropna(subset="pos_snapshot_date")
    frame["beds_total"] = np.log1p(frame.beds_total)
    frame["fips_state"] = frame.fips_state.replace("", np.nan)
    assert frame.pos_snapshot_date.add(POS_DELAY).lt(frame.month).all()

    fin_keys = ["ccn", "hcris_fy_end", "system_id", *FINANCE]
    reports = panel.loc[panel.hcris_fy_end.notna(), ["month", *fin_keys]].drop_duplicates(fin_keys)
    reports["available"] = pd.concat([reports.month + pd.Timedelta(days=90),
                                      reports.hcris_fy_end + pd.Timedelta(days=365)], axis=1).max(axis=1)
    reports = reports.sort_values(["available", "hcris_fy_end"]).drop_duplicates(
        ["ccn", "available"], keep="last")
    reports = reports[reports.hcris_fy_end.eq(reports.groupby("ccn").hcris_fy_end.cummax())]
    frame = asof(frame, reports.drop(columns="month"))
    frame["in_system"] = frame.system_id.notna().astype(int)
    frame["system_size"] = frame.groupby(["month", "system_id"]).ccn.transform("size").fillna(1)
    for column in ["net_patient_revenue", "total_assets", "inpatient_days_annual", "discharges_annual"]:
        frame[column] = np.sign(frame[column]) * np.log1p(frame[column].abs())

    history = panel.groupby("ccn").prior_attacks_self
    change = history.diff().fillna(panel.prior_attacks_self)
    if not change.isin([0, 1]).all():
        raise ValueError("The source history has increments that cannot identify individual report months.")
    reports = panel.loc[change.eq(1), [*KEY, "months_since_prior_attack"]].copy()
    report_month = reports.month.dt.to_period("M").array - reports.months_since_prior_attack.astype(int).to_numpy()
    reports["report_month"] = pd.PeriodIndex(report_month).to_timestamp()
    reports = reports[["ccn", "report_month"]].drop_duplicates().sort_values(["ccn", "report_month"])
    reports["available"] = reports.report_month + pd.DateOffset(months=2)
    reports["prior_count"] = reports.groupby("ccn").cumcount() + 1
    frame = asof(frame, reports, exact=True)
    frame["prior_count"] = frame.prior_count.fillna(0)
    frame["months_since_report"] = ((frame.month.dt.year - frame.report_month.dt.year) * 12
                                    + frame.month.dt.month - frame.report_month.dt.month)
    # Peers are assigned using membership available when the report clears its buffer.
    event_keys = reports[["ccn", "available"]].rename(columns={"available": "month"})
    state = panel.drop_duplicates("ccn").set_index("ccn").state
    event_keys["state"] = event_keys.ccn.map(state)
    event_keys = event_keys.merge(frame[KEY + ["system_id"]], on=KEY, how="left", validate="many_to_one")
    for by, name in [("state", "state_peers"), ("system_id", "system_peers")]:
        peer_events = event_keys.dropna(subset=by)
        total = lagged_sum(frame, peer_events, [by], range(6))
        self_count = lagged_sum(frame, peer_events, ["ccn", by], range(6))
        frame[name] = total - self_count
        assert frame[name].ge(0).all()

    raw = pd.read_csv(OCR, dtype=str)
    raw.columns = ["name", "state", "type", "affected", "submission", "breach", "location",
                   "associate", "description"]
    submitted = pd.to_datetime(raw.submission, format="%m/%d/%Y", errors="raise")
    hack = raw.breach.str.contains("Hacking/IT", na=False)
    raw["provider"] = hack & raw.type.eq("Healthcare Provider")
    raw["vendor"] = hack & raw.associate.eq("Yes")
    raw["state"] = raw.state.str.strip().str.upper()
    raw["month"] = (submitted + pd.Timedelta(days=30)).dt.to_period("M").dt.to_timestamp()
    raw["national"] = frame["national"] = 1
    frame["ocr_providers_national"] = lagged_sum(frame, raw[raw.provider], ["national"], range(1, 4))
    frame["ocr_vendors_national"] = lagged_sum(frame, raw[raw.vendor], ["national"], range(1, 4))
    frame["ocr_providers_state"] = lagged_sum(frame, raw[raw.provider], ["state"], range(1, 7))
    return frame.reset_index(drop=True), {
        "eligible_before_pos_release_guard": len(base),
        "linked_report_month_keys_recovered": len(reports),
        "ocr_provider_hacking_reports": int(raw.provider.sum()),
        "ocr_latest_submission": str(submitted.max().date()),
    }


def model(fields, family, setting):
    cat = [c for c in fields if c in CATEGORICAL]
    num = [c for c in fields if c not in cat]
    numeric = SimpleImputer(strategy="median", add_indicator=True)
    if family == "logistic":
        numeric = make_pipeline(numeric, StandardScaler())
    encoder = ColumnTransformer([
        ("num", numeric, num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    if family == "logistic":
        estimator = LogisticRegression(C=setting, max_iter=500)
    else:
        estimator = XGBClassifier(max_depth=setting, n_estimators=120, learning_rate=.05,
                                  tree_method="hist", n_jobs=4, random_state=0)
    return make_pipeline(encoder, estimator)


def rank_metrics(rows, p):
    y = rows.y
    return dict(rows=len(rows), positives=int(y.sum()), auroc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p), brier=brier_score_loss(y, p),
                mean_predicted=float(np.mean(p)), observed_rate=float(y.mean()))


def top50(rows, scores):
    """Allocate fractional credit for ties at rank 50, including the constant baseline."""
    results = []
    for month, g in rows.assign(score=scores).groupby("month"):
        k = min(TOP_K, len(g))
        cutoff = g.score.nlargest(k).iloc[-1]
        above = g.score.gt(cutoff)
        tied = g.score.eq(cutoff)
        hits = g.loc[above, "y"].sum() + (k - above.sum()) * g.loc[tied, "y"].mean()
        results.append(dict(month=month, eligible=len(g), positives=int(g.y.sum()),
                            slots=k, positive_windows_at_k=hits, precision_at_k=hits/k))
    return pd.DataFrame(results)


def write_plots(by_month, calibration, selected, out):
    labels = ["prevalence", selected]
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for name in labels:
        part = by_month[by_month.model.eq(name)]
        ax.plot(part.month, part.positive_windows_at_k, marker=".", label=name)
    ax.set(ylabel="Positive windows in top 50", xlabel="Test month")
    ax.legend()
    fig.savefig(out / "monthly_top50.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    end = calibration[["predicted", "observed"]].max().max()
    ax.plot([0, end], [0, end], "--", c=".6")
    for name in labels:
        part = calibration[calibration.model.eq(name)]
        ax.plot(part.predicted, part.observed, "o-", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive rate")
    ax.legend()
    fig.savefig(out / "calibration.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    out = parser.parse_args().out
    panel = pd.read_parquet(PANEL).sort_values(KEY, ignore_index=True)
    if list(panel.columns) != pd.read_csv(DICTIONARY).column.tolist():
        raise ValueError("Panel schema disagrees with data dictionary.")
    if panel.duplicated(KEY).any() or panel[KEY].isna().any().any():
        raise ValueError("Panel has invalid hospital-month keys.")
    if not panel.month.dt.is_month_start.all() or panel.groupby("ccn").month.diff().dt.days.gt(31).any():
        raise ValueError("Expected first-of-month landmarks with no internal CCN gaps.")
    labels = ["y_hack_3m", "y_hack_3m_facility", "attack_this_month_hack"]
    if not panel[labels].isin([0, 1]).all().all() or panel.y_hack_3m_facility.gt(panel.y_hack_3m).any():
        raise ValueError("Invalid incident labels.")

    frame, audit = predictors(panel)
    frame["y"] = frame.y_hack_3m
    maturity = frame.month + pd.DateOffset(months=4) + OUTCOME_BUFFER
    stages = {
        "train": frame[frame.month.lt(VALID_FREEZE) & maturity.le(VALID_FREEZE)],
        "validation": frame[frame.month.ge(VALID_FREEZE) & maturity.le(TEST_FREEZE)],
        "test": frame[frame.month.ge(TEST_FREEZE) & maturity.le(pd.Timestamp(audit["ocr_latest_submission"]))],
    }
    train, val, test = stages.values()
    development = frame[maturity.le(TEST_FREEZE)].copy()
    if any(part.y.nunique() != 2 for part in [*stages.values(), development]):
        raise ValueError("Each split needs positive and negative windows.")
    assert len(development) > len(train) + len(val)
    assert test.month.max() == panel.month.max()
    out.mkdir(parents=True, exist_ok=False)
    review = pd.read_csv(REVIEW, dtype=str)
    leak = pd.read_csv(LEAK, dtype=str)
    audit.update(
        commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (PANEL, DICTIONARY, OCR, REVIEW, LEAK)},
        panel_rows=len(panel), panel_hospitals=panel.ccn.nunique(), eligible_rows=len(frame),
        eligible_hospitals=frame.ccn.nunique(), review_candidate_rows=len(review),
        review_incidents=review.incident_id.nunique(), accepted_review_rows=int(review.accept.eq("1").sum()),
        rejected_review_rows=int(review.accept.eq("0").sum()), undecided_review_rows=int(review.accept.isna().sum()),
        raw_leak_posts=len(leak), test_facility_positive_windows=int(test.y_hack_3m_facility.sum()),
        linked_test_hospital_event_months=int(test.attack_this_month_hack.sum()),
        exact_link_artifacts_present=sorted(p.name for p in (DATA / "processed").glob("*event*.parquet")),
        pos_release_guard_days=POS_DELAY.days, outcome_buffer_days=OUTCOME_BUFFER.days,
        splits={name: dict(rows=len(part), hospitals=part.ccn.nunique(), positives=int(part.y.sum()),
                          first=str(part.month.min().date()), last=str(part.month.max().date()))
                for name, part in {**stages, "refit": development}.items()},
        groups=GROUPS)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({name: part[GROUPS["A+B+C+D"]].isna().mean()
                  for name, part in stages.items()}).to_csv(out / "missingness.csv")
    validation, models, scores = [], {}, {"prevalence": np.full(len(test), development.y.mean())}
    val_baseline = rank_metrics(val, np.full(len(val), train.y.mean()))
    for group, fields in GROUPS.items():
        for family, grid in [("logistic", (.1, 1.)), ("boosting", (2, 3))]:
            name = f"{family} {group}"
            candidates = []
            for setting in grid:
                fitted = model(fields, family, setting).fit(train[fields], train.y)
                metrics = rank_metrics(val, fitted.predict_proba(val[fields])[:, 1])
                record = dict(model=name, group=group, family=family, setting=setting, **metrics)
                validation.append(record)
                candidates.append(record)
            best = max(candidates, key=lambda r: r["average_precision"])
            models[name] = best
            print(name, best["setting"], f"{best['average_precision']:.5f}", flush=True)
    selected = max(models.values(), key=lambda r: r["average_precision"])["model"]
    for name, candidate in models.items():
        fields = GROUPS[candidate["group"]]
        refit = model(fields, candidate["family"], candidate["setting"]).fit(
            development[fields], development.y)
        scores[name] = refit.predict_proba(test[fields])[:, 1]
    pd.DataFrame([dict(model="prevalence", **val_baseline), *validation]).to_csv(
        out / "validation_search.csv", index=False)

    test_metrics, months, bins = [], [], []
    for name, p in scores.items():
        monthly = top50(test, p).assign(model=name)
        observed, predicted = calibration_curve(test.y, p, n_bins=10, strategy="quantile")
        test_metrics.append(dict(model=name, validation_winner=name == selected,
                                 **rank_metrics(test, p),
                                 top50_hits=float(monthly.positive_windows_at_k.sum()),
                                 top50_slots=int(monthly.slots.sum()),
                                 top50_precision=float(monthly.positive_windows_at_k.sum()/monthly.slots.sum()),
                                 mean_hits_per_month=float(monthly.positive_windows_at_k.mean())))
        months.append(monthly)
        bins.append(pd.DataFrame({"model": name, "predicted": predicted, "observed": observed}))
    metrics = pd.DataFrame(test_metrics)
    per_month, calibration = pd.concat(months), pd.concat(bins)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    per_month.to_csv(out / "monthly_top50.csv", index=False)
    calibration.to_csv(out / "calibration.csv", index=False)
    write_plots(per_month, calibration, selected, out)
    print(f"Validation winner: {selected}", flush=True)
    print(metrics.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
