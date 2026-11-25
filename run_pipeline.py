"""
Run the data-processing pipeline.

    python run_pipeline.py            # all steps
    python run_pipeline.py --from 4   # re-run from step 4 (e.g. after manual match review)
    python run_pipeline.py --only 2   # a single step

Steps
  1  hospitals    CMS POS      -> hospital universe, open/close dates
  2  hcris        cost reports -> finances, health-system membership
  3  incidents    OCR + ransomware.live -> cleaned incident tables
  4  match        incidents -> hospitals (writes data/manual/match_review.csv)
  5  threat_env   monthly national / state threat series (+ CISA KEV)
  6  panel        hospital-month panel with features and labels
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import s01_hospitals, s02_hcris, s03_incidents, s04_match, s05_threat_env, s06_panel  # noqa: E402

STEPS = {1: s01_hospitals, 2: s02_hcris, 3: s03_incidents, 4: s04_match,
         5: s05_threat_env, 6: s06_panel}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--only", type=int)
    a = ap.parse_args()
    todo = [a.only] if a.only else [s for s in STEPS if s >= a.start]
    for s in todo:
        t = time.time()
        print(f"\n===== step {s}: {STEPS[s].__name__} =====", flush=True)
        STEPS[s].main()
        print(f"----- step {s} done in {time.time() - t:.0f}s", flush=True)
