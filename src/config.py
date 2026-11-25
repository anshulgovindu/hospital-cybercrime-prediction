"""
Central configuration for the hospital cyberattack prediction pipeline.

Every assumption that affects the analysis (date lags, thresholds, sample
definition, variable locations in the cost reports) lives here so it can be
changed in one place and reported in the methods section.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"        # cleaned single-source tables (regenerable)
PROCESSED = DATA / "processed"    # analysis-ready tables
MANUAL = DATA / "manual"          # hand-reviewed inputs (NOT regenerated)
REPORTS = ROOT / "reports"        # QC summaries written by the scripts

POS_DIR = RAW / "cms providers"          # one sub-folder per quarter, e.g. 2024-Q4/
HCRIS_DIR = RAW / "cms cost reports"     # one sub-folder per year, e.g. HOSP10FY2024/
OCR_FILE = RAW / "breach_report.csv"     # HHS OCR breach portal export
RL_FILE = RAW / "victims.csv"            # ransomware.live victims export
KEV_FILE = RAW / "KEV_catalog.csv"       # CISA Known Exploited Vulnerabilities

for _p in (INTERIM, PROCESSED, MANUAL, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Study window
# --------------------------------------------------------------------------
# First and last *prediction* month in the panel. PANEL_END is set well before
# the download date (Nov 2026) so that (a) the 6-month label horizon is fully
# observed and (b) breaches have had time to be reported to OCR (up to ~60
# days after discovery, often longer in practice).
PANEL_START = "2016-01"
PANEL_END = "2025-12"

LABEL_HORIZONS = [1, 3, 6]   # months ahead; 3 is the primary outcome

# Time-based split (by prediction month). Labels near a boundary look up to 6
# months ahead, so leave a gap or drop the last months of train when tuning.
TRAIN_END = "2021-12"
VALID_END = "2022-12"        # test = months after VALID_END up to PANEL_END
RECOVERY_MONTHS = 6          # months after an attack flagged as "in recovery"

# --------------------------------------------------------------------------
# Hospital sample (CMS Provider of Services codes)
# --------------------------------------------------------------------------
POS_HOSPITAL_CATEGORY = "01"                 # PRVDR_CTGRY_CD 01 = Hospital
HOSPITAL_SUBTYPES = {                        # PRVDR_CTGRY_SBTYP_CD
    "01": "short_term",
    "06": "childrens",
    "11": "critical_access",
}

# POS general control type (hospital section of the record layout)
OWNERSHIP_MAP = {
    "01": "nonprofit_church",
    "02": "nonprofit_private",
    "03": "nonprofit_other",
    "04": "for_profit",
    "05": "gov_federal",
    "06": "gov_state",
    "07": "gov_local",
    "08": "gov_hospital_district",
    "09": "physician_owned",
    "10": "tribal",
}
OWNERSHIP_GROUP = {
    "nonprofit_church": "nonprofit", "nonprofit_private": "nonprofit",
    "nonprofit_other": "nonprofit", "for_profit": "for_profit",
    "physician_owned": "for_profit", "gov_federal": "government",
    "gov_state": "government", "gov_local": "government",
    "gov_hospital_district": "government", "tribal": "government",
}
# MDCL_SCHL_AFLTN_CD: 1=major, 2=limited, 3=graduate, 4=no affiliation
TEACHING_MAP = {"1": "major", "2": "limited", "3": "graduate", "4": "none"}

# --------------------------------------------------------------------------
# Cost reports (HCRIS, form CMS-2552-10)
# --------------------------------------------------------------------------
HCRIS_RPT_COLS = [
    "rpt_rec_num", "prvdr_ctrl_type_cd", "prvdr_num", "npi", "rpt_stus_cd",
    "fy_bgn_dt", "fy_end_dt", "proc_dt", "initl_rpt_sw", "last_rpt_sw",
    "trnsmtl_num", "fi_num", "adr_vndr_cd", "fi_creat_dt", "util_cd",
    "npr_dt", "spec_ind", "fi_rcpt_dt",
]
HCRIS_DATA_COLS = ["rpt_rec_num", "wksht_cd", "line_num", "clmn_num", "value"]

# (worksheet, line, column) for each numeric variable. Checked against FY2023
# medians (e.g. total assets G line 36 == total liabilities + fund balance
# G line 60). "Flow" variables are annualised by reporting-period length.
HCRIS_NUMERIC = {
    # Worksheet S-3 Part I, line 14 = hospital total
    "beds_hcris":                 ("S300001", "01400", "00200"),
    "bed_days_available":         ("S300001", "01400", "00300"),
    "inpatient_days":             ("S300001", "01400", "00800"),
    "fte_employees":              ("S300001", "01400", "01000"),
    "discharges":                 ("S300001", "01400", "01500"),
    # Worksheet G-3 Statement of revenues and expenses
    "total_patient_revenue":      ("G300000", "00100", "00100"),
    "contractual_allowances":     ("G300000", "00200", "00100"),
    "net_patient_revenue":        ("G300000", "00300", "00100"),
    "total_operating_expenses":   ("G300000", "00400", "00100"),
    "net_income_patient_services": ("G300000", "00500", "00100"),
    "other_income":               ("G300000", "02500", "00100"),
    "net_income":                 ("G300000", "02900", "00100"),
    # Worksheet G Balance sheet (column 1 = general fund)
    "cash":                       ("G000000", "00100", "00100"),
    "temporary_investments":      ("G000000", "00200", "00100"),
    "total_current_assets":       ("G000000", "01100", "00100"),
    "total_assets":               ("G000000", "03600", "00100"),
    "total_current_liabilities":  ("G000000", "04500", "00100"),
    "total_liabilities":          ("G000000", "05100", "00100"),
}
HCRIS_FLOW_VARS = [
    "inpatient_days", "discharges", "total_patient_revenue",
    "contractual_allowances", "net_patient_revenue", "total_operating_expenses",
    "net_income_patient_services", "other_income", "net_income",
    "bed_days_available",
]
# Worksheet S-2 Part I, lines 140-141: home office (health system) chain
HCRIS_ALPHA = {
    "home_office_flag":  ("S200001", "14000", "00100"),   # Y/N
    "home_office_chain": ("S200001", "14000", "00200"),   # chain number = system id
    "home_office_name":  ("S200001", "14100", "00100"),
}
# A cost report is treated as publicly available this many days after CMS
# receives it (FI_RCPT_DT). If the receipt date is missing, fall back to
# fiscal-year end + HCRIS_FALLBACK_LAG_DAYS.
HCRIS_PUBLIC_LAG_DAYS = 90
HCRIS_FALLBACK_LAG_DAYS = 270

# --------------------------------------------------------------------------
# Incident dates
# --------------------------------------------------------------------------
# OCR only gives the submission date. Estimated attack start =
# submission date - OCR_REPORT_LAG_DAYS. (HIPAA allows up to 60 days after
# discovery; many reports are later, so this is conservative.)
OCR_REPORT_LAG_DAYS = 60
# ransomware.live gives the leak-site post date. Groups usually post 1-3
# weeks after encryption/exfiltration.
RL_POST_LAG_DAYS = 14
# Records of the same hospital from different sources within this many days
# are merged into one attack event.
DEDUP_WINDOW_DAYS = 120

# Breach description text that marks an OCR *hacking/IT* breach as
# ransomware/extortion. ("encrypt" alone is not used: theft reports often say
# a laptop "was not encrypted".)
RANSOM_REGEX = (r"ransom|extort|encryption attack|malicious encryption|encryption of"
                r"|encrypted (?:its |their |the |certain |some )?(?:server|system|network|file|data|computer)"
                r"|leak site|threat actor group")

# ransomware.live only labels sectors reliably from 2024; before that most
# posts have no healthcare label. Posts whose victim name matches this pattern
# are also treated as healthcare.
RL_HEALTH_NAME_REGEX = (r"hospital|medical|health|clinic|surgery|surgical|physician|orthop"
                        r"|pediatr|rehab|cardio|oncolog|radiolog|imaging|behavioral|hospice"
                        r"|nursing|med ctr|medical center")

# --------------------------------------------------------------------------
# Name matching (incident -> hospital)
# --------------------------------------------------------------------------
MATCH_AUTO_ACCEPT = 93     # score >= this (and unambiguous) -> accepted automatically
MATCH_AUTO_ACCEPT_NO_STATE = 97   # stricter when the incident's state is unknown (nationwide search)
MATCH_REVIEW_MIN = 80      # scores in [REVIEW_MIN, AUTO_ACCEPT) -> manual review file
MATCH_MIN_MARGIN = 3       # best must beat 2nd-best candidate by this much to auto-accept

# --------------------------------------------------------------------------
# CISA KEV: internet-facing "edge" products commonly used for initial access
# --------------------------------------------------------------------------
KEV_EDGE_VENDORS = [
    "fortinet", "citrix", "ivanti", "pulse secure", "palo alto networks",
    "cisco", "sonicwall", "f5", "progress", "fortra", "accellion",
    "connectwise", "kaseya", "zoho", "vmware", "barracuda", "sophos",
    "watchguard", "zyxel", "checkpoint", "check point", "juniper",
    "simplehelp", "beyondtrust", "atlassian",
]
# Products from other vendors that are also internet-facing entry points
# (matched against the KEV "product" field, case-insensitive).
KEV_EDGE_PRODUCT_KEYWORDS = [
    "exchange server", "moveit", "goanywhere", "screenconnect",
    "remote desktop", "rd gateway",
]
