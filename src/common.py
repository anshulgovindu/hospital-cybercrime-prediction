"""Shared helpers: name normalisation, US-state extraction, date utilities."""
import re
import unicodedata

import pandas as pd

# --------------------------------------------------------------------------
# Organisation-name normalisation (used for incident -> hospital matching)
# --------------------------------------------------------------------------
_ABBREV = {
    "HOSP": "HOSPITAL", "HOSPS": "HOSPITALS", "MED": "MEDICAL", "CTR": "CENTER",
    "CNTR": "CENTER", "CENTRE": "CENTER", "MC": "MEDICAL CENTER",
    "REG": "REGIONAL", "RGNL": "REGIONAL", "HLTH": "HEALTH", "HLTHCARE": "HEALTHCARE",
    "SYS": "SYSTEM", "SYST": "SYSTEM", "UNIV": "UNIVERSITY", "MEM": "MEMORIAL",
    "MEML": "MEMORIAL", "CNTY": "COUNTY", "CO": "COUNTY", "CMTY": "COMMUNITY",
    "COMM": "COMMUNITY", "GEN": "GENERAL", "ST": "SAINT", "STE": "SAINTE",
    "MT": "MOUNT", "FT": "FORT", "N": "NORTH", "S": "SOUTH", "E": "EAST",
    "W": "WEST", "DIST": "DISTRICT", "CHILDRENS": "CHILDREN", "CHLDRN": "CHILDREN",
    "HEALTHCARE": "HEALTH CARE", "INST": "INSTITUTE", "SVCS": "SERVICES",
}
_DROP = {
    "THE", "OF", "AND", "INC", "INCORPORATED", "LLC", "LLP", "LP", "PC", "PLLC",
    "CORP", "CORPORATION", "COMPANY", "LTD", "DBA", "D", "B", "A", "AN", "AT",
    "FOR", "IN", "A", "NFP",
}
# Words so common in hospital names that a name made only of these cannot be
# matched automatically (e.g. "MEMORIAL HOSPITAL").
GENERIC_WORDS = {
    "HOSPITAL", "HOSPITALS", "MEDICAL", "CENTER", "CENTERS", "HEALTH", "CARE",
    "REGIONAL", "COMMUNITY", "MEMORIAL", "GENERAL", "SYSTEM", "SYSTEMS",
    "SAINT", "COUNTY", "DISTRICT", "SERVICES", "NETWORK", "CLINIC", "CLINICS",
    "PHYSICIANS", "GROUP", "UNIVERSITY", "CHILDREN", "NORTH", "SOUTH", "EAST",
    "WEST", "VALLEY", "AREA", "CAMPUS", "FOUNDATION", "PARTNERS",
}


def normalize_name(name) -> str:
    """Upper-case, strip accents/punctuation, expand abbreviations, drop legal words."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.upper().replace("&", " AND ").replace("'", "")
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    toks = []
    for t in s.split():
        t = _ABBREV.get(t, t)
        toks.extend(t.split())
    toks = [t for t in toks if t not in _DROP]
    return " ".join(toks)


def name_variants(raw) -> list[str]:
    """
    Split an incident name into matchable alternatives, e.g.
    'ABC Holdings d/b/a Sunrise Hospital (Sunrise Health)' ->
    ['ABC HOLDINGS', 'SUNRISE HOSPITAL', 'SUNRISE HEALTH', <full name>]
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    s = str(raw)
    s = re.sub(r"\s+-\s+[\d,\.]+\s*(records|gb|tb|mb)\b.*$", "", s, flags=re.I)  # RL size suffix
    parts = [s]
    parts += re.findall(r"\(([^)]+)\)", s)
    no_paren = re.sub(r"\([^)]*\)", " ", s)
    parts += re.split(r"\b(?:d/?b/?a|doing business as|on behalf of|f/?k/?a|formerly|aka|a/k/a)\b|[;/]",
                      no_paren, flags=re.I)
    # domain-looking names: 'stjoeshealth.org' -> 'stjoeshealth'
    if re.fullmatch(r"[\w\-\.]+\.(com|org|net|us|edu|health|care)", s.strip(), flags=re.I):
        parts.append(s.strip().rsplit(".", 1)[0].replace("-", " ").replace(".", " "))
    out = []
    for p in parts:
        n = normalize_name(p)
        if len(n) >= 4 and n not in out:
            out.append(n)
    return out


def is_generic(norm_name: str) -> bool:
    toks = [t for t in norm_name.split() if not t.isdigit()]
    return len([t for t in toks if t not in GENERIC_WORDS]) == 0


# --------------------------------------------------------------------------
# US state extraction from free text (ransomware.live descriptions)
# --------------------------------------------------------------------------
STATES = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "DISTRICT OF COLUMBIA": "DC", "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI",
    "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
    "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN", "MISSISSIPPI": "MS",
    "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK",
    "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX",
    "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY", "PUERTO RICO": "PR",
}
_STATE_RE = re.compile(r"\b(" + "|".join(sorted(STATES, key=len, reverse=True)) + r")\b")


def extract_states(text) -> list[str]:
    """Return the distinct US state codes named in a text (full names only)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    t = str(text).upper().replace("WASHINGTON, D.C", "DISTRICT OF COLUMBIA") \
                         .replace("WASHINGTON D.C", "DISTRICT OF COLUMBIA")
    found = []
    for m in _STATE_RE.findall(t):
        code = STATES[m]
        if code not in found:
            found.append(code)
    # "West Virginia" also contains "Virginia"; regex alternation is longest-first
    return found


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------
def to_month(s: pd.Series) -> pd.Series:
    """Datetime series -> monthly Period."""
    return pd.to_datetime(s).dt.to_period("M")


def parse_mdy(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")


def parse_ymd(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype("string").str.slice(0, 8), format="%Y%m%d", errors="coerce")


def write_report(name: str, text: str):
    from config import REPORTS
    p = REPORTS / name
    p.write_text(text)
    print(text)
    print(f"[report written to {p}]")
