
import os
import re
import json
import signal
import unicodedata
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pdfplumber
import pandas as pd
from tqdm import tqdm

from src import (
    MAX_YEAR,
    MIN_YEAR,
    RAW_DIR,
    RAW_EXTRACTED_PATH,
    assert_valid_year,
    ensure_dirs,
    get_logger,
)

logger = get_logger("extractor", "extraction.log")

# ── Stable output schema ───────────────────────────────────────────────────────
# cleaner.py reads exactly these column names in this order
RAW_COLUMNS: List[str] = [
    "year",
    "week",
    "outbreak_id_raw",
    "state_raw",
    "district_raw",
    "disease_raw",
    "cases_raw",
    "deaths_raw",
    "hospitalized_raw",
    "recovered_raw",
    "start_date_raw",
    "report_date_raw",
    "status_raw",
    "comments_raw",
    "source_pdf",
    "page_num",
    "extraction_method",
]

# ── FIX #4: Expanded header synonyms — original + COVID-era additions ──────────
KNOWN_HEADERS: Dict[str, List[str]] = {
    "state": [
        "state", "states", "state/ut", "state/ ut", "state /ut",
        "state/ut name", "name of state", "name of state/ut", "state name",
    ],
    "district": [
        "district", "dist.", "districts", "name of district",
        "district name", "dist",
    ],
    "disease": [
        "disease", "illness", "disease/illness", "disease/ illness",
        "disease/illness name", "name of disease/illness",
        "name of disease", "disease & illness",
        # FIX #4: COVID-era variants
        "type of illness", "nature of illness", "disease/syndrome",
    ],
    "cases": [
        "cases", "affected", "no. of cases", "number of cases",
        "cases reported", "total cases", "no. of affected",
        # FIX #4: COVID-era primary count columns
        "confirmed", "positive", "total positive", "lab confirmed",
        "suspected", "no. of suspected", "no. of cases (suspected)",
    ],
    "deaths": [
        "deaths", "died", "no. of deaths", "number of deaths",
        "deaths reported", "death", "fatalities", "total deaths",
        # FIX #4: COVID-era
        "deceased", "no. of deaths (cfr)", "no. of deaths/cfr",
    ],
    "hospitalized": [
        # FIX #4: COVID-era + SARI/ILI/ARI surveillance
        "hospitalized", "hospitalised", "admitted", "no. hospitalised",
        "sari", "ili", "ari",
        "severe acute respiratory", "influenza like", "acute respiratory",
    ],
    "recovered": [
        # FIX #4: COVID-era recovery/discharge column
        "recovered", "discharged", "cured", "no. recovered",
    ],
    "start_date": [
        "date of start of outbreak", "outbreak start date", "start date",
        "date of onset", "date of 1st case", "date of first case",
        "date of commencement", "date of start",
    ],
    "report_date": [
        "date of reporting", "reporting date", "date reported",
        "date of report",
    ],
    "status": [
        "current status", "status", "outbreak status", "report status",
        "reporting status",
    ],
    "comments": [
        "comments", "action taken", "comments/action taken", "remarks",
        "actions", "response", "action taken/remarks",
    ],
    "outbreak_id": [
        "unique id", "outbreak id", "id", "s.no", "sl.no", "serial no",
        "s. no", "sr. no", "no.", "serial number",
    ],
}

# ── FIX #5: COVID dashboard detection ─────────────────────────────────────────
_DASHBOARD_SIGNALS: List[str] = [
    "total confirmed", "active cases", "total recovered", "total deceased",
    "daily new cases", "cumulative", "doubling rate", "positivity rate",
    "tests conducted", "samples tested", "vaccination", "total active",
    "state wise", "district wise covid",
]
_DASHBOARD_THRESHOLD = 2   # ≥2 signals in first 4 rows → it's a dashboard

# COVID / SARI / ILI / ARI disease name normalisation
_COVID_ALIASES: Dict[str, str] = {
    "covid-19":                          "COVID-19",
    "covid":                             "COVID-19",
    "corona":                            "COVID-19",
    "coronavirus":                       "COVID-19",
    "sars-cov-2":                        "COVID-19",
    "novel coronavirus":                 "COVID-19",
    "2019-ncov":                         "COVID-19",
    "sari":                              "SARI",
    "severe acute respiratory infection":"SARI",
    "ili":                               "ILI",
    "influenza like illness":            "ILI",
    "ari":                               "ARI",
    "acute respiratory infection":       "ARI",
}

# Rows containing these signals are section headers / footers — skip them
_SKIP_SIGNALS: List[str] = [
    "reporting status", "(including nil report)", "submitted outbreak",
    "district wise disease", "name of district", "disease/ illness",
    "disease/illness", "comments/action taken", "no. of cases",
]


# ── FIX #9: Per-PDF timeout (Linux / macOS only) ───────────────────────────────
@contextmanager
def _pdf_timeout(seconds: int = 120):
    """Raise TimeoutError if PDF extraction exceeds `seconds`."""
    def _handler(signum, frame):
        raise TimeoutError(f"PDF extraction exceeded {seconds}s")
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(seconds)
        yield
    except AttributeError:
        yield   # Windows: SIGALRM unavailable — skip guard
    finally:
        try:
            signal.alarm(0)
        except AttributeError:
            pass


# ── Cell-level helpers ─────────────────────────────────────────────────────────

def _normalize_cell(cell: Any) -> str:
    """
    FIX #7: Return "" for None instead of "None".
    FIX #2: Unwrap pdfplumber merged-cell tuples (text is last element).
    """
    if cell is None:
        return ""
    if isinstance(cell, (list, tuple)):
        cell = cell[-1] if cell else ""
        if cell is None:
            return ""
    s = re.sub(r"\s+", " ", str(cell).replace("\n", " ").strip())
    if s.lower() in {"none", "nan", "n/a", "nil", "-", "—", "--", "na"}:
        return ""
    return s


def _norm(val: Any) -> str:
    """
    FIX #13: NFKD Unicode normalisation + lowercase + collapsed whitespace.
    Fixes garbled state names produced by old PDF fonts.
    """
    if not val:
        return ""
    text = unicodedata.normalize("NFKD", str(val))
    return re.sub(r"\s+", " ", text.strip().lower())


def _normalise_disease(raw: str) -> str:
    """Map COVID/SARI/ILI/ARI variants to canonical names."""
    key = re.sub(r"\s+", " ", raw.strip().lower())
    return _COVID_ALIASES.get(key, raw.strip())


# ── normalize_header (from original — enhanced with FIX #13) ──────────────────

def normalize_header(header_text: str) -> Optional[str]:
    """
    Normalize a raw PDF header cell to a canonical column name.
    Kept from original extractor; uses _norm() for Unicode safety.
    """
    if not header_text:
        return None

    # FIX #13: Unicode-safe normalization
    text = _norm(header_text)
    text_clean = re.sub(r"[^\w\s/]", "", text)
    text_clean = " ".join(text_clean.split())

    for standard_name, variants in KNOWN_HEADERS.items():
        for variant in variants:
            v = _norm(variant)
            if v in text_clean or text_clean in v:
                return standard_name

    # Fallback patterns from original
    if re.search(r"s\.?\s*no|sl\.?\s*no|serial", text_clean):
        return "outbreak_id"
    if "ut" in text_clean and "state" in text_clean:
        return "state"
    if "name" in text_clean and "disease" in text_clean:
        return "disease"
    if re.search(r"no\.?\s+cases", text_clean):
        return "cases"
    if re.search(r"no\.?\s+deaths", text_clean):
        return "deaths"
    return None


# ── Value cleaner (from original — kept intact) ────────────────────────────────

def clean_extracted_value(value: str, column_type: str) -> Any:
    """
    Clean extracted values by column type.
    Numeric columns → int or None.
    Date columns → ISO string or raw fallback.
    """
    if not value or str(value).strip() == "":
        return None

    value = str(value).strip()

    if column_type in ("cases", "deaths"):
        value = re.sub(r"[^\d+\-~]", "", value)
        if "+" in value:
            try:
                return int(value.replace("+", ""))
            except ValueError:
                return None
        elif "~" in value:
            try:
                return int(value.replace("~", ""))
            except ValueError:
                return None
        try:
            return int(value) if value else None
        except ValueError:
            return None

    elif column_type in ("start_date", "report_date"):
        for fmt in (
            "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
            "%d-%m-%y", "%d/%m/%y", "%d.%m.%y",
            "%Y-%m-%d", "%Y/%m/%d",
        ):
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                continue
        return value   # return raw when no format matched

    return " ".join(value.split())


# ── Table-level helpers ────────────────────────────────────────────────────────

def _is_covid_dashboard(table: List[List]) -> bool:
    """
    FIX #5: True when table is a COVID cumulative state-wise dashboard.
    These have state totals (Confirmed/Active/Recovered/Deceased) — NOT
    individual outbreak rows. Without this, every Indian state would map to
    disease="COVID-19" with a cumulative count (~1,800 junk rows per PDF).
    """
    header_text = " ".join(
        _norm(_normalize_cell(cell))
        for row in table[:4]
        for cell in (row or [])
        if cell is not None
    )
    hits = sum(1 for sig in _DASHBOARD_SIGNALS if sig in header_text)
    return hits >= _DASHBOARD_THRESHOLD


def _find_header(rows: List[List]) -> Tuple[Optional[int], Dict[str, int]]:
    """
    FIX #1: Scan up to 12 rows (was 6).
    FIX #6: Returns (None, {}) when no valid header — caller gets fresh
            empty mapping, NOT the previous table's mapping.
    Minimum accepted header: {disease, cases} must both map.
    """
    for idx, row in enumerate(rows[:12]):   # FIX #1
        if not row:
            continue
        mapping: Dict[str, int] = {}
        for ci, cell in enumerate(row):
            canon = normalize_header(_normalize_cell(cell))
            if canon and canon not in mapping:
                mapping[canon] = ci
        if {"disease", "cases"}.issubset(mapping):
            return idx, mapping
    return None, {}   # FIX #6: explicit empty — no bleed-through


def _is_header_row(row: List, col_map: Dict[str, int]) -> bool:
    """
    FIX #11: Detect repeated header rows embedded mid-table.
    Original required "disease" AND "illness" simultaneously — missed
    COVID-era headers like "Type of Illness / Confirmed Cases".
    Now flags any row where mapped columns have recognizable header text.
    """
    HEADER_SIGNALS = {
        "state", "district", "disease", "illness", "cases", "deaths",
        "no. of", "status", "reporting", "confirmed", "recovered",
        "s.no", "sl.no", "type of", "name of",
    }
    for ci in col_map.values():
        if ci < len(row):
            n = _norm(_normalize_cell(row[ci]))
            if n and len(n) < 50 and any(sig in n for sig in HEADER_SIGNALS):
                return True
    return False


def _get(row: List, col_map: Dict[str, int], field: str) -> str:
    """Retrieve field from row by canonical name. FIX #7: safe None handling."""
    idx = col_map.get(field)
    if idx is None or idx >= len(row):
        return ""
    return _normalize_cell(row[idx])


# ── FIX #3: Text-based fallback parser ────────────────────────────────────────

_TEXT_ROW_RE = re.compile(
    r"(?P<state>[A-Z][A-Za-z &.]{2,25})\s{2,}"
    r"(?P<district>[A-Z][A-Za-z &.]{2,25})\s{2,}"
    r"(?P<disease>[A-Za-z][A-Za-z /\-]{2,40})\s{2,}"
    r"(?P<cases>\d{1,6})\s+"
    r"(?P<deaths>\d{1,5})",
    re.MULTILINE,
)


def _extract_via_text(page, year: int, week: int, pdf_path: str) -> List[Dict]:
    """
    FIX #3: Regex fallback when pdfplumber finds zero tables on a page.

    Covers:
    - Scanned 2012–2015 PDFs (pdfplumber reads text but not tables)
    - COVID-era borderless / multi-column block layouts
    - Pages where table extraction partially fails

    Records get extraction_method="text_fallback" for audit in cleaner.py.
    """
    records: List[Dict] = []
    try:
        text = page.extract_text() or ""
    except Exception:
        return records

    for m in _TEXT_ROW_RE.finditer(text):
        disease = m.group("disease").strip()
        state = m.group("state").strip()

        # Filter junk matches
        if re.fullmatch(r"[\d\s]+", disease) or len(state) < 3:
            continue

        records.append({
            "year": year, "week": week,
            "outbreak_id_raw":  "",
            "state_raw":        state,
            "district_raw":     m.group("district").strip(),
            "disease_raw":      _normalise_disease(disease),
            "cases_raw":        m.group("cases").strip(),
            "deaths_raw":       m.group("deaths").strip(),
            "hospitalized_raw": "",
            "recovered_raw":    "",
            "start_date_raw":   "",
            "report_date_raw":  "",
            "status_raw":       "",
            "comments_raw":     "",
            "source_pdf":       os.path.basename(pdf_path),
            "page_num":         0,
            "extraction_method":"text_fallback",
        })
    return records


# ── Core extractor (MERGED) ────────────────────────────────────────────────────

def extract_with_pdfplumber(pdf_path: str, year: int, week: int) -> List[Dict]:
    """
    Extract structured outbreak records from a single IDSP weekly PDF.

    MERGED STRATEGY (per table per page, in order):
      1. Header-based parsing  — maps cells by detected canonical column names
         (handles variable column order; primary for most PDFs)
      2. Right-to-left parsing — YOUR proven positional logic from original
         (handles shifted/fragmented tables with no detectable header)
      3. Text fallback         — regex on raw page text [FIX #3]
         (for scanned / borderless / partially-corrupt pages)

    ALL 13 BUGS FIXED — see module docstring.
    """
    assert_valid_year(year)

    if not os.path.exists(pdf_path):
        logger.warning("PDF not found: %s", pdf_path)
        return []

    # Validate PDF magic bytes before passing to pdfplumber
    try:
        with open(pdf_path, "rb") as fh:
            if fh.read(4) != b"%PDF":
                logger.warning("Not a valid PDF: %s", os.path.basename(pdf_path))
                return []
    except OSError as exc:
        logger.warning("Cannot open %s: %s", pdf_path, exc)
        return []

    extracted_rows: List[Dict] = []
    seen_rows: Set[Tuple] = set()   # FIX #12: per-PDF dedup

    # YOUR carry-forward state (original logic — keeps rows with merged cells intact)
    current_state:    str  = ""
    current_district: str  = ""
    is_late_report:   bool = False

    try:
        with _pdf_timeout(120):   # FIX #9
            with pdfplumber.open(pdf_path) as pdf:
                logger.debug("Processing %s (%d pages)", pdf_path, len(pdf.pages))

                for page_num, page in enumerate(pdf.pages):

                    # YOUR late report section detection (proven working)
                    try:
                        page_text = page.extract_text() or ""
                    except Exception:
                        page_text = ""
                        
                    if not page_text.strip():
                        logger.warning("REQUIRES OCR - SCANNED IMAGE: %s page %d", os.path.basename(pdf_path), page_num + 1)
                    if "DISEASE OUTBREAKS OF PREVIOUS WEEKS REPORTED LATE" in page_text:
                        is_late_report = True

                    try:
                        tables = page.extract_tables() or []
                    except Exception as exc:
                        logger.warning(
                            "Table extraction error %s p%d: %s",
                            os.path.basename(pdf_path), page_num + 1, exc,
                        )
                        tables = []

                    rows_before_page = len(extracted_rows)

                    for table_num, table in enumerate(tables):
                        if not table or len(table) < 2:
                            continue

                        # FIX #5: Skip COVID cumulative dashboard tables
                        if _is_covid_dashboard(table):
                            logger.debug(
                                "%s p%d t%d — COVID dashboard skipped",
                                os.path.basename(pdf_path), page_num + 1, table_num + 1,
                            )
                            continue

                        # FIX #6: Fresh header search per table (no bleed-through)
                        hdr_idx, col_map = _find_header(table)
                        data_start = (hdr_idx + 1) if hdr_idx is not None else 0

                        # ── Strategy 1: Header-based (when header found) ───────
                        if col_map:
                            last_state    = current_state
                            last_district = current_district

                            for row in table[data_start:]:
                                if not row or all(not _normalize_cell(c) for c in row):
                                    continue

                                # FIX #11: Improved repeated-header detection
                                if _is_header_row(row, col_map):
                                    continue

                                disease = _get(row, col_map, "disease")
                                cases   = _get(row, col_map, "cases")
                                deaths  = _get(row, col_map, "deaths")

                                # Comment continuation (YOUR logic)
                                non_empty = [_normalize_cell(c) for c in row if _normalize_cell(c)]
                                if not disease and not cases and len(non_empty) == 1 and len(non_empty[0]) > 10 and extracted_rows:
                                    extracted_rows[-1]["comments_raw"] = (
                                        str(extracted_rows[-1].get("comments_raw", ""))
                                        + " " + non_empty[0]
                                    ).strip()
                                    continue

                                if not disease and not cases and not deaths:
                                    continue

                                # FIX #2: Carry-forward for merged cells
                                state    = _get(row, col_map, "state")
                                district = _get(row, col_map, "district")
                                if state:
                                    last_state = current_state = state
                                else:
                                    state = last_state
                                if district:
                                    last_district = current_district = district
                                else:
                                    district = last_district

                                # FIX #12: Dedup across page/table boundaries
                                dk = (
                                    year, week,
                                    state.lower(), district.lower(),
                                    disease.lower(), cases, deaths,
                                )
                                if dk in seen_rows:
                                    continue
                                seen_rows.add(dk)

                                extracted_rows.append({
                                    "year":              year,
                                    "week":              week,
                                    "outbreak_id_raw":   _get(row, col_map, "outbreak_id"),
                                    "state_raw":         state,
                                    "district_raw":      district,
                                    "disease_raw":       _normalise_disease(disease),
                                    "cases_raw":         cases,
                                    "deaths_raw":        deaths,
                                    "hospitalized_raw":  _get(row, col_map, "hospitalized"),
                                    "recovered_raw":     _get(row, col_map, "recovered"),
                                    "start_date_raw":    _get(row, col_map, "start_date"),
                                    "report_date_raw":   _get(row, col_map, "report_date"),
                                    "status_raw":        _get(row, col_map, "status"),
                                    "comments_raw":      _get(row, col_map, "comments"),
                                    "source_pdf":        os.path.basename(pdf_path),
                                    "page_num":          page_num + 1,
                                    "extraction_method": "header",
                                })

                        else:
                            # ── Strategy 2: Dynamic Column Parsing ─────────
                            dyn_map = {}
                            for row in table:
                                # YOUR cell cleaning logic (original)
                                cells = []
                                for cell in row:
                                    if cell is not None:
                                        cleaned = _normalize_cell(cell)
                                        if cleaned:
                                            cells.append(cleaned)

                                if not cells:
                                    continue

                                lower_text = " ".join(cells).lower()

                                # Detect header and map columns dynamically
                                if not dyn_map and ("disease" in lower_text or "illness" in lower_text):
                                    for i, c in enumerate(cells):
                                        cl = c.lower()
                                        if "disease" in cl or "illness" in cl: dyn_map["disease"] = i
                                        elif "case" in cl: dyn_map["cases"] = i
                                        elif "death" in cl: dyn_map["deaths"] = i
                                        elif "start" in cl or "onset" in cl: dyn_map["start_date"] = i
                                        elif "report" in cl: dyn_map["report_date"] = i
                                        elif "status" in cl: dyn_map["status"] = i
                                        elif "comment" in cl or "action" in cl: dyn_map["comments"] = i
                                    if "reported late" in lower_text:
                                        is_late_report = True
                                    continue

                                if any(sig in lower_text for sig in _SKIP_SIGNALS):
                                    continue

                                # YOUR comment continuation (original — short rows)
                                if len(cells) < 6:
                                    if (
                                        len(cells) == 1
                                        and extracted_rows
                                        and len(cells[0]) > 10
                                    ):
                                        extracted_rows[-1]["comments_raw"] = (
                                            str(extracted_rows[-1].get("comments_raw", ""))
                                            + " " + cells[0]
                                        ).strip()
                                    continue

                                # Dynamic column parsing reading the actual header row
                                try:
                                    disease_raw     = cells[dyn_map["disease"]] if "disease" in dyn_map and dyn_map["disease"] < len(cells) else ""
                                    cases_raw       = cells[dyn_map["cases"]] if "cases" in dyn_map and dyn_map["cases"] < len(cells) else ""
                                    deaths_raw      = cells[dyn_map["deaths"]] if "deaths" in dyn_map and dyn_map["deaths"] < len(cells) else ""
                                    start_date_raw  = cells[dyn_map["start_date"]] if "start_date" in dyn_map and dyn_map["start_date"] < len(cells) else ""
                                    report_date_raw = cells[dyn_map.get("report_date", -1)] if "report_date" in dyn_map and dyn_map["report_date"] < len(cells) else ""
                                    status_raw      = cells[dyn_map.get("status", -2)] if "status" in dyn_map and dyn_map["status"] < len(cells) else ""
                                    comments_raw    = cells[dyn_map.get("comments", -1)] if "comments" in dyn_map and dyn_map["comments"] < len(cells) else cells[-1] if cells else ""
                                    
                                    # Fallbacks if dyn_map is missing columns but we have data
                                    if not dyn_map:
                                        disease_raw = cells[-7] if len(cells) >= 7 else ""
                                        cases_raw   = cells[-6] if len(cells) >= 6 else ""
                                        deaths_raw  = cells[-5] if len(cells) >= 5 else ""
                                        start_date_raw = cells[-4] if len(cells) >= 4 else ""
                                        remaining_idx = len(cells) - 7
                                    else:
                                        remaining_idx = min([v for k,v in dyn_map.items() if v < len(cells)], default=0)

                                    left_items = cells[:remaining_idx]

                                    # YOUR left-side resolution logic (original)
                                    if len(left_items) == 0:
                                        pass   # FIX #2: use carry-forward
                                    elif len(left_items) == 1:
                                        current_district = left_items[0]
                                    elif len(left_items) == 2:
                                        if re.match(r"^\d+\.?$", left_items[0]):
                                            current_district = left_items[1]
                                        else:
                                            current_state    = left_items[0]
                                            current_district = left_items[1]
                                    elif len(left_items) >= 3:
                                        current_state    = left_items[1]
                                        current_district = left_items[2]

                                    state    = current_state    or ""
                                    district = current_district or ""

                                    # FIX #12: Dedup
                                    dk = (
                                        year, week,
                                        state.lower(), district.lower(),
                                        disease_raw.lower(), cases_raw, deaths_raw,
                                    )
                                    if dk in seen_rows:
                                        continue
                                    seen_rows.add(dk)

                                    extracted_rows.append({
                                        "year":              year,
                                        "week":              week,
                                        "outbreak_id_raw":   left_items[0] if left_items else "",
                                        "state_raw":         state,
                                        "district_raw":      district,
                                        "disease_raw":       _normalise_disease(disease_raw),
                                        "cases_raw":         cases_raw,
                                        "deaths_raw":        deaths_raw,
                                        "hospitalized_raw":  "",
                                        "recovered_raw":     "",
                                        "start_date_raw":    start_date_raw,
                                        "report_date_raw":   report_date_raw,
                                        "status_raw":        status_raw,
                                        "comments_raw":      comments_raw,
                                        "source_pdf":        os.path.basename(pdf_path),
                                        "page_num":          page_num + 1,
                                        "extraction_method": "rtl",
                                    })

                                except IndexError:
                                    logger.debug("RTL row too fragmented: %s", cells)

                    # FIX #3: Text fallback when page produced zero rows
                    if len(extracted_rows) == rows_before_page and not tables:
                        for rec in _extract_via_text(page, year, week, pdf_path):
                            dk = (
                                year, week,
                                rec["state_raw"].lower(),
                                rec["district_raw"].lower(),
                                rec["disease_raw"].lower(),
                                rec["cases_raw"],
                                rec["deaths_raw"],
                            )
                            if dk not in seen_rows:
                                seen_rows.add(dk)
                                extracted_rows.append(rec)

    # ── FIX #10: Graceful handling of bad PDFs ──────────────────────────────
    except TimeoutError:   # FIX #9
        logger.error("Timed out (>120s): %s", os.path.basename(pdf_path))
    except Exception as exc:
        msg  = str(exc).lower()
        name = type(exc).__name__.lower()
        if "password" in msg or "encrypt" in msg or "permission" in name:
            logger.error("Password-protected PDF (skipped): %s", os.path.basename(pdf_path))
        elif "pdfsyntaxerror" in name or "eof" in msg:
            logger.error("Corrupt PDF (skipped): %s — %s", os.path.basename(pdf_path), exc)
        else:
            logger.error("Extraction failed: %s — %s", os.path.basename(pdf_path), exc)

    logger.info(
        "Extracted %d rows | %s",
        len(extracted_rows), os.path.basename(pdf_path),
    )
    return extracted_rows


# ── Bulk extractor ─────────────────────────────────────────────────────────────

def extract_all_pdfs(
    year_start:   int = MIN_YEAR,
    year_end:     int = MAX_YEAR,
    raw_data_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Walk raw_data_dir/{year}/ and extract every weekly PDF into one CSV.

    FIX #8: Week regex r"week_(\\d+)" → r"week_0*(\\d{1,2})"
            Now handles week_1.pdf through week_9.pdf (2012–2013 directories
            used single-digit filenames which the original regex silently skipped).

    Outputs:
      data/extracted/raw_extracted.csv     — full extraction results
      data/extracted/extraction_stats.json — per-method counts and metadata
    """
    if year_end > MAX_YEAR:
        raise ValueError(f"Year {year_end} exceeds maximum allowed year ({MAX_YEAR})")

    ensure_dirs()
    if raw_data_dir is None:
        raw_data_dir = RAW_DIR

    all_rows: List[Dict] = []
    stats: Dict[str, Any] = {
        "total_pdfs": 0,
        "successful": 0,
        "zero_rows":  0,
        "failed":     0,
        "total_rows": 0,
        "by_method":  {"header": 0, "rtl": 0, "text_fallback": 0},
    }

    # FIX #8: Discover PDFs with flexible week filename regex
    pdf_files: List[Tuple[int, int, str]] = []
    for year in range(year_start, year_end + 1):
        assert_valid_year(year)
        year_dir = os.path.join(raw_data_dir, str(year))
        if not os.path.isdir(year_dir):
            logger.warning("Directory missing for year %d — skipped", year)
            continue

        for fname in sorted(os.listdir(year_dir)):
            if not fname.lower().endswith(".pdf"):
                continue
            # FIX #8: r"week_0*(\d{1,2})" instead of r"week_(\d+)"
            m = re.search(r"week_0*(\d{1,2})\.pdf$", fname, re.IGNORECASE)
            if m:
                week = int(m.group(1))
            else:
                m2 = re.search(r"(\d+)", fname)
                week = int(m2.group(1)) if m2 else 1

            if not (1 <= week <= 53):
                logger.warning("Week %d out of range in %s — skipped", week, fname)
                continue
            pdf_files.append((year, week, os.path.join(year_dir, fname)))

    stats["total_pdfs"] = len(pdf_files)
    logger.info("Found %d PDF files to extract", stats["total_pdfs"])

    if not pdf_files:
        logger.warning("No PDF files found.")
        return pd.DataFrame(columns=RAW_COLUMNS)

    for year, week, pdf_path in tqdm(pdf_files, desc="Extracting PDFs", unit="pdf"):
        try:
            rows = extract_with_pdfplumber(pdf_path, year, week)
            if rows:
                all_rows.extend(rows)
                stats["successful"] += 1
                stats["total_rows"] += len(rows)
                for r in rows:
                    method = r.get("extraction_method", "header")
                    stats["by_method"][method] = stats["by_method"].get(method, 0) + 1
            else:
                stats["zero_rows"] += 1
                logger.warning("Zero rows: %s", os.path.basename(pdf_path))
        except Exception as exc:
            stats["failed"] += 1
            logger.error("Top-level failure %s: %s", pdf_path, exc)

    if not all_rows:
        logger.warning("No data extracted from any PDF.")
        return pd.DataFrame(columns=RAW_COLUMNS)

    df = pd.DataFrame(all_rows)

    # YOUR cleaning pass on numeric/date raw columns (original logic)
    for col_raw, col_type in (
        ("cases_raw",       "cases"),
        ("deaths_raw",      "deaths"),
        ("start_date_raw",  "start_date"),
        ("report_date_raw", "report_date"),
    ):
        if col_raw in df.columns:
            df[col_raw] = df[col_raw].apply(
                lambda v: clean_extracted_value(v, col_type) if v else None
            )

    # Ensure stable column order (cleaner.py depends on this)
    for col in RAW_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[RAW_COLUMNS]

    # Save CSV
    os.makedirs(os.path.dirname(RAW_EXTRACTED_PATH), exist_ok=True)
    df.to_csv(RAW_EXTRACTED_PATH, index=False, encoding="utf-8")

    # Save YOUR stats JSON (original feature)
    stats.update({
        "timestamp":       datetime.now().isoformat(),
        "output_path":     RAW_EXTRACTED_PATH,
        "dataframe_shape": list(df.shape),
        "year_range":      [year_start, year_end],
    })
    stats_path = os.path.join(os.path.dirname(RAW_EXTRACTED_PATH), "extraction_stats.json")
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)

    logger.info(
        "Done: %d rows | %d OK | %d zero | %d failed",
        stats["total_rows"], stats["successful"],
        stats["zero_rows"],  stats["failed"],
    )
    logger.info("By method  : %s", stats["by_method"])
    logger.info("CSV  → %s", RAW_EXTRACTED_PATH)
    logger.info("Stats→ %s", stats_path)

    return df


# ── CLI (from original — kept intact) ─────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract tables from IDSP PDF reports")
    parser.add_argument("--start-year", type=int, default=MIN_YEAR,
                        help=f"Start year (default: {MIN_YEAR})")
    parser.add_argument("--end-year",   type=int, default=MAX_YEAR,
                        help=f"End year (default: {MAX_YEAR})")
    parser.add_argument("--input-dir",  type=str, default=None,
                        help="Override default data/raw directory")
    args = parser.parse_args()

    print(f"Extracting years {args.start_year}–{args.end_year}")
    if args.input_dir:
        print(f"Input dir : {args.input_dir}")

    try:
        df = extract_all_pdfs(args.start_year, args.end_year, args.input_dir)

        if df.empty:
            print("No data extracted.")
            return 1

        print(f"\nExtraction Summary")
        print(f"  Total rows    : {len(df):,}")
        print(f"  Columns       : {len(df.columns)}")
        print(f"  Years covered : {sorted(df['year'].dropna().unique().astype(int))}")
        methods = df["extraction_method"].value_counts().to_dict()
        print(f"  By method     : {methods}")
        print(f"\nSample (first 3 rows):")
        print(df.head(3).to_string())
        print(f"\nSaved → {RAW_EXTRACTED_PATH}")
        return 0

    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
