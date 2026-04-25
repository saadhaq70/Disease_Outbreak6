

import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import gdown
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src import (
    BASE_URL,
    DOWNLOAD_LOG_PATH,
    MAX_YEAR,
    MIN_YEAR,
    RAW_DIR,
    assert_valid_year,
    ensure_dirs,
    get_logger,
)

logger = get_logger("scraper", "download.log")

# ── Constants ──────────────────────────────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

MIN_FILE_SIZE   = 5 * 1024   # 5 KB minimum to reject empty responses
PDF_MAGIC       = b"%PDF"    # First 4 bytes of every valid PDF  ← FIX #3
CONNECT_TIMEOUT = 15         # seconds
READ_TIMEOUT    = 90         # seconds — govt servers are slow
MAX_RETRIES     = 4          # download attempts per file


# ── Session factory ────────────────────────────────────────────────────────────
def _make_session() -> requests.Session:
    """
    FIX #9: Use Session instead of bare requests.get() for cookie persistence.
    Transport-level retries handle connection drops; HTTP retries are manual.
    """
    session = requests.Session()
    session.headers.update(HEADERS)
    adapter = HTTPAdapter(
        max_retries=Retry(total=1, connect=1, backoff_factor=0.5)
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ── Parsers ────────────────────────────────────────────────────────────────────
def _parse_week(anchor_text: str, href: str = "", row_text: str = "") -> Optional[int]:
    """
    Extract week number from anchor text, href, or surrounding row text.

    FIX #1: Added bare-ordinal pattern as HIGHEST priority — the live IDSP page
    (April) labels most links as "1st", "14th", "52nd" with no "week" word.
    Without this, every link is skipped and zero PDFs are discovered.
    """

    def _valid(n: int) -> Optional[int]:
        return n if 1 <= n <= 53 else None

    anchor = (anchor_text or "").strip()
    href_s = (href or "").strip()
    row    = (row_text or "").strip()

    # Priority 1 — FIX #1: bare ordinal IS the full anchor text e.g. "1st", "14th"
    m = re.fullmatch(r"(\d{1,2})\s*(?:st|nd|rd|th)", anchor, re.IGNORECASE)
    if m:
        return _valid(int(m.group(1)))

    # Priority 2 — explicit "week"/"wk" anywhere in anchor or href
    explicit_patterns = [
        r"(?:week|wk)\s*[_\-: ]*(\d{1,2})\b",
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:week|wk)\b",
        r"\bW[\-_]?(\d{1,2})\b",      # W01 / W-01  ← IDSP filenames
        r"_W(\d{1,2})[_\.\-]",         # _W01_
        r"[\-_](\d{1,2})\.pdf$",       # -01.pdf / _01.pdf
    ]
    for pat in explicit_patterns:
        for src in (anchor, href_s):
            m = re.search(pat, src, re.IGNORECASE)
            if m:
                return _valid(int(m.group(1)))

    # Priority 3 — row context (only if "week"/"wk" explicitly present to avoid
    #              false positives from year numbers in surrounding text)
    if re.search(r"\b(?:week|wk)\b", row, re.IGNORECASE):
        for pat in explicit_patterns:
            m = re.search(pat, row, re.IGNORECASE)
            if m:
                return _valid(int(m.group(1)))

    return None


def _parse_year(
    text: str, href: str, fallback: Optional[int] = None
) -> Optional[int]:
    """Extract year in range MIN_YEAR–MAX_YEAR from text or href."""
    m = re.search(r"\b(20\d{2})\b", f"{text} {href}")
    return int(m.group(1)) if m else fallback


def _extract_gdrive_id(url: str) -> Optional[str]:
    """Extract Google Drive file ID from any Drive URL format."""
    for pat in (
        r"/d/([a-zA-Z0-9_-]{10,})",
        r"[?&]id=([a-zA-Z0-9_-]{10,})",
        r"open\?id=([a-zA-Z0-9_-]{10,})",
    ):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _resolve_url(href: str, base: str) -> str:
    """
    FIX #10: Handle protocol-relative URLs ("//host/file.pdf") that urljoin
    leaves as invalid. Also handles absolute and relative paths correctly.
    """
    if href.startswith("http"):
        return href
    if href.startswith("//"):        # protocol-relative
        return "https:" + href
    return urljoin(base, href)


def _is_pdf_link(href: str) -> bool:
    """Detect direct PDF links, Google Drive links, and IDSP WriteReadData paths."""
    h = href.lower()
    return ".pdf" in h or "drive.google.com" in h or "writereaddata" in h


# ── File validation ────────────────────────────────────────────────────────────
def _is_valid_pdf(path: str) -> bool:
    """
    FIX #3: Validate file by SIZE *and* PDF magic bytes.
    Previously only size was checked — HTML error pages (≥5 KB) passed and
    later crashed pdfplumber with "PdfReadError: EOF marker not found".
    """
    if not os.path.exists(path):
        return False
    if os.path.getsize(path) < MIN_FILE_SIZE:
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == PDF_MAGIC
    except OSError:
        return False


def _safe_remove(path: str) -> None:
    """Remove file if it exists, silently."""
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


# ── DOM helper ─────────────────────────────────────────────────────────────────
def _year_from_dom(tag, year_start: int, year_end: int) -> Optional[int]:
    """
    FIX #2: Walk up DOM tree (max 8 levels) to find a year near this <a> tag.
    Used when year is not in the anchor text or href directly.
    """
    node = tag
    for _ in range(8):
        node = node.parent
        if node is None:
            break
        y = _parse_year(node.get_text(" ", strip=True), "")
        if y and year_start <= y <= year_end:
            return y
    return None


# ── Link discovery ─────────────────────────────────────────────────────────────
def get_all_pdf_links(
    base_url: str = BASE_URL,
    year_start: int = MIN_YEAR,
    year_end: int = MAX_YEAR,
) -> List[Dict]:
    """
    Fetch IDSP index page and return all unique PDF download records, sorted
    by (year, week).

    Returns list of dicts: {year, week, url, link_type: "direct"|"gdrive"}

    FIX #2: Now iterates ALL <a> tags directly (not tr/p/li/div containers)
            and resolves year context per-anchor via DOM walk.
    FIX #7: Dedup key = (year, week) — prefers 'direct' over 'gdrive'.
    FIX #9: Uses requests.Session for cookie persistence.
    FIX #10: Protocol-relative URLs handled via _resolve_url().
    """
    assert year_end <= MAX_YEAR, f"Year {year_end} exceeds MAX_YEAR ({MAX_YEAR})"
    logger.info("Fetching IDSP index page: %s", base_url)

    session = _make_session()
    html = None

    # FIX #6: Try with SSL verification; fall back to unverified on SSLError
    for verify_ssl in (True, False):
        try:
            r = session.get(
                base_url,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                verify=verify_ssl,
            )
            r.raise_for_status()
            html = r.text
            if not verify_ssl:
                logger.warning(
                    "SSL verification disabled for index page "
                    "(certificate issue on mohfw.gov.in — normal for Indian govt sites)."
                )
            break
        except requests.exceptions.SSLError:
            if verify_ssl:
                logger.warning("SSL error; retrying without SSL verification...")
                continue
            logger.error("SSL error even without verification. Cannot fetch index page.")
            return []
        except requests.RequestException as exc:
            logger.error("Failed to fetch IDSP index page: %s", exc)
            return []

    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    all_anchors = soup.find_all("a", href=True)
    logger.info("Total <a> tags on IDSP page: %d", len(all_anchors))

    # FIX #7: slot_map keyed by (year, week) — direct beats gdrive
    slot_map: Dict[Tuple[int, int], Dict] = {}

    for a in all_anchors:
        href = a["href"].strip()
        if not _is_pdf_link(href):
            continue

        anchor_text = a.get_text(" ", strip=True)
        url         = _resolve_url(href, base_url)   # FIX #10
        link_type   = "gdrive" if "drive.google.com" in url.lower() else "direct"

        # ── Resolve year ─────────────────────────────────────────────────
        year = _parse_year(anchor_text, href)
        if year is None:
            parent = a.find_parent(["tr", "li", "p"])
            if parent:
                year = _parse_year(parent.get_text(" ", strip=True), "")
        if year is None:
            year = _year_from_dom(a, year_start, year_end)  # FIX #2
        if year is None or not (year_start <= year <= year_end):
            continue

        # ── Resolve week ─────────────────────────────────────────────────
        row_text = ""
        parent = a.find_parent(["tr", "li", "p", "div"])
        if parent:
            row_text = parent.get_text(" ", strip=True)

        week = _parse_week(anchor_text, href, row_text)   # FIX #1
        if week is None:
            logger.debug("Week not found — anchor=%r href=%r", anchor_text[:50], href[:60])
            continue

        # ── FIX #7: Prefer direct links; skip if already have direct ─────
        key = (year, week)
        existing = slot_map.get(key)
        if existing is None:
            slot_map[key] = {"url": url, "link_type": link_type}
        elif existing["link_type"] == "gdrive" and link_type == "direct":
            slot_map[key] = {"url": url, "link_type": link_type}
            logger.debug("Upgraded Y%d W%02d: gdrive → direct", year, week)

    links = [
        {"year": yr, "week": wk, "url": v["url"], "link_type": v["link_type"]}
        for (yr, wk), v in sorted(slot_map.items())
    ]
    logger.info(
        "Discovered %d unique PDF links (%d–%d)",
        len(links), year_start, year_end,
    )
    return links


# ── Low-level downloaders ──────────────────────────────────────────────────────
def _download_direct(session: requests.Session, url: str, save_path: str) -> bool:
    """
    FIX #5: Check Content-Type — abort if server returns HTML (login wall / error page).
    FIX #6: SSL fallback — retry with verify=False on SSLError.
    """
    for verify_ssl in (True, False):
        try:
            r = session.get(
                url,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                stream=True,
                verify=verify_ssl,
                allow_redirects=True,
            )
            r.raise_for_status()

            # FIX #5: Reject HTML responses
            ct = r.headers.get("Content-Type", "").lower()
            if "text/html" in ct and "pdf" not in ct:
                logger.warning(
                    "Server returned HTML instead of PDF for %s "
                    "(possible login wall or access denial).", url
                )
                return False

            with open(save_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        fh.write(chunk)
            return True

        except requests.exceptions.SSLError:
            if verify_ssl:
                logger.warning("SSL error on %s; retrying without SSL verify...", url)
                continue
            raise
        except requests.RequestException as exc:
            logger.warning("HTTP error for %s: %s", url, exc)
            return False

    return False


def _download_gdrive(url: str, save_path: str) -> bool:
    """
    FIX #4: Two-strategy gdown download with fuzzy=True (required for gdown ≥ 4.6).
    Strategy 1 — export URL with fuzzy=True
    Strategy 2 — original /file/d/ URL with fuzzy=True
    """
    fid = _extract_gdrive_id(url)
    if not fid:
        logger.error("Cannot extract Google Drive file ID from: %s", url)
        return False

    strategies = [
        f"https://drive.google.com/uc?id={fid}&export=download",
        url,
    ]
    for i, dl_url in enumerate(strategies, start=1):
        try:
            logger.debug("GDrive strategy %d: %s", i, dl_url)
            result = gdown.download(dl_url, save_path, quiet=True, fuzzy=True)
            if result and os.path.exists(save_path):
                return True
        except Exception as exc:
            logger.warning("GDrive strategy %d failed: %s", i, exc)
        _safe_remove(save_path)

    return False


# ── Public download API ────────────────────────────────────────────────────────
def download_pdf(
    url: str,
    save_path: str,
    link_type: str = "direct",
    retries: int = MAX_RETRIES,
) -> bool:
    """
    Download a single PDF with exponential backoff.
    Returns True only when a valid PDF (magic bytes + size) exists at save_path.

    FIX #3: Uses _is_valid_pdf() (magic bytes) not just os.path.getsize().
    FIX #8: Exponential backoff — 1 s, 2 s, 4 s, 8 s between retries.
    FIX #9: Creates a fresh Session per call for cookie persistence.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if _is_valid_pdf(save_path):
        logger.info("Already cached (valid PDF): %s", os.path.basename(save_path))
        return True

    session = _make_session()

    for attempt in range(1, retries + 1):
        backoff = 2 ** (attempt - 1)   # 1, 2, 4, 8 seconds  ← FIX #8
        try:
            if link_type == "gdrive":
                ok = _download_gdrive(url, save_path)
            else:
                ok = _download_direct(session, url, save_path)

            if ok and _is_valid_pdf(save_path):   # FIX #3: magic bytes check
                logger.info(
                    "✓ Downloaded [%s] %s",
                    link_type, os.path.basename(save_path),
                )
                return True

            # File exists but is not a valid PDF (HTML page, truncated, etc.)
            _safe_remove(save_path)
            logger.warning(
                "Attempt %d/%d: file is not a valid PDF — %s",
                attempt, retries, os.path.basename(save_path),
            )

        except Exception as exc:
            _safe_remove(save_path)
            logger.warning(
                "Attempt %d/%d exception for %s: %s",
                attempt, retries, os.path.basename(save_path), exc,
            )

        if attempt < retries:
            logger.info("Backing off %d s before retry #%d...", backoff, attempt + 1)
            time.sleep(backoff)

    logger.error("✗ All %d retries exhausted: %s", retries, url)
    return False


# ── Main entry point ───────────────────────────────────────────────────────────
def download_all_pdfs(
    year_start: int = MIN_YEAR,
    year_end: int = MAX_YEAR,
    force: bool = False,   # FIX #11: re-download even if valid cache exists
) -> Dict:
    """
    Download all IDSP weekly PDF reports for year_start–year_end.

    Args:
        force: If True, re-download files even when a valid PDF is already cached.

    Returns:
        {year_str: {week_str: "success" | "failed" | "cached"}}
    """
    assert year_end <= MAX_YEAR, f"Year {year_end} exceeds MAX_YEAR ({MAX_YEAR})"
    ensure_dirs()

    links = get_all_pdf_links(BASE_URL, year_start, year_end)
    if not links:
        logger.error(
            "No PDF links discovered. Run diagnose_scraper() to investigate."
        )
        return {}

    summary: Dict[str, Dict[str, str]] = {}
    ok_n = fail_n = cached_n = 0

    for item in tqdm(links, desc="Downloading PDFs", unit="file"):
        year, week = item["year"], item["week"]
        assert_valid_year(year)

        save_path = os.path.join(RAW_DIR, str(year), f"week_{week:02d}.pdf")

        # FIX #11: respect force flag
        if not force and _is_valid_pdf(save_path):
            summary.setdefault(str(year), {})[str(week)] = "cached"
            cached_n += 1
            continue

        ok = download_pdf(item["url"], save_path, item["link_type"])
        summary.setdefault(str(year), {})[str(week)] = "success" if ok else "failed"
        if ok:
            ok_n += 1
        else:
            fail_n += 1

    os.makedirs(os.path.dirname(DOWNLOAD_LOG_PATH), exist_ok=True)
    with open(DOWNLOAD_LOG_PATH, "w") as fh:
        json.dump(summary, fh, indent=2)

    logger.info(
        "Done → ✓ %d downloaded  |  ✓ %d cached  |  ✗ %d failed  |  log: %s",
        ok_n, cached_n, fail_n, DOWNLOAD_LOG_PATH,
    )
    return summary


# ── Diagnostic tool ────────────────────────────────────────────────────────────
def diagnose_scraper(year_start: int = MIN_YEAR, year_end: int = MAX_YEAR) -> None:
    """
    FIX #12: Step-by-step diagnostic report. Run this FIRST when downloads fail.

    Usage:
        python -m src.scraper diagnose
        # or in Python:
        from src.scraper import diagnose_scraper; diagnose_scraper()
    """
    SEP = "=" * 65
    print(f"\n{SEP}\n  IDSP SCRAPER — DIAGNOSTIC REPORT\n{SEP}")

    # Step 1 — Network + SSL
    print("\n[1] Network connectivity & SSL")
    session = _make_session()
    resp = None
    for verify in (True, False):
        try:
            r = session.get(BASE_URL, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), verify=verify)
            print(f"  ✅  HTTP {r.status_code}  |  SSL verify={verify}  |  Page: {len(r.content):,} bytes")
            resp = r
            if not verify:
                print("  ⚠️   SSL cert issue on mohfw.gov.in (normal for Indian govt sites).")
            break
        except requests.exceptions.SSLError as e:
            print(f"  ⚠️   SSL error (verify={verify}): {e}")
        except requests.RequestException as e:
            print(f"  ❌   Connection failed: {e}")
            break

    if resp is None:
        print("\n  ❌  Cannot reach server. Check VPN/network.\n")
        return

    # Step 2 — Raw link scan
    print("\n[2] Raw <a> tag analysis")
    soup = BeautifulSoup(resp.text, "html.parser")
    all_a   = soup.find_all("a", href=True)
    pdf_a   = [a for a in all_a if ".pdf"   in a["href"].lower()]
    drive_a = [a for a in all_a if "drive.google.com" in a["href"].lower()]
    print(f"  Total <a> tags  : {len(all_a)}")
    print(f"  Direct PDF links: {len(pdf_a)}")
    print(f"  Google Drive    : {len(drive_a)}")
    if not pdf_a and not drive_a:
        print("  ❌  Zero PDF/Drive links. Page structure may have changed.")
    else:
        print("\n  Sample links:")
        for a in (pdf_a + drive_a)[:4]:
            print(f"    anchor : {a.get_text(strip=True)[:55]}")
            print(f"    href   : {a['href'][:80]}\n")

    # Step 3 — Regex parsing on samples
    print("[3] Year & Week regex on sample links")
    for a in (pdf_a + drive_a)[:8]:
        anchor = a.get_text(" ", strip=True)
        href   = a["href"]
        year   = _parse_year(anchor, href)
        week   = _parse_week(anchor, href)
        ok     = "✅" if (year and week) else "❌"
        print(f"  {ok}  Y={str(year or '?'):>4}  W={str(week or '?'):>2}  "
              f"| {anchor[:35]:35}| {href[:50]}")

    # Step 4 — Full discovery run
    print("\n[4] Full link discovery")
    links = get_all_pdf_links(BASE_URL, year_start, year_end)
    if links:
        years  = sorted({l["year"] for l in links})
        types  = {}
        for l in links:
            types[l["link_type"]] = types.get(l["link_type"], 0) + 1
        missing = [y for y in range(year_start, year_end + 1) if y not in years]
        print(f"  Links found  : {len(links)}")
        print(f"  Years covered: {years}")
        print(f"  Link types   : {types}")
        if missing:
            print(f"  ⚠️   Years with no links: {missing}")
    else:
        print("  ❌  Zero valid links after parsing. Check regex patterns.")

    # Step 5 — Single download test
    if links:
        print("\n[5] Test download of first discovered link")
        item  = links[0]
        tpath = f"/tmp/idsp_test_y{item['year']}_w{item['week']:02d}.pdf"
        _safe_remove(tpath)
        ok    = download_pdf(item["url"], tpath, item["link_type"], retries=2)
        valid = _is_valid_pdf(tpath)
        print(f"  URL       : {item['url'][:70]}")
        print(f"  Download  : {'✅ OK' if ok else '❌ FAILED'}")
        print(f"  Valid PDF : {'✅ YES' if valid else '❌ NO (magic bytes wrong — got HTML?)'}")
        if valid:
            print(f"  Size      : {os.path.getsize(tpath):,} bytes")
        _safe_remove(tpath)

    print(f"\n{SEP}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "diagnose":
        diagnose_scraper()
    elif len(sys.argv) > 1 and sys.argv[1] == "force":
        download_all_pdfs(force=True)
    else:
        download_all_pdfs()
