"""Historical draw discovery and result parsing for the official SELAE site."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import cast
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from quiniela_history.db import Database
from quiniela_history.http import HttpClient
from quiniela_history.models import DrawRecord, FixtureRecord, ParsedDraw, PlenoCategory, Sign
from quiniela_history.providers.results import persist_draw, pleno_category, result_sign

BASE_URL = "https://www.loteriasyapuestas.es"
RESULTS_URL = f"{BASE_URL}/es/la-quiniela/resultados"
DATE_RE = re.compile(r"(\d{2})[/-](\d{2})[/-](\d{4})")
SPANISH_DATE_RE = re.compile(r"(\d{1,2})\s+de\s+([a-záéíóúñ]+)\s+de\s+(\d{4})", re.IGNORECASE)
SPANISH_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}
SCORE_RE = re.compile(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$")
PLENO_RE = re.compile(r"^\s*([012M])\s*[- ]?\s*([012M])\s*$", re.IGNORECASE)


def _clean(text: str) -> str:
    """Collapse repeated whitespace in provider text."""
    return re.sub(r"\s+", " ", text).strip()


def _date_from_url(url: str) -> date | None:
    """Extract the date embedded in a Spanish draw URL."""
    match = re.search(r"resultados-del-(\d{1,2})-de-([a-záéíóúñ]+)-de-(\d{4})", url, re.IGNORECASE)
    if not match:
        return None
    month = SPANISH_MONTHS.get(match.group(2).casefold())
    if month is None:
        return None
    return date(int(match.group(3)), month, int(match.group(1)))


def parse_index_links(html: str, base_url: str = RESULTS_URL) -> tuple[list[str], list[str]]:
    """Separate draw detail links from index pagination links."""
    soup = BeautifulSoup(html, "html.parser")
    details: list[str] = []
    pages: list[str] = []
    for anchor in soup.find_all("a", href=True):
        raw_href = anchor.get("href")
        if not isinstance(raw_href, str):
            continue
        href = urljoin(base_url, raw_href)
        text = _clean(anchor.get_text(" ", strip=True)).casefold()
        if "la quiniela" in text and "resultados del" in text:
            details.append(href)
        if "vgnextcomponentid" in href and re.search(r"[?&]page=\d+", href):
            pages.append(href)
    return list(dict.fromkeys(details)), list(dict.fromkeys(pages))


def _list_values(tag: Tag) -> list[str]:
    """Extract the text of individual list entries."""
    direct = [_clean(li.get_text(" ", strip=True)) for li in tag.find_all("li", recursive=False)]
    return [value for value in direct if value]


def _candidate_lists(soup: BeautifulSoup) -> list[list[str]]:
    """Collect potential fixture columns from the page's lists."""
    values: list[list[str]] = []
    for tag in soup.find_all(["ul", "ol"]):
        items = _list_values(tag)
        if items:
            values.append(items)
    return values


def _parse_table(soup: BeautifulSoup) -> list[FixtureRecord] | None:
    """Read all fixtures from a tabular draw layout when available."""
    for table in soup.find_all("table"):
        parsed: list[FixtureRecord] = []
        for row in table.find_all("tr"):
            cells = [_clean(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
            if len(cells) < 4 or not cells[0].isdigit():
                continue
            position = int(cells[0])
            if not 1 <= position <= 15:
                continue
            score_idx = next((i for i, value in enumerate(cells) if SCORE_RE.match(value)), None)
            if score_idx is None or score_idx < 3:
                continue
            match = SCORE_RE.match(cells[score_idx])
            if match is None:
                continue
            home, away = cells[score_idx - 2], cells[score_idx - 1]
            hg, ag = int(match.group(1)), int(match.group(2))
            sign: Sign | None = result_sign(hg, ag)
            pleno_home: PlenoCategory | None = None
            pleno_away: PlenoCategory | None = None
            if position == 15:
                pleno_home = pleno_category(hg)
                pleno_away = pleno_category(ag)
                sign = None
            parsed.append(FixtureRecord(position, home, away, hg, ag, sign, pleno_home, pleno_away))
        if len(parsed) == 15:
            return sorted(parsed, key=lambda item: item.position)
    return None


def _find_main_columns(lists: list[list[str]]) -> tuple[list[str], list[str], list[str], list[str]]:
    """Identify the team, score and outcome columns for the main fixtures."""
    positions_idx = next(
        (i for i, values in enumerate(lists) if values == [str(n) for n in range(1, 15)]),
        None,
    )
    if positions_idx is None:
        raise ValueError("Could not find the 1..14 position list in SELAE detail page")

    window = lists[positions_idx + 1 :]
    score_pos = next(
        (
            i
            for i, values in enumerate(window)
            if len(values) == 14 and all(SCORE_RE.match(v) for v in values)
        ),
        None,
    )
    sign_pos = next(
        (
            i
            for i, values in enumerate(window)
            if len(values) == 14 and all(v.upper() in {"1", "X", "2"} for v in values)
        ),
        None,
    )
    if score_pos is None or sign_pos is None:
        raise ValueError("Could not find score/sign columns in SELAE detail page")

    before_scores = [values for values in window[:score_pos] if len(values) == 14]
    if len(before_scores) < 2:
        raise ValueError("Could not find home/away team columns in SELAE detail page")
    return before_scores[-2], before_scores[-1], window[score_pos], window[sign_pos]


def _find_pleno(lists: list[list[str]], soup: BeautifulSoup) -> FixtureRecord:
    # First prefer a table row if the site changes to a tabular layout.
    """Locate the fifteenth fixture and its goal categories."""
    table = _parse_table(soup)
    if table:
        return table[-1]

    one_item = [values[0] for values in lists if len(values) == 1]
    for idx, value in enumerate(one_item):
        if value != "15":
            continue
        tail = one_item[idx + 1 : idx + 6]
        if len(tail) < 4:
            continue
        score_idx = next((i for i, item in enumerate(tail) if SCORE_RE.match(item)), None)
        if score_idx is None or score_idx < 2:
            continue
        home, away = tail[score_idx - 2], tail[score_idx - 1]
        match = SCORE_RE.match(tail[score_idx])
        if match is None:
            continue
        hg, ag = int(match.group(1)), int(match.group(2))
        cat = next((item for item in tail[score_idx + 1 :] if PLENO_RE.match(item)), None)
        if cat:
            cat_match = PLENO_RE.match(cat)
            if cat_match is None:
                raise ValueError("Invalid Pleno al 15 categories")
            ph = cast(PlenoCategory, cat_match.group(1).upper())
            pa = cast(PlenoCategory, cat_match.group(2).upper())
        else:
            ph, pa = pleno_category(hg), pleno_category(ag)
        return FixtureRecord(15, home, away, hg, ag, None, ph, pa)
    raise ValueError("Could not find Pleno al 15 in SELAE detail page")


def parse_detail(html: str, source_url: str) -> ParsedDraw:
    """Parse a SELAE result page into a draw and its fifteen fixtures."""
    soup = BeautifulSoup(html, "html.parser")
    title = _clean(soup.get_text(" ", strip=True))
    title_node = soup.find(["h1", "h2"], string=re.compile(r"resultados del", re.IGNORECASE))
    title_text = _clean(title_node.get_text(" ", strip=True)) if title_node else title
    numeric_date = DATE_RE.search(title_text)
    spanish_date = SPANISH_DATE_RE.search(title_text)
    if numeric_date:
        draw_date = date(
            int(numeric_date.group(3)),
            int(numeric_date.group(2)),
            int(numeric_date.group(1)),
        )
    elif spanish_date:
        month_name = spanish_date.group(2).casefold()
        month = SPANISH_MONTHS.get(month_name)
        if month is None:
            raise ValueError(f"Unsupported Spanish month: {month_name!r}")
        draw_date = date(int(spanish_date.group(3)), month, int(spanish_date.group(1)))
    else:
        raise ValueError("Could not parse draw date from SELAE page")

    table_fixtures = _parse_table(soup)
    if table_fixtures:
        fixtures = table_fixtures
    else:
        lists = _candidate_lists(soup)
        homes, aways, scores, signs = _find_main_columns(lists)
        fixtures = []
        for position, (home, away, score, sign) in enumerate(
            zip(homes, aways, scores, signs, strict=True), start=1
        ):
            match = SCORE_RE.match(score)
            if match is None:
                raise ValueError(f"Invalid score at position {position}")
            hg, ag = int(match.group(1)), int(match.group(2))
            fixtures.append(FixtureRecord(position, home, away, hg, ag, cast(Sign, sign.upper())))
        fixtures.append(_find_pleno(lists, soup))

    provider_key = (
        f"selae:{draw_date.isoformat()}:{hashlib.sha1(source_url.encode()).hexdigest()[:8]}"
    )
    draw = DrawRecord(
        provider="selae",
        provider_key=provider_key,
        draw_date=draw_date,
        source_url=source_url,
    )
    return ParsedDraw(draw, fixtures)


class SelaeIngestor:
    """Discover and import draws from the official SELAE results archive."""

    def __init__(self, db: Database, raw_dir: Path, http: HttpClient | None = None):
        """Configure database storage, the local cache and the provider client."""
        self.db = db
        self.raw_dir = raw_dir
        self.http = http or HttpClient()

    def discover(self, max_pages: int | None = None) -> list[str]:
        """Collect distinct detail links from the results index pages."""
        first_html = self.http.get_text(RESULTS_URL)
        detail_links, page_links = parse_index_links(first_html)
        page_numbers = []
        for url in page_links:
            page_match = re.search(r"[?&]page=(\d+)", url)
            if page_match is not None:
                page_numbers.append(int(page_match.group(1)))
        max_page = max(page_numbers, default=0)
        if max_pages is not None:
            max_page = min(max_page, max_pages)
        discovered_pages = {0: first_html}
        page_template = next(iter(page_links), None)
        if page_template:
            for page in range(1, max_page + 1):
                url = re.sub(r"([?&]page=)\d+", rf"\g<1>{page}", page_template)
                discovered_pages[page] = self.http.get_text(url)
        for html in discovered_pages.values():
            links, _ = parse_index_links(html)
            detail_links.extend(links)
        return list(dict.fromkeys(detail_links))

    def ingest(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
        max_pages: int | None = None,
        refresh: bool = False,
        limit: int | None = None,
    ) -> int:
        """Import discovered SELAE draws within the requested date range."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        count = 0
        for url in self.discover(max_pages=max_pages):
            url_date = _date_from_url(url)
            if start_date and url_date and url_date < start_date:
                continue
            if end_date and url_date and url_date > end_date:
                continue

            raw_name = f"{(url_date or date.min).isoformat()}-{hashlib.sha1(url.encode()).hexdigest()[:8]}.html"
            raw_path = self.raw_dir / "selae" / raw_name
            if raw_path.exists() and not refresh:
                html = raw_path.read_text(encoding="utf-8")
            else:
                html = self.http.get_text(url)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(html, encoding="utf-8")

            parsed = parse_detail(html, url)
            if start_date and parsed.draw.draw_date < start_date:
                continue
            if end_date and parsed.draw.draw_date > end_date:
                continue
            raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            persist_draw(self.db, parsed, raw_path, raw_sha)
            count += 1
            if limit is not None and count >= limit:
                break
        return count
