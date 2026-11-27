"""Draw discovery, match results and prize settlements from QuinielaFutbol."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup, Tag

from quiniela_history.db import Database
from quiniela_history.http import HttpClient
from quiniela_history.models import (
    DrawRecord,
    FixtureRecord,
    NoWinnersPrizeCategory,
    PaidPrizeCategory,
    ParsedDraw,
    ParsedSettlement,
    PendingPrizeCategory,
    PlenoCategory,
    PrizeCategory,
    PrizeCategoryResult,
    RolloverPrizeCategory,
    Sign,
    UnpaidPrizeCategory,
)
from quiniela_history.providers.results import (
    persist_draw,
    pleno_category,
    result_sign,
    settlement_totals_status,
)

PROVIDER = "quinielafutbol"
HOST = "www.quinielafutbol.info"
SITEMAP_URL = f"https://{HOST}/sitemap.xml"
DETAIL_PATH_RE = re.compile(
    r"^/resultados/jornada-quiniela-[a-z]+-(\d{1,2})-de-([a-z]+)-de-(\d{4})\.html$",
    re.IGNORECASE,
)
SCORE_RE = re.compile(r"(\d+)\s*[-:]\s*(\d+)")
PLENO_RE = re.compile(r"([012M])\s*[-:]\s*([012M])", re.IGNORECASE)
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
PRIZE_CATEGORY_LABELS: dict[str, PrizeCategory] = {
    "pleno al 15": "p15",
    "especial (15 aciertos)": "p15",
    "14 aciertos": "14",
    "1ª (14 aciertos)": "14",
    "13 aciertos": "13",
    "2ª (13 aciertos)": "13",
    "12 aciertos": "12",
    "3ª (12 aciertos)": "12",
    "11 aciertos": "11",
    "4ª (11 aciertos)": "11",
    "10 aciertos": "10",
    "5ª (10 aciertos)": "10",
}
EXPECTED_PRIZE_CATEGORIES = frozenset(PRIZE_CATEGORY_LABELS.values())
ELIGE8_LABELS = frozenset({"elige 8", "elige8"})
ROLLOVER_VALUES = frozenset({"bote", "bote en juego"})


def _clean(text: str) -> str:
    """Collapse repeated whitespace in provider text."""
    return re.sub(r"\s+", " ", text).strip()


def _date_from_parts(day: str, month_name: str, year: str) -> date:
    """Assemble a date from a day, Spanish month name and year."""
    month = SPANISH_MONTHS.get(month_name.casefold())
    if month is None:
        raise ValueError(f"Unsupported Spanish month: {month_name!r}")
    return date(int(year), month, int(day))


def _detail_date(url: str) -> date:
    """Extract the draw date from a detail URL."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != HOST or parts.port is not None:
        raise ValueError(f"Unexpected QuinielaFutbol detail URL: {url!r}")
    match = DETAIL_PATH_RE.fullmatch(parts.path)
    if match is None or parts.query or parts.fragment:
        raise ValueError(f"Unexpected QuinielaFutbol detail URL: {url!r}")
    return _date_from_parts(match.group(1), match.group(2), match.group(3))


def parse_sitemap(xml: str) -> list[str]:
    """Collect supported draw URLs and order them newest first."""
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise ValueError("Invalid QuinielaFutbol sitemap XML") from exc

    dated_urls: dict[str, date] = {}
    for node in root.findall(".//{*}loc"):
        url = (node.text or "").strip()
        try:
            dated_urls[url] = _detail_date(url)
        except ValueError:
            continue
    if not dated_urls:
        raise ValueError("QuinielaFutbol sitemap contains no supported detail URLs")
    return sorted(dated_urls, key=lambda url: (dated_urls[url], url), reverse=True)


def _required_text(row: Tag, selector: str, position: int) -> str:
    """Read a required nonempty text field from the page."""
    nodes = row.select(selector)
    if len(nodes) != 1:
        raise ValueError(f"Position {position} must contain exactly one {selector!r} field")
    value = _clean(nodes[0].get_text(" ", strip=True))
    if not value:
        raise ValueError(f"Position {position} contains an empty {selector!r} field")
    return value


def _single_text(node: Tag, selector: str, context: str) -> str:
    """Extract a single required text field from matching elements."""
    fields = node.select(selector)
    if len(fields) != 1:
        raise ValueError(f"{context} must contain exactly one {selector!r} field")
    return _clean(fields[0].get_text(" ", strip=True))


def _parse_spanish_integer(raw_value: str, context: str) -> int:
    """Parse an integer with Spanish thousands separators."""
    value = _clean(raw_value)
    if re.fullmatch(r"(?:\d+|\d{1,3}(?:\.\d{3})+)", value) is None:
        raise ValueError(f"Invalid Spanish integer for {context}: {raw_value!r}")
    return int(value.replace(".", ""))


def _parse_euro_cents(raw_value: str, context: str) -> int:
    """Convert a Spanish euro amount to integer cents."""
    value = _clean(raw_value)
    match = re.fullmatch(
        r"(?P<euros>\d+|\d{1,3}(?:\.\d{3})+)(?:,(?P<cents>\d{2}))?\s*€?",
        value,
    )
    if match is None:
        raise ValueError(f"Invalid Spanish euro amount for {context}: {raw_value!r}")
    euros = int(match.group("euros").replace(".", ""))
    cents = int(match.group("cents") or "0")
    return euros * 100 + cents


def _parse_prize_category(row: Tag, category: PrizeCategory) -> PrizeCategoryResult:
    """Interpret a prize category's winner count and payout state."""
    context = f"Prize category {category}"
    raw_winners = _single_text(row, ".acertantes-numero", context)
    raw_payout = _single_text(row, ".premio-importe", context)
    payout_is_rollover = raw_payout.casefold() in ROLLOVER_VALUES

    if raw_winners.casefold() == "por determinar":
        if not payout_is_rollover:
            raise ValueError(f"{context} has pending winners without a rollover marker")
        return PendingPrizeCategory(category)

    winner_count = _parse_spanish_integer(raw_winners, f"{context} winners")
    if payout_is_rollover:
        if winner_count != 0:
            raise ValueError(f"{context} has winners and a rollover payout")
        return RolloverPrizeCategory(category)

    payout_cents = _parse_euro_cents(raw_payout, f"{context} payout")
    if winner_count == 0:
        if payout_cents != 0:
            raise ValueError(f"{context} has no winners but a positive unit payout")
        return NoWinnersPrizeCategory(category)
    if payout_cents == 0:
        return UnpaidPrizeCategory(category, winner_count)
    return PaidPrizeCategory(category, winner_count, payout_cents)


def _parse_aggregate_fields(soup: BeautifulSoup) -> tuple[int | None, int | None, int | None]:
    """Extract accepted bets, revenue and the total prize pool."""
    blocks = soup.select(".recaudacion-info")
    if not blocks:
        return None, None, None
    if len(blocks) != 1:
        raise ValueError("QuinielaFutbol page must contain at most one aggregate totals block")

    values: dict[str, str] = {}
    supported_labels = {
        "recaudación": "reported_revenue_cents",
        "apuestas recibidas": "accepted_bets",
        "premios": "reported_prize_total_cents",
    }
    for paragraph in blocks[0].select("p"):
        labels = paragraph.select("strong")
        if len(labels) != 1:
            raise ValueError("Each aggregate total must contain exactly one label")
        raw_label = _clean(labels[0].get_text(" ", strip=True))
        label = raw_label.removesuffix(":").casefold()
        field = supported_labels.get(label)
        if field is None:
            raise ValueError(f"Unsupported aggregate total label: {raw_label!r}")
        if field in values:
            raise ValueError(f"Duplicate aggregate total label: {raw_label!r}")
        paragraph_text = _clean(paragraph.get_text(" ", strip=True))
        if not paragraph_text.startswith(raw_label):
            raise ValueError(f"Could not isolate aggregate total value for {raw_label!r}")
        values[field] = paragraph_text[len(raw_label) :].strip()

    raw_bets = values.get("accepted_bets", "")
    raw_revenue = values.get("reported_revenue_cents", "")
    raw_prizes = values.get("reported_prize_total_cents", "")
    accepted_bets = _parse_spanish_integer(raw_bets, "accepted bets") if raw_bets else None
    revenue_cents = _parse_euro_cents(raw_revenue, "reported revenue") if raw_revenue else None
    prize_total_cents = (
        _parse_euro_cents(raw_prizes, "reported prize total") if raw_prizes else None
    )
    return accepted_bets, revenue_cents, prize_total_cents


def parse_settlement(html: str) -> ParsedSettlement:
    """Parse prize categories and reconcile the reported totals."""
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.select("table.tabla-escrutinio")
    if len(tables) != 1:
        raise ValueError("QuinielaFutbol page must contain exactly one prize table")

    categories: list[PrizeCategoryResult] = []
    seen_categories: set[PrizeCategory] = set()
    seen_elige8 = False
    for row in tables[0].select("tbody > tr"):
        raw_label = _single_text(row, ".categoria-nombre", "Prize row")
        label = raw_label.casefold()
        if label in ELIGE8_LABELS:
            if seen_elige8:
                raise ValueError("QuinielaFutbol prize table contains duplicate Elige 8 rows")
            seen_elige8 = True
            continue
        category = PRIZE_CATEGORY_LABELS.get(label)
        if category is None:
            raise ValueError(f"Unsupported QuinielaFutbol prize category: {raw_label!r}")
        if category in seen_categories:
            raise ValueError(f"Duplicate QuinielaFutbol prize category: {category}")
        seen_categories.add(category)
        categories.append(_parse_prize_category(row, category))

    missing_categories = EXPECTED_PRIZE_CATEGORIES - seen_categories
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise ValueError(f"QuinielaFutbol prize table is missing categories: {missing}")

    accepted_bets, revenue_cents, prize_total_cents = _parse_aggregate_fields(soup)
    totals_status = settlement_totals_status(accepted_bets, revenue_cents, prize_total_cents)

    return ParsedSettlement(
        accepted_bets=accepted_bets,
        reported_revenue_cents=revenue_cents,
        reported_prize_total_cents=prize_total_cents,
        totals_status=totals_status,
        categories=tuple(categories),
    )


def parse_detail(html: str, source_url: str) -> ParsedDraw:
    """Extract a draw and its fixture results from a QuinielaFutbol page."""
    url_date = _detail_date(source_url)
    soup = BeautifulSoup(html, "html.parser")

    date_nodes = soup.select("p.datedraw span")
    if len(date_nodes) != 1:
        raise ValueError("QuinielaFutbol page must contain exactly one draw date")
    date_match = SPANISH_DATE_RE.search(_clean(date_nodes[0].get_text(" ", strip=True)))
    if date_match is None:
        raise ValueError("Could not parse draw date from QuinielaFutbol page")
    page_date = _date_from_parts(date_match.group(1), date_match.group(2), date_match.group(3))
    if page_date != url_date:
        raise ValueError("QuinielaFutbol page date does not match its source URL")

    tables = soup.select("table.quiniela-table")
    if len(tables) != 1:
        raise ValueError("QuinielaFutbol page must contain exactly one results table")
    rows = tables[0].select("tbody > tr")
    if len(rows) != 15:
        raise ValueError("QuinielaFutbol results table must contain exactly 15 rows")

    fixtures: list[FixtureRecord] = []
    for row in rows:
        raw_position = _required_text(row, ".partido-numero", 0)
        if not raw_position.isdigit():
            raise ValueError(f"Invalid QuinielaFutbol position: {raw_position!r}")
        position = int(raw_position)
        home = _required_text(row, ".local", position)
        away = _required_text(row, ".visitante", position)
        raw_score = _required_text(row, ".resultado-partido", position)
        score_match = SCORE_RE.fullmatch(raw_score)
        if raw_score == "-":
            home_goals = away_goals = None
        elif score_match is not None:
            home_goals, away_goals = int(score_match.group(1)), int(score_match.group(2))
        else:
            raise ValueError(f"Invalid score at position {position}: {raw_score!r}")
        displayed_sign = _required_text(row, ".signo-resultado", position).upper()

        if position < 15:
            accepted_sign: Sign
            if home_goals is None and displayed_sign in {"1", "X", "2"}:
                accepted_sign = cast(Sign, displayed_sign)
            elif home_goals is not None and away_goals is not None:
                accepted_sign = result_sign(home_goals, away_goals)
            else:
                raise ValueError(f"Invalid adjudicated sign at position {position}")
            if displayed_sign != accepted_sign:
                raise ValueError(f"Displayed sign does not match score at position {position}")
            fixture = FixtureRecord(position, home, away, home_goals, away_goals, accepted_sign)
        else:
            if home_goals is None or away_goals is None:
                raise ValueError("Pleno al 15 must contain a numeric score")
            pleno_match = PLENO_RE.fullmatch(displayed_sign)
            if pleno_match is not None:
                pleno_home = cast(PlenoCategory, pleno_match.group(1).upper())
                pleno_away = cast(PlenoCategory, pleno_match.group(2).upper())
            elif displayed_sign in {"1", "X", "2"} and displayed_sign == result_sign(
                home_goals, away_goals
            ):
                pleno_home = pleno_category(home_goals)
                pleno_away = pleno_category(away_goals)
            else:
                raise ValueError("Invalid Pleno al 15 result")
            if pleno_home != pleno_category(home_goals) or pleno_away != pleno_category(away_goals):
                raise ValueError("Displayed Pleno categories do not match score")
            fixture = FixtureRecord(
                position,
                home,
                away,
                home_goals,
                away_goals,
                None,
                pleno_home,
                pleno_away,
            )
        fixtures.append(fixture)

    if {fixture.position for fixture in fixtures} != set(range(1, 16)):
        raise ValueError("QuinielaFutbol results table must contain positions 1 through 15")

    url_hash = hashlib.sha256(source_url.encode()).hexdigest()[:12]
    draw = DrawRecord(
        provider=PROVIDER,
        provider_key=f"{PROVIDER}:{page_date.isoformat()}:{url_hash}",
        draw_date=page_date,
        source_url=source_url,
    )
    return ParsedDraw(draw, fixtures)


class QuinielaFutbolIngestor:
    """Discover and import QuinielaFutbol draw pages and settlements."""

    def __init__(self, db: Database, raw_dir: Path, http: HttpClient | None = None):
        """Configure database storage, the local cache and the provider client."""
        self.db = db
        self.raw_dir = raw_dir
        self.http = http or HttpClient()

    def discover(self) -> list[str]:
        """Read available draw detail URLs from the provider sitemap."""
        sitemap = self.http.get_text(SITEMAP_URL)
        sitemap_path = self.raw_dir / PROVIDER / "sitemap.xml"
        sitemap_path.parent.mkdir(parents=True, exist_ok=True)
        sitemap_path.write_text(sitemap, encoding="utf-8")
        return parse_sitemap(sitemap)

    def ingest(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
        limit: int | None = None,
        refresh: bool = False,
    ) -> int:
        """Import selected draw pages and their prize settlements."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")

        urls = [
            url
            for url in self.discover()
            if (start_date is None or _detail_date(url) >= start_date)
            and (end_date is None or _detail_date(url) <= end_date)
        ]
        if limit is not None:
            urls = urls[:limit]

        count = 0
        for url in urls:
            draw_date = _detail_date(url)
            url_hash = hashlib.sha256(url.encode()).hexdigest()[:12]
            raw_path = self.raw_dir / PROVIDER / f"{draw_date.isoformat()}-{url_hash}.html"
            if raw_path.exists() and not refresh:
                html = raw_path.read_text(encoding="utf-8")
            else:
                html = self.http.get_text(url)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(html, encoding="utf-8")

            parsed = parse_detail(html, url)
            settlement = parse_settlement(html)
            raw_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            persist_draw(self.db, parsed, raw_path, raw_sha256, settlement=settlement)
            count += 1
        return count
