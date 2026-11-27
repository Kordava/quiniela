"""Manifest-driven import of historical draws from QuinielaResultados."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import requests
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
    PlenoCategory,
    PrizeCategory,
    PrizeCategoryResult,
    Sign,
    UnpaidPrizeCategory,
)
from quiniela_history.providers.results import persist_draw

PROVIDER = "quinielaresultados"
SOURCE_HOST = "www.quinielaresultados.es"
SOURCE_PATHS = frozenset({"/quiniela-domingo.php", "/quiniela-miercoles.php"})
MANIFEST_COLUMNS = (
    "season",
    "jornada",
    "draw_date",
    "source_url",
    "calendar_url",
)
DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
PLENO_RE = re.compile(r"([012M])-([012M])", re.IGNORECASE)
SEASON_RE = re.compile(r"(20\d{2})-(20\d{2})")
PRIZE_LABELS: dict[str, PrizeCategory] = {
    "pleno al 15": "p15",
    "1ª (14 aciertos)": "14",
    "2ª (13 aciertos)": "13",
    "3ª (12 aciertos)": "12",
    "4ª (11 aciertos)": "11",
    "5ª (10 aciertos)": "10",
}


@dataclass(frozen=True, slots=True)
class HistoricalDrawSource:
    """A manifest entry linking a draw to its source page and official calendar."""

    season: str
    jornada: int
    draw_date: date
    source_url: str
    calendar_url: str


@dataclass(frozen=True, slots=True)
class HistoricalIngestFailure:
    """A failed manifest entry and the error reported for it."""

    source: HistoricalDrawSource
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class HistoricalIngestResult:
    """The number of imported draws and any per-entry failures."""

    ingested_count: int
    failures: tuple[HistoricalIngestFailure, ...]


def _clean(text: str) -> str:
    """Collapse repeated whitespace in provider text."""
    return re.sub(r"\s+", " ", text).strip()


def _source_date(source_url: str) -> date:
    """Validate the results URL and extract the requested draw date."""
    parts = urlsplit(source_url)
    if (
        parts.scheme != "https"
        or parts.hostname != SOURCE_HOST
        or parts.port is not None
        or parts.path not in SOURCE_PATHS
        or parts.fragment
    ):
        raise ValueError(f"Unexpected QuinielaResultados source URL: {source_url!r}")
    query = parse_qs(parts.query, keep_blank_values=True, strict_parsing=True)
    if set(query) != {"del-dia"} or len(query["del-dia"]) != 1:
        raise ValueError(f"Unexpected QuinielaResultados source query: {source_url!r}")
    try:
        return date.fromisoformat(query["del-dia"][0])
    except ValueError as exc:
        raise ValueError(f"Invalid QuinielaResultados source date: {source_url!r}") from exc


def _validate_calendar_url(calendar_url: str) -> None:
    """Check that a manifest calendar points to an official SELAE document."""
    parts = urlsplit(calendar_url)
    if (
        parts.scheme != "https"
        or parts.hostname != "www.loteriasyapuestas.es"
        or parts.port is not None
        or not parts.path.endswith(".pdf")
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"Unexpected SELAE calendar URL: {calendar_url!r}")


def read_manifest(path: Path) -> tuple[HistoricalDrawSource, ...]:
    """Read and validate a season's list of historical draw pages."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(f"Manifest columns must be {MANIFEST_COLUMNS!r}")
        sources: list[HistoricalDrawSource] = []
        for row_number, row in enumerate(reader, start=2):
            season = row["season"].strip()
            season_match = SEASON_RE.fullmatch(season)
            if season_match is None or int(season_match.group(2)) != int(season_match.group(1)) + 1:
                raise ValueError(f"Invalid season at manifest row {row_number}: {season!r}")
            try:
                jornada = int(row["jornada"])
                draw_date = date.fromisoformat(row["draw_date"].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid identity at manifest row {row_number}") from exc
            if jornada < 1:
                raise ValueError(f"Invalid jornada at manifest row {row_number}: {jornada}")
            start_year = int(season_match.group(1))
            if not date(start_year, 8, 1) <= draw_date <= date(start_year + 1, 8, 31):
                raise ValueError(f"Draw date outside season at manifest row {row_number}")
            source_url = row["source_url"].strip()
            if _source_date(source_url) != draw_date:
                raise ValueError(f"Source date mismatch at manifest row {row_number}")
            calendar_url = row["calendar_url"].strip()
            _validate_calendar_url(calendar_url)
            sources.append(
                HistoricalDrawSource(season, jornada, draw_date, source_url, calendar_url)
            )

    if not sources:
        raise ValueError("Historical draw manifest is empty")
    identities = [(item.season, item.jornada) for item in sources]
    if len(identities) != len(set(identities)):
        raise ValueError("Historical draw manifest contains duplicate season/jornada identities")
    dates = [item.draw_date for item in sources]
    if len(dates) != len(set(dates)):
        raise ValueError("Historical draw manifest contains duplicate draw dates")
    return tuple(sorted(sources, key=lambda item: (item.draw_date, item.season, item.jornada)))


def _heading_table(soup: BeautifulSoup, prefix: str) -> tuple[Tag, Tag]:
    """Locate the expected heading and its associated results table."""
    headings = [
        heading
        for heading in soup.find_all("h4")
        if _clean(heading.get_text(" ", strip=True)).casefold().startswith(prefix.casefold())
    ]
    if len(headings) != 1:
        raise ValueError(f"Expected exactly one {prefix!r} heading")
    table = headings[0].find_next("table")
    if table is None:
        raise ValueError(f"Missing table after {prefix!r} heading")
    return headings[0], table


def _page_date(heading: Tag) -> date:
    """Read the draw date displayed on the results page."""
    match = DATE_RE.search(_clean(heading.get_text(" ", strip=True)))
    if match is None:
        raise ValueError("Could not parse QuinielaResultados page date")
    return date(int(match.group(3)), int(match.group(2)), int(match.group(1)))


def _parse_fixtures(soup: BeautifulSoup, source: HistoricalDrawSource) -> list[FixtureRecord]:
    """Extract team names and recorded outcomes by draw position."""
    heading, table = _heading_table(soup, "Partidos de la Quiniela")
    page_date = _page_date(heading)
    if page_date != source.draw_date or page_date != _source_date(source.source_url):
        raise ValueError("QuinielaResultados page date does not match manifest/source URL")

    fixtures: list[FixtureRecord] = []
    for row in table.select("tbody > tr"):
        cells = [_clean(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
        if len(cells) != 3 or not cells[0].isdigit():
            raise ValueError("Invalid QuinielaResultados fixture row")
        position = int(cells[0])
        home, separator, away = cells[1].partition("-")
        if not separator or not home.strip() or not away.strip():
            raise ValueError(f"Invalid team pair at position {position}")
        displayed = cells[2].upper()
        if position < 15:
            if displayed not in {"1", "X", "2"}:
                raise ValueError(f"Invalid adjudicated sign at position {position}")
            fixtures.append(
                FixtureRecord(
                    position,
                    home.strip(),
                    away.strip(),
                    None,
                    None,
                    cast(Sign, displayed),
                )
            )
            continue
        pleno_match = PLENO_RE.fullmatch(displayed)
        if position != 15 or pleno_match is None:
            raise ValueError("Invalid Pleno al 15 category result")
        fixtures.append(
            FixtureRecord(
                position,
                home.strip(),
                away.strip(),
                None,
                None,
                None,
                cast(PlenoCategory, pleno_match.group(1).upper()),
                cast(PlenoCategory, pleno_match.group(2).upper()),
            )
        )
    if [fixture.position for fixture in fixtures] != list(range(1, 16)):
        raise ValueError("QuinielaResultados page must contain ordered positions 1 through 15")
    return fixtures


def _parse_spanish_integer(value: str, context: str) -> int:
    """Parse an integer with Spanish thousands separators."""
    cleaned = _clean(value)
    if re.fullmatch(r"(?:\d+|\d{1,3}(?:\.\d{3})+)", cleaned) is None:
        raise ValueError(f"Invalid Spanish integer for {context}: {value!r}")
    return int(cleaned.replace(".", ""))


def _parse_euro_cents(value: str, context: str) -> int:
    """Convert a Spanish euro amount to integer cents."""
    cleaned = _clean(value).replace("€", "").strip()
    match = re.fullmatch(r"(?P<euros>\d+|\d{1,3}(?:\.\d{3})+)(?:,(?P<cents>\d{1,2}))?", cleaned)
    if match is None:
        raise ValueError(f"Invalid Spanish euro amount for {context}: {value!r}")
    cents_text = match.group("cents") or "00"
    cents = int(cents_text) * 10 if len(cents_text) == 1 else int(cents_text)
    return int(match.group("euros").replace(".", "")) * 100 + cents


def _prize_result(category: PrizeCategory, winners: int, payout: int) -> PrizeCategoryResult:
    """Interpret a reported winner count and unit prize."""
    if winners == 0:
        if payout != 0:
            raise ValueError(f"Prize category {category} has no winners and a positive payout")
        return NoWinnersPrizeCategory(category)
    if payout == 0:
        return UnpaidPrizeCategory(category, winners)
    return PaidPrizeCategory(category, winners, payout)


def _parse_settlement(soup: BeautifulSoup, source: HistoricalDrawSource) -> ParsedSettlement:
    """Read category payouts from the historical results table."""
    heading, table = _heading_table(soup, "Premios de la Quiniela")
    if _page_date(heading) != source.draw_date:
        raise ValueError("QuinielaResultados settlement date does not match manifest")

    categories: list[PrizeCategoryResult] = []
    seen: set[PrizeCategory] = set()
    for row in table.select("tbody > tr"):
        cells = [_clean(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
        if len(cells) != 3:
            raise ValueError("Invalid QuinielaResultados prize row")
        label = cells[0].casefold()
        category = PRIZE_LABELS.get(label)
        if category is None:
            raise ValueError(f"Unsupported QuinielaResultados prize category: {cells[0]!r}")
        if category in seen:
            raise ValueError(f"Duplicate QuinielaResultados prize category: {category}")
        seen.add(category)
        winners = _parse_spanish_integer(cells[1], f"prize category {category} winners")
        payout = _parse_euro_cents(cells[2], f"prize category {category} payout")
        categories.append(_prize_result(category, winners, payout))
    missing = set(PRIZE_LABELS.values()) - seen
    if missing:
        raise ValueError(
            f"QuinielaResultados prize table is missing categories: {', '.join(sorted(missing))}"
        )
    return ParsedSettlement(None, None, None, "missing", tuple(categories))


def parse_page(html: str, source: HistoricalDrawSource) -> tuple[ParsedDraw, ParsedSettlement]:
    """Parse the fixtures and settlement for a manifest entry."""
    soup = BeautifulSoup(html, "html.parser")
    fixtures = _parse_fixtures(soup, source)
    settlement = _parse_settlement(soup, source)
    draw = DrawRecord(
        provider=PROVIDER,
        provider_key=f"{PROVIDER}:{source.draw_date.isoformat()}",
        draw_date=source.draw_date,
        source_url=source.source_url,
    )
    return ParsedDraw(draw, fixtures), settlement


class QuinielaResultadosIngestor:
    """Import historical results and settlements from a season manifest."""

    def __init__(self, db: Database, raw_dir: Path, http: HttpClient | None = None):
        """Configure database storage, the local cache and the provider client."""
        self.db = db
        self.raw_dir = raw_dir
        self.http = http or HttpClient()

    def ingest_manifest(
        self,
        manifest_path: Path,
        start_date: date | None = None,
        end_date: date | None = None,
        limit: int | None = None,
        refresh: bool = False,
        continue_on_error: bool = False,
    ) -> HistoricalIngestResult:
        """Import manifest entries and collect failures when continuation is enabled."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        sources = [
            source
            for source in read_manifest(manifest_path)
            if (start_date is None or source.draw_date >= start_date)
            and (end_date is None or source.draw_date <= end_date)
        ]
        if limit is not None:
            sources = sources[:limit]

        ingested_count = 0
        failures: list[HistoricalIngestFailure] = []
        for source in sources:
            raw_path = (
                self.raw_dir / PROVIDER / source.season / f"{source.draw_date.isoformat()}.html"
            )
            try:
                if raw_path.exists() and not refresh:
                    html = raw_path.read_text(encoding="utf-8")
                else:
                    html = self.http.get_text(source.source_url)
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(html, encoding="utf-8")
                parsed, settlement = parse_page(html, source)
            except (requests.RequestException, UnicodeError, ValueError) as exc:
                if not continue_on_error:
                    raise
                failures.append(HistoricalIngestFailure(source, type(exc).__name__, str(exc)))
                continue
            raw_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            persist_draw(self.db, parsed, raw_path, raw_sha256, settlement=settlement)
            ingested_count += 1
        return HistoricalIngestResult(ingested_count, tuple(failures))
