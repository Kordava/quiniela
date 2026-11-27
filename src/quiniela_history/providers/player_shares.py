"""Parsing and storage of SELAE player-share snapshots."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from quiniela_history.db import Database
from quiniela_history.models import (
    ParsedPlayerShareSnapshot,
    PlayerSharePositionRecord,
    PlayerShareSnapshotRecord,
)
from quiniela_history.normalization import normalize_team

PROVIDER = "selae"
DATE_TOKEN = r"\d{1,2}[/-]\d{1,2}[/-](?:\d{2}|\d{4})"
JORNADA_RE = re.compile(r"\bJORNADA\s+(\d+)[ªº]?\b", re.IGNORECASE)
DRAW_DATE_RE = re.compile(rf"\bFECHA\s*:\s*({DATE_TOKEN})", re.IGNORECASE)
CUTOFF_DATE_RE = re.compile(
    rf"%\s*ACUMULADOS\s+HASTA\s+EL\s+D[IÍ]A\s*:\s*({DATE_TOKEN})",
    re.IGNORECASE,
)
SEASON_RE = re.compile(r"(?<!\d)(\d{2})-(\d{2})(?!\d)")
PERCENT_TOKEN = r"\d{1,3}(?:[.,]\d{1,2})?"
POSITION_ROW_RE = re.compile(
    rf"^\s*(?P<teams>.+?)\.{{2,}}\s*(?P<position>1[0-4]|[1-9])\s+"
    rf"(?P<one>{PERCENT_TOKEN})\s+(?P<x>{PERCENT_TOKEN})\s+"
    rf"(?P<two>{PERCENT_TOKEN})\s*$"
)


def _parse_date(value: str) -> date:
    """Parse a calendar date from a player-share document."""
    normalized = value.replace("/", "-")
    day, month, year = (int(part) for part in normalized.split("-"))
    if year < 100:
        year += 2000 if year <= 68 else 1900
    return date(year, month, day)


def _parse_basis_points(value: str) -> int:
    """Convert a reported betting percentage to integer basis points."""
    try:
        basis_points = Decimal(value.replace(",", ".")) * 100
    except InvalidOperation as exc:
        raise ValueError(f"Invalid player-share percentage: {value!r}") from exc
    if basis_points != basis_points.to_integral_value():
        raise ValueError(f"Player-share percentage exceeds basis-point precision: {value!r}")
    return int(basis_points)


def _required_match(pattern: re.Pattern[str], text: str, label: str) -> str:
    """Extract a required field that occurs exactly once."""
    matches = pattern.findall(text)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {label}, found {len(matches)}")
    value = matches[0]
    if not isinstance(value, str):
        raise TypeError(f"Unexpected regex result for {label}")
    return value


def _season_from_source_url(source_url: str) -> str:
    """Identify the season encoded in a provider document URL."""
    matches = SEASON_RE.findall(source_url)
    seasons = {f"{start}-{end}" for start, end in matches}
    if len(seasons) != 1:
        raise ValueError(f"Expected exactly one season in source URL, found {len(seasons)}")
    return seasons.pop()


def validate_player_share_snapshot(parsed: ParsedPlayerShareSnapshot) -> None:
    """Check the snapshot identity, match positions and betting shares."""
    snapshot = parsed.snapshot
    if snapshot.provider != PROVIDER:
        raise ValueError(f"Unsupported player-share provider: {snapshot.provider!r}")
    expected_provider_key = (
        f"{snapshot.provider}:player-shares:{snapshot.season}:"
        f"{snapshot.jornada}:{snapshot.cutoff_date.isoformat()}"
    )
    if snapshot.provider_key != expected_provider_key:
        raise ValueError("Player-share provider_key does not match snapshot identity")
    if not re.fullmatch(r"\d{2}-\d{2}", snapshot.season):
        raise ValueError("Player-share season must use YY-YY format")
    if snapshot.jornada < 1:
        raise ValueError("Player-share jornada must be positive")
    if snapshot.cutoff_date > snapshot.draw_date:
        raise ValueError("Player-share cutoff date cannot be after draw date")
    if not snapshot.source_url.startswith("https://"):
        raise ValueError("Player-share source URL must use HTTPS")
    if len(parsed.positions) != 14:
        raise ValueError("A player-share snapshot must contain exactly 14 positions")

    positions = {row.position for row in parsed.positions}
    if positions != set(range(1, 15)):
        raise ValueError("A player-share snapshot must contain positions 1 through 14 exactly once")

    for row in parsed.positions:
        if not row.home_team.strip() or not row.away_team.strip():
            raise ValueError(f"Player-share position {row.position} has an empty team name")
        shares = (row.share_1_bp, row.share_x_bp, row.share_2_bp)
        if any(share < 0 or share > 10_000 for share in shares):
            raise ValueError(f"Player-share position {row.position} is outside 0..100%")
        if not 9_980 <= sum(shares) <= 10_020:
            raise ValueError(
                f"Player-share position {row.position} does not total 100% within rounding tolerance"
            )


def parse_player_share_document(text: str, source_url: str) -> ParsedPlayerShareSnapshot:
    """Parse the published teams, dates and betting shares from document text."""
    jornada = int(_required_match(JORNADA_RE, text, "jornada"))
    draw_date = _parse_date(_required_match(DRAW_DATE_RE, text, "draw date"))
    cutoff_date = _parse_date(_required_match(CUTOFF_DATE_RE, text, "cutoff date"))
    season = _season_from_source_url(source_url)

    rows: list[PlayerSharePositionRecord] = []
    for line in text.splitlines():
        match = POSITION_ROW_RE.match(line)
        if match is None:
            continue
        teams = [team.strip() for team in match.group("teams").split("-")]
        if len(teams) != 2 or not all(teams):
            raise ValueError(f"Ambiguous team names in player-share row: {line!r}")
        rows.append(
            PlayerSharePositionRecord(
                position=int(match.group("position")),
                home_team=teams[0],
                away_team=teams[1],
                share_1_bp=_parse_basis_points(match.group("one")),
                share_x_bp=_parse_basis_points(match.group("x")),
                share_2_bp=_parse_basis_points(match.group("two")),
            )
        )

    provider_key = f"{PROVIDER}:player-shares:{season}:{jornada}:{cutoff_date.isoformat()}"
    parsed = ParsedPlayerShareSnapshot(
        snapshot=PlayerShareSnapshotRecord(
            provider=PROVIDER,
            provider_key=provider_key,
            season=season,
            jornada=jornada,
            draw_date=draw_date,
            cutoff_date=cutoff_date,
            source_url=source_url,
        ),
        positions=tuple(sorted(rows, key=lambda row: row.position)),
    )
    validate_player_share_snapshot(parsed)
    return parsed


def persist_player_share_snapshot(
    db: Database,
    parsed: ParsedPlayerShareSnapshot,
    raw_path: Path,
    raw_sha256: str,
) -> None:
    """Store a validated snapshot and its positions in one transaction."""
    validate_player_share_snapshot(parsed)
    if not re.fullmatch(r"[0-9a-f]{64}", raw_sha256):
        raise ValueError("Player-share raw_sha256 must be a lowercase SHA-256 digest")

    snapshot = parsed.snapshot
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO player_share_snapshots(
                provider, provider_key, season, jornada, draw_date, cutoff_date,
                source_url, raw_path, raw_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider_key) DO UPDATE SET
                provider=excluded.provider,
                season=excluded.season,
                jornada=excluded.jornada,
                draw_date=excluded.draw_date,
                cutoff_date=excluded.cutoff_date,
                source_url=excluded.source_url,
                raw_path=excluded.raw_path,
                raw_sha256=excluded.raw_sha256
            """,
            (
                snapshot.provider,
                snapshot.provider_key,
                snapshot.season,
                snapshot.jornada,
                snapshot.draw_date.isoformat(),
                snapshot.cutoff_date.isoformat(),
                snapshot.source_url,
                str(raw_path),
                raw_sha256,
            ),
        )
        snapshot_row = conn.execute(
            "SELECT id FROM player_share_snapshots WHERE provider_key = ?",
            (snapshot.provider_key,),
        ).fetchone()
        if snapshot_row is None:
            raise RuntimeError("Persisted player-share snapshot is not visible in its transaction")
        snapshot_id = int(snapshot_row["id"])
        conn.execute("DELETE FROM player_share_positions WHERE snapshot_id = ?", (snapshot_id,))
        conn.executemany(
            """
            INSERT INTO player_share_positions(
                snapshot_id, position, home_team, away_team, home_team_norm, away_team_norm,
                share_1_bp, share_x_bp, share_2_bp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    snapshot_id,
                    row.position,
                    row.home_team,
                    row.away_team,
                    normalize_team(row.home_team),
                    normalize_team(row.away_team),
                    row.share_1_bp,
                    row.share_x_bp,
                    row.share_2_bp,
                )
                for row in parsed.positions
            ],
        )
