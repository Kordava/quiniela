"""Historical match results and decimal odds from Football-Data CSV files."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import date, datetime
from pathlib import Path

from quiniela_history.db import Database
from quiniela_history.http import HttpClient
from quiniela_history.models import OddsRecord, Sign
from quiniela_history.normalization import normalize_team

URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season_code}/{division}.csv"

ODDS_POLICIES = [
    ("AvgCH", "AvgCD", "AvgCA"),
    ("PSCH", "PSCD", "PSCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("MaxCH", "MaxCD", "MaxCA"),
    ("AvgH", "AvgD", "AvgA"),
    ("PSH", "PSD", "PSA"),
    ("B365H", "B365D", "B365A"),
]
RESULT_SIGNS: dict[str, Sign] = {"H": "1", "D": "X", "A": "2"}


def season_code(season: str) -> str:
    """Convert a season label to the provider's four-digit directory code."""
    start, end = season.replace("/", "-").split("-", maxsplit=1)
    return start[-2:] + end[-2:]


def parse_date(value: str) -> date:
    """Parse the match date formats used in Football-Data files."""
    value = value.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
        try:
            # Football-Data supplies a calendar date; an optional time has no timezone semantics.
            return datetime.strptime(value, fmt).date()  # noqa: DTZ007
        except ValueError:
            pass
    raise ValueError(f"Unsupported Football-Data date: {value!r}")


def _float(row: dict[str, str], key: str) -> float | None:
    """Read a usable decimal price from an odds column."""
    value = (row.get(key) or "").strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if number > 1.0 else None


def select_odds(row: dict[str, str]) -> tuple[float, float, float, str] | None:
    """Choose the preferred complete set of home, draw and away prices."""
    for home_key, draw_key, away_key in ODDS_POLICIES:
        home = _float(row, home_key)
        draw = _float(row, draw_key)
        away = _float(row, away_key)
        if home is not None and draw is not None and away is not None:
            return home, draw, away, f"{home_key},{draw_key},{away_key}"
    return None


def parse_csv(content: str, season: str, division: str) -> list[OddsRecord]:
    """Parse match results with usable odds from a Football-Data CSV."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    result: list[OddsRecord] = []
    for row in reader:
        home = (row.get("HomeTeam") or "").strip()
        away = (row.get("AwayTeam") or "").strip()
        date_value = (row.get("Date") or "").strip()
        odds = select_odds(row)
        if not home or not away or not date_value or not odds:
            continue
        match_date = parse_date(date_value)
        ftr = (row.get("FTR") or "").strip().upper()
        sign = RESULT_SIGNS.get(ftr)
        provider_key = hashlib.sha256(
            f"football-data|{season}|{division}|{match_date}|{home}|{away}".encode()
        ).hexdigest()
        result.append(
            OddsRecord(
                provider_key=provider_key,
                competition=division,
                season=season,
                match_date=match_date,
                home_team=home,
                away_team=away,
                home_goals=int(row["FTHG"]) if (row.get("FTHG") or "").isdigit() else None,
                away_goals=int(row["FTAG"]) if (row.get("FTAG") or "").isdigit() else None,
                result=sign,
                odd_home=odds[0],
                odd_draw=odds[1],
                odd_away=odds[2],
                odds_columns=odds[3],
            )
        )
    return result


class FootballDataIngestor:
    """Import Football-Data matches into the history database."""

    def __init__(self, db: Database, raw_dir: Path, http: HttpClient | None = None):
        """Configure database storage, the local cache and the provider client."""
        self.db = db
        self.raw_dir = raw_dir
        self.http = http or HttpClient()

    def ingest(
        self,
        seasons: list[str],
        divisions: list[str],
        refresh: bool = False,
    ) -> int:
        """Fetch season and division files and import their usable odds."""
        count = 0
        for season in seasons:
            code = season_code(season)
            for division in divisions:
                url = URL_TEMPLATE.format(season_code=code, division=division)
                raw_path = self.raw_dir / "football-data" / code / f"{division}.csv"
                if raw_path.exists() and not refresh:
                    content = raw_path.read_text(encoding="utf-8-sig")
                else:
                    content = self.http.get_text(url)
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(content, encoding="utf-8")
                records = parse_csv(content, season, division)
                self._persist(records)
                count += len(records)
        return count

    def ingest_file(self, path: Path, season: str, division: str) -> int:
        """Import match odds from an existing CSV file."""
        records = parse_csv(path.read_text(encoding="utf-8-sig"), season, division)
        self._persist(records)
        return len(records)

    def _persist(self, records: list[OddsRecord]) -> None:
        """Store imported odds records and their source column information."""
        with self.db.connect() as conn:
            for record in records:
                raw = {
                    "provider_key": record.provider_key,
                    "competition": record.competition,
                    "season": record.season,
                    "match_date": record.match_date.isoformat(),
                    "home_team": record.home_team,
                    "away_team": record.away_team,
                    "odds_columns": record.odds_columns,
                }
                conn.execute(
                    """
                    INSERT INTO odds_events(
                        provider, provider_key, competition, season, match_date,
                        home_team, away_team, home_team_norm, away_team_norm,
                        home_goals, away_goals, result_1x2,
                        odd_home, odd_draw, odd_away, odds_columns, odds_timing, raw_json
                    ) VALUES('football-data', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(provider_key) DO UPDATE SET
                        odd_home=excluded.odd_home,
                        odd_draw=excluded.odd_draw,
                        odd_away=excluded.odd_away,
                        odds_columns=excluded.odds_columns,
                        raw_json=excluded.raw_json
                    """,
                    (
                        record.provider_key,
                        record.competition,
                        record.season,
                        record.match_date.isoformat(),
                        record.home_team,
                        record.away_team,
                        normalize_team(record.home_team),
                        normalize_team(record.away_team),
                        record.home_goals,
                        record.away_goals,
                        record.result,
                        record.odd_home,
                        record.odd_draw,
                        record.odd_away,
                        record.odds_columns,
                        record.timing,
                        Database.dumps(raw),
                    ),
                )
