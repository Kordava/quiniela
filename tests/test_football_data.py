"""Football-Data CSV parsing and provider season identifiers."""

from pathlib import Path

from quiniela_history.providers.football_data import parse_csv, season_code


def test_parse_csv_prefers_closing_average() -> None:
    """Prefer closing average odds when several price sets are available."""
    records = parse_csv(Path("tests/fixtures/football_data.csv").read_text(), "2025-2026", "SP1")
    assert len(records) == 2
    assert records[0].odd_home == 2.60
    assert records[0].odds_columns == "AvgCH,AvgCD,AvgCA"
    assert records[0].result == "2"


def test_season_code() -> None:
    """Check the four-digit provider code for a season spanning two years."""
    assert season_code("2025-2026") == "2526"
