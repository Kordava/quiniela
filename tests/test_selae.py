"""Parsing of teams, scores and Pleno al 15 from SELAE result pages."""

from pathlib import Path

from quiniela_history.providers.selae import parse_detail


def test_parse_detail_columns() -> None:
    """Check the fixture records extracted from the provider's column layout."""
    html = Path("tests/fixtures/selae_detail.html").read_text()
    parsed = parse_detail(html, "https://example.test/draw")
    assert parsed.draw.draw_date.isoformat() == "2026-08-02"
    assert len(parsed.fixtures) == 15
    assert parsed.fixtures[0].home_team == "Vps"
    assert parsed.fixtures[0].sign == "2"
    assert parsed.fixtures[13].away_team == "Malmo"
    assert parsed.fixtures[14].pleno_away == "M"
