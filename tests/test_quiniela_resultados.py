"""Historical manifest validation and QuinielaResultados ingestion tests."""

import hashlib
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from quiniela_history.cli import build_parser
from quiniela_history.db import Database
from quiniela_history.http import HttpClient
from quiniela_history.providers.quiniela_resultados import (
    HistoricalDrawSource,
    QuinielaResultadosIngestor,
    parse_page,
    read_manifest,
)
from quiniela_history.providers.results import validate_parsed_draw

FIXTURE_PATH = Path("tests/fixtures/quiniela_resultados_2024-08-18.html")
SOURCE_URL = "https://www.quinielaresultados.es/quiniela-domingo.php?del-dia=2024-08-18"
CALENDAR_URL = (
    "https://www.loteriasyapuestas.es/f/loterias/documentos/Quiniela/Calendarios/"
    "CALENDARIO_Quiniela_provisional_24-25.pdf"
)
SOURCE = HistoricalDrawSource(
    season="2024-2025",
    jornada=1,
    draw_date=date(2024, 8, 18),
    source_url=SOURCE_URL,
    calendar_url=CALENDAR_URL,
)


def fixture_text() -> str:
    """Read the bundled historical results page."""
    return FIXTURE_PATH.read_text(encoding="utf-8")


def manifest_text(*rows: str) -> str:
    """Build a CSV manifest from individual draw entries."""
    header = "season,jornada,draw_date,source_url,calendar_url\n"
    return header + "\n".join(rows) + "\n"


def source_row(*, jornada: int = 1, draw_date: str = "2024-08-18", url: str = SOURCE_URL) -> str:
    """Construct one configurable season manifest row."""
    return f"2024-2025,{jornada},{draw_date},{url},{CALENDAR_URL}"


def test_parse_page_normalizes_adjudicated_signs_category_only_pleno_and_payouts() -> None:
    """Check adjudicated results, Pleno al 15 categories and historical payouts."""
    parsed, settlement = parse_page(fixture_text(), SOURCE)
    categories = {prize.category: prize for prize in settlement.categories}

    assert parsed.draw.provider_key == "quinielaresultados:2024-08-18"
    assert [fixture.position for fixture in parsed.fixtures] == list(range(1, 16))
    assert (parsed.fixtures[0].home_team, parsed.fixtures[0].away_team) == ("Celta", "Alavés")
    assert (parsed.fixtures[0].home_goals, parsed.fixtures[0].sign) == (None, "1")
    assert (parsed.fixtures[-1].home_goals, parsed.fixtures[-1].away_goals) == (None, None)
    assert (parsed.fixtures[-1].pleno_home, parsed.fixtures[-1].pleno_away) == ("M", "0")
    assert settlement.totals_status == "missing"
    assert categories["14"].state == "no_winners"
    assert categories["13"].unit_payout_cents == 16_093_238
    assert categories["11"].unit_payout_cents == 31_310
    assert categories["10"].winner_count == 4_188
    validate_parsed_draw(parsed)


def test_parse_page_rejects_date_position_category_and_money_contract_violations() -> None:
    """Reject inconsistent dates, positions, prize categories and money fields."""
    html = fixture_text()
    wrong_date = replace(SOURCE, draw_date=date(2024, 8, 25))
    with pytest.raises(ValueError, match="page date does not match"):
        parse_page(html, wrong_date)
    with pytest.raises(ValueError, match="ordered positions 1 through 15"):
        parse_page(html.replace("<td>14</td>", "<td>13</td>", 1), SOURCE)
    with pytest.raises(ValueError, match="Duplicate QuinielaResultados prize category"):
        parse_page(html.replace("2ª (13 Aciertos)", "1ª (14 Aciertos)", 1), SOURCE)
    with pytest.raises(ValueError, match="Invalid Spanish euro amount"):
        parse_page(html.replace("313,1 €", "313,123 €", 1), SOURCE)


def test_manifest_contract_and_tracked_validation_sets(tmp_path: Path) -> None:
    """Check the bundled seasonal manifests against the supported format."""
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest_text(source_row()), encoding="utf-8")

    assert read_manifest(manifest) == (SOURCE,)
    assert len(read_manifest(Path("data/manifests/quiniela-2023-2024.csv"))) == 35
    assert len(read_manifest(Path("data/manifests/quiniela-2024-2025.csv"))) == 34

    manifest.write_text(manifest_text(source_row(), source_row()), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate season/jornada"):
        read_manifest(manifest)


@pytest.mark.parametrize(
    ("url", "message"),
    [
        (
            "https://evil.example/quiniela-domingo.php?del-dia=2024-08-18",
            "Unexpected QuinielaResultados source URL",
        ),
        (
            "https://www.quinielaresultados.es/quiniela-domingo.php?del-dia=2024-08-25",
            "Source date mismatch",
        ),
    ],
)
def test_manifest_rejects_untrusted_or_mismatched_source(
    tmp_path: Path, url: str, message: str
) -> None:
    """Reject source links that conflict with the expected host or draw date."""
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest_text(source_row(url=url)), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        read_manifest(manifest)


def test_ingest_is_idempotent_and_reuses_cached_page(tmp_path: Path) -> None:
    """Import the same cached historical page twice and check the stored result."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest_text(source_row()), encoding="utf-8")
    http = create_autospec(HttpClient, instance=True)
    http.get_text.return_value = fixture_text()
    ingestor = QuinielaResultadosIngestor(db, tmp_path / "raw", http=http)

    assert ingestor.ingest_manifest(manifest).ingested_count == 1
    assert ingestor.ingest_manifest(manifest).ingested_count == 1

    with db.connect() as conn:
        draw = conn.execute("SELECT * FROM draws").fetchone()
        fixture_count = conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0]
        settlement = conn.execute("SELECT * FROM draw_settlements").fetchone()
        category_count = conn.execute("SELECT COUNT(*) FROM draw_prize_categories").fetchone()[0]
    assert draw["provider"] == "quinielaresultados"
    assert draw["raw_sha256"] == hashlib.sha256(Path(draw["raw_path"]).read_bytes()).hexdigest()
    assert fixture_count == 15
    assert settlement["totals_status"] == "missing"
    assert category_count == 6
    http.get_text.assert_called_once_with(SOURCE_URL)


def test_continue_on_error_reports_validation_gap_and_ingests_remaining_draw(
    tmp_path: Path,
) -> None:
    """Record a failed entry and continue importing the remaining draws."""
    second_url = SOURCE_URL.replace("2024-08-18", "2024-08-25")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        manifest_text(source_row(), source_row(jornada=2, draw_date="2024-08-25", url=second_url)),
        encoding="utf-8",
    )
    valid_second = fixture_text().replace("18/08/2024", "25/08/2024")
    invalid_first = fixture_text().replace("2ª (13 Aciertos)", "1ª (14 Aciertos)", 1)
    http = create_autospec(HttpClient, instance=True)
    http.get_text.side_effect = [invalid_first, valid_second]
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    result = QuinielaResultadosIngestor(db, tmp_path / "raw", http=http).ingest_manifest(
        manifest, continue_on_error=True
    )

    assert result.ingested_count == 1
    assert len(result.failures) == 1
    assert result.failures[0].source.draw_date == date(2024, 8, 18)
    assert result.failures[0].error_type == "ValueError"
    assert "Duplicate QuinielaResultados prize category" in result.failures[0].message
    with db.connect() as conn:
        assert conn.execute("SELECT draw_date FROM draws").fetchone()[0] == "2024-08-25"


def test_fetch_results_cli_accepts_historical_manifest() -> None:
    """Check that the results command accepts a historical season manifest."""
    args = build_parser().parse_args(
        [
            "fetch-results",
            "--provider",
            "quinielaresultados",
            "--dates-file",
            "data/manifests/quiniela-2024-2025.csv",
            "--continue-on-error",
        ]
    )

    assert args.provider == "quinielaresultados"
    assert args.dates_file == Path("data/manifests/quiniela-2024-2025.csv")
    assert args.continue_on_error is True
