"""End-to-end coverage of draw ingestion, matching and forecast persistence."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from quiniela_history.backtest import export_report, run_market_backtest
from quiniela_history.db import Database
from quiniela_history.matching import match_fixtures
from quiniela_history.providers.football_data import FootballDataIngestor
from quiniela_history.providers.results import persist_draw
from quiniela_history.providers.selae import parse_detail


def test_end_to_end_partial_coverage(tmp_path: Path) -> None:
    """Follow two matched fixtures from raw provider data through a saved backtest."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    html = Path("tests/fixtures/selae_detail.html").read_text()
    parsed = parse_detail(html, "https://example.test/draw")
    raw_path = tmp_path / "draw.html"
    raw_path.write_text(html)
    persist_draw(db, parsed, raw_path, hashlib.sha256(html.encode()).hexdigest())

    FootballDataIngestor(db, tmp_path / "raw").ingest_file(
        Path("tests/fixtures/football_data.csv"), "2025-2026", "SP1"
    )
    stats = match_fixtures(db)
    assert stats["exact"] == 2

    run_id = run_market_backtest(db, allow_match_closing_proxy=True)
    report = export_report(db, run_id, tmp_path / "report.csv")
    assert report.exists()
    assert "matches,2" in report.read_text()

    with db.connect() as conn:
        run = conn.execute(
            "SELECT model_version, config_json FROM backtest_runs WHERE id = ?", (run_id,)
        ).fetchone()
    assert run is not None
    config = json.loads(run["config_json"])
    assert run["model_version"] == "market_favorite_v1"
    assert config["dataset"]["sample_count"] == 2
    assert len(config["dataset"]["fingerprint_sha256"]) == 64
    assert config["dataset"]["fingerprint_version"] == "evaluation_dataset_v1"
    assert config["dataset"]["ordering"] == "draw_date,position,draw_key,odds_key"
    assert config["dataset"]["selection"] == [
        "fixture_position_1_14",
        "fixture_result_1x2",
        "accepted_review_or_automatic_exact",
        "odds_result_agrees_with_fixture",
    ]

    with (
        patch(
            "quiniela_history.forecasting.market.MarketFavoriteModel.forecast",
            autospec=True,
            side_effect=RuntimeError("forecast failed"),
        ),
        pytest.raises(RuntimeError, match="forecast failed"),
    ):
        run_market_backtest(db, allow_match_closing_proxy=True)

    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 1
