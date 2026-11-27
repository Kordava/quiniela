"""Temporal model comparison, report publication and rollback tests."""

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from quiniela_history.backtest import run_model_comparison
from quiniela_history.db import Database
from quiniela_history.normalization import normalize_team


def comparison_db(path: Path) -> Database:
    """Build a multi-draw database suitable for fitting and testing both models."""
    db = Database(path)
    db.initialize()
    start = date(2025, 8, 1)
    signs = ("1", "X", "2")
    odds_by_sign = {
        "1": (1.7, 3.8, 5.0),
        "X": (3.2, 2.3, 3.6),
        "2": (5.0, 3.8, 1.8),
    }
    with db.connect() as conn:
        for draw_offset in range(4):
            draw_date = start + timedelta(days=7 * draw_offset)
            draw = conn.execute(
                """
                INSERT INTO draws(provider, provider_key, draw_date, source_url)
                VALUES('test', ?, ?, ?)
                """,
                (f"draw:{draw_date}", draw_date.isoformat(), f"https://example.test/{draw_date}"),
            )
            assert draw.lastrowid is not None
            for position, sign in enumerate(signs, start=1):
                home = f"Home {draw_offset} {position}"
                away = f"Away {draw_offset} {position}"
                fixture = conn.execute(
                    """
                    INSERT INTO fixtures(
                        draw_id, position, home_team, away_team,
                        home_team_norm, away_team_norm, result_1x2
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        draw.lastrowid,
                        position,
                        home,
                        away,
                        normalize_team(home),
                        normalize_team(away),
                        sign,
                    ),
                )
                assert fixture.lastrowid is not None
                odd_home, odd_draw, odd_away = odds_by_sign[sign]
                odds = conn.execute(
                    """
                    INSERT INTO odds_events(
                        provider, provider_key, competition, season, match_date,
                        home_team, away_team, home_team_norm, away_team_norm,
                        result_1x2, odd_home, odd_draw, odd_away,
                        odds_columns, odds_timing, raw_json
                    ) VALUES('test', ?, 'TEST', '2025-2026', ?, ?, ?, ?, ?, ?, ?, ?, ?,
                             'test', 'match_closing_proxy', '{}')
                    """,
                    (
                        f"odds:{draw_date}:{position}",
                        draw_date.isoformat(),
                        home,
                        away,
                        normalize_team(home),
                        normalize_team(away),
                        sign,
                        odd_home,
                        odd_draw,
                        odd_away,
                    ),
                )
                assert odds.lastrowid is not None
                conn.execute(
                    """
                    INSERT INTO fixture_odds_matches(
                        fixture_id, odds_id, score, method, date_distance_days, confirmed
                    ) VALUES (?, ?, 1.0, 'exact', 0, 1)
                    """,
                    (fixture.lastrowid, odds.lastrowid),
                )
    return db


def test_model_comparison_persists_identical_temporal_test_samples(tmp_path: Path) -> None:
    """Check that both stored runs score exactly the same held-out fixtures."""
    db = comparison_db(tmp_path / "comparison.sqlite3")
    report = tmp_path / "comparison.csv"

    result = run_model_comparison(
        db,
        train_fraction=0.5,
        allow_match_closing_proxy=True,
        report_path=report,
    )

    assert report == result.report_path
    assert report.exists()
    with db.connect() as conn:
        runs = conn.execute(
            "SELECT id, model_version, config_json FROM backtest_runs ORDER BY id"
        ).fetchall()
        prediction_sets = {
            row["id"]: {
                item[0]
                for item in conn.execute(
                    "SELECT fixture_id FROM predictions WHERE run_id = ?", (row["id"],)
                )
            }
            for row in runs
        }

    assert [row["model_version"] for row in runs] == [
        "market_favorite_v1",
        "market_logit_v1",
    ]
    configs = [json.loads(row["config_json"]) for row in runs]
    assert configs[0]["dataset"]["sample_count"] == 6
    assert (
        configs[0]["dataset"]["fingerprint_sha256"] == configs[1]["dataset"]["fingerprint_sha256"]
    )
    assert configs[0]["evaluation"] == configs[1]["evaluation"]
    assert configs[0]["evaluation"]["train_sample_count"] == 6
    assert configs[0]["evaluation"]["test_sample_count"] == 6
    assert configs[0]["evaluation"]["cutoff_date"] == "2025-08-08"
    assert configs[0]["evaluation"]["first_test_date"] == "2025-08-15"
    assert configs[1]["classes"] == ["1", "2", "X"]
    assert prediction_sets[runs[0]["id"]] == prediction_sets[runs[1]["id"]]
    assert len(prediction_sets[runs[0]["id"]]) == 6

    content = report.read_text()
    assert "market_favorite_v1" in content
    assert "market_logit_v1" in content
    assert configs[0]["dataset"]["fingerprint_sha256"] in content
    assert "fixture_id" in content


def test_model_comparison_is_deterministic(tmp_path: Path) -> None:
    """Compare repeated runs on the same ordered draws."""
    db = comparison_db(tmp_path / "comparison.sqlite3")

    first = run_model_comparison(db, 0.5, True, tmp_path / "first.csv")
    second = run_model_comparison(db, 0.5, True, tmp_path / "second.csv")

    with db.connect() as conn:
        first_config = json.loads(
            conn.execute(
                "SELECT config_json FROM backtest_runs WHERE id = ?", (first.logit_run_id,)
            ).fetchone()[0]
        )
        second_config = json.loads(
            conn.execute(
                "SELECT config_json FROM backtest_runs WHERE id = ?", (second.logit_run_id,)
            ).fetchone()[0]
        )
        first_predictions = conn.execute(
            """
            SELECT fixture_id, p_home, p_draw, p_away
            FROM predictions WHERE run_id = ? ORDER BY fixture_id
            """,
            (first.logit_run_id,),
        ).fetchall()
        second_predictions = conn.execute(
            """
            SELECT fixture_id, p_home, p_draw, p_away
            FROM predictions WHERE run_id = ? ORDER BY fixture_id
            """,
            (second.logit_run_id,),
        ).fetchall()

    assert first_config == second_config
    assert [tuple(row) for row in first_predictions] == [tuple(row) for row in second_predictions]


def test_model_comparison_rolls_back_both_runs_when_report_fails(tmp_path: Path) -> None:
    """Roll back both stored runs when the comparison report cannot be written."""
    db = comparison_db(tmp_path / "comparison.sqlite3")
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("occupied")

    with pytest.raises(OSError):
        run_model_comparison(
            db,
            train_fraction=0.5,
            allow_match_closing_proxy=True,
            report_path=not_a_directory / "comparison.csv",
        )

    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_model_comparison_removes_temporary_report_when_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remove the staged comparison report after a publication failure."""
    db = comparison_db(tmp_path / "comparison.sqlite3")
    report = tmp_path / "comparison.csv"

    def failed_replace(source: Path, target: Path) -> Path:
        """Simulate a failure while publishing the staged report."""
        raise OSError(f"could not publish {source} as {target}")

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="could not publish"):
        run_model_comparison(db, 0.5, True, report)

    assert not report.exists()
    assert not list(tmp_path.glob(".comparison.csv.*.tmp"))
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
