"""Team aliases, fixture matching and review decisions."""

from pathlib import Path

import pytest

from quiniela_history.backtest import run_market_backtest
from quiniela_history.coverage import export_coverage
from quiniela_history.db import Database
from quiniela_history.matching import match_fixtures, review_match
from quiniela_history.normalization import normalize_team


@pytest.mark.parametrize(
    ("source_name", "canonical_name"),
    [
        ("Racing de Santander", "racing santander"),
        ("Racing S.", "racing santander"),
        ("Racing Ferrol", "ferrol"),
        ("R. Ferrol", "ferrol"),
        ("Santander", "racing santander"),
        ("Sp Gijon", "sporting"),
        ("Zaragoza", "real zaragoza"),
        ("R. Zaragoza", "real zaragoza"),
        ("Sociedad B", "real sociedad b"),
        ("R. Sociedad B", "real sociedad b"),
        ("C. Leonesa", "cultural leonesa"),
        ("Vallecano", "rayo vallecano"),
        ("R. Vallecano", "rayo vallecano"),
        ("R. Madrid", "real madrid"),
        ("R. Valladolid", "real valladolid"),
        ("Cultural L.", "cultural leonesa"),
    ],
)
def test_team_aliases(source_name: str, canonical_name: str) -> None:
    """Check known team aliases against their canonical names."""
    assert normalize_team(source_name) == canonical_name


def test_exact_matching_replaces_stale_link_on_stricter_rerun(tmp_path: Path) -> None:
    """Replace obsolete matches when a later run uses stricter criteria."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    with db.connect() as conn:
        draw_id = conn.execute(
            """
            INSERT INTO draws(provider, provider_key, draw_date, source_url)
            VALUES ('test-results', 'draw-1', '2025-09-07', 'https://example.test/draw-1')
            """
        ).lastrowid
        fixture_id = conn.execute(
            """
            INSERT INTO fixtures(
                draw_id, position, home_team, away_team, home_team_norm, away_team_norm,
                home_goals, away_goals, result_1x2
            ) VALUES (?, 1, 'Almeria', 'Racing S.', 'almeria', 'racing s', 1, 0, '1')
            """,
            (draw_id,),
        ).lastrowid
        odds_id = conn.execute(
            """
            INSERT INTO odds_events(
                provider, provider_key, competition, season, match_date,
                home_team, away_team, home_team_norm, away_team_norm,
                home_goals, away_goals, result_1x2,
                odd_home, odd_draw, odd_away, odds_columns, odds_timing, raw_json
            ) VALUES (
                'football-data', 'SP2:2025-2026:2025-09-07:Almeria:Santander',
                'SP2', '2025-2026', '2025-09-07',
                'Almeria', 'Santander', 'almeria', 'santander',
                1, 0, '1', 2.0, 3.0, 4.0, 'AvgCH,AvgCD,AvgCA',
                'match_closing_proxy', '{}'
            )
            """
        ).lastrowid

    assert match_fixtures(db) == {
        "exact": 1,
        "fuzzy": 0,
        "unmatched": 0,
        "ambiguous": 0,
    }

    with db.connect() as conn:
        match = conn.execute(
            "SELECT * FROM fixture_odds_matches WHERE fixture_id = ?", (fixture_id,)
        ).fetchone()

    assert match["odds_id"] == odds_id
    assert match["score"] == 1.0
    assert match["method"] == "exact"
    assert match["confirmed"] == 1

    assert match_fixtures(db, fuzzy_threshold=1.01) == {
        "exact": 0,
        "fuzzy": 0,
        "unmatched": 1,
        "ambiguous": 0,
    }
    with db.connect() as conn:
        stale_match = conn.execute(
            "SELECT 1 FROM fixture_odds_matches WHERE fixture_id = ?", (fixture_id,)
        ).fetchone()
    assert stale_match is None

    assert match_fixtures(db)["exact"] == 1
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO odds_events(
                provider, provider_key, competition, season, match_date,
                home_team, away_team, home_team_norm, away_team_norm,
                home_goals, away_goals, result_1x2,
                odd_home, odd_draw, odd_away, odds_columns, odds_timing, raw_json
            )
            SELECT provider, 'duplicate-odds', competition, season, match_date,
                   home_team, away_team, home_team_norm, away_team_norm,
                   home_goals, away_goals, result_1x2,
                   odd_home, odd_draw, odd_away, odds_columns, odds_timing, raw_json
            FROM odds_events WHERE id = ?
            """,
            (odds_id,),
        )
    assert match_fixtures(db)["ambiguous"] == 1
    with db.connect() as conn:
        ambiguous_stale_match = conn.execute(
            "SELECT 1 FROM fixture_odds_matches WHERE fixture_id = ?", (fixture_id,)
        ).fetchone()
    assert ambiguous_stale_match is None


def create_fuzzy_scenario(tmp_path: Path) -> tuple[Database, int, int]:
    """Build a fixture whose odds link requires manual review."""
    db = Database(tmp_path / "review.sqlite3")
    db.initialize()
    with db.connect() as conn:
        draw_id = conn.execute(
            """
            INSERT INTO draws(provider, provider_key, draw_date, source_url)
            VALUES ('test-results', 'review-draw', '2025-09-07', 'https://example.test/review')
            """
        ).lastrowid
        fixture_id = conn.execute(
            """
            INSERT INTO fixtures(
                draw_id, position, home_team, away_team, home_team_norm, away_team_norm,
                home_goals, away_goals, result_1x2
            ) VALUES (?, 1, 'Alpha United', 'Beta City', 'alpha united', 'beta city', 2, 1, '1')
            """,
            (draw_id,),
        ).lastrowid
        odds_id = conn.execute(
            """
            INSERT INTO odds_events(
                provider, provider_key, competition, season, match_date,
                home_team, away_team, home_team_norm, away_team_norm,
                home_goals, away_goals, result_1x2,
                odd_home, odd_draw, odd_away, odds_columns, odds_timing, raw_json
            ) VALUES (
                'football-data', 'review-odds', 'SP1', '2025-2026', '2025-09-09',
                'Alpha Utd', 'Beta City', 'alpha utd', 'beta city',
                2, 1, '1', 2.0, 3.0, 4.0, 'AvgCH,AvgCD,AvgCA',
                'match_closing_proxy', '{}'
            )
            """
        ).lastrowid
    assert fixture_id is not None
    assert odds_id is not None
    return db, fixture_id, odds_id


def test_review_lifecycle_controls_matching(tmp_path: Path) -> None:
    """Exercise the matching outcomes produced by successive review decisions."""
    db, fixture_id, odds_id = create_fuzzy_scenario(tmp_path)

    assert match_fixtures(db, fuzzy_threshold=0.5)["fuzzy"] == 1

    assert review_match(db, fixture_id, odds_id, "accepted")["status"] == "accepted"
    assert match_fixtures(db, max_days=0, fuzzy_threshold=1.01)["fuzzy"] == 1
    with db.connect() as conn:
        accepted = conn.execute(
            """
            SELECT m.odds_id, r.status
            FROM fixture_odds_matches m
            JOIN fixture_odds_match_reviews r
              ON r.fixture_id = m.fixture_id AND r.odds_id = m.odds_id
            WHERE m.fixture_id = ?
            """,
            (fixture_id,),
        ).fetchone()
    assert tuple(accepted) == (odds_id, "accepted")

    review_match(db, fixture_id, odds_id, "pending")
    with db.connect() as conn:
        explicit_review = conn.execute(
            "SELECT 1 FROM fixture_odds_match_reviews WHERE fixture_id = ? AND odds_id = ?",
            (fixture_id, odds_id),
        ).fetchone()
        current_match = conn.execute(
            "SELECT method FROM fixture_odds_matches WHERE fixture_id = ?", (fixture_id,)
        ).fetchone()
    assert explicit_review is None
    assert current_match["method"] == "fuzzy"
    assert match_fixtures(db, fuzzy_threshold=1.01)["unmatched"] == 1

    review_match(db, fixture_id, odds_id, "accepted")
    review_match(db, fixture_id, odds_id, "rejected")
    assert match_fixtures(db, fuzzy_threshold=0.5)["unmatched"] == 1
    with db.connect() as conn:
        current_match = conn.execute(
            "SELECT 1 FROM fixture_odds_matches WHERE fixture_id = ?", (fixture_id,)
        ).fetchone()
        rejected = conn.execute(
            """
            SELECT status FROM fixture_odds_match_reviews
            WHERE fixture_id = ? AND odds_id = ?
            """,
            (fixture_id, odds_id),
        ).fetchone()
    assert current_match is None
    assert rejected["status"] == "rejected"


def test_backtest_and_coverage_require_reviewed_agree_match(tmp_path: Path) -> None:
    """Include reviewed matches in coverage and backtests only when results agree."""
    db, fixture_id, odds_id = create_fuzzy_scenario(tmp_path)
    match_fixtures(db, fuzzy_threshold=0.5)

    pending_coverage = export_coverage(db, tmp_path / "pending.csv").read_text()
    pending_run = run_market_backtest(db, allow_match_closing_proxy=True)
    with db.connect() as conn:
        pending_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE run_id = ?", (pending_run,)
        ).fetchone()[0]
    assert pending_count == 0
    assert "pending,agree" in pending_coverage

    review_match(db, fixture_id, odds_id, "accepted")
    accepted_run = run_market_backtest(db, allow_match_closing_proxy=True)
    with db.connect() as conn:
        accepted_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE run_id = ?", (accepted_run,)
        ).fetchone()[0]
        config = conn.execute(
            "SELECT config_json FROM backtest_runs WHERE id = ?", (accepted_run,)
        ).fetchone()[0]
    assert accepted_count == 1
    assert '"match_review_status": "accepted"' in config
    assert '"result_check": "agree"' in config

    with db.connect() as conn:
        conn.execute("UPDATE odds_events SET result_1x2 = '2' WHERE id = ?", (odds_id,))
    conflict_run = run_market_backtest(db, allow_match_closing_proxy=True)
    coverage = export_coverage(db, tmp_path / "coverage.csv").read_text()
    with db.connect() as conn:
        conflict_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE run_id = ?", (conflict_run,)
        ).fetchone()[0]
    assert conflict_count == 0
    assert "result_conflicts" in coverage
    assert "accepted,conflict" in coverage

    with db.connect() as conn:
        conn.execute("UPDATE odds_events SET result_1x2 = NULL WHERE id = ?", (odds_id,))
    unavailable_coverage = export_coverage(db, tmp_path / "unavailable.csv").read_text()
    assert "accepted,unavailable" in unavailable_coverage
