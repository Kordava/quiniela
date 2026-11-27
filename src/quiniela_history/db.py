"""SQLite schema and connection management for historical research data."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS draws (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_key TEXT NOT NULL UNIQUE,
    draw_date TEXT NOT NULL,
    published_at TEXT,
    source_url TEXT NOT NULL,
    raw_path TEXT,
    raw_sha256 TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fixtures (
    id INTEGER PRIMARY KEY,
    draw_id INTEGER NOT NULL REFERENCES draws(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position BETWEEN 1 AND 15),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_team_norm TEXT NOT NULL,
    away_team_norm TEXT NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result_1x2 TEXT,
    pleno_home_cat TEXT,
    pleno_away_cat TEXT,
    UNIQUE(draw_id, position)
);

CREATE TABLE IF NOT EXISTS draw_settlements (
    draw_id INTEGER PRIMARY KEY REFERENCES draws(id) ON DELETE CASCADE,
    accepted_bets INTEGER CHECK(accepted_bets IS NULL OR accepted_bets >= 0),
    reported_revenue_cents INTEGER
        CHECK(reported_revenue_cents IS NULL OR reported_revenue_cents >= 0),
    reported_prize_total_cents INTEGER
        CHECK(reported_prize_total_cents IS NULL OR reported_prize_total_cents >= 0),
    totals_status TEXT NOT NULL CHECK(totals_status IN ('verified', 'conflict', 'missing'))
);

CREATE TABLE IF NOT EXISTS draw_prize_categories (
    draw_id INTEGER NOT NULL REFERENCES draws(id) ON DELETE CASCADE,
    category TEXT NOT NULL CHECK(category IN ('p15', '14', '13', '12', '11', '10')),
    state TEXT NOT NULL CHECK(state IN ('paid', 'unpaid', 'no_winners', 'rollover', 'pending')),
    winner_count INTEGER,
    unit_payout_cents INTEGER,
    PRIMARY KEY(draw_id, category),
    CHECK(
        (state = 'paid' AND winner_count > 0 AND unit_payout_cents > 0)
        OR (state = 'unpaid' AND winner_count > 0 AND unit_payout_cents = 0)
        OR (state = 'no_winners' AND winner_count = 0 AND unit_payout_cents = 0)
        OR (state = 'rollover' AND winner_count = 0 AND unit_payout_cents IS NULL)
        OR (state = 'pending' AND winner_count IS NULL AND unit_payout_cents IS NULL)
    )
);

CREATE TABLE IF NOT EXISTS player_share_snapshots (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_key TEXT NOT NULL UNIQUE,
    season TEXT NOT NULL,
    jornada INTEGER NOT NULL CHECK(jornada > 0),
    draw_date TEXT NOT NULL,
    cutoff_date TEXT NOT NULL,
    source_url TEXT NOT NULL,
    raw_path TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(provider, season, jornada, cutoff_date)
);

CREATE TABLE IF NOT EXISTS player_share_positions (
    snapshot_id INTEGER NOT NULL REFERENCES player_share_snapshots(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position BETWEEN 1 AND 14),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_team_norm TEXT NOT NULL,
    away_team_norm TEXT NOT NULL,
    share_1_bp INTEGER NOT NULL CHECK(share_1_bp BETWEEN 0 AND 10000),
    share_x_bp INTEGER NOT NULL CHECK(share_x_bp BETWEEN 0 AND 10000),
    share_2_bp INTEGER NOT NULL CHECK(share_2_bp BETWEEN 0 AND 10000),
    PRIMARY KEY(snapshot_id, position),
    CHECK(share_1_bp + share_x_bp + share_2_bp BETWEEN 9980 AND 10020)
);

CREATE TABLE IF NOT EXISTS odds_events (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_key TEXT NOT NULL UNIQUE,
    competition TEXT NOT NULL,
    season TEXT NOT NULL,
    match_date TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_team_norm TEXT NOT NULL,
    away_team_norm TEXT NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    result_1x2 TEXT,
    odd_home REAL NOT NULL,
    odd_draw REAL NOT NULL,
    odd_away REAL NOT NULL,
    odds_columns TEXT NOT NULL,
    odds_timing TEXT NOT NULL,
    raw_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_odds_events_date ON odds_events(match_date);
CREATE INDEX IF NOT EXISTS ix_odds_events_teams ON odds_events(home_team_norm, away_team_norm);

CREATE TABLE IF NOT EXISTS fixture_odds_matches (
    fixture_id INTEGER PRIMARY KEY REFERENCES fixtures(id) ON DELETE CASCADE,
    odds_id INTEGER NOT NULL REFERENCES odds_events(id) ON DELETE CASCADE,
    score REAL NOT NULL,
    method TEXT NOT NULL,
    date_distance_days INTEGER NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fixture_odds_match_reviews (
    fixture_id INTEGER NOT NULL REFERENCES fixtures(id) ON DELETE CASCADE,
    odds_id INTEGER NOT NULL REFERENCES odds_events(id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK(status IN ('accepted', 'rejected')),
    reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(fixture_id, odds_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_fixture_odds_match_reviews_accepted
ON fixture_odds_match_reviews(fixture_id)
WHERE status = 'accepted';

CREATE TABLE IF NOT EXISTS backtest_runs (
    id INTEGER PRIMARY KEY,
    model_version TEXT NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
    fixture_id INTEGER NOT NULL REFERENCES fixtures(id) ON DELETE CASCADE,
    odds_id INTEGER NOT NULL REFERENCES odds_events(id) ON DELETE CASCADE,
    p_home REAL NOT NULL,
    p_draw REAL NOT NULL,
    p_away REAL NOT NULL,
    predicted_sign TEXT NOT NULL,
    actual_sign TEXT NOT NULL,
    correct INTEGER NOT NULL,
    log_loss REAL NOT NULL,
    brier REAL NOT NULL,
    UNIQUE(run_id, fixture_id)
);
"""


class Database:
    """Manage connections and schema creation for a local history database."""

    def __init__(self, path: Path | str):
        """Set the database path and create its parent directory."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a transaction and commit it when the operation succeeds."""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def connect_readonly(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only connection to an existing database."""
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create any missing schema objects."""
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @staticmethod
    def dumps(value: object) -> str:
        """Serialize database metadata with stable key ordering."""
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
