"""Automatic fixture matching and manual review of candidate odds records."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Literal

from quiniela_history.db import Database
from quiniela_history.normalization import pair_similarity

type ReviewStatus = Literal["accepted", "rejected", "pending"]


def _upsert_match(
    conn: sqlite3.Connection,
    fixture_id: int,
    odds_id: int,
    score: float,
    method: str,
    distance: int,
) -> None:
    """Insert or update a link between a fixture and an odds record."""
    conn.execute(
        """
        INSERT INTO fixture_odds_matches(
            fixture_id, odds_id, score, method, date_distance_days, confirmed
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(fixture_id) DO UPDATE SET
            odds_id=excluded.odds_id,
            score=excluded.score,
            method=excluded.method,
            date_distance_days=excluded.date_distance_days,
            confirmed=excluded.confirmed
        """,
        (fixture_id, odds_id, score, method, distance, int(method == "exact")),
    )


def review_match(
    db: Database, fixture_id: int, odds_id: int, status: ReviewStatus
) -> dict[str, int | str]:
    """Record a review decision for a fixture and odds pair."""
    with db.connect() as conn:
        fixture = conn.execute(
            """
            SELECT f.*, d.draw_date
            FROM fixtures f
            JOIN draws d ON d.id = f.draw_id
            WHERE f.id = ? AND f.position <= 14
            """,
            (fixture_id,),
        ).fetchone()
        if fixture is None:
            raise ValueError(f"Eligible fixture {fixture_id} does not exist")
        odds = conn.execute("SELECT * FROM odds_events WHERE id = ?", (odds_id,)).fetchone()
        if odds is None:
            raise ValueError(f"Odds event {odds_id} does not exist")

        if status == "pending":
            conn.execute(
                "DELETE FROM fixture_odds_match_reviews WHERE fixture_id = ? AND odds_id = ?",
                (fixture_id, odds_id),
            )
        else:
            if status == "accepted":
                conn.execute(
                    """
                    DELETE FROM fixture_odds_match_reviews
                    WHERE fixture_id = ? AND status = 'accepted' AND odds_id != ?
                    """,
                    (fixture_id, odds_id),
                )
            conn.execute(
                """
                INSERT INTO fixture_odds_match_reviews(fixture_id, odds_id, status)
                VALUES (?, ?, ?)
                ON CONFLICT(fixture_id, odds_id) DO UPDATE SET
                    status=excluded.status,
                    reviewed_at=CURRENT_TIMESTAMP
                """,
                (fixture_id, odds_id, status),
            )

        if status == "accepted":
            fixture_date = date.fromisoformat(fixture["draw_date"])
            distance = abs((date.fromisoformat(odds["match_date"]) - fixture_date).days)
            score = pair_similarity(
                fixture["home_team"],
                fixture["away_team"],
                odds["home_team"],
                odds["away_team"],
            )
            method = "exact" if score == 1.0 else "fuzzy"
            _upsert_match(conn, fixture_id, odds_id, score, method, distance)
        elif status == "rejected":
            conn.execute(
                "DELETE FROM fixture_odds_matches WHERE fixture_id = ? AND odds_id = ?",
                (fixture_id, odds_id),
            )

    return {"fixture_id": fixture_id, "odds_id": odds_id, "status": status}


def match_fixtures(
    db: Database, max_days: int = 2, fuzzy_threshold: float = 0.84
) -> dict[str, int]:
    """Match fixtures to odds records using teams, dates and observed results."""
    stats = {"exact": 0, "fuzzy": 0, "unmatched": 0, "ambiguous": 0}
    with db.connect() as conn:
        fixtures = conn.execute(
            """
            SELECT f.*, d.draw_date
            FROM fixtures f
            JOIN draws d ON d.id = f.draw_id
            WHERE f.position <= 14
            ORDER BY d.draw_date, f.position
            """
        ).fetchall()
        for fixture in fixtures:
            fixture_date = date.fromisoformat(fixture["draw_date"])
            accepted = conn.execute(
                """
                SELECT o.*
                FROM fixture_odds_match_reviews r
                JOIN odds_events o ON o.id = r.odds_id
                WHERE r.fixture_id = ? AND r.status = 'accepted'
                """,
                (fixture["id"],),
            ).fetchone()
            if accepted is not None:
                distance = abs((date.fromisoformat(accepted["match_date"]) - fixture_date).days)
                score = pair_similarity(
                    fixture["home_team"],
                    fixture["away_team"],
                    accepted["home_team"],
                    accepted["away_team"],
                )
                method = "exact" if score == 1.0 else "fuzzy"
                _upsert_match(conn, fixture["id"], accepted["id"], score, method, distance)
                stats[method] += 1
                continue

            candidates = conn.execute(
                """
                SELECT o.* FROM odds_events o
                WHERE o.match_date BETWEEN date(?, ?) AND date(?, ?)
                  AND NOT EXISTS (
                      SELECT 1 FROM fixture_odds_match_reviews r
                      WHERE r.fixture_id = ? AND r.odds_id = o.id AND r.status = 'rejected'
                  )
                """,
                (
                    fixture_date.isoformat(),
                    f"-{max_days} day",
                    fixture_date.isoformat(),
                    f"+{max_days} day",
                    fixture["id"],
                ),
            ).fetchall()
            ranked: list[tuple[float, int, int, str]] = []
            for candidate in candidates:
                distance = abs((date.fromisoformat(candidate["match_date"]) - fixture_date).days)
                score = pair_similarity(
                    fixture["home_team"],
                    fixture["away_team"],
                    candidate["home_team"],
                    candidate["away_team"],
                )
                method = "exact" if score == 1.0 else "fuzzy"
                ranked.append((score, -distance, candidate["id"], method))
            ranked.sort(reverse=True)
            if not ranked or ranked[0][0] < fuzzy_threshold:
                conn.execute(
                    "DELETE FROM fixture_odds_matches WHERE fixture_id = ?",
                    (fixture["id"],),
                )
                stats["unmatched"] += 1
                continue
            best = ranked[0]
            if len(ranked) > 1 and abs(best[0] - ranked[1][0]) < 0.02 and best[1] == ranked[1][1]:
                conn.execute(
                    "DELETE FROM fixture_odds_matches WHERE fixture_id = ?",
                    (fixture["id"],),
                )
                stats["ambiguous"] += 1
                continue
            distance = -best[1]
            _upsert_match(conn, fixture["id"], best[2], best[0], best[3], distance)
            stats[best[3]] += 1
    return stats
