"""CSV reporting for draw coverage and unresolved fixture matches."""

from __future__ import annotations

import csv
from pathlib import Path

from quiniela_history.db import Database


def export_coverage(db: Database, path: Path) -> Path:
    """Write draw coverage and fixture matching details to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with db.connect() as conn:
        rows = conn.execute(
            """
            WITH match_states AS (
                SELECT m.fixture_id,
                       m.method,
                       CASE
                           WHEN r.status = 'accepted' THEN 'accepted'
                           WHEN r.status = 'rejected' THEN 'rejected'
                           WHEN m.method = 'exact' THEN 'accepted'
                           ELSE 'pending'
                       END AS review_status,
                       CASE
                           WHEN f.result_1x2 IS NULL
                             OR o.result_1x2 IS NULL
                             OR f.result_1x2 NOT IN ('1', 'X', '2')
                             OR o.result_1x2 NOT IN ('1', 'X', '2') THEN 'unavailable'
                           WHEN f.result_1x2 = o.result_1x2 THEN 'agree'
                           ELSE 'conflict'
                       END AS result_check
                FROM fixture_odds_matches m
                JOIN fixtures f ON f.id = m.fixture_id
                JOIN odds_events o ON o.id = m.odds_id
                LEFT JOIN fixture_odds_match_reviews r
                  ON r.fixture_id = m.fixture_id AND r.odds_id = m.odds_id
            )
            SELECT d.provider_key,
                   d.draw_date,
                   COUNT(f.id) AS expected_matches,
                   COUNT(ms.fixture_id) AS linked_matches,
                   SUM(CASE WHEN ms.review_status = 'accepted' THEN 1 ELSE 0 END)
                       AS accepted_matches,
                   SUM(CASE WHEN ms.review_status = 'pending' THEN 1 ELSE 0 END)
                       AS pending_matches,
                   SUM(CASE WHEN ms.result_check = 'conflict' THEN 1 ELSE 0 END)
                       AS result_conflicts,
                   SUM(CASE
                       WHEN ms.review_status = 'accepted' AND ms.result_check = 'agree' THEN 1
                       ELSE 0
                   END) AS backtest_eligible_matches,
                   CASE WHEN SUM(CASE
                       WHEN ms.review_status = 'accepted' AND ms.result_check = 'agree' THEN 1
                       ELSE 0
                   END) = 14 THEN 1 ELSE 0 END AS fully_covered
            FROM draws d
            JOIN fixtures f ON f.draw_id = d.id AND f.position <= 14
            LEFT JOIN match_states ms ON ms.fixture_id = f.id
            GROUP BY d.id
            ORDER BY d.draw_date
            """
        ).fetchall()
        unmatched = conn.execute(
            """
            SELECT d.provider_key, d.draw_date, f.position, f.home_team, f.away_team
            FROM fixtures f
            JOIN draws d ON d.id = f.draw_id
            LEFT JOIN fixture_odds_matches m ON m.fixture_id = f.id
            WHERE f.position <= 14 AND m.fixture_id IS NULL
            ORDER BY d.draw_date, f.position
            """
        ).fetchall()
        review = conn.execute(
            """
            SELECT d.provider_key, d.draw_date, f.position, f.id AS fixture_id,
                   o.id AS odds_id,
                   f.home_team AS selae_home, f.away_team AS selae_away,
                   o.home_team AS odds_home, o.away_team AS odds_away,
                   m.method, m.score, m.date_distance_days,
                   CASE
                       WHEN r.status = 'accepted' THEN 'accepted'
                       WHEN r.status = 'rejected' THEN 'rejected'
                       WHEN m.method = 'exact' THEN 'accepted'
                       ELSE 'pending'
                   END AS review_status,
                   CASE
                       WHEN f.result_1x2 IS NULL
                         OR o.result_1x2 IS NULL
                         OR f.result_1x2 NOT IN ('1', 'X', '2')
                         OR o.result_1x2 NOT IN ('1', 'X', '2') THEN 'unavailable'
                       WHEN f.result_1x2 = o.result_1x2 THEN 'agree'
                       ELSE 'conflict'
                   END AS result_check
            FROM fixture_odds_matches m
            JOIN fixtures f ON f.id = m.fixture_id
            JOIN draws d ON d.id = f.draw_id
            JOIN odds_events o ON o.id = m.odds_id
            LEFT JOIN fixture_odds_match_reviews r
              ON r.fixture_id = m.fixture_id AND r.odds_id = m.odds_id
            WHERE (r.status IS NULL AND m.method != 'exact')
               OR r.status = 'rejected'
               OR f.result_1x2 IS NULL
               OR o.result_1x2 IS NULL
               OR f.result_1x2 NOT IN ('1', 'X', '2')
               OR o.result_1x2 NOT IN ('1', 'X', '2')
               OR f.result_1x2 != o.result_1x2
            ORDER BY d.draw_date, f.position
            """
        ).fetchall()
        rejected = conn.execute(
            """
            SELECT d.provider_key, d.draw_date, f.position, f.id AS fixture_id,
                   o.id AS odds_id,
                   f.home_team AS selae_home, f.away_team AS selae_away,
                   o.home_team AS odds_home, o.away_team AS odds_away,
                   r.reviewed_at
            FROM fixture_odds_match_reviews r
            JOIN fixtures f ON f.id = r.fixture_id
            JOIN draws d ON d.id = f.draw_id
            JOIN odds_events o ON o.id = r.odds_id
            WHERE r.status = 'rejected'
            ORDER BY d.draw_date, f.position, o.id
            """
        ).fetchall()

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["DRAW COVERAGE"])
        writer.writerow(rows[0].keys() if rows else [])
        for row in rows:
            writer.writerow(list(row))
        writer.writerow([])
        writer.writerow(["UNMATCHED FIXTURES"])
        writer.writerow(unmatched[0].keys() if unmatched else [])
        for row in unmatched:
            writer.writerow(list(row))
        writer.writerow([])
        writer.writerow(["MATCHES TO REVIEW"])
        writer.writerow(review[0].keys() if review else [])
        for row in review:
            writer.writerow(list(row))
        writer.writerow([])
        writer.writerow(["REJECTED MATCH REVIEWS"])
        writer.writerow(rejected[0].keys() if rejected else [])
        for row in rejected:
            writer.writerow(list(row))
    return path
