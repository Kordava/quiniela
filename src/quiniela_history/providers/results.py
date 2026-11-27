"""Shared validation and storage of provider draw results and settlements."""

from __future__ import annotations

from pathlib import Path

from quiniela_history.db import Database
from quiniela_history.models import (
    NoWinnersPrizeCategory,
    PaidPrizeCategory,
    ParsedDraw,
    ParsedSettlement,
    PendingPrizeCategory,
    PlenoCategory,
    PrizeCategory,
    RolloverPrizeCategory,
    SettlementTotalsStatus,
    Sign,
    UnpaidPrizeCategory,
)
from quiniela_history.normalization import normalize_team


def result_sign(home_goals: int, away_goals: int) -> Sign:
    """Convert a final score to a home win, draw or away win."""
    if home_goals > away_goals:
        return "1"
    if home_goals == away_goals:
        return "X"
    return "2"


def pleno_category(goals: int) -> PlenoCategory:
    """Map a goal count to its Pleno al 15 category."""
    if goals < 0:
        raise ValueError("Goal count cannot be negative")
    return "M" if goals >= 3 else ("0", "1", "2")[goals]


def validate_parsed_draw(parsed: ParsedDraw) -> None:
    """Check fixture positions, results and Pleno al 15 goal categories."""
    draw = parsed.draw
    if not draw.provider or not draw.provider_key.startswith(f"{draw.provider}:"):
        raise ValueError("Draw provider_key must be namespaced by its provider")
    if not draw.source_url.startswith("https://"):
        raise ValueError("Draw source URL must use HTTPS")
    if len(parsed.fixtures) != 15:
        raise ValueError("A Quiniela draw must contain exactly 15 fixtures")

    positions = {fixture.position for fixture in parsed.fixtures}
    if positions != set(range(1, 16)):
        raise ValueError("A Quiniela draw must contain each position from 1 to 15 exactly once")

    for fixture in parsed.fixtures:
        if not fixture.home_team.strip() or not fixture.away_team.strip():
            raise ValueError(f"Fixture {fixture.position} has an empty team name")
        home_goals = fixture.home_goals
        away_goals = fixture.away_goals
        if (home_goals is None) != (away_goals is None):
            raise ValueError(f"Fixture {fixture.position} has a partial score")
        if home_goals is not None and away_goals is not None and (home_goals < 0 or away_goals < 0):
            raise ValueError(f"Fixture {fixture.position} has a negative score")
        if fixture.position < 15:
            if home_goals is None or away_goals is None:
                if fixture.sign not in {"1", "X", "2"}:
                    raise ValueError(f"Fixture {fixture.position} has no score or adjudicated sign")
            elif fixture.sign != result_sign(home_goals, away_goals):
                raise ValueError(f"Fixture {fixture.position} sign does not match its score")
            if fixture.pleno_home is not None or fixture.pleno_away is not None:
                raise ValueError(f"Fixture {fixture.position} cannot contain Pleno categories")
        else:
            if fixture.sign is not None:
                raise ValueError("Pleno al 15 cannot contain a 1X2 sign")
            if home_goals is None or away_goals is None:
                if fixture.pleno_home not in {"0", "1", "2", "M"} or fixture.pleno_away not in {
                    "0",
                    "1",
                    "2",
                    "M",
                }:
                    raise ValueError("Pleno al 15 requires numeric score or both categories")
            elif fixture.pleno_home != pleno_category(
                home_goals
            ) or fixture.pleno_away != pleno_category(away_goals):
                raise ValueError("Pleno al 15 categories do not match its score")


def settlement_totals_status(
    accepted_bets: int | None,
    revenue_cents: int | None,
    prize_total_cents: int | None,
) -> SettlementTotalsStatus:
    """Classify the agreement between reported settlement totals."""
    if accepted_bets is None or revenue_cents is None or prize_total_cents is None:
        return "missing"
    if (
        revenue_cents == accepted_bets * 75
        and abs(prize_total_cents * 100 - revenue_cents * 55) <= 50
    ):
        return "verified"
    return "conflict"


def validate_parsed_settlement(settlement: ParsedSettlement) -> None:
    """Check that prize states and monetary values are consistent."""
    aggregate_values = (
        settlement.accepted_bets,
        settlement.reported_revenue_cents,
        settlement.reported_prize_total_cents,
    )
    if any(value is not None and value < 0 for value in aggregate_values):
        raise ValueError("Settlement aggregate values cannot be negative")
    expected_status = settlement_totals_status(*aggregate_values)
    if settlement.totals_status != expected_status:
        raise ValueError("Settlement totals status does not match aggregate validation")

    expected_categories: set[PrizeCategory] = {"p15", "14", "13", "12", "11", "10"}
    categories = [prize.category for prize in settlement.categories]
    if len(categories) != len(set(categories)):
        raise ValueError("Settlement contains duplicate prize categories")
    if set(categories) != expected_categories:
        raise ValueError("Settlement must contain all prize categories exactly once")

    for prize in settlement.categories:
        if isinstance(prize, PaidPrizeCategory):
            if prize.winner_count <= 0 or prize.unit_payout_cents <= 0:
                raise ValueError(f"Paid category {prize.category} requires positive values")
        elif isinstance(prize, UnpaidPrizeCategory):
            if prize.winner_count <= 0:
                raise ValueError(f"Unpaid category {prize.category} requires winners")
        elif not isinstance(
            prize,
            (NoWinnersPrizeCategory, RolloverPrizeCategory, PendingPrizeCategory),
        ):
            raise TypeError(f"Unsupported prize category result: {type(prize).__name__}")


def persist_draw(
    db: Database,
    parsed: ParsedDraw,
    raw_path: Path,
    raw_sha256: str,
    *,
    settlement: ParsedSettlement | None = None,
) -> None:
    """Store a validated draw, its fixtures and any settlement together."""
    validate_parsed_draw(parsed)
    if settlement is not None:
        validate_parsed_settlement(settlement)
    draw = parsed.draw
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO draws(
                provider, provider_key, draw_date, published_at, source_url, raw_path, raw_sha256
            ) VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider_key) DO UPDATE SET
                provider=excluded.provider,
                draw_date=excluded.draw_date,
                published_at=excluded.published_at,
                source_url=excluded.source_url,
                raw_path=excluded.raw_path,
                raw_sha256=excluded.raw_sha256
            """,
            (
                draw.provider,
                draw.provider_key,
                draw.draw_date.isoformat(),
                draw.published_at.isoformat() if draw.published_at else None,
                draw.source_url,
                str(raw_path),
                raw_sha256,
            ),
        )
        draw_id = conn.execute(
            "SELECT id FROM draws WHERE provider_key = ?", (draw.provider_key,)
        ).fetchone()["id"]
        for fixture in parsed.fixtures:
            conn.execute(
                """
                INSERT INTO fixtures(
                    draw_id, position, home_team, away_team, home_team_norm, away_team_norm,
                    home_goals, away_goals, result_1x2, pleno_home_cat, pleno_away_cat
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(draw_id, position) DO UPDATE SET
                    home_team=excluded.home_team,
                    away_team=excluded.away_team,
                    home_team_norm=excluded.home_team_norm,
                    away_team_norm=excluded.away_team_norm,
                    home_goals=excluded.home_goals,
                    away_goals=excluded.away_goals,
                    result_1x2=excluded.result_1x2,
                    pleno_home_cat=excluded.pleno_home_cat,
                    pleno_away_cat=excluded.pleno_away_cat
                """,
                (
                    draw_id,
                    fixture.position,
                    fixture.home_team,
                    fixture.away_team,
                    normalize_team(fixture.home_team),
                    normalize_team(fixture.away_team),
                    fixture.home_goals,
                    fixture.away_goals,
                    fixture.sign,
                    fixture.pleno_home,
                    fixture.pleno_away,
                ),
            )
        if settlement is not None:
            conn.execute(
                """
                INSERT INTO draw_settlements(
                    draw_id, accepted_bets, reported_revenue_cents,
                    reported_prize_total_cents, totals_status
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(draw_id) DO UPDATE SET
                    accepted_bets=excluded.accepted_bets,
                    reported_revenue_cents=excluded.reported_revenue_cents,
                    reported_prize_total_cents=excluded.reported_prize_total_cents,
                    totals_status=excluded.totals_status
                """,
                (
                    draw_id,
                    settlement.accepted_bets,
                    settlement.reported_revenue_cents,
                    settlement.reported_prize_total_cents,
                    settlement.totals_status,
                ),
            )
            conn.execute("DELETE FROM draw_prize_categories WHERE draw_id = ?", (draw_id,))
            conn.executemany(
                """
                INSERT INTO draw_prize_categories(
                    draw_id, category, state, winner_count, unit_payout_cents
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        draw_id,
                        prize.category,
                        prize.state,
                        prize.winner_count,
                        prize.unit_payout_cents,
                    )
                    for prize in settlement.categories
                ],
            )
