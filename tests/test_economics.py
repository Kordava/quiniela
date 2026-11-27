"""Historical payout accounting and equal-budget strategy comparisons."""

import hashlib
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from quiniela_history.cli import build_parser
from quiniela_history.db import Database
from quiniela_history.diversity_economics import (
    CANDIDATE_POOL_SIZE,
    evaluate_diverse_market_portfolios,
    export_diversity_report,
)
from quiniela_history.economics import (
    ExcludedEconomicDraw,
    PricedEconomicDraw,
    UnpricedEconomicDraw,
    evaluate_single_market_favorite,
    export_economic_report,
)
from quiniela_history.models import Sign
from quiniela_history.multiples_economics import (
    FIXED_MULTIPLE_SYSTEMS,
    evaluate_uncertainty_multiples,
    export_multiples_report,
)
from quiniela_history.normalization import normalize_team
from quiniela_history.portfolio_economics import (
    PricedPortfolioDraw,
    UnpricedPortfolioDraw,
    evaluate_fixed_market_portfolios,
    export_portfolio_report,
)


def _actual_signs(home_hits: int) -> tuple[Sign, ...]:
    """Construct observed signs with a prescribed number of home wins."""
    return (*(("1",) * home_hits), *(("2",) * (14 - home_hits)))


def _insert_draw(
    db: Database,
    draw_date: date,
    actual_signs: tuple[Sign, ...],
    *,
    covered_matches: int = 14,
    include_settlement: bool = True,
    totals_status: str = "verified",
    ten_hit_state: str = "paid",
    provider: str = "quinielafutbol",
) -> int:
    """Insert a draw with controlled odds, results and prize states."""
    draw_key = f"{provider}:{draw_date.isoformat()}"
    with db.connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO draws(provider, provider_key, draw_date, source_url)
            VALUES(?, ?, ?, ?)
            """,
            (provider, draw_key, draw_date.isoformat(), f"https://example.test/{draw_date}"),
        )
        assert cursor.lastrowid is not None
        draw_id = cursor.lastrowid
        for position, actual_sign in enumerate(actual_signs, start=1):
            home = f"Home {draw_date} {position}"
            away = f"Away {draw_date} {position}"
            fixture = conn.execute(
                """
                INSERT INTO fixtures(
                    draw_id, position, home_team, away_team,
                    home_team_norm, away_team_norm, result_1x2
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draw_id,
                    position,
                    home,
                    away,
                    normalize_team(home),
                    normalize_team(away),
                    actual_sign,
                ),
            )
            assert fixture.lastrowid is not None
            if position > covered_matches:
                continue
            odds = conn.execute(
                """
                INSERT INTO odds_events(
                    provider, provider_key, competition, season, match_date,
                    home_team, away_team, home_team_norm, away_team_norm,
                    result_1x2, odd_home, odd_draw, odd_away,
                    odds_columns, odds_timing, raw_json
                ) VALUES('test', ?, 'TEST', '2025-2026', ?, ?, ?, ?, ?, ?,
                         1.5, 4.0, 6.0, 'test', 'match_closing_proxy', '{}')
                """,
                (
                    f"odds:{draw_date}:{position}",
                    draw_date.isoformat(),
                    home,
                    away,
                    normalize_team(home),
                    normalize_team(away),
                    actual_sign,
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

        if include_settlement:
            revenue_cents = 75_000 if totals_status == "verified" else 74_000
            conn.execute(
                """
                INSERT INTO draw_settlements(
                    draw_id, accepted_bets, reported_revenue_cents,
                    reported_prize_total_cents, totals_status
                ) VALUES (?, 1000, ?, 41250, ?)
                """,
                (draw_id, revenue_cents, totals_status),
            )
            for category in ("p15", "14", "13", "12", "11", "10"):
                state = ten_hit_state if category == "10" else "paid"
                if state == "paid":
                    winner_count, payout_cents = 10, 500
                elif state == "unpaid":
                    winner_count, payout_cents = 100, 0
                elif state == "no_winners":
                    winner_count, payout_cents = 0, 0
                elif state == "rollover":
                    winner_count, payout_cents = 0, None
                elif state == "pending":
                    winner_count, payout_cents = None, None
                else:
                    raise ValueError(f"Unsupported test prize state: {state}")
                conn.execute(
                    """
                    INSERT INTO draw_prize_categories(
                        draw_id, category, state, winner_count, unit_payout_cents
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (draw_id, category, state, winner_count, payout_cents),
                )
    return draw_id


def _economic_db(path: Path) -> Database:
    """Build a database with priced, unresolved and excluded draws."""
    db = Database(path)
    db.initialize()
    _insert_draw(
        db,
        date(2025, 1, 1),
        _actual_signs(10),
        totals_status="conflict",
        ten_hit_state="paid",
    )
    _insert_draw(db, date(2025, 1, 8), _actual_signs(9))
    _insert_draw(db, date(2025, 1, 15), _actual_signs(10), covered_matches=13)
    _insert_draw(db, date(2025, 1, 22), _actual_signs(10), include_settlement=False)
    return db


def test_single_market_economics_prices_draws_and_reports_exclusions_read_only(
    tmp_path: Path,
) -> None:
    """Check ticket pricing and exclusions against historical inputs in a read-only evaluation."""
    db_path = tmp_path / "economics.sqlite3"
    db = _economic_db(db_path)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    evaluation = evaluate_single_market_favorite(db, allow_match_closing_proxy=True)
    repeated = evaluate_single_market_favorite(db, allow_match_closing_proxy=True)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert evaluation.dataset_fingerprint_sha256 == repeated.dataset_fingerprint_sha256
    assert evaluation.total_draw_count == 4
    assert evaluation.evaluated_draw_count == 2
    assert evaluation.priced_draw_count == 2
    assert evaluation.unpriced_draw_count == 0
    assert evaluation.excluded_draw_count == 2
    assert evaluation.known_paid_draw_count == 1
    assert evaluation.hit_distribution == ((9, 1), (10, 1))
    assert evaluation.total_cost_cents == 150
    assert evaluation.total_revenue_cents == 500
    assert evaluation.total_profit_cents == 350
    assert evaluation.roi == pytest.approx(350 / 150)
    assert evaluation.maximum_drawdown_cents == 75

    priced = [draw for draw in evaluation.draws if isinstance(draw, PricedEconomicDraw)]
    excluded = [draw for draw in evaluation.draws if isinstance(draw, ExcludedEconomicDraw)]
    assert priced[0].totals_status == "conflict"
    assert priced[0].hits == 10
    assert priced[0].revenue_cents == 500
    assert priced[1].hits == 9
    assert priced[1].revenue_cents == 0
    assert {draw.reason for draw in excluded} == {
        "incomplete_market_coverage",
        "missing_settlement",
    }

    with db.connect_readonly() as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO backtest_runs(model_version, config_json) VALUES('x', '{}')")


@pytest.mark.parametrize("state", ["no_winners", "rollover", "pending"])
def test_unknown_counterfactual_payout_keeps_cost_and_invalidates_roi(
    tmp_path: Path,
    state: str,
) -> None:
    """Keep the stake and withhold ROI when a hypothetical payout is unknown."""
    db = Database(tmp_path / f"{state}.sqlite3")
    db.initialize()
    _insert_draw(db, date(2025, 2, 1), _actual_signs(10), ten_hit_state=state)

    evaluation = evaluate_single_market_favorite(db, True)

    assert evaluation.evaluated_draw_count == 1
    assert evaluation.priced_draw_count == 0
    assert evaluation.unpriced_draw_count == 1
    assert evaluation.total_cost_cents == 75
    assert evaluation.total_revenue_cents is None
    assert evaluation.total_profit_cents is None
    assert evaluation.roi is None
    assert evaluation.maximum_drawdown_cents is None
    draw = evaluation.draws[0]
    assert isinstance(draw, UnpricedEconomicDraw)
    assert draw.prize_state == state
    assert draw.reason == "counterfactual_payout_unknown"


def test_missing_reached_prize_category_is_unpriced(tmp_path: Path) -> None:
    """Treat a winning category with missing prize data as unpriced."""
    db = Database(tmp_path / "missing-category.sqlite3")
    db.initialize()
    draw_id = _insert_draw(db, date(2025, 3, 1), _actual_signs(10))
    with db.connect() as conn:
        conn.execute(
            "DELETE FROM draw_prize_categories WHERE draw_id = ? AND category = '10'",
            (draw_id,),
        )

    evaluation = evaluate_single_market_favorite(db, True)

    draw = evaluation.draws[0]
    assert isinstance(draw, UnpricedEconomicDraw)
    assert draw.reason == "missing_prize_category"
    assert draw.prize_state is None
    assert evaluation.roi is None


def test_economic_evaluation_requires_timing_acknowledgement(tmp_path: Path) -> None:
    """Require explicit acceptance of match closing odds before evaluating payouts."""
    db = _economic_db(tmp_path / "economics.sqlite3")

    with pytest.raises(ValueError, match="--allow-match-closing-proxy"):
        evaluate_single_market_favorite(db)


def test_economic_selection_accepts_historical_provider_and_rejects_duplicate_draw_date(
    tmp_path: Path,
) -> None:
    """Accept supported historical draws and reject ambiguous duplicate draw dates."""
    db = Database(tmp_path / "historical-provider.sqlite3")
    db.initialize()
    draw_date = date(2024, 8, 18)
    _insert_draw(db, draw_date, _actual_signs(10), provider="quinielaresultados")

    assert evaluate_single_market_favorite(db, True).evaluated_draw_count == 1

    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO draws(provider, provider_key, draw_date, source_url)
            VALUES('quinielafutbol', 'quinielafutbol:duplicate', ?, 'https://example.test/duplicate')
            """,
            (draw_date.isoformat(),),
        )
    with pytest.raises(ValueError, match="Multiple results providers for the same draw date"):
        evaluate_single_market_favorite(db, True)


def test_economic_report_contains_summary_draws_and_fingerprint(tmp_path: Path) -> None:
    """Check that the report identifies its data and records individual draw results."""
    evaluation = evaluate_single_market_favorite(
        _economic_db(tmp_path / "economics.sqlite3"),
        True,
    )

    report = export_economic_report(evaluation, tmp_path / "reports" / "economics.csv")

    content = report.read_text(encoding="utf-8")
    assert "odds_timing,match_closing_proxy" in content
    assert "dataset_selection,fixture_position_1_14|" in content
    assert f"dataset_fingerprint_sha256,{evaluation.dataset_fingerprint_sha256}" in content
    assert "total_cost_cents,150" in content
    assert "hit_distribution_10,1" in content
    assert "incomplete_market_coverage" in content
    assert "priced" in content


def test_economic_report_removes_temporary_file_when_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove the temporary single-ticket report when publication fails."""
    evaluation = evaluate_single_market_favorite(
        _economic_db(tmp_path / "economics.sqlite3"),
        True,
    )
    report = tmp_path / "economics.csv"

    def failed_replace(source: Path, target: Path) -> Path:
        """Simulate a failure while publishing the staged report."""
        raise OSError(f"could not publish {source} as {target}")

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="could not publish"):
        export_economic_report(evaluation, report)

    assert not report.exists()
    assert not list(tmp_path.glob(".economics.csv.*.tmp"))


def test_economic_baseline_cli_defaults() -> None:
    """Check the single-ticket report defaults and timing acknowledgement."""
    args = build_parser().parse_args(["economic-baseline", "--allow-match-closing-proxy"])

    assert args.allow_match_closing_proxy is True
    assert args.report.as_posix() == "reports/economic-baseline.csv"


def test_fixed_portfolios_are_read_only_and_k1_matches_single_ticket(
    tmp_path: Path,
) -> None:
    """Reconcile a one-column portfolio with the single-ticket baseline."""
    db_path = tmp_path / "portfolio.sqlite3"
    db = _economic_db(db_path)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    single = evaluate_single_market_favorite(db, True)
    comparison = evaluate_fixed_market_portfolios(db, True)
    repeated = evaluate_fixed_market_portfolios(db, True)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert comparison.k_values == (1, 5, 10, 20)
    assert comparison.total_draw_count == single.total_draw_count
    assert comparison.evaluated_draw_count == single.evaluated_draw_count
    assert comparison.excluded_draw_count == single.excluded_draw_count
    assert comparison.selection_fingerprint_sha256 == single.selection_fingerprint_sha256
    assert [item.dataset_fingerprint_sha256 for item in comparison.evaluations] == [
        item.dataset_fingerprint_sha256 for item in repeated.evaluations
    ]

    k1 = comparison.evaluations[0]
    assert k1.k == 1
    assert k1.draw_count == single.evaluated_draw_count
    assert k1.total_cost_cents == single.total_cost_cents
    assert k1.total_revenue_cents == single.total_revenue_cents
    assert k1.total_profit_cents == single.total_profit_cents
    assert k1.roi == single.roi
    assert k1.maximum_drawdown_cents == single.maximum_drawdown_cents
    assert k1.best_hit_distribution == single.hit_distribution
    assert [draw.best_hits for draw in k1.draws] == [
        draw.hits
        for draw in single.draws
        if isinstance(draw, (PricedEconomicDraw, UnpricedEconomicDraw))
    ]
    for evaluation in comparison.evaluations:
        assert evaluation.total_cost_cents == evaluation.draw_count * evaluation.k * 75
        assert all(
            len({ticket.signs for ticket in draw.tickets}) == evaluation.k
            for draw in evaluation.draws
        )


def test_portfolio_sums_every_winning_column(tmp_path: Path) -> None:
    """Count winnings from every paid column in the portfolio."""
    db = Database(tmp_path / "many-winners.sqlite3")
    db.initialize()
    _insert_draw(db, date(2025, 4, 1), _actual_signs(14))

    comparison = evaluate_fixed_market_portfolios(db, True)
    k20 = comparison.evaluations[-1]

    assert k20.total_cost_cents == 1_500
    assert k20.total_revenue_cents == 10_000
    assert k20.total_profit_cents == 8_500
    assert k20.known_paid_column_count == 20
    draw = k20.draws[0]
    assert isinstance(draw, PricedPortfolioDraw)
    assert draw.paid_column_count == 20
    assert draw.revenue_cents == sum(ticket.revenue_cents for ticket in draw.tickets)


@pytest.mark.parametrize("state", ["no_winners", "rollover", "pending"])
def test_portfolio_unknown_payout_keeps_cost_and_invalidates_k_economics(
    tmp_path: Path,
    state: str,
) -> None:
    """Preserve the stake when an unresolved column prevents computing portfolio returns."""
    db = Database(tmp_path / f"portfolio-{state}.sqlite3")
    db.initialize()
    _insert_draw(db, date(2025, 5, 1), _actual_signs(10), ten_hit_state=state)

    k1 = evaluate_fixed_market_portfolios(db, True).evaluations[0]

    assert k1.total_cost_cents == 75
    assert k1.total_revenue_cents is None
    assert k1.total_profit_cents is None
    assert k1.roi is None
    assert k1.maximum_drawdown_cents is None
    draw = k1.draws[0]
    assert isinstance(draw, UnpricedPortfolioDraw)
    assert draw.tickets[0].prize_state == state


def test_portfolio_report_contains_comparison_draws_and_columns(tmp_path: Path) -> None:
    """Check the portfolio summary against its draw and column details."""
    comparison = evaluate_fixed_market_portfolios(
        _economic_db(tmp_path / "portfolio.sqlite3"),
        True,
    )

    report = export_portfolio_report(comparison, tmp_path / "reports" / "portfolio.csv")

    content = report.read_text(encoding="utf-8")
    assert "strategy_version,top_k_market_portfolio_v1" in content
    assert "fixed_k_values,1|5|10|20" in content
    assert f"selection_fingerprint_sha256,{comparison.selection_fingerprint_sha256}" in content
    assert "strategy_fingerprint_sha256" in content
    assert "column_index,column_status,signs,log_probability" in content
    assert "incomplete_market_coverage" in content


def test_portfolio_report_removes_temporary_file_when_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove the temporary portfolio report when publication fails."""
    comparison = evaluate_fixed_market_portfolios(
        _economic_db(tmp_path / "portfolio.sqlite3"),
        True,
    )
    report = tmp_path / "portfolio.csv"

    def failed_replace(source: Path, target: Path) -> Path:
        """Simulate a failure while publishing the staged report."""
        raise OSError(f"could not publish {source} as {target}")

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="could not publish"):
        export_portfolio_report(comparison, report)

    assert not report.exists()
    assert not list(tmp_path.glob(".portfolio.csv.*.tmp"))


def test_portfolio_baseline_cli_has_fixed_budgets() -> None:
    """Check the predefined column budgets used by the portfolio command."""
    parser = build_parser()
    args = parser.parse_args(["portfolio-baseline", "--allow-match-closing-proxy"])

    assert args.allow_match_closing_proxy is True
    assert args.report.as_posix() == "reports/portfolio-baseline.csv"
    with pytest.raises(SystemExit):
        parser.parse_args(["portfolio-baseline", "--k", "10"])


def test_multiple_systems_cover_every_nonempty_configuration_up_to_twenty() -> None:
    """Check every supported combination of doubles and triples within the column limit."""
    expected = {
        (doubles, triples, (2**doubles) * (3**triples))
        for doubles in range(6)
        for triples in range(4)
        if doubles + triples > 0 and (2**doubles) * (3**triples) <= 20
    }

    assert {
        (config.doubles, config.triples, config.column_count) for config in FIXED_MULTIPLE_SYSTEMS
    } == expected
    assert [config.column_count for config in FIXED_MULTIPLE_SYSTEMS] == [
        2,
        3,
        4,
        6,
        8,
        9,
        12,
        16,
        18,
    ]
    assert [config.label for config in FIXED_MULTIPLE_SYSTEMS] == [
        "D1",
        "T1",
        "D2",
        "T1+D1",
        "D3",
        "T2",
        "T1+D2",
        "D4",
        "T2+D1",
    ]


def test_multiples_comparison_is_read_only_deterministic_and_equal_budget(
    tmp_path: Path,
) -> None:
    """Compare multiple systems and ranked columns at identical cost on repeated runs."""
    db_path = tmp_path / "multiples.sqlite3"
    db = _economic_db(db_path)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    comparison = evaluate_uncertainty_multiples(db, True)
    repeated = evaluate_uncertainty_multiples(db, True)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert comparison.total_draw_count == 4
    assert comparison.evaluated_draw_count == 2
    assert comparison.excluded_draw_count == 2
    assert [pair.system.dataset_fingerprint_sha256 for pair in comparison.pairs] == [
        pair.system.dataset_fingerprint_sha256 for pair in repeated.pairs
    ]
    for pair in comparison.pairs:
        assert pair.system.k == pair.top_k.k == pair.config.column_count
        assert pair.system.total_cost_cents == pair.top_k.total_cost_cents
        assert [draw.draw_key for draw in pair.system.draws] == [
            draw.draw_key for draw in pair.top_k.draws
        ]
        assert all(
            len(plan.selected_matches) == pair.config.doubles + pair.config.triples
            for plan in pair.plans
        )
        assert all(
            sum(match.mode == "triple" for match in plan.selected_matches) == pair.config.triples
            for plan in pair.plans
        )


@pytest.mark.parametrize("state", ["no_winners", "rollover", "pending"])
def test_multiples_unknown_payout_keeps_equal_cost_and_invalidates_economics(
    tmp_path: Path,
    state: str,
) -> None:
    """Preserve equal stakes when an unknown prize prevents a return calculation."""
    db = Database(tmp_path / f"multiples-{state}.sqlite3")
    db.initialize()
    _insert_draw(db, date(2025, 6, 1), _actual_signs(10), ten_hit_state=state)

    pair = evaluate_uncertainty_multiples(db, True).pairs[0]

    assert pair.system.total_cost_cents == pair.top_k.total_cost_cents == 150
    assert pair.system.total_revenue_cents is None
    assert pair.top_k.total_revenue_cents is None


def test_multiples_report_contains_pairs_plans_draws_and_columns(tmp_path: Path) -> None:
    """Check the multiple-system report from paired summaries down to ticket columns."""
    comparison = evaluate_uncertainty_multiples(
        _economic_db(tmp_path / "multiples.sqlite3"),
        True,
    )

    report = export_multiples_report(comparison, tmp_path / "reports" / "multiples.csv")

    content = report.read_text(encoding="utf-8")
    assert "strategy_version,uncertainty_multiples_v1" in content
    assert "uncertainty_measure,normalized_shannon_entropy" in content
    assert "system_label,doubles,triples,column_count,strategy_kind" in content
    assert "system_label,draw_key,draw_date,uncertainty_rank,position" in content
    assert "D1,system" in content
    assert "D1,top_k" in content
    assert "incomplete_market_coverage" in content


def test_multiples_report_removes_temporary_file_when_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove the temporary multiple-system report when publication fails."""
    comparison = evaluate_uncertainty_multiples(
        _economic_db(tmp_path / "multiples.sqlite3"),
        True,
    )
    report = tmp_path / "multiples.csv"

    def failed_replace(source: Path, target: Path) -> Path:
        """Simulate a failure while publishing the staged report."""
        raise OSError(f"could not publish {source} as {target}")

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="could not publish"):
        export_multiples_report(comparison, report)

    assert not report.exists()
    assert not list(tmp_path.glob(".multiples.csv.*.tmp"))


def test_multiples_baseline_cli_has_fixed_systems() -> None:
    """Check the predefined system configurations used by the multiples command."""
    parser = build_parser()
    args = parser.parse_args(["multiples-baseline", "--allow-match-closing-proxy"])

    assert args.allow_match_closing_proxy is True
    assert args.report.as_posix() == "reports/multiples-baseline.csv"
    with pytest.raises(SystemExit):
        parser.parse_args(["multiples-baseline", "--doubles", "2"])


def test_diversity_comparison_is_read_only_deterministic_and_equal_budget(
    tmp_path: Path,
) -> None:
    """Compare three strategies at equal cost and check reproducibility on the same data."""
    db_path = tmp_path / "diversity.sqlite3"
    db = _economic_db(db_path)
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    comparison = evaluate_diverse_market_portfolios(db, True)
    repeated = evaluate_diverse_market_portfolios(db, True)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert comparison.candidate_pool_size == CANDIDATE_POOL_SIZE == 1024
    assert comparison.total_draw_count == 4
    assert comparison.evaluated_draw_count == 2
    assert comparison.excluded_draw_count == 2
    assert [budget.diverse.dataset_fingerprint_sha256 for budget in comparison.budgets] == [
        budget.diverse.dataset_fingerprint_sha256 for budget in repeated.budgets
    ]
    for budget in comparison.budgets:
        assert budget.diverse.k == budget.top_k.k == budget.multiples.k
        assert (
            budget.diverse.total_cost_cents
            == budget.top_k.total_cost_cents
            == budget.multiples.total_cost_cents
        )
        assert (
            [draw.draw_key for draw in budget.diverse.draws]
            == [draw.draw_key for draw in budget.top_k.draws]
            == [draw.draw_key for draw in budget.multiples.draws]
        )
        assert budget.diverse_structure.mean_column_log_probability is not None
        assert budget.top_k_structure.mean_column_log_probability is not None
        assert (
            budget.diverse_structure.mean_column_log_probability
            <= budget.top_k_structure.mean_column_log_probability + 1e-12
        )
        assert all(plan.candidate_count == CANDIDATE_POOL_SIZE for plan in budget.plans)
        assert all(len(plan.selections) == budget.config.column_count for plan in budget.plans)
        assert all(plan.selections[0].candidate_rank == 1 for plan in budget.plans)

    for smaller, larger in zip(comparison.budgets, comparison.budgets[1:], strict=False):
        for smaller_plan, larger_plan in zip(smaller.plans, larger.plans, strict=True):
            assert smaller_plan.selections == larger_plan.selections[: len(smaller_plan.selections)]


def test_diversity_empty_dataset_has_no_structural_metrics(tmp_path: Path) -> None:
    """Leave ticket structure metrics undefined when there are no eligible draws."""
    db = Database(tmp_path / "empty-diversity.sqlite3")
    db.initialize()

    comparison = evaluate_diverse_market_portfolios(db, True)

    assert comparison.total_draw_count == 0
    assert comparison.evaluated_draw_count == 0
    for budget in comparison.budgets:
        assert budget.diverse.total_cost_cents == 0
        assert budget.diverse_structure.mean_minimum_pairwise_distance is None
        assert budget.diverse_structure.mean_pairwise_distance is None
        assert budget.diverse_structure.mean_column_log_probability is None


@pytest.mark.parametrize("state", ["no_winners", "rollover", "pending"])
def test_diversity_unknown_payout_keeps_three_way_cost_and_invalidates_economics(
    tmp_path: Path,
    state: str,
) -> None:
    """Keep three-way stakes comparable when a prize cannot be priced."""
    db = Database(tmp_path / f"diversity-{state}.sqlite3")
    db.initialize()
    _insert_draw(db, date(2025, 7, 1), _actual_signs(10), ten_hit_state=state)

    budget = evaluate_diverse_market_portfolios(db, True).budgets[0]

    assert budget.diverse.total_cost_cents == budget.top_k.total_cost_cents == 150
    assert budget.multiples.total_cost_cents == 150
    assert budget.diverse.total_revenue_cents is None
    assert budget.top_k.total_revenue_cents is None
    assert budget.multiples.total_revenue_cents is None


def test_diversity_report_contains_structure_plans_and_three_strategies(
    tmp_path: Path,
) -> None:
    """Check that the diversity report explains ticket selection and all three strategies."""
    comparison = evaluate_diverse_market_portfolios(
        _economic_db(tmp_path / "diversity.sqlite3"),
        True,
    )

    report = export_diversity_report(comparison, tmp_path / "reports" / "diversity.csv")

    content = report.read_text(encoding="utf-8")
    assert "strategy_version,diverse_market_portfolio_v1" in content
    assert "selection_policy,greedy_maximin_hamming_v1" in content
    assert "candidate_pool_size,1024" in content
    assert "mean_minimum_pairwise_distance" in content
    assert "selection_index,candidate_rank,minimum_distance_at_selection" in content
    assert ",diverse," in content
    assert ",top_k," in content
    assert ",multiples," in content
    assert "incomplete_market_coverage" in content


def test_diversity_report_removes_temporary_file_when_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remove the temporary diversity report when publication fails."""
    comparison = evaluate_diverse_market_portfolios(
        _economic_db(tmp_path / "diversity.sqlite3"),
        True,
    )
    report = tmp_path / "diversity.csv"

    def failed_replace(source: Path, target: Path) -> Path:
        """Simulate a failure while publishing the staged report."""
        raise OSError(f"could not publish {source} as {target}")

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="could not publish"):
        export_diversity_report(comparison, report)

    assert not report.exists()
    assert not list(tmp_path.glob(".diversity.csv.*.tmp"))


def test_diversity_baseline_cli_has_fixed_policy() -> None:
    """Check the fixed selection policy exposed by the diversity command."""
    parser = build_parser()
    args = parser.parse_args(["diversity-baseline", "--allow-match-closing-proxy"])

    assert args.allow_match_closing_proxy is True
    assert args.report.as_posix() == "reports/diversity-baseline.csv"
    with pytest.raises(SystemExit):
        parser.parse_args(["diversity-baseline", "--candidate-pool-size", "512"])
