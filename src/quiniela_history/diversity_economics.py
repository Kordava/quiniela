"""Equal-budget comparisons of diverse, top-ranked and multiple-entry portfolios."""

from __future__ import annotations

import csv
import json
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import fmean
from typing import Final, Protocol

from quiniela_history.core.tickets import (
    DiversePlan,
    DiverseSelection,
    Ticket,
    diverse_market_plan,
    hamming_distance,
)
from quiniela_history.db import Database
from quiniela_history.economics import (
    PAYOUT_SEMANTICS,
    EligibleEconomicDrawSource,
    ExcludedEconomicDraw,
    economic_selection_fingerprint,
    load_economic_draw_sources,
)
from quiniela_history.forecasting.market import MarketFavoriteModel
from quiniela_history.multiples_economics import (
    FIXED_MULTIPLE_SYSTEMS,
    MultipleSystemConfig,
    evaluate_multiple_pair,
)
from quiniela_history.portfolio_economics import (
    PortfolioDrawResult,
    PortfolioEvaluation,
    PortfolioStrategyIdentity,
    PricedPortfolioDraw,
    PricedPortfolioTicket,
    UnpricedPortfolioTicket,
    evaluate_generated_portfolio,
)

STRATEGY_VERSION: Final = "diverse_market_portfolio_v1"
FINGERPRINT_VERSION: Final = "diverse_market_evaluation_v1"
SELECTION_POLICY: Final = "greedy_maximin_hamming_v1"
DISTANCE_METRIC: Final = "hamming"
CANDIDATE_POOL_SIZE: Final = 1024
MAX_K: Final = 18


class CsvWriter(Protocol):
    """Row-writing interface used by the CSV report sections."""

    def writerow(self, row: Iterable[object], /) -> object:
        """Write one sequence of fields as a report row."""
        ...


@dataclass(frozen=True, slots=True)
class PortfolioStructureMetrics:
    """Ticket distance and log-probability averages across draws."""

    mean_minimum_pairwise_distance: float | None
    mean_pairwise_distance: float | None
    mean_column_log_probability: float | None


@dataclass(frozen=True, slots=True)
class DiversityDrawPlan:
    """Ranked selections and candidate count for one draw."""

    draw_key: str
    draw_date: str
    candidate_count: int
    selections: tuple[DiverseSelection, ...]


@dataclass(frozen=True, slots=True)
class DiversityBudgetEvaluation:
    """Payout and ticket structure for three strategies at one budget."""

    config: MultipleSystemConfig
    diverse: PortfolioEvaluation
    top_k: PortfolioEvaluation
    multiples: PortfolioEvaluation
    diverse_structure: PortfolioStructureMetrics
    top_k_structure: PortfolioStructureMetrics
    multiples_structure: PortfolioStructureMetrics
    plans: tuple[DiversityDrawPlan, ...]


@dataclass(frozen=True, slots=True)
class DiversityComparison:
    """Results and selection settings for all portfolio budgets."""

    strategy_version: str
    fingerprint_version: str
    selection_policy: str
    distance_metric: str
    candidate_pool_size: int
    payout_semantics: str
    selection_fingerprint_sha256: str
    total_draw_count: int
    evaluated_draw_count: int
    excluded_draw_count: int
    exclusions: tuple[ExcludedEconomicDraw, ...]
    budgets: tuple[DiversityBudgetEvaluation, ...]


@dataclass(frozen=True, slots=True)
class _PreparedDiverseDraw:
    """Draw inputs and a reusable sequence of diverse tickets."""

    source: EligibleEconomicDrawSource
    probability_key: tuple[tuple[float, float, float], ...]
    plan: DiversePlan


def evaluate_diverse_market_portfolios(
    db: Database,
    allow_match_closing_proxy: bool = False,
) -> DiversityComparison:
    """Compare three ticket strategies at matching column budgets."""
    sources = load_economic_draw_sources(db, allow_match_closing_proxy)
    selection_fingerprint = economic_selection_fingerprint(sources)
    eligible = tuple(source for source in sources if isinstance(source, EligibleEconomicDrawSource))
    exclusions = tuple(source for source in sources if isinstance(source, ExcludedEconomicDraw))
    prepared = _prepare_diverse_draws(eligible)
    plan_by_probabilities = {item.probability_key: item.plan for item in prepared}
    budgets = tuple(
        _evaluate_budget(
            eligible,
            prepared,
            plan_by_probabilities,
            config,
            selection_fingerprint,
        )
        for config in FIXED_MULTIPLE_SYSTEMS
    )
    return DiversityComparison(
        strategy_version=STRATEGY_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        selection_policy=SELECTION_POLICY,
        distance_metric=DISTANCE_METRIC,
        candidate_pool_size=CANDIDATE_POOL_SIZE,
        payout_semantics=PAYOUT_SEMANTICS,
        selection_fingerprint_sha256=selection_fingerprint,
        total_draw_count=len(sources),
        evaluated_draw_count=len(eligible),
        excluded_draw_count=len(exclusions),
        exclusions=exclusions,
        budgets=budgets,
    )


def _prepare_diverse_draws(
    sources: tuple[EligibleEconomicDrawSource, ...],
) -> tuple[_PreparedDiverseDraw, ...]:
    """Build reusable candidate selections for eligible draws."""
    model = MarketFavoriteModel()
    prepared: list[_PreparedDiverseDraw] = []
    for source in sources:
        probabilities = tuple(
            model.forecast(sample.odd_home, sample.odd_draw, sample.odd_away).probabilities
            for sample in source.samples
        )
        prepared.append(
            _PreparedDiverseDraw(
                source=source,
                probability_key=probabilities,
                plan=diverse_market_plan(list(probabilities), MAX_K, CANDIDATE_POOL_SIZE),
            )
        )
    return tuple(prepared)


def _evaluate_budget(
    sources: tuple[EligibleEconomicDrawSource, ...],
    prepared: tuple[_PreparedDiverseDraw, ...],
    plan_by_probabilities: dict[tuple[tuple[float, float, float], ...], DiversePlan],
    config: MultipleSystemConfig,
    selection_fingerprint: str,
) -> DiversityBudgetEvaluation:
    """Evaluate the three strategies for one column count."""
    identity = PortfolioStrategyIdentity(
        strategy_version=STRATEGY_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        parameters=(
            ("candidate_pool_size", CANDIDATE_POOL_SIZE),
            ("selection_policy", SELECTION_POLICY),
            ("distance_metric", DISTANCE_METRIC),
            ("distance_tie_break", "joint_probability_then_1_X_2"),
        ),
    )

    def generate(probabilities: list[tuple[float, float, float]]) -> Sequence[Ticket]:
        """Take the budgeted prefix of the prepared ticket selection."""
        return plan_by_probabilities[tuple(probabilities)].tickets[: config.column_count]

    diverse = evaluate_generated_portfolio(
        sources,
        config.column_count,
        selection_fingerprint,
        identity,
        generate,
    )
    multiple_pair = evaluate_multiple_pair(sources, config, selection_fingerprint)
    if not (
        diverse.total_cost_cents
        == multiple_pair.top_k.total_cost_cents
        == multiple_pair.system.total_cost_cents
    ):
        raise ValueError(f"Unequal diversity comparison budget for {config.label}")
    if not (
        _draw_keys(diverse.draws)
        == _draw_keys(multiple_pair.top_k.draws)
        == _draw_keys(multiple_pair.system.draws)
    ):
        raise ValueError(f"Unequal diversity comparison draw set for {config.label}")
    plans = tuple(
        DiversityDrawPlan(
            draw_key=item.source.draw_key,
            draw_date=item.source.draw_date.isoformat(),
            candidate_count=item.plan.candidate_count,
            selections=item.plan.selections[: config.column_count],
        )
        for item in prepared
    )
    return DiversityBudgetEvaluation(
        config=config,
        diverse=diverse,
        top_k=multiple_pair.top_k,
        multiples=multiple_pair.system,
        diverse_structure=_portfolio_structure(diverse),
        top_k_structure=_portfolio_structure(multiple_pair.top_k),
        multiples_structure=_portfolio_structure(multiple_pair.system),
        plans=tuple(sorted(plans, key=lambda item: (item.draw_date, item.draw_key))),
    )


def _draw_keys(draws: tuple[PortfolioDrawResult, ...]) -> tuple[str, ...]:
    """Collect draw identifiers in evaluation order."""
    return tuple(draw.draw_key for draw in draws)


def _ticket_distances(
    tickets: Sequence[PricedPortfolioTicket | UnpricedPortfolioTicket],
) -> list[int]:
    """Compute Hamming distances for every pair of tickets."""
    return [hamming_distance(left.signs, right.signs) for left, right in combinations(tickets, 2)]


def _portfolio_structure(evaluation: PortfolioEvaluation) -> PortfolioStructureMetrics:
    """Aggregate ticket separation and log probabilities across draws."""
    if not evaluation.draws:
        return PortfolioStructureMetrics(None, None, None)
    draw_minimum_distances: list[int] = []
    all_distances: list[int] = []
    log_probabilities: list[float] = []
    for draw in evaluation.draws:
        distances = _ticket_distances(draw.tickets)
        draw_minimum_distances.append(min(distances))
        all_distances.extend(distances)
        log_probabilities.extend(ticket.log_probability for ticket in draw.tickets)
    return PortfolioStructureMetrics(
        mean_minimum_pairwise_distance=fmean(draw_minimum_distances),
        mean_pairwise_distance=fmean(all_distances),
        mean_column_log_probability=fmean(log_probabilities),
    )


def _draw_structure(draw: PortfolioDrawResult) -> tuple[int, float, float]:
    """Measure ticket separation and mean log probability within one draw."""
    distances = _ticket_distances(draw.tickets)
    return (
        min(distances),
        fmean(distances),
        fmean(ticket.log_probability for ticket in draw.tickets),
    )


def _canonical_json(value: object) -> str:
    """Serialize fingerprint inputs with stable keys and compact separators."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def export_diversity_report(comparison: DiversityComparison, path: Path) -> Path:
    """Write strategy results, ticket distances and selections to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.writer(file)
            _write_metadata(writer, comparison)
            writer.writerow([])
            _write_summary(writer, comparison)
            writer.writerow([])
            _write_exclusions(writer, comparison)
            writer.writerow([])
            _write_plans(writer, comparison)
            writer.writerow([])
            _write_draws(writer, comparison)
            writer.writerow([])
            _write_columns(writer, comparison)
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def _write_metadata(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write the evaluation settings and dataset identifiers."""
    writer.writerow(["strategy_version", comparison.strategy_version])
    writer.writerow(["fingerprint_version", comparison.fingerprint_version])
    writer.writerow(["selection_policy", comparison.selection_policy])
    writer.writerow(["distance_metric", comparison.distance_metric])
    writer.writerow(["candidate_pool_size", comparison.candidate_pool_size])
    writer.writerow(["payout_semantics", comparison.payout_semantics])
    writer.writerow(["selection_fingerprint_sha256", comparison.selection_fingerprint_sha256])
    writer.writerow(["total_draw_count", comparison.total_draw_count])
    writer.writerow(["evaluated_draw_count", comparison.evaluated_draw_count])
    writer.writerow(["excluded_draw_count", comparison.excluded_draw_count])


def _write_summary(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write aggregate performance by strategy and budget."""
    writer.writerow(
        [
            "multiple_label",
            "k",
            "strategy_kind",
            "strategy_fingerprint_sha256",
            "mean_minimum_pairwise_distance",
            "mean_pairwise_distance",
            "mean_column_log_probability",
            "known_paid_draw_count",
            "known_paid_column_count",
            "total_cost_cents",
            "total_revenue_cents",
            "total_profit_cents",
            "roi",
            "maximum_drawdown_cents",
            "best_hit_distribution",
        ]
    )
    for budget in comparison.budgets:
        for strategy_kind, evaluation, structure in _budget_strategies(budget):
            writer.writerow(
                [
                    budget.config.label,
                    budget.config.column_count,
                    strategy_kind,
                    evaluation.dataset_fingerprint_sha256,
                    structure.mean_minimum_pairwise_distance,
                    structure.mean_pairwise_distance,
                    structure.mean_column_log_probability,
                    evaluation.known_paid_draw_count,
                    evaluation.known_paid_column_count,
                    evaluation.total_cost_cents,
                    evaluation.total_revenue_cents,
                    evaluation.total_profit_cents,
                    evaluation.roi,
                    evaluation.maximum_drawdown_cents,
                    _canonical_json(evaluation.best_hit_distribution),
                ]
            )


def _budget_strategies(
    budget: DiversityBudgetEvaluation,
) -> tuple[tuple[str, PortfolioEvaluation, PortfolioStructureMetrics], ...]:
    """Associate each strategy with its evaluation and structural measures."""
    return (
        ("diverse", budget.diverse, budget.diverse_structure),
        ("top_k", budget.top_k, budget.top_k_structure),
        ("multiples", budget.multiples, budget.multiples_structure),
    )


def _write_exclusions(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write the reason for each draw excluded from evaluation."""
    writer.writerow(
        [
            "exclusion_reason",
            "draw_key",
            "draw_date",
            "covered_matches",
            "observation_fingerprint_sha256",
            "totals_status",
        ]
    )
    for exclusion in comparison.exclusions:
        writer.writerow(
            [
                exclusion.reason,
                exclusion.draw_key,
                exclusion.draw_date.isoformat(),
                exclusion.covered_matches,
                exclusion.observation_fingerprint_sha256,
                exclusion.totals_status,
            ]
        )


def _write_plans(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write candidate ranks and selection distances for each draw."""
    writer.writerow(
        [
            "k",
            "draw_key",
            "draw_date",
            "selection_index",
            "candidate_rank",
            "minimum_distance_at_selection",
            "signs",
            "log_probability",
        ]
    )
    for budget in comparison.budgets:
        for plan in budget.plans:
            for selection in plan.selections:
                writer.writerow(
                    [
                        budget.config.column_count,
                        plan.draw_key,
                        plan.draw_date,
                        selection.selection_index,
                        selection.candidate_rank,
                        selection.minimum_distance,
                        "".join(selection.ticket.signs),
                        selection.ticket.log_probability,
                    ]
                )


def _write_draws(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write strategy outcomes for individual draws."""
    writer.writerow(
        [
            "k",
            "strategy_kind",
            "draw_status",
            "draw_key",
            "draw_date",
            "best_hits",
            "minimum_pairwise_distance",
            "average_pairwise_distance",
            "average_column_log_probability",
            "cost_cents",
            "revenue_cents",
            "profit_cents",
        ]
    )
    for budget in comparison.budgets:
        for strategy_kind, evaluation, _ in _budget_strategies(budget):
            for draw in evaluation.draws:
                minimum_distance, average_distance, average_log_probability = _draw_structure(draw)
                writer.writerow(
                    [
                        budget.config.column_count,
                        strategy_kind,
                        draw.status,
                        draw.draw_key,
                        draw.draw_date,
                        draw.best_hits,
                        minimum_distance,
                        average_distance,
                        average_log_probability,
                        draw.cost_cents,
                        draw.revenue_cents if isinstance(draw, PricedPortfolioDraw) else None,
                        draw.profit_cents if isinstance(draw, PricedPortfolioDraw) else None,
                    ]
                )


def _write_columns(writer: CsvWriter, comparison: DiversityComparison) -> None:
    """Write the predicted signs and outcomes for individual tickets."""
    writer.writerow(
        [
            "k",
            "strategy_kind",
            "draw_key",
            "column_index",
            "column_status",
            "signs",
            "log_probability",
            "hits",
            "prize_category",
            "prize_state",
            "winner_count",
            "unit_payout_cents",
            "revenue_cents",
            "reason",
        ]
    )
    for budget in comparison.budgets:
        for strategy_kind, evaluation, _ in _budget_strategies(budget):
            for draw in evaluation.draws:
                for ticket in draw.tickets:
                    writer.writerow(
                        [
                            budget.config.column_count,
                            strategy_kind,
                            draw.draw_key,
                            ticket.column_index,
                            ticket.status,
                            "".join(ticket.signs),
                            ticket.log_probability,
                            ticket.hits,
                            ticket.prize_category,
                            ticket.prize_state,
                            ticket.winner_count,
                            ticket.unit_payout_cents,
                            (
                                ticket.revenue_cents
                                if isinstance(ticket, PricedPortfolioTicket)
                                else None
                            ),
                            (
                                ticket.reason
                                if isinstance(ticket, UnpricedPortfolioTicket)
                                else None
                            ),
                        ]
                    )
