"""Equal-budget evaluation of doubles and triples against top-ranked tickets."""

from __future__ import annotations

import csv
import json
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from quiniela_history.core.tickets import (
    MultipleMatch,
    Ticket,
    top_k_tickets,
    uncertainty_multiple_plan,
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
from quiniela_history.portfolio_economics import (
    TOP_K_STRATEGY_IDENTITY,
    PortfolioDrawResult,
    PortfolioEvaluation,
    PortfolioGenerator,
    PortfolioStrategyIdentity,
    PricedPortfolioDraw,
    PricedPortfolioTicket,
    UnpricedPortfolioTicket,
    evaluate_generated_portfolio,
)

STRATEGY_VERSION: Final = "uncertainty_multiples_v1"
FINGERPRINT_VERSION: Final = "uncertainty_multiples_evaluation_v1"
UNCERTAINTY_MEASURE: Final = "normalized_shannon_entropy"
MAX_COLUMNS: Final = 20


class CsvWriter(Protocol):
    """Row-writing interface used by the CSV report sections."""

    def writerow(self, row: Iterable[object], /) -> object:
        """Write one sequence of fields as a report row."""
        ...


@dataclass(frozen=True, slots=True)
class MultipleSystemConfig:
    """A doubles and triples configuration and its resulting column count."""

    label: str
    doubles: int
    triples: int
    column_count: int


FIXED_MULTIPLE_SYSTEMS: Final = (
    MultipleSystemConfig("D1", 1, 0, 2),
    MultipleSystemConfig("T1", 0, 1, 3),
    MultipleSystemConfig("D2", 2, 0, 4),
    MultipleSystemConfig("T1+D1", 1, 1, 6),
    MultipleSystemConfig("D3", 3, 0, 8),
    MultipleSystemConfig("T2", 0, 2, 9),
    MultipleSystemConfig("T1+D2", 2, 1, 12),
    MultipleSystemConfig("D4", 4, 0, 16),
    MultipleSystemConfig("T2+D1", 1, 2, 18),
)


@dataclass(frozen=True, slots=True)
class MultipleDrawPlan:
    """Positions selected for doubles or triples in a draw."""

    draw_key: str
    draw_date: str
    selected_matches: tuple[MultipleMatch, ...]


@dataclass(frozen=True, slots=True)
class MultiplePairEvaluation:
    """Results for one multiple system and its equal-cost top-ranked portfolio."""

    config: MultipleSystemConfig
    system: PortfolioEvaluation
    top_k: PortfolioEvaluation
    plans: tuple[MultipleDrawPlan, ...]


@dataclass(frozen=True, slots=True)
class MultiplesComparison:
    """Evaluations and selection metadata for the configured multiple systems."""

    strategy_version: str
    fingerprint_version: str
    payout_semantics: str
    uncertainty_measure: str
    maximum_columns: int
    selection_fingerprint_sha256: str
    total_draw_count: int
    evaluated_draw_count: int
    excluded_draw_count: int
    exclusions: tuple[ExcludedEconomicDraw, ...]
    pairs: tuple[MultiplePairEvaluation, ...]


def evaluate_uncertainty_multiples(
    db: Database,
    allow_match_closing_proxy: bool = False,
) -> MultiplesComparison:
    """Compare entropy-based multiple systems with equal-budget portfolios."""
    sources = load_economic_draw_sources(db, allow_match_closing_proxy)
    selection_fingerprint = economic_selection_fingerprint(sources)
    eligible = tuple(source for source in sources if isinstance(source, EligibleEconomicDrawSource))
    exclusions = tuple(source for source in sources if isinstance(source, ExcludedEconomicDraw))
    pairs = tuple(
        evaluate_multiple_pair(eligible, config, selection_fingerprint)
        for config in FIXED_MULTIPLE_SYSTEMS
    )
    return MultiplesComparison(
        strategy_version=STRATEGY_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        payout_semantics=PAYOUT_SEMANTICS,
        uncertainty_measure=UNCERTAINTY_MEASURE,
        maximum_columns=MAX_COLUMNS,
        selection_fingerprint_sha256=selection_fingerprint,
        total_draw_count=len(sources),
        evaluated_draw_count=len(eligible),
        excluded_draw_count=len(exclusions),
        exclusions=exclusions,
        pairs=pairs,
    )


def evaluate_multiple_pair(
    sources: tuple[EligibleEconomicDrawSource, ...],
    config: MultipleSystemConfig,
    selection_fingerprint: str,
) -> MultiplePairEvaluation:
    """Evaluate one multiple system and its top-ranked counterpart."""
    if config.column_count != (2**config.doubles) * (3**config.triples):
        raise ValueError(f"Invalid multiple system column count: {config.label}")
    if config.column_count > MAX_COLUMNS:
        raise ValueError(f"Multiple system exceeds {MAX_COLUMNS} columns: {config.label}")

    identity = PortfolioStrategyIdentity(
        strategy_version=STRATEGY_VERSION,
        fingerprint_version=FINGERPRINT_VERSION,
        parameters=(
            ("system_label", config.label),
            ("doubles", config.doubles),
            ("triples", config.triples),
            ("uncertainty_measure", UNCERTAINTY_MEASURE),
            ("uncertainty_tie_break", "position_ascending"),
            ("multiple_assignment", "triples_then_doubles"),
            ("sign_tie_break", "1_X_2"),
        ),
    )
    system = evaluate_generated_portfolio(
        sources,
        config.column_count,
        selection_fingerprint,
        identity,
        _multiple_generator(config),
    )
    top_k = evaluate_generated_portfolio(
        sources,
        config.column_count,
        selection_fingerprint,
        TOP_K_STRATEGY_IDENTITY,
        lambda probabilities: top_k_tickets(probabilities, config.column_count),
    )
    if system.total_cost_cents != top_k.total_cost_cents:
        raise ValueError(f"Unequal comparison budget for {config.label}")
    if _draw_keys(system.draws) != _draw_keys(top_k.draws):
        raise ValueError(f"Unequal comparison draw set for {config.label}")
    return MultiplePairEvaluation(
        config=config,
        system=system,
        top_k=top_k,
        plans=_build_draw_plans(sources, config),
    )


def _multiple_generator(config: MultipleSystemConfig) -> PortfolioGenerator:
    """Build a ticket generator for a fixed combination of doubles and triples."""

    def generate(probabilities: list[tuple[float, float, float]]) -> tuple[Ticket, ...]:
        """Expand the configured multiple system into individual tickets."""
        return uncertainty_multiple_plan(
            probabilities,
            config.doubles,
            config.triples,
        ).tickets

    return generate


def _draw_keys(draws: tuple[PortfolioDrawResult, ...]) -> tuple[str, ...]:
    """Collect draw identifiers in evaluation order."""
    return tuple(draw.draw_key for draw in draws)


def _build_draw_plans(
    sources: tuple[EligibleEconomicDrawSource, ...],
    config: MultipleSystemConfig,
) -> tuple[MultipleDrawPlan, ...]:
    """Record the positions selected for each eligible draw."""
    model = MarketFavoriteModel()
    results: list[MultipleDrawPlan] = []
    for source in sources:
        probabilities = [
            model.forecast(sample.odd_home, sample.odd_draw, sample.odd_away).probabilities
            for sample in source.samples
        ]
        plan = uncertainty_multiple_plan(probabilities, config.doubles, config.triples)
        results.append(
            MultipleDrawPlan(
                draw_key=source.draw_key,
                draw_date=source.draw_date.isoformat(),
                selected_matches=tuple(
                    sorted(
                        (match for match in plan.matches if match.mode != "fixed"),
                        key=lambda match: (-match.entropy, match.position),
                    )
                ),
            )
        )
    return tuple(sorted(results, key=lambda item: (item.draw_date, item.draw_key)))


def _canonical_json(value: object) -> str:
    """Serialize fingerprint inputs with stable keys and compact separators."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def export_multiples_report(comparison: MultiplesComparison, path: Path) -> Path:
    """Write equal-budget comparisons and per-draw ticket plans to CSV."""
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


def _write_metadata(writer: CsvWriter, comparison: MultiplesComparison) -> None:
    """Write the evaluation settings and dataset identifiers."""
    writer.writerow(["strategy_version", comparison.strategy_version])
    writer.writerow(["fingerprint_version", comparison.fingerprint_version])
    writer.writerow(["payout_semantics", comparison.payout_semantics])
    writer.writerow(["uncertainty_measure", comparison.uncertainty_measure])
    writer.writerow(["uncertainty_tie_break", "position_ascending"])
    writer.writerow(["multiple_assignment", "triples_then_doubles"])
    writer.writerow(["maximum_columns", comparison.maximum_columns])
    writer.writerow(["selection_fingerprint_sha256", comparison.selection_fingerprint_sha256])
    writer.writerow(["total_draw_count", comparison.total_draw_count])
    writer.writerow(["evaluated_draw_count", comparison.evaluated_draw_count])
    writer.writerow(["excluded_draw_count", comparison.excluded_draw_count])


def _write_summary(writer: CsvWriter, comparison: MultiplesComparison) -> None:
    """Write aggregate performance by strategy and budget."""
    writer.writerow(
        [
            "system_label",
            "doubles",
            "triples",
            "column_count",
            "strategy_kind",
            "strategy_fingerprint_sha256",
            "priced_draw_count",
            "unpriced_draw_count",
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
    for pair in comparison.pairs:
        for strategy_kind, evaluation in (("system", pair.system), ("top_k", pair.top_k)):
            writer.writerow(
                [
                    pair.config.label,
                    pair.config.doubles,
                    pair.config.triples,
                    pair.config.column_count,
                    strategy_kind,
                    evaluation.dataset_fingerprint_sha256,
                    evaluation.priced_draw_count,
                    evaluation.unpriced_draw_count,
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


def _write_exclusions(writer: CsvWriter, comparison: MultiplesComparison) -> None:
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


def _write_plans(writer: CsvWriter, comparison: MultiplesComparison) -> None:
    """Write the positions chosen for doubles and triples in each draw."""
    writer.writerow(
        [
            "system_label",
            "draw_key",
            "draw_date",
            "uncertainty_rank",
            "position",
            "multiple_mode",
            "normalized_entropy",
            "included_signs",
        ]
    )
    for pair in comparison.pairs:
        for plan in pair.plans:
            for rank, match in enumerate(plan.selected_matches, start=1):
                writer.writerow(
                    [
                        pair.config.label,
                        plan.draw_key,
                        plan.draw_date,
                        rank,
                        match.position,
                        match.mode,
                        match.entropy,
                        "".join(match.included_signs),
                    ]
                )


def _write_draws(writer: CsvWriter, comparison: MultiplesComparison) -> None:
    """Write strategy outcomes for individual draws."""
    writer.writerow(
        [
            "system_label",
            "strategy_kind",
            "draw_status",
            "draw_key",
            "draw_date",
            "best_hits",
            "paid_column_count",
            "cost_cents",
            "revenue_cents",
            "profit_cents",
        ]
    )
    for pair in comparison.pairs:
        for strategy_kind, evaluation in (("system", pair.system), ("top_k", pair.top_k)):
            for draw in evaluation.draws:
                writer.writerow(
                    [
                        pair.config.label,
                        strategy_kind,
                        draw.status,
                        draw.draw_key,
                        draw.draw_date,
                        draw.best_hits,
                        (
                            draw.paid_column_count
                            if isinstance(draw, PricedPortfolioDraw)
                            else draw.known_paid_column_count
                        ),
                        draw.cost_cents,
                        draw.revenue_cents if isinstance(draw, PricedPortfolioDraw) else None,
                        draw.profit_cents if isinstance(draw, PricedPortfolioDraw) else None,
                    ]
                )


def _write_columns(writer: CsvWriter, comparison: MultiplesComparison) -> None:
    """Write the predicted signs and outcomes for individual tickets."""
    writer.writerow(
        [
            "system_label",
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
    for pair in comparison.pairs:
        for strategy_kind, evaluation in (("system", pair.system), ("top_k", pair.top_k)):
            for draw in evaluation.draws:
                for ticket in draw.tickets:
                    writer.writerow(
                        [
                            pair.config.label,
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
