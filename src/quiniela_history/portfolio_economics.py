"""Historical pricing and evaluation of multi-column ticket portfolios."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, cast

from quiniela_history.core.tickets import Ticket, top_k_tickets
from quiniela_history.db import Database
from quiniela_history.economics import (
    FINGERPRINT_VERSION as SINGLE_FINGERPRINT_VERSION,
)
from quiniela_history.economics import (
    PAYOUT_SEMANTICS,
    TICKET_COST_CENTS,
    EligibleEconomicDrawSource,
    ExcludedEconomicDraw,
    KnownPrizeState,
    UnknownPrizeState,
    UnpricedReason,
    economic_selection_fingerprint,
    load_economic_draw_sources,
    prize_for,
)
from quiniela_history.forecasting.market import MarketFavoriteModel
from quiniela_history.models import PrizeCategory, SettlementTotalsStatus, Sign

STRATEGY_VERSION: Final = "top_k_market_portfolio_v1"
FINGERPRINT_VERSION: Final = "portfolio_evaluation_v1"
FIXED_K_VALUES: Final = (1, 5, 10, 20)


@dataclass(frozen=True, slots=True)
class PortfolioStrategyIdentity:
    """Strategy version and parameters included in portfolio fingerprints."""

    strategy_version: str
    fingerprint_version: str
    parameters: tuple[tuple[str, object], ...] = ()


TOP_K_STRATEGY_IDENTITY = PortfolioStrategyIdentity(
    strategy_version=STRATEGY_VERSION,
    fingerprint_version=FINGERPRINT_VERSION,
)

PortfolioGenerator = Callable[
    [list[tuple[float, float, float]]],
    Sequence[Ticket],
]


@dataclass(frozen=True, slots=True)
class PricedPortfolioTicket:
    """A ticket column with a known payout."""

    column_index: int
    signs: tuple[Sign, ...]
    log_probability: float
    hits: int
    prize_category: PrizeCategory | None
    prize_state: KnownPrizeState | None
    winner_count: int | None
    unit_payout_cents: int | None
    revenue_cents: int
    status: Literal["priced"] = field(init=False, default="priced")


@dataclass(frozen=True, slots=True)
class UnpricedPortfolioTicket:
    """A ticket column with an unresolved payout."""

    column_index: int
    signs: tuple[Sign, ...]
    log_probability: float
    hits: int
    prize_category: PrizeCategory
    prize_state: UnknownPrizeState | None
    winner_count: int | None
    unit_payout_cents: int | None
    reason: UnpricedReason
    status: Literal["unpriced"] = field(init=False, default="unpriced")


PortfolioTicketResult = PricedPortfolioTicket | UnpricedPortfolioTicket


@dataclass(frozen=True, slots=True)
class PricedPortfolioDraw:
    """A draw whose portfolio cost and payout are known."""

    draw_key: str
    draw_date: str
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus
    k: int
    actual_signs: tuple[Sign, ...]
    tickets: tuple[PricedPortfolioTicket, ...]
    best_hits: int
    paid_column_count: int
    cost_cents: int
    revenue_cents: int
    profit_cents: int
    status: Literal["priced"] = field(init=False, default="priced")


@dataclass(frozen=True, slots=True)
class UnpricedPortfolioDraw:
    """A draw with known stakes and at least one unresolved ticket payout."""

    draw_key: str
    draw_date: str
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus
    k: int
    actual_signs: tuple[Sign, ...]
    tickets: tuple[PortfolioTicketResult, ...]
    best_hits: int
    known_paid_column_count: int
    cost_cents: int
    status: Literal["unpriced"] = field(init=False, default="unpriced")


PortfolioDrawResult = PricedPortfolioDraw | UnpricedPortfolioDraw


@dataclass(frozen=True, slots=True)
class PortfolioEvaluation:
    """Aggregate results and dataset identity for one portfolio size."""

    k: int
    dataset_fingerprint_sha256: str
    draw_count: int
    priced_draw_count: int
    unpriced_draw_count: int
    known_paid_draw_count: int
    known_paid_column_count: int
    column_hit_distribution: tuple[tuple[int, int], ...]
    best_hit_distribution: tuple[tuple[int, int], ...]
    total_cost_cents: int
    total_revenue_cents: int | None
    total_profit_cents: int | None
    roi: float | None
    maximum_drawdown_cents: int | None
    draws: tuple[PortfolioDrawResult, ...]


@dataclass(frozen=True, slots=True)
class PortfolioComparison:
    """Evaluations of fixed portfolio sizes on the same draw selection."""

    strategy_version: str
    payout_semantics: str
    fingerprint_version: str
    single_fingerprint_version: str
    selection_fingerprint_sha256: str
    k_values: tuple[int, ...]
    total_draw_count: int
    evaluated_draw_count: int
    excluded_draw_count: int
    exclusions: tuple[ExcludedEconomicDraw, ...]
    evaluations: tuple[PortfolioEvaluation, ...]


def evaluate_fixed_market_portfolios(
    db: Database,
    allow_match_closing_proxy: bool = False,
) -> PortfolioComparison:
    """Compare portfolios of the most probable columns at fixed sizes."""
    sources = load_economic_draw_sources(db, allow_match_closing_proxy)
    selection_fingerprint = economic_selection_fingerprint(sources)
    eligible = tuple(source for source in sources if isinstance(source, EligibleEconomicDrawSource))
    exclusions = tuple(source for source in sources if isinstance(source, ExcludedEconomicDraw))
    evaluations = tuple(_evaluate_k(eligible, k, selection_fingerprint) for k in FIXED_K_VALUES)
    return PortfolioComparison(
        strategy_version=STRATEGY_VERSION,
        payout_semantics=PAYOUT_SEMANTICS,
        fingerprint_version=FINGERPRINT_VERSION,
        single_fingerprint_version=SINGLE_FINGERPRINT_VERSION,
        selection_fingerprint_sha256=selection_fingerprint,
        k_values=FIXED_K_VALUES,
        total_draw_count=len(sources),
        evaluated_draw_count=len(eligible),
        excluded_draw_count=len(exclusions),
        exclusions=exclusions,
        evaluations=evaluations,
    )


def _evaluate_k(
    sources: tuple[EligibleEconomicDrawSource, ...],
    k: int,
    selection_fingerprint: str,
) -> PortfolioEvaluation:
    """Evaluate the top-ranked tickets for one portfolio size."""
    return evaluate_generated_portfolio(
        sources,
        k,
        selection_fingerprint,
        TOP_K_STRATEGY_IDENTITY,
        lambda probabilities: top_k_tickets(probabilities, k),
    )


def evaluate_generated_portfolio(
    sources: tuple[EligibleEconomicDrawSource, ...],
    k: int,
    selection_fingerprint: str,
    identity: PortfolioStrategyIdentity,
    generator: PortfolioGenerator,
) -> PortfolioEvaluation:
    """Price a strategy's generated tickets across the selected draws."""
    model = MarketFavoriteModel()
    draw_results: list[PortfolioDrawResult] = []
    for source in sources:
        probabilities = [
            model.forecast(sample.odd_home, sample.odd_draw, sample.odd_away).probabilities
            for sample in source.samples
        ]
        generated = tuple(generator(probabilities))
        unique_signs = {ticket.signs for ticket in generated}
        if len(generated) != k or len(unique_signs) != k:
            raise ValueError(f"Portfolio generator did not produce {k} unique columns")
        actual_signs = tuple(sample.actual_sign for sample in source.samples)
        ticket_results = tuple(
            _price_ticket(source, index, ticket.signs, ticket.log_probability, actual_signs)
            for index, ticket in enumerate(generated, start=1)
        )
        best_hits = max(ticket.hits for ticket in ticket_results)
        cost_cents = k * TICKET_COST_CENTS
        unpriced = tuple(
            ticket for ticket in ticket_results if isinstance(ticket, UnpricedPortfolioTicket)
        )
        if unpriced:
            draw_results.append(
                UnpricedPortfolioDraw(
                    draw_key=source.draw_key,
                    draw_date=source.draw_date.isoformat(),
                    observation_fingerprint_sha256=source.observation_fingerprint_sha256,
                    totals_status=source.totals_status,
                    k=k,
                    actual_signs=actual_signs,
                    tickets=ticket_results,
                    best_hits=best_hits,
                    known_paid_column_count=sum(
                        isinstance(ticket, PricedPortfolioTicket) and ticket.revenue_cents > 0
                        for ticket in ticket_results
                    ),
                    cost_cents=cost_cents,
                )
            )
            continue
        priced_tickets = cast(tuple[PricedPortfolioTicket, ...], ticket_results)
        revenue_cents = sum(ticket.revenue_cents for ticket in priced_tickets)
        draw_results.append(
            PricedPortfolioDraw(
                draw_key=source.draw_key,
                draw_date=source.draw_date.isoformat(),
                observation_fingerprint_sha256=source.observation_fingerprint_sha256,
                totals_status=source.totals_status,
                k=k,
                actual_signs=actual_signs,
                tickets=priced_tickets,
                best_hits=best_hits,
                paid_column_count=sum(ticket.revenue_cents > 0 for ticket in priced_tickets),
                cost_cents=cost_cents,
                revenue_cents=revenue_cents,
                profit_cents=revenue_cents - cost_cents,
            )
        )
    ordered = tuple(sorted(draw_results, key=lambda draw: (draw.draw_date, draw.draw_key)))
    return _summarize_k(ordered, k, selection_fingerprint, identity)


def _price_ticket(
    source: EligibleEconomicDrawSource,
    column_index: int,
    raw_signs: tuple[str, ...],
    log_probability: float,
    actual_signs: tuple[Sign, ...],
) -> PortfolioTicketResult:
    """Resolve a ticket's hits and payout from the recorded prize categories."""
    signs = cast(tuple[Sign, ...], raw_signs)
    hits = sum(predicted == actual for predicted, actual in zip(signs, actual_signs, strict=True))
    if hits < 10:
        return PricedPortfolioTicket(
            column_index,
            signs,
            log_probability,
            hits,
            None,
            None,
            None,
            None,
            0,
        )
    category = cast(PrizeCategory, str(hits))
    prize = prize_for(source, category)
    if prize is None:
        return UnpricedPortfolioTicket(
            column_index,
            signs,
            log_probability,
            hits,
            category,
            None,
            None,
            None,
            "missing_prize_category",
        )
    if prize.state == "paid":
        if prize.unit_payout_cents is None:
            raise ValueError(f"Paid category {source.draw_key}/{category} has no unit payout")
        return PricedPortfolioTicket(
            column_index,
            signs,
            log_probability,
            hits,
            category,
            "paid",
            prize.winner_count,
            prize.unit_payout_cents,
            prize.unit_payout_cents,
        )
    if prize.state == "unpaid":
        return PricedPortfolioTicket(
            column_index,
            signs,
            log_probability,
            hits,
            category,
            "unpaid",
            prize.winner_count,
            prize.unit_payout_cents,
            0,
        )
    return UnpricedPortfolioTicket(
        column_index,
        signs,
        log_probability,
        hits,
        category,
        prize.state,
        prize.winner_count,
        prize.unit_payout_cents,
        "counterfactual_payout_unknown",
    )


def _summarize_k(
    draws: tuple[PortfolioDrawResult, ...],
    k: int,
    selection_fingerprint: str,
    identity: PortfolioStrategyIdentity,
) -> PortfolioEvaluation:
    """Aggregate per-draw results for one column budget."""
    priced = tuple(draw for draw in draws if isinstance(draw, PricedPortfolioDraw))
    unpriced = tuple(draw for draw in draws if isinstance(draw, UnpricedPortfolioDraw))
    all_tickets = tuple(ticket for draw in draws for ticket in draw.tickets)
    total_cost_cents = len(draws) * k * TICKET_COST_CENTS
    if unpriced:
        total_revenue_cents = None
        total_profit_cents = None
        roi = None
        maximum_drawdown_cents = None
    else:
        total_revenue_cents = sum(draw.revenue_cents for draw in priced)
        total_profit_cents = total_revenue_cents - total_cost_cents
        roi = total_profit_cents / total_cost_cents if total_cost_cents else None
        maximum_drawdown_cents = _maximum_drawdown(priced)
    return PortfolioEvaluation(
        k=k,
        dataset_fingerprint_sha256=_portfolio_fingerprint(
            draws,
            k,
            selection_fingerprint,
            identity,
        ),
        draw_count=len(draws),
        priced_draw_count=len(priced),
        unpriced_draw_count=len(unpriced),
        known_paid_draw_count=sum(
            (
                draw.paid_column_count
                if isinstance(draw, PricedPortfolioDraw)
                else draw.known_paid_column_count
            )
            > 0
            for draw in draws
        ),
        known_paid_column_count=sum(
            isinstance(ticket, PricedPortfolioTicket) and ticket.revenue_cents > 0
            for ticket in all_tickets
        ),
        column_hit_distribution=tuple(
            sorted(Counter(ticket.hits for ticket in all_tickets).items())
        ),
        best_hit_distribution=tuple(sorted(Counter(draw.best_hits for draw in draws).items())),
        total_cost_cents=total_cost_cents,
        total_revenue_cents=total_revenue_cents,
        total_profit_cents=total_profit_cents,
        roi=roi,
        maximum_drawdown_cents=maximum_drawdown_cents,
        draws=draws,
    )


def _maximum_drawdown(draws: tuple[PricedPortfolioDraw, ...]) -> int:
    """Measure the largest peak-to-trough loss in cumulative net winnings."""
    balance = 0
    peak = 0
    maximum_drawdown = 0
    for draw in sorted(draws, key=lambda item: (item.draw_date, item.draw_key)):
        balance += draw.profit_cents
        peak = max(peak, balance)
        maximum_drawdown = max(maximum_drawdown, peak - balance)
    return maximum_drawdown


def _portfolio_fingerprint(
    draws: tuple[PortfolioDrawResult, ...],
    k: int,
    selection_fingerprint: str,
    identity: PortfolioStrategyIdentity,
) -> str:
    """Hash strategy settings, draw selection and ticket outcomes."""
    config = {
        "fingerprint_version": identity.fingerprint_version,
        "strategy_version": identity.strategy_version,
        "payout_semantics": PAYOUT_SEMANTICS,
        "selection_fingerprint_sha256": selection_fingerprint,
        "ticket_cost_cents": TICKET_COST_CENTS,
        "k": k,
    }
    config.update(identity.parameters)
    records = [_canonical_json(config)]
    for draw in draws:
        payload: dict[str, object] = {
            "status": draw.status,
            "draw_key": draw.draw_key,
            "draw_date": draw.draw_date,
            "observation_fingerprint_sha256": draw.observation_fingerprint_sha256,
            "totals_status": draw.totals_status,
            "k": draw.k,
            "actual_signs": draw.actual_signs,
            "best_hits": draw.best_hits,
            "cost_cents": draw.cost_cents,
            "tickets": [_ticket_payload(ticket) for ticket in draw.tickets],
        }
        if isinstance(draw, PricedPortfolioDraw):
            payload.update(
                {
                    "paid_column_count": draw.paid_column_count,
                    "revenue_cents": draw.revenue_cents,
                    "profit_cents": draw.profit_cents,
                }
            )
        else:
            payload["known_paid_column_count"] = draw.known_paid_column_count
        records.append(_canonical_json(payload))
    return hashlib.sha256("\n".join(records).encode()).hexdigest()


def _ticket_payload(ticket: PortfolioTicketResult) -> dict[str, object]:
    """Select ticket fields used in the portfolio fingerprint."""
    payload: dict[str, object] = {
        "status": ticket.status,
        "column_index": ticket.column_index,
        "signs": ticket.signs,
        "log_probability": ticket.log_probability,
        "hits": ticket.hits,
        "prize_category": ticket.prize_category,
        "prize_state": ticket.prize_state,
        "winner_count": ticket.winner_count,
        "unit_payout_cents": ticket.unit_payout_cents,
    }
    if isinstance(ticket, PricedPortfolioTicket):
        payload["revenue_cents"] = ticket.revenue_cents
    else:
        payload["reason"] = ticket.reason
    return payload


def _canonical_json(value: object) -> str:
    """Serialize fingerprint inputs with stable keys and compact separators."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def export_portfolio_report(comparison: PortfolioComparison, path: Path) -> Path:
    """Write fixed-budget portfolio totals and ticket details to CSV."""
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
            writer.writerow(["strategy_version", comparison.strategy_version])
            writer.writerow(["payout_semantics", comparison.payout_semantics])
            writer.writerow(["fingerprint_version", comparison.fingerprint_version])
            writer.writerow(
                ["selection_fingerprint_sha256", comparison.selection_fingerprint_sha256]
            )
            writer.writerow(["fixed_k_values", "|".join(map(str, comparison.k_values))])
            writer.writerow(["total_draw_count", comparison.total_draw_count])
            writer.writerow(["evaluated_draw_count", comparison.evaluated_draw_count])
            writer.writerow(["excluded_draw_count", comparison.excluded_draw_count])
            writer.writerow([])
            writer.writerow(
                [
                    "k",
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
                    "column_hit_distribution",
                    "best_hit_distribution",
                ]
            )
            for evaluation in comparison.evaluations:
                writer.writerow(
                    [
                        evaluation.k,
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
                        _canonical_json(evaluation.column_hit_distribution),
                        _canonical_json(evaluation.best_hit_distribution),
                    ]
                )
            writer.writerow([])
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
            writer.writerow([])
            writer.writerow(
                [
                    "k",
                    "draw_status",
                    "draw_key",
                    "draw_date",
                    "totals_status",
                    "best_hits",
                    "paid_column_count",
                    "cost_cents",
                    "revenue_cents",
                    "profit_cents",
                ]
            )
            for evaluation in comparison.evaluations:
                for draw in evaluation.draws:
                    writer.writerow(
                        [
                            evaluation.k,
                            draw.status,
                            draw.draw_key,
                            draw.draw_date,
                            draw.totals_status,
                            draw.best_hits,
                            (
                                draw.paid_column_count
                                if isinstance(draw, PricedPortfolioDraw)
                                else draw.known_paid_column_count
                            ),
                            draw.cost_cents,
                            (draw.revenue_cents if isinstance(draw, PricedPortfolioDraw) else None),
                            (draw.profit_cents if isinstance(draw, PricedPortfolioDraw) else None),
                        ]
                    )
            writer.writerow([])
            writer.writerow(
                [
                    "k",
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
            for evaluation in comparison.evaluations:
                for draw in evaluation.draws:
                    for ticket in draw.tickets:
                        writer.writerow(
                            [
                                evaluation.k,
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
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path
