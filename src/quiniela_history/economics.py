"""Historical costs and payouts for a single market-favorite ticket."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Final, Literal, cast

from quiniela_history.db import Database
from quiniela_history.forecasting.dataset import (
    DATASET_ORDERING,
    DATASET_SELECTION,
    EvaluationDataset,
    EvaluationSample,
    load_evaluation_dataset,
)
from quiniela_history.forecasting.market import MarketFavoriteModel
from quiniela_history.models import PrizeCategory, SettlementTotalsStatus, Sign

STRATEGY_VERSION: Final = "single_market_favorite_v1"
PAYOUT_SEMANTICS: Final = "published_unit_payout_v1"
FINGERPRINT_VERSION: Final = "economic_evaluation_v1"
SELECTION_FINGERPRINT_VERSION: Final = "economic_selection_v1"
RESULTS_PROVIDERS: Final = ("quinielafutbol", "quinielaresultados")
ODDS_TIMING: Final = "match_closing_proxy"
TICKET_COST_CENTS: Final = 75

ExclusionReason = Literal["missing_settlement", "incomplete_market_coverage"]
UnpricedReason = Literal["missing_prize_category", "counterfactual_payout_unknown"]
KnownPrizeState = Literal["paid", "unpaid"]
UnknownPrizeState = Literal["no_winners", "rollover", "pending"]
PrizeState = KnownPrizeState | UnknownPrizeState


@dataclass(frozen=True, slots=True)
class ExcludedEconomicDraw:
    """Draw omitted from payout evaluation with its exclusion reason."""

    draw_key: str
    draw_date: date
    covered_matches: int
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus | None
    reason: ExclusionReason
    status: Literal["excluded"] = field(init=False, default="excluded")


@dataclass(frozen=True, slots=True)
class EconomicPrize:
    """Recorded winner count and payout state for one prize category."""

    category: PrizeCategory
    state: PrizeState
    winner_count: int | None
    unit_payout_cents: int | None


@dataclass(frozen=True, slots=True)
class KnownPayout:
    """Revenue and published prize details for one ticket column."""

    revenue_cents: int
    prize_category: PrizeCategory | None = None
    prize_state: KnownPrizeState | None = None
    winner_count: int | None = None
    unit_payout_cents: int | None = None


@dataclass(frozen=True, slots=True)
class UnknownPayout:
    """Published details and the reason a column's payout cannot be determined."""

    prize_category: PrizeCategory
    reason: UnpricedReason
    prize_state: UnknownPrizeState | None = None
    winner_count: int | None = None
    unit_payout_cents: int | None = None


@dataclass(frozen=True, slots=True)
class EligibleEconomicDrawSource:
    """Matched fixtures and prize records for an eligible draw."""

    draw_key: str
    draw_date: date
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus
    samples: tuple[EvaluationSample, ...]
    prizes: tuple[EconomicPrize, ...]
    status: Literal["eligible"] = field(init=False, default="eligible")


EconomicDrawSource = ExcludedEconomicDraw | EligibleEconomicDrawSource


@dataclass(frozen=True, slots=True)
class PricedEconomicDraw:
    """Single-ticket result with a known payout."""

    draw_key: str
    draw_date: date
    covered_matches: Literal[14]
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus
    hits: int
    ticket_signs: tuple[Sign, ...]
    actual_signs: tuple[Sign, ...]
    prize_category: PrizeCategory | None
    prize_state: KnownPrizeState | None
    winner_count: int | None
    unit_payout_cents: int | None
    cost_cents: Literal[75]
    revenue_cents: int
    profit_cents: int
    status: Literal["priced"] = field(init=False, default="priced")


@dataclass(frozen=True, slots=True)
class UnpricedEconomicDraw:
    """Single-ticket result whose payout cannot be determined."""

    draw_key: str
    draw_date: date
    covered_matches: Literal[14]
    observation_fingerprint_sha256: str
    totals_status: SettlementTotalsStatus
    hits: int
    ticket_signs: tuple[Sign, ...]
    actual_signs: tuple[Sign, ...]
    prize_category: PrizeCategory
    prize_state: UnknownPrizeState | None
    winner_count: int | None
    unit_payout_cents: int | None
    cost_cents: Literal[75]
    reason: UnpricedReason
    status: Literal["unpriced"] = field(init=False, default="unpriced")


EconomicDrawResult = ExcludedEconomicDraw | PricedEconomicDraw | UnpricedEconomicDraw


@dataclass(frozen=True, slots=True)
class EconomicEvaluation:
    """Draw results, costs and aggregate performance for the single-ticket strategy."""

    strategy_version: str
    payout_semantics: str
    fingerprint_version: str
    selection_fingerprint_sha256: str
    dataset_fingerprint_sha256: str
    ticket_cost_cents: int
    total_draw_count: int
    evaluated_draw_count: int
    priced_draw_count: int
    unpriced_draw_count: int
    excluded_draw_count: int
    known_paid_draw_count: int
    hit_distribution: tuple[tuple[int, int], ...]
    total_cost_cents: int
    total_revenue_cents: int | None
    total_profit_cents: int | None
    roi: float | None
    maximum_drawdown_cents: int | None
    draws: tuple[EconomicDrawResult, ...]


def load_economic_draw_sources(
    db: Database,
    allow_match_closing_proxy: bool = False,
) -> tuple[EconomicDrawSource, ...]:
    """Assemble eligible draw inputs and record why other draws are excluded."""
    if not allow_match_closing_proxy:
        raise ValueError(
            "Football-Data odds are a match-closing proxy. Pass --allow-match-closing-proxy "
            "to acknowledge that this is not a draw-cutoff economic evaluation."
        )

    with db.connect_readonly() as conn:
        dataset = load_evaluation_dataset(conn)
        samples_by_draw: dict[str, list[EvaluationSample]] = defaultdict(list)
        for sample in dataset.samples:
            samples_by_draw[sample.draw_key].append(sample)

        draw_rows = conn.execute(
            """
            SELECT d.provider_key, d.draw_date, s.totals_status
            FROM draws d
            LEFT JOIN draw_settlements s ON s.draw_id = d.id
            WHERE d.provider IN (?, ?)
            ORDER BY d.draw_date, d.provider_key
            """,
            RESULTS_PROVIDERS,
        ).fetchall()
        duplicate_dates = conn.execute(
            """
            SELECT d.draw_date, GROUP_CONCAT(d.provider, ',') AS providers
            FROM draws d
            WHERE d.provider IN (?, ?)
            GROUP BY d.draw_date
            HAVING COUNT(*) > 1
            ORDER BY d.draw_date
            """,
            RESULTS_PROVIDERS,
        ).fetchall()
        prize_rows = conn.execute(
            """
            SELECT d.provider_key, c.category, c.state,
                   c.winner_count, c.unit_payout_cents
            FROM draw_prize_categories c
            JOIN draws d ON d.id = c.draw_id
            WHERE d.provider IN (?, ?)
            ORDER BY d.provider_key, c.category
            """,
            RESULTS_PROVIDERS,
        ).fetchall()

    if duplicate_dates:
        conflicts = ", ".join(f"{row['draw_date']} ({row['providers']})" for row in duplicate_dates)
        raise ValueError(f"Multiple results providers for the same draw date: {conflicts}")

    prizes_by_draw: dict[str, list[EconomicPrize]] = defaultdict(list)
    valid_prize_states = {"paid", "unpaid", "no_winners", "rollover", "pending"}
    for row in prize_rows:
        state = str(row["state"])
        if state not in valid_prize_states:
            raise ValueError(f"Unsupported prize state: {state!r}")
        prizes_by_draw[str(row["provider_key"])].append(
            EconomicPrize(
                category=cast(PrizeCategory, row["category"]),
                state=cast(PrizeState, state),
                winner_count=cast(int | None, row["winner_count"]),
                unit_payout_cents=cast(int | None, row["unit_payout_cents"]),
            )
        )

    sources: list[EconomicDrawSource] = []
    for draw in draw_rows:
        draw_key = str(draw["provider_key"])
        draw_date = date.fromisoformat(draw["draw_date"])
        samples = tuple(
            sorted(samples_by_draw.get(draw_key, []), key=lambda sample: sample.position)
        )
        observation_fingerprint = EvaluationDataset.build(samples).fingerprint_sha256
        totals_status = (
            cast(SettlementTotalsStatus, draw["totals_status"])
            if draw["totals_status"] is not None
            else None
        )
        if totals_status is None:
            sources.append(
                ExcludedEconomicDraw(
                    draw_key,
                    draw_date,
                    len(samples),
                    observation_fingerprint,
                    None,
                    "missing_settlement",
                )
            )
            continue
        if len(samples) != 14 or {sample.position for sample in samples} != set(range(1, 15)):
            sources.append(
                ExcludedEconomicDraw(
                    draw_key,
                    draw_date,
                    len(samples),
                    observation_fingerprint,
                    totals_status,
                    "incomplete_market_coverage",
                )
            )
            continue
        timings = {sample.odds_timing for sample in samples}
        if timings != {ODDS_TIMING}:
            raise ValueError(f"Draw {draw_key} has unsupported odds timing: {sorted(timings)}")
        sources.append(
            EligibleEconomicDrawSource(
                draw_key=draw_key,
                draw_date=draw_date,
                observation_fingerprint_sha256=observation_fingerprint,
                totals_status=totals_status,
                samples=samples,
                prizes=tuple(prizes_by_draw[draw_key]),
            )
        )
    return tuple(sources)


def prize_for(source: EligibleEconomicDrawSource, category: PrizeCategory) -> EconomicPrize | None:
    """Find the recorded prize for a category in an eligible draw."""
    return next((prize for prize in source.prizes if prize.category == category), None)


def payout_for_hits(source: EligibleEconomicDrawSource, hits: int) -> KnownPayout | UnknownPayout:
    """Resolve one column's payout from its hit count and the draw's published prizes."""
    if hits < 10:
        return KnownPayout(revenue_cents=0)

    category = cast(PrizeCategory, str(hits))
    prize = prize_for(source, category)
    if prize is None:
        return UnknownPayout(prize_category=category, reason="missing_prize_category")

    if prize.state == "paid":
        if prize.unit_payout_cents is None:
            raise ValueError(f"Paid category {source.draw_key}/{category} has no unit payout")
        revenue_cents = prize.unit_payout_cents
    elif prize.state == "unpaid":
        revenue_cents = 0
    elif prize.state in ("no_winners", "rollover", "pending"):
        return UnknownPayout(
            prize_category=category,
            prize_state=prize.state,
            winner_count=prize.winner_count,
            unit_payout_cents=prize.unit_payout_cents,
            reason="counterfactual_payout_unknown",
        )
    else:
        raise ValueError(f"Draw {source.draw_key} has unsupported prize state: {prize.state!r}")

    return KnownPayout(
        revenue_cents=revenue_cents,
        prize_category=category,
        prize_state=prize.state,
        winner_count=prize.winner_count,
        unit_payout_cents=prize.unit_payout_cents,
    )


def economic_selection_fingerprint(sources: tuple[EconomicDrawSource, ...]) -> str:
    """Hash the draw selection used to evaluate ticket strategies."""
    config = {
        "fingerprint_version": SELECTION_FINGERPRINT_VERSION,
        "providers": RESULTS_PROVIDERS,
        "odds_timing": ODDS_TIMING,
        "dataset_ordering": DATASET_ORDERING,
        "dataset_selection": DATASET_SELECTION,
    }
    records = [_canonical_json(config)]
    for source in sources:
        payload: dict[str, object] = {
            "status": source.status,
            "draw_key": source.draw_key,
            "draw_date": source.draw_date.isoformat(),
            "observation_fingerprint_sha256": source.observation_fingerprint_sha256,
            "totals_status": source.totals_status,
        }
        if isinstance(source, ExcludedEconomicDraw):
            payload.update(
                {
                    "covered_matches": source.covered_matches,
                    "reason": source.reason,
                }
            )
        else:
            payload["prizes"] = [
                {
                    "category": prize.category,
                    "state": prize.state,
                    "winner_count": prize.winner_count,
                    "unit_payout_cents": prize.unit_payout_cents,
                }
                for prize in source.prizes
            ]
        records.append(_canonical_json(payload))
    return hashlib.sha256("\n".join(records).encode()).hexdigest()


def evaluate_single_market_favorite(
    db: Database,
    allow_match_closing_proxy: bool = False,
) -> EconomicEvaluation:
    """Evaluate the stake and payout of one market-favorite column per eligible draw."""
    sources = load_economic_draw_sources(db, allow_match_closing_proxy)
    model = MarketFavoriteModel()
    draw_results: list[EconomicDrawResult] = []
    for source in sources:
        if isinstance(source, ExcludedEconomicDraw):
            draw_results.append(source)
            continue

        ticket_signs = tuple(
            model.forecast(sample.odd_home, sample.odd_draw, sample.odd_away).predicted_sign
            for sample in source.samples
        )
        actual_signs = tuple(sample.actual_sign for sample in source.samples)
        hits = sum(
            predicted == actual
            for predicted, actual in zip(ticket_signs, actual_signs, strict=True)
        )
        payout = payout_for_hits(source, hits)
        if isinstance(payout, UnknownPayout):
            draw_results.append(
                UnpricedEconomicDraw(
                    draw_key=source.draw_key,
                    draw_date=source.draw_date,
                    covered_matches=14,
                    observation_fingerprint_sha256=source.observation_fingerprint_sha256,
                    totals_status=source.totals_status,
                    hits=hits,
                    ticket_signs=ticket_signs,
                    actual_signs=actual_signs,
                    prize_category=payout.prize_category,
                    prize_state=payout.prize_state,
                    winner_count=payout.winner_count,
                    unit_payout_cents=payout.unit_payout_cents,
                    cost_cents=TICKET_COST_CENTS,
                    reason=payout.reason,
                )
            )
            continue

        draw_results.append(
            PricedEconomicDraw(
                draw_key=source.draw_key,
                draw_date=source.draw_date,
                covered_matches=14,
                observation_fingerprint_sha256=source.observation_fingerprint_sha256,
                totals_status=source.totals_status,
                hits=hits,
                ticket_signs=ticket_signs,
                actual_signs=actual_signs,
                prize_category=payout.prize_category,
                prize_state=payout.prize_state,
                winner_count=payout.winner_count,
                unit_payout_cents=payout.unit_payout_cents,
                cost_cents=TICKET_COST_CENTS,
                revenue_cents=payout.revenue_cents,
                profit_cents=payout.revenue_cents - TICKET_COST_CENTS,
            )
        )

    ordered_results = tuple(
        sorted(draw_results, key=lambda result: (result.draw_date, result.draw_key))
    )
    return _summarize(ordered_results, economic_selection_fingerprint(sources))


def _summarize(
    draws: tuple[EconomicDrawResult, ...],
    selection_fingerprint: str,
) -> EconomicEvaluation:
    """Aggregate draw outcomes, stakes and known payouts."""
    priced = tuple(draw for draw in draws if isinstance(draw, PricedEconomicDraw))
    unpriced = tuple(draw for draw in draws if isinstance(draw, UnpricedEconomicDraw))
    evaluated: tuple[PricedEconomicDraw | UnpricedEconomicDraw, ...] = (*priced, *unpriced)
    hit_distribution = tuple(sorted(Counter(draw.hits for draw in evaluated).items()))
    total_cost_cents = len(evaluated) * TICKET_COST_CENTS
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

    fingerprint = _economic_fingerprint(draws)
    return EconomicEvaluation(
        strategy_version=STRATEGY_VERSION,
        payout_semantics=PAYOUT_SEMANTICS,
        fingerprint_version=FINGERPRINT_VERSION,
        selection_fingerprint_sha256=selection_fingerprint,
        dataset_fingerprint_sha256=fingerprint,
        ticket_cost_cents=TICKET_COST_CENTS,
        total_draw_count=len(draws),
        evaluated_draw_count=len(evaluated),
        priced_draw_count=len(priced),
        unpriced_draw_count=len(unpriced),
        excluded_draw_count=len(draws) - len(evaluated),
        known_paid_draw_count=sum(draw.revenue_cents > 0 for draw in priced),
        hit_distribution=hit_distribution,
        total_cost_cents=total_cost_cents,
        total_revenue_cents=total_revenue_cents,
        total_profit_cents=total_profit_cents,
        roi=roi,
        maximum_drawdown_cents=maximum_drawdown_cents,
        draws=draws,
    )


def _maximum_drawdown(draws: tuple[PricedEconomicDraw, ...]) -> int:
    """Measure the largest peak-to-trough loss in cumulative net winnings."""
    balance = 0
    peak = 0
    maximum_drawdown = 0
    for draw in sorted(draws, key=lambda item: (item.draw_date, item.draw_key)):
        balance += draw.profit_cents
        peak = max(peak, balance)
        maximum_drawdown = max(maximum_drawdown, peak - balance)
    return maximum_drawdown


def _economic_fingerprint(draws: tuple[EconomicDrawResult, ...]) -> str:
    """Hash the economic outcomes in evaluation order."""
    config = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "strategy_version": STRATEGY_VERSION,
        "payout_semantics": PAYOUT_SEMANTICS,
        "ticket_cost_cents": TICKET_COST_CENTS,
        "odds_timing": ODDS_TIMING,
        "providers": RESULTS_PROVIDERS,
        "dataset_ordering": DATASET_ORDERING,
        "dataset_selection": DATASET_SELECTION,
    }
    records = [_canonical_json(config), *(_canonical_json(_draw_payload(draw)) for draw in draws)]
    return hashlib.sha256("\n".join(records).encode()).hexdigest()


def _draw_payload(draw: EconomicDrawResult) -> dict[str, object]:
    """Select draw fields used to identify an economic result."""
    payload: dict[str, object] = {
        "status": draw.status,
        "draw_key": draw.draw_key,
        "draw_date": draw.draw_date.isoformat(),
        "covered_matches": draw.covered_matches,
        "observation_fingerprint_sha256": draw.observation_fingerprint_sha256,
        "totals_status": draw.totals_status,
    }
    if isinstance(draw, ExcludedEconomicDraw):
        payload["reason"] = draw.reason
    elif isinstance(draw, PricedEconomicDraw):
        payload.update(
            {
                "hits": draw.hits,
                "ticket_signs": draw.ticket_signs,
                "actual_signs": draw.actual_signs,
                "prize_category": draw.prize_category,
                "prize_state": draw.prize_state,
                "winner_count": draw.winner_count,
                "unit_payout_cents": draw.unit_payout_cents,
                "cost_cents": draw.cost_cents,
                "revenue_cents": draw.revenue_cents,
                "profit_cents": draw.profit_cents,
            }
        )
    else:
        payload.update(
            {
                "reason": draw.reason,
                "hits": draw.hits,
                "ticket_signs": draw.ticket_signs,
                "actual_signs": draw.actual_signs,
                "prize_category": draw.prize_category,
                "prize_state": draw.prize_state,
                "winner_count": draw.winner_count,
                "unit_payout_cents": draw.unit_payout_cents,
                "cost_cents": draw.cost_cents,
            }
        )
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


def export_economic_report(evaluation: EconomicEvaluation, path: Path) -> Path:
    """Write the single-ticket evaluation and per-draw results to CSV."""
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
            writer.writerow(["results_providers", "|".join(RESULTS_PROVIDERS)])
            writer.writerow(["odds_timing", ODDS_TIMING])
            writer.writerow(["dataset_ordering", DATASET_ORDERING])
            writer.writerow(["dataset_selection", "|".join(DATASET_SELECTION)])
            for field_name in (
                "strategy_version",
                "payout_semantics",
                "fingerprint_version",
                "selection_fingerprint_sha256",
                "dataset_fingerprint_sha256",
                "ticket_cost_cents",
                "total_draw_count",
                "evaluated_draw_count",
                "priced_draw_count",
                "unpriced_draw_count",
                "excluded_draw_count",
                "known_paid_draw_count",
                "total_cost_cents",
                "total_revenue_cents",
                "total_profit_cents",
                "roi",
                "maximum_drawdown_cents",
            ):
                writer.writerow([field_name, getattr(evaluation, field_name)])
            for hits, count in evaluation.hit_distribution:
                writer.writerow([f"hit_distribution_{hits}", count])
            writer.writerow([])
            writer.writerow(
                [
                    "status",
                    "reason",
                    "draw_key",
                    "draw_date",
                    "covered_matches",
                    "observation_fingerprint_sha256",
                    "totals_status",
                    "hits",
                    "ticket_signs",
                    "actual_signs",
                    "prize_category",
                    "prize_state",
                    "winner_count",
                    "unit_payout_cents",
                    "cost_cents",
                    "revenue_cents",
                    "profit_cents",
                ]
            )
            for draw in evaluation.draws:
                writer.writerow(_report_row(draw))
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def _report_row(draw: EconomicDrawResult) -> list[object]:
    """Format one economic draw result for CSV output."""
    common: list[object] = [
        draw.status,
        draw.reason if isinstance(draw, (ExcludedEconomicDraw, UnpricedEconomicDraw)) else None,
        draw.draw_key,
        draw.draw_date.isoformat(),
        draw.covered_matches,
        draw.observation_fingerprint_sha256,
        draw.totals_status,
    ]
    if isinstance(draw, ExcludedEconomicDraw):
        return [*common, *([None] * 10)]
    economics = (
        [draw.revenue_cents, draw.profit_cents]
        if isinstance(draw, PricedEconomicDraw)
        else [None, None]
    )
    return [
        *common,
        draw.hits,
        "".join(draw.ticket_signs),
        "".join(draw.actual_signs),
        draw.prize_category,
        draw.prize_state,
        draw.winner_count,
        draw.unit_payout_cents,
        draw.cost_cents,
        *economics,
    ]
