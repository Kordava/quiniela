"""Market-based ticket selection for single columns, multiples and diverse portfolios."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import product
from typing import Literal

SIGNS = ("1", "X", "2")
SIGN_ORDER = {sign: index for index, sign in enumerate(SIGNS)}
MultipleMode = Literal["fixed", "double", "triple"]


@dataclass(frozen=True, slots=True)
class Ticket:
    """One column of predicted outcomes and its log probability."""

    signs: tuple[str, ...]
    log_probability: float

    def hits(self, actual: tuple[str, ...]) -> int:
        """Count predicted outcomes that match the observed signs."""
        return sum(
            predicted == observed for predicted, observed in zip(self.signs, actual, strict=True)
        )


@dataclass(frozen=True, slots=True)
class MultipleMatch:
    """Outcome choices for one position in a doubles or triples system."""

    position: int
    entropy: float
    mode: MultipleMode
    included_signs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MultiplePlan:
    """Selected match outcomes and the ticket columns they expand into."""

    doubles: int
    triples: int
    column_count: int
    matches: tuple[MultipleMatch, ...]
    tickets: tuple[Ticket, ...]


@dataclass(frozen=True, slots=True)
class DiverseSelection:
    """A selected ticket with its candidate rank and distance at selection."""

    selection_index: int
    candidate_rank: int
    minimum_distance: int | None
    ticket: Ticket


@dataclass(frozen=True, slots=True)
class DiversePlan:
    """An ordered selection of tickets from a ranked candidate pool."""

    column_count: int
    candidate_pool_size: int
    candidate_count: int
    selections: tuple[DiverseSelection, ...]

    @property
    def tickets(self) -> tuple[Ticket, ...]:
        """List the selected columns in selection order."""
        return tuple(selection.ticket for selection in self.selections)


def top_k_tickets(probabilities: list[tuple[float, float, float]], k: int) -> list[Ticket]:
    """Rank the most probable columns across a sequence of matches."""
    if k < 1:
        raise ValueError("k must be >= 1")
    beam: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    for match_probs in probabilities:
        expanded: list[tuple[float, tuple[str, ...]]] = []
        for score, prefix in beam:
            for sign, probability in zip(SIGNS, match_probs, strict=True):
                expanded.append((score + math.log(probability), prefix + (sign,)))
        beam = heapq.nlargest(k, expanded, key=lambda item: item[0])
    return [Ticket(signs=ticket, log_probability=score) for score, ticket in beam]


def normalized_shannon_entropy(probabilities: tuple[float, float, float]) -> float:
    """Measure uncertainty on a scale from zero to one for three outcomes."""
    if any(not math.isfinite(value) or value <= 0 for value in probabilities):
        raise ValueError("probabilities must be finite and positive")
    if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("probabilities must sum to 1")
    return -sum(value * math.log(value) for value in probabilities) / math.log(3)


def uncertainty_multiple_plan(
    probabilities: list[tuple[float, float, float]],
    doubles: int,
    triples: int,
) -> MultiplePlan:
    """Allocate doubles and triples to the most uncertain matches."""
    if doubles < 0 or triples < 0:
        raise ValueError("doubles and triples must be non-negative")
    if doubles + triples > len(probabilities):
        raise ValueError("multiples exceed the number of matches")

    entropies = tuple(normalized_shannon_entropy(item) for item in probabilities)
    uncertainty_order = sorted(
        range(len(probabilities)),
        key=lambda index: (-entropies[index], index),
    )
    triple_positions = set(uncertainty_order[:triples])
    double_positions = set(uncertainty_order[triples : triples + doubles])

    matches: list[MultipleMatch] = []
    probability_by_sign: list[dict[str, float]] = []
    for index, match_probabilities in enumerate(probabilities):
        ranked_signs = tuple(
            sign
            for sign, _ in sorted(
                zip(SIGNS, match_probabilities, strict=True),
                key=lambda item: (-item[1], SIGN_ORDER[item[0]]),
            )
        )
        if index in triple_positions:
            mode: MultipleMode = "triple"
            included_signs = ranked_signs
        elif index in double_positions:
            mode = "double"
            included_signs = ranked_signs[:2]
        else:
            mode = "fixed"
            included_signs = ranked_signs[:1]
        matches.append(
            MultipleMatch(
                position=index + 1,
                entropy=entropies[index],
                mode=mode,
                included_signs=included_signs,
            )
        )
        probability_by_sign.append(dict(zip(SIGNS, match_probabilities, strict=True)))

    tickets = tuple(
        sorted(
            (
                Ticket(
                    signs=signs,
                    log_probability=sum(
                        math.log(probability_by_sign[index][sign])
                        for index, sign in enumerate(signs)
                    ),
                )
                for signs in product(*(match.included_signs for match in matches))
            ),
            key=lambda ticket: (
                -ticket.log_probability,
                tuple(SIGN_ORDER[sign] for sign in ticket.signs),
            ),
        )
    )
    expected_count = (2**doubles) * (3**triples)
    if (
        len(tickets) != expected_count
        or len({ticket.signs for ticket in tickets}) != expected_count
    ):
        raise ValueError("multiple expansion did not produce the expected unique columns")
    return MultiplePlan(
        doubles=doubles,
        triples=triples,
        column_count=expected_count,
        matches=tuple(matches),
        tickets=tickets,
    )


def hamming_distance(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """Count positions where two ticket columns differ."""
    if len(left) != len(right):
        raise ValueError("columns must have equal length")
    return sum(left_sign != right_sign for left_sign, right_sign in zip(left, right, strict=True))


def diverse_market_plan(
    probabilities: list[tuple[float, float, float]],
    k: int,
    candidate_pool_size: int,
) -> DiversePlan:
    """Select high-probability tickets by their minimum distance from earlier picks."""
    if k < 1:
        raise ValueError("k must be positive")
    if candidate_pool_size < k:
        raise ValueError("candidate pool must contain at least k columns")

    candidates = tuple(top_k_tickets(probabilities, candidate_pool_size))
    if len(candidates) < k:
        raise ValueError("candidate universe contains fewer than k columns")

    ranked_remaining = list(enumerate(candidates[1:], start=2))
    selections = [
        DiverseSelection(
            selection_index=1,
            candidate_rank=1,
            minimum_distance=None,
            ticket=candidates[0],
        )
    ]
    while len(selections) < k:
        candidate_rank, ticket = max(
            ranked_remaining,
            key=lambda item: (
                min(
                    hamming_distance(item[1].signs, selected.ticket.signs)
                    for selected in selections
                ),
                item[1].log_probability,
                tuple(-SIGN_ORDER[sign] for sign in item[1].signs),
            ),
        )
        minimum_distance = min(
            hamming_distance(ticket.signs, selected.ticket.signs) for selected in selections
        )
        selections.append(
            DiverseSelection(
                selection_index=len(selections) + 1,
                candidate_rank=candidate_rank,
                minimum_distance=minimum_distance,
                ticket=ticket,
            )
        )
        ranked_remaining.remove((candidate_rank, ticket))

    return DiversePlan(
        column_count=k,
        candidate_pool_size=candidate_pool_size,
        candidate_count=len(candidates),
        selections=tuple(selections),
    )
