"""Probability scoring, ticket selection and model comparison CLI tests."""

import math
from itertools import product

import pytest

from quiniela_history.cli import build_parser
from quiniela_history.core.probabilities import fair_probabilities, predicted_sign
from quiniela_history.core.tickets import (
    diverse_market_plan,
    hamming_distance,
    normalized_shannon_entropy,
    top_k_tickets,
    uncertainty_multiple_plan,
)


def test_fair_probabilities() -> None:
    """Check that removing the market margin yields probabilities summing to one."""
    probabilities = fair_probabilities(2.0, 3.5, 4.0)
    assert math.isclose(sum(probabilities), 1.0)
    assert predicted_sign(probabilities) == "1"


def test_top_k_tickets_deterministic() -> None:
    """Check the expected ordering of the three highest-probability columns."""
    probabilities = [(0.6, 0.25, 0.15), (0.45, 0.3, 0.25)]
    tickets = top_k_tickets(probabilities, 3)
    assert [ticket.signs for ticket in tickets] == [("1", "1"), ("1", "X"), ("1", "2")]


def test_top_k_tickets_matches_exhaustive_ranking() -> None:
    """Compare the selected tickets with an exhaustive ranking on a small draw."""
    probabilities = [(0.57, 0.29, 0.14), (0.51, 0.31, 0.18)]

    tickets = top_k_tickets(probabilities, 9)
    exhaustive = sorted(
        (
            (
                sum(
                    math.log(probabilities[index][("1", "X", "2").index(sign)])
                    for index, sign in enumerate(signs)
                ),
                signs,
            )
            for signs in product(("1", "X", "2"), repeat=2)
        ),
        key=lambda item: item[0],
        reverse=True,
    )

    assert len({ticket.signs for ticket in tickets}) == 9
    assert [ticket.signs for ticket in tickets] == [signs for _, signs in exhaustive]
    assert [ticket.log_probability for ticket in tickets] == pytest.approx(
        [score for score, _ in exhaustive]
    )


def test_uncertainty_multiple_plan_uses_entropy_position_and_sign_ties() -> None:
    """Check which positions and signs win ties when allocating doubles and triples."""
    probabilities = [
        (1 / 3, 1 / 3, 1 / 3),
        (1 / 3, 1 / 3, 1 / 3),
        (0.6, 0.3, 0.1),
        (0.7, 0.2, 0.1),
    ]

    plan = uncertainty_multiple_plan(probabilities, doubles=1, triples=1)

    assert normalized_shannon_entropy(probabilities[0]) == pytest.approx(1.0)
    assert plan.column_count == 6
    assert plan.matches[0].mode == "triple"
    assert plan.matches[0].included_signs == ("1", "X", "2")
    assert plan.matches[1].mode == "double"
    assert plan.matches[1].included_signs == ("1", "X")
    assert [match.mode for match in plan.matches[2:]] == ["fixed", "fixed"]
    assert len({ticket.signs for ticket in plan.tickets}) == 6
    assert [ticket.signs[:2] for ticket in plan.tickets] == [
        ("1", "1"),
        ("1", "X"),
        ("X", "1"),
        ("X", "X"),
        ("2", "1"),
        ("2", "X"),
    ]


@pytest.mark.parametrize(
    ("doubles", "triples", "error"),
    [(-1, 0, "non-negative"), (0, -1, "non-negative"), (3, 2, "exceed")],
)
def test_uncertainty_multiple_plan_rejects_invalid_counts(
    doubles: int,
    triples: int,
    error: str,
) -> None:
    """Reject doubles and triples counts that cannot fit the draw."""
    with pytest.raises(ValueError, match=error):
        uncertainty_multiple_plan([(0.5, 0.3, 0.2)] * 4, doubles, triples)


@pytest.mark.parametrize(
    ("probabilities", "error"),
    [
        ((0.0, 0.5, 0.5), "positive"),
        ((math.nan, 0.5, 0.5), "finite"),
        ((0.5, 0.3, 0.3), "sum to 1"),
    ],
)
def test_normalized_shannon_entropy_rejects_invalid_probabilities(
    probabilities: tuple[float, float, float],
    error: str,
) -> None:
    """Reject invalid three-outcome distributions before ranking uncertainty."""
    with pytest.raises(ValueError, match=error):
        normalized_shannon_entropy(probabilities)


def test_diverse_market_plan_is_deterministic_maximin_and_prefix_stable() -> None:
    """Check that larger budgets preserve the same maximin selection prefix."""
    probabilities = [
        (0.55, 0.3, 0.15),
        (0.5, 0.32, 0.18),
        (0.6, 0.25, 0.15),
    ]

    plan = diverse_market_plan(probabilities, k=4, candidate_pool_size=27)
    repeated = diverse_market_plan(probabilities, k=4, candidate_pool_size=27)
    shorter = diverse_market_plan(probabilities, k=3, candidate_pool_size=27)
    candidates = top_k_tickets(probabilities, 27)

    assert plan == repeated
    assert plan.tickets[:3] == shorter.tickets
    assert plan.selections[0].candidate_rank == 1
    assert plan.selections[0].ticket == candidates[0]
    assert plan.selections[0].minimum_distance is None
    assert len(set(plan.tickets)) == 4
    for selection in plan.selections[1:]:
        expected_distance = min(
            hamming_distance(selection.ticket.signs, previous.ticket.signs)
            for previous in plan.selections[: selection.selection_index - 1]
        )
        assert selection.minimum_distance == expected_distance
        remaining = [
            candidate
            for candidate in candidates
            if candidate not in plan.tickets[: selection.selection_index - 1]
        ]
        assert expected_distance == max(
            min(
                hamming_distance(candidate.signs, previous.ticket.signs)
                for previous in plan.selections[: selection.selection_index - 1]
            )
            for candidate in remaining
        )


def test_hamming_distance_and_diverse_plan_validation() -> None:
    """Reject incompatible ticket lengths and invalid diversity settings."""
    assert hamming_distance(("1", "X", "2"), ("1", "2", "2")) == 1
    with pytest.raises(ValueError, match="equal length"):
        hamming_distance(("1",), ("1", "X"))
    with pytest.raises(ValueError, match="positive"):
        diverse_market_plan([(0.5, 0.3, 0.2)], 0, 1)
    with pytest.raises(ValueError, match="at least k"):
        diverse_market_plan([(0.5, 0.3, 0.2)], 2, 1)
    with pytest.raises(ValueError, match="fewer than k"):
        diverse_market_plan([(0.5, 0.3, 0.2)], 4, 4)


def test_compare_models_cli_defaults() -> None:
    """Check the default split and report path for model comparisons."""
    args = build_parser().parse_args(["compare-models", "--allow-match-closing-proxy"])

    assert args.train_fraction == 0.7
    assert args.report.as_posix() == "reports/model-comparison.csv"


@pytest.mark.parametrize("value", ["0", "1", "-0.1", "1.1", "nan", "not-a-number"])
def test_compare_models_cli_rejects_invalid_train_fraction(value: str) -> None:
    """Reject training fractions outside the permitted interval."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["compare-models", "--train-fraction", value])
