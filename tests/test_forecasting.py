"""Market forecasts and reproducible evaluation dataset identities."""

from dataclasses import replace
from datetime import date

import pytest

from quiniela_history.forecasting.dataset import (
    FINGERPRINT_VERSION,
    EvaluationDataset,
    EvaluationSample,
)
from quiniela_history.forecasting.market import (
    DEVIG_METHOD,
    MODEL_VERSION,
    MarketFavoriteModel,
)


def sample(**changes: object) -> EvaluationSample:
    """Build a sample with selected input or outcome fields overridden."""
    baseline = EvaluationSample(
        fixture_id=10,
        odds_id=20,
        draw_key="draw:2025-08-17",
        draw_date=date(2025, 8, 17),
        position=1,
        odds_key="odds:barcelona-valencia",
        odd_home=1.8,
        odd_draw=3.5,
        odd_away=4.8,
        odds_timing="match_closing_proxy",
        actual_sign="1",
    )
    return replace(baseline, **changes)


def test_market_favorite_model_contract() -> None:
    """Check the baseline model's configuration, probabilities and predicted outcome."""
    model = MarketFavoriteModel()
    forecast = model.forecast(2.0, 3.5, 4.0)

    assert model.model_version == MODEL_VERSION == "market_favorite_v1"
    assert DEVIG_METHOD == "multiplicative"
    assert model.config == {"devig": "multiplicative"}
    assert forecast.predicted_sign == "1"
    assert forecast.probabilities == pytest.approx(
        (0.4827586206896552, 0.27586206896551724, 0.2413793103448276)
    )


def test_evaluation_dataset_has_canonical_order_and_stable_fingerprint() -> None:
    """Check that input order does not change the dataset fingerprint."""
    first = sample()
    second = sample(
        fixture_id=11,
        odds_id=21,
        draw_key="draw:2025-08-24",
        draw_date=date(2025, 8, 24),
        odds_key="odds:second",
        actual_sign="X",
    )

    dataset = EvaluationDataset.build([second, first])
    rebuilt = EvaluationDataset.build(
        [replace(first, fixture_id=999, odds_id=888), replace(second, fixture_id=777, odds_id=666)]
    )

    assert dataset.samples == (first, second)
    assert dataset.fingerprint_sha256 == rebuilt.fingerprint_sha256
    assert len(dataset.fingerprint_sha256) == 64


def test_evaluation_fingerprint_has_stable_serialization_contract() -> None:
    """Pin the fingerprint to the expected canonical serialization."""
    dataset = EvaluationDataset.build([sample()])

    assert FINGERPRINT_VERSION == "evaluation_dataset_v1"
    assert dataset.fingerprint_sha256 == (
        "6fb5826292e412a00bce10ce1e84b651a93313c9e2d5902897c7788e46170f73"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("draw_key", "draw:other"),
        ("draw_date", date(2025, 8, 18)),
        ("position", 2),
        ("odds_key", "odds:other"),
        ("odd_home", 1.9),
        ("odd_draw", 3.6),
        ("odd_away", 4.9),
        ("odds_timing", "draw_cutoff"),
        ("actual_sign", "2"),
    ],
)
def test_evaluation_fingerprint_covers_model_input_and_outcome(field: str, value: object) -> None:
    """Check that changes to a model input or result affect the fingerprint."""
    baseline = EvaluationDataset.build([sample()])
    changed = EvaluationDataset.build([sample(**{field: value})])

    assert changed.fingerprint_sha256 != baseline.fingerprint_sha256


def test_empty_evaluation_dataset_has_sha256_identity() -> None:
    """Check the defined fingerprint for an empty dataset."""
    dataset = EvaluationDataset.build([])

    assert dataset.samples == ()
    assert dataset.fingerprint_sha256 == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
