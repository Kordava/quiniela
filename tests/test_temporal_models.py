"""Chronological dataset splits and fitted logistic forecast tests."""

import math
from dataclasses import replace
from datetime import date, timedelta
from importlib.metadata import version

import pytest

from quiniela_history.forecasting.dataset import (
    EvaluationDataset,
    EvaluationSample,
    TemporalSplit,
)
from quiniela_history.forecasting.interface import FittedForecastModel
from quiniela_history.forecasting.logit import (
    FEATURE_CONTRACT,
    MODEL_VERSION,
    fit_market_logit,
    odds_log_ratios,
)
from quiniela_history.forecasting.market import MarketFavoriteModel
from quiniela_history.models import Sign


def sample(
    day: date,
    position: int,
    actual_sign: Sign,
    odds: tuple[float, float, float],
) -> EvaluationSample:
    """Build a dated evaluation sample with controlled odds and outcome."""
    return EvaluationSample(
        fixture_id=int(day.strftime("%m%d")) * 100 + position,
        odds_id=int(day.strftime("%m%d")) * 1000 + position,
        draw_key=f"draw:{day.isoformat()}",
        draw_date=day,
        position=position,
        odds_key=f"odds:{day.isoformat()}:{position}",
        odd_home=odds[0],
        odd_draw=odds[1],
        odd_away=odds[2],
        odds_timing="match_closing_proxy",
        actual_sign=actual_sign,
    )


def training_dataset() -> EvaluationDataset:
    """Create a training dataset covering all three match outcomes."""
    start = date(2025, 8, 1)
    rows: list[EvaluationSample] = []
    templates: tuple[tuple[Sign, tuple[float, float, float]], ...] = (
        ("1", (1.6, 4.0, 5.5)),
        ("X", (3.4, 2.2, 3.8)),
        ("2", (5.2, 4.0, 1.7)),
    )
    for offset in range(4):
        day = start + timedelta(days=7 * offset)
        rows.extend(
            sample(day, position, sign, odds)
            for position, (sign, odds) in enumerate(templates, start=1)
        )
    return EvaluationDataset.build(rows)


def assert_fitted_model(model: FittedForecastModel) -> None:
    """Check that a fitted model exposes a version, configuration and usable forecast."""
    forecast = model.forecast(1.8, 3.5, 4.8)
    assert math.isclose(sum(forecast.probabilities), 1.0)
    assert forecast.predicted_sign in ("1", "X", "2")


def test_temporal_split_keeps_draws_together() -> None:
    """Keep fixtures sharing a draw date on the same side of the split."""
    dataset = training_dataset()

    split = TemporalSplit.build(dataset, train_fraction=0.5)

    assert split.train_fraction == 0.5
    assert split.draw_count == 4
    assert split.train_draw_count == 2
    assert split.test_draw_count == 2
    assert len(split.train.samples) == 6
    assert len(split.test.samples) == 6
    assert split.cutoff_date == date(2025, 8, 8)
    assert split.first_test_date == date(2025, 8, 15)
    assert {row.draw_date for row in split.train.samples}.isdisjoint(
        row.draw_date for row in split.test.samples
    )
    assert max(row.draw_date for row in split.train.samples) < min(
        row.draw_date for row in split.test.samples
    )


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1, math.nan])
def test_temporal_split_rejects_invalid_fraction(fraction: float) -> None:
    """Reject invalid or nonfinite training fractions."""
    with pytest.raises(ValueError, match="train_fraction"):
        TemporalSplit.build(training_dataset(), train_fraction=fraction)


def test_temporal_split_rejects_one_draw() -> None:
    """Reject a dataset with too few draw dates for a chronological split."""
    one_draw = EvaluationDataset.build([sample(date(2025, 8, 1), 1, "1", (1.8, 3.5, 4.8))])

    with pytest.raises(ValueError, match="at least two draw dates"):
        TemporalSplit.build(one_draw, train_fraction=0.7)


def test_logit_model_uses_two_log_ratio_features_and_domain_class_order() -> None:
    """Check the log-ratio features and the model's domain-specific outcome ordering."""
    dataset = training_dataset()

    model = fit_market_logit(dataset)
    features = odds_log_ratios(2.0, 3.5, 4.0)
    forecast = model.forecast(2.0, 3.5, 4.0)

    assert model.model_version == MODEL_VERSION == "market_logit_v1"
    assert FEATURE_CONTRACT == "fair_log_ratios_to_draw_v1"
    assert features == pytest.approx((math.log(3.5 / 2.0), math.log(3.5 / 4.0)))
    assert len(forecast.probabilities) == 3
    assert math.isclose(sum(forecast.probabilities), 1.0)
    assert forecast.predicted_sign in ("1", "X", "2")
    assert model.config["classes"] == ["1", "2", "X"]
    assert model.config["scikit_learn_version"] == version("scikit-learn")
    assert model.config["feature_contract"] == FEATURE_CONTRACT
    assert model.config["solver"] == "lbfgs"
    assert model.config["regularization"] == "l2"
    assert model.config["C"] == 1.0
    assert len(model.config["coefficients"]) == 3
    assert all(len(row) == 2 for row in model.config["coefficients"])
    assert len(model.config["intercept"]) == 3

    assert_fitted_model(model)
    assert_fitted_model(MarketFavoriteModel())


def test_logit_fit_is_deterministic_for_same_training_dataset() -> None:
    """Check that repeated fits on identical samples produce identical forecasts."""
    dataset = training_dataset()

    first = fit_market_logit(dataset)
    second = fit_market_logit(
        EvaluationDataset.build(
            replace(row, fixture_id=row.fixture_id + 1_000_000) for row in dataset.samples
        )
    )

    assert first.config == second.config
    assert first.forecast(2.0, 3.5, 4.0).probabilities == pytest.approx(
        second.forecast(2.0, 3.5, 4.0).probabilities
    )


def test_logit_fit_requires_all_outcome_classes() -> None:
    """Reject training samples missing a required outcome class."""
    incomplete = EvaluationDataset.build(
        row for row in training_dataset().samples if row.actual_sign != "X"
    )

    with pytest.raises(ValueError, match="all outcome classes"):
        fit_market_logit(incomplete)
