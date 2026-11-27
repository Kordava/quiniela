"""Multinomial logistic regression on market-implied log odds ratios."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from typing import Final, cast

from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from quiniela_history.core.probabilities import fair_probabilities, predicted_sign
from quiniela_history.forecasting.dataset import EvaluationDataset
from quiniela_history.forecasting.interface import Forecast

MODEL_VERSION: Final = "market_logit_v1"
FEATURE_CONTRACT: Final = "fair_log_ratios_to_draw_v1"
DEVIG_METHOD: Final = "multiplicative"
SOLVER: Final = "lbfgs"
REGULARIZATION: Final = "l2"
REGULARIZATION_C: Final = 1.0
MAX_ITER: Final = 1_000


def odds_log_ratios(odd_home: float, odd_draw: float, odd_away: float) -> tuple[float, float]:
    """Express home and away probabilities relative to the draw probability."""
    p_home, p_draw, p_away = fair_probabilities(odd_home, odd_draw, odd_away)
    return math.log(p_home / p_draw), math.log(p_away / p_draw)


@dataclass(frozen=True, slots=True)
class MarketLogitModel:
    """Fitted logistic model for home wins, draws and away wins."""

    estimator: LogisticRegression

    @property
    def model_version(self) -> str:
        """Identify the version recorded alongside this model's predictions."""
        return MODEL_VERSION

    @property
    def config(self) -> dict[str, object]:
        """Describe the model settings saved with an evaluation run."""
        return {
            "C": REGULARIZATION_C,
            "classes": self.estimator.classes_.tolist(),
            "coefficients": self.estimator.coef_.tolist(),
            "devig": DEVIG_METHOD,
            "feature_contract": FEATURE_CONTRACT,
            "intercept": self.estimator.intercept_.tolist(),
            "max_iter": MAX_ITER,
            "n_iter": self.estimator.n_iter_.tolist(),
            "regularization": REGULARIZATION,
            "scikit_learn_version": version("scikit-learn"),
            "solver": SOLVER,
        }

    def forecast(self, odd_home: float, odd_draw: float, odd_away: float) -> Forecast:
        """Map the fitted class probabilities to home, draw and away order."""
        features = odds_log_ratios(odd_home, odd_draw, odd_away)
        predicted = self.estimator.predict_proba([features])[0]
        by_class = dict(zip(self.estimator.classes_, predicted, strict=True))
        probabilities = (
            float(by_class["1"]),
            float(by_class["X"]),
            float(by_class["2"]),
        )
        return Forecast(
            probabilities=probabilities,
            predicted_sign=predicted_sign(probabilities),
        )


def fit_market_logit(training: EvaluationDataset) -> MarketLogitModel:
    """Fit the model to matched fixtures with observed outcomes in all three classes."""
    classes = {sample.actual_sign for sample in training.samples}
    if classes != {"1", "X", "2"}:
        raise ValueError("Training dataset must contain all outcome classes: 1, X, 2")

    features = [
        odds_log_ratios(sample.odd_home, sample.odd_draw, sample.odd_away)
        for sample in training.samples
    ]
    targets = [sample.actual_sign for sample in training.samples]
    estimator = LogisticRegression(
        C=REGULARIZATION_C,
        l1_ratio=0.0,
        max_iter=MAX_ITER,
        solver=SOLVER,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(features, targets)
    return MarketLogitModel(estimator=cast(LogisticRegression, estimator))
