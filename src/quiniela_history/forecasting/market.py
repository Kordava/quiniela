"""Market-favorite forecasts from normalized inverse odds."""

from __future__ import annotations

from typing import Final

from quiniela_history.core.probabilities import fair_probabilities, predicted_sign
from quiniela_history.forecasting.interface import Forecast

MODEL_VERSION: Final = "market_favorite_v1"
DEVIG_METHOD: Final = "multiplicative"


class MarketFavoriteModel:
    """Baseline that selects the outcome favored by normalized market odds."""

    @property
    def model_version(self) -> str:
        """Identify the version recorded alongside this model's predictions."""
        return MODEL_VERSION

    @property
    def config(self) -> dict[str, object]:
        """Describe the model settings saved with an evaluation run."""
        return {"devig": DEVIG_METHOD}

    def forecast(self, odd_home: float, odd_draw: float, odd_away: float) -> Forecast:
        """Normalize the odds and select the most probable outcome."""
        probabilities = fair_probabilities(odd_home, odd_draw, odd_away)
        return Forecast(
            probabilities=probabilities,
            predicted_sign=predicted_sign(probabilities),
        )
