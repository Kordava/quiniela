"""Shared forecast representation and fitted-model interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from quiniela_history.models import Sign


@dataclass(frozen=True, slots=True)
class Forecast:
    """Three outcome probabilities and the model's chosen sign."""

    probabilities: tuple[float, float, float]
    predicted_sign: Sign


class FittedForecastModel(Protocol):
    """Interface for reproducible three-outcome forecasts from market odds."""

    @property
    def model_version(self) -> str:
        """Identify the version recorded alongside this model's predictions."""
        ...

    @property
    def config(self) -> dict[str, object]:
        """Describe the model settings saved with an evaluation run."""
        ...

    def forecast(self, odd_home: float, odd_draw: float, odd_away: float) -> Forecast:
        """Predict the three match outcomes from decimal odds."""
        ...
