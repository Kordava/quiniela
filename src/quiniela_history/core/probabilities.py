"""Probability and scoring rules for home wins, draws and away wins."""

from __future__ import annotations

import math

from quiniela_history.models import Sign


def fair_probabilities(
    odd_home: float, odd_draw: float, odd_away: float
) -> tuple[float, float, float]:
    """Normalize inverse decimal odds across the three outcomes."""
    if min(odd_home, odd_draw, odd_away) <= 1.0:
        raise ValueError("Decimal odds must be greater than 1")
    raw = (1 / odd_home, 1 / odd_draw, 1 / odd_away)
    total = sum(raw)
    return raw[0] / total, raw[1] / total, raw[2] / total


def predicted_sign(probabilities: tuple[float, float, float]) -> Sign:
    """Pick the outcome with the highest probability."""
    signs: tuple[Sign, Sign, Sign] = ("1", "X", "2")
    return signs[max(range(3), key=probabilities.__getitem__)]


def log_loss(
    probabilities: tuple[float, float, float], actual: str, epsilon: float = 1e-15
) -> float:
    """Score a forecast by the negative log probability of the observed result."""
    index = {"1": 0, "X": 1, "2": 2}[actual]
    return -math.log(max(probabilities[index], epsilon))


def brier_score(probabilities: tuple[float, float, float], actual: str) -> float:
    """Sum the squared probability errors across all three outcomes."""
    actual_index = {"1": 0, "X": 1, "2": 2}[actual]
    return sum(
        (probability - int(index == actual_index)) ** 2
        for index, probability in enumerate(probabilities)
    )
