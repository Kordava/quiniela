"""Reproducible samples and chronological splits for forecast evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Final, cast

from quiniela_history.models import Sign

FINGERPRINT_VERSION: Final = "evaluation_dataset_v1"
DATASET_ORDERING: Final = "draw_date,position,draw_key,odds_key"
DATASET_SELECTION: Final = (
    "fixture_position_1_14",
    "fixture_result_1x2",
    "accepted_review_or_automatic_exact",
    "odds_result_agrees_with_fixture",
)


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    """One matched fixture, its market odds and the observed outcome."""

    fixture_id: int
    odds_id: int
    draw_key: str
    draw_date: date
    position: int
    odds_key: str
    odd_home: float
    odd_draw: float
    odd_away: float
    odds_timing: str
    actual_sign: Sign


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """Ordered evaluation samples and their content fingerprint."""

    samples: tuple[EvaluationSample, ...]
    fingerprint_sha256: str

    @classmethod
    def build(cls, samples: Iterable[EvaluationSample]) -> EvaluationDataset:
        """Sort samples and fingerprint their canonical records."""
        ordered = tuple(sorted(samples, key=_sort_key))
        manifest = b"\n".join(_canonical_record(sample).encode() for sample in ordered)
        return cls(samples=ordered, fingerprint_sha256=hashlib.sha256(manifest).hexdigest())


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Training and test datasets separated by whole draw dates."""

    train: EvaluationDataset
    test: EvaluationDataset
    train_fraction: float
    draw_count: int
    train_draw_count: int
    test_draw_count: int
    cutoff_date: date
    first_test_date: date

    @classmethod
    def build(cls, dataset: EvaluationDataset, train_fraction: float) -> TemporalSplit:
        """Partition whole draw dates into earlier training and later test sets."""
        if not math.isfinite(train_fraction) or not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be finite and between 0 and 1")

        draw_dates = sorted({sample.draw_date for sample in dataset.samples})
        if len(draw_dates) < 2:
            raise ValueError("Temporal split requires at least two draw dates")

        train_draw_count = math.floor(len(draw_dates) * train_fraction)
        if train_draw_count == 0 or train_draw_count == len(draw_dates):
            raise ValueError("train_fraction produces an empty train or test partition")

        cutoff_date = draw_dates[train_draw_count - 1]
        first_test_date = draw_dates[train_draw_count]
        train = EvaluationDataset.build(
            sample for sample in dataset.samples if sample.draw_date <= cutoff_date
        )
        test = EvaluationDataset.build(
            sample for sample in dataset.samples if sample.draw_date >= first_test_date
        )
        return cls(
            train=train,
            test=test,
            train_fraction=train_fraction,
            draw_count=len(draw_dates),
            train_draw_count=train_draw_count,
            test_draw_count=len(draw_dates) - train_draw_count,
            cutoff_date=cutoff_date,
            first_test_date=first_test_date,
        )


def load_evaluation_dataset(conn: sqlite3.Connection) -> EvaluationDataset:
    """Load accepted fixture matches with consistent outcomes and usable odds."""
    rows = conn.execute(
        """
        SELECT f.id AS fixture_id, f.result_1x2 AS actual_sign, f.position,
               d.provider_key AS draw_key, d.draw_date,
               o.id AS odds_id, o.provider_key AS odds_key,
               o.odd_home, o.odd_draw, o.odd_away, o.odds_timing
        FROM fixture_odds_matches m
        JOIN fixtures f ON f.id = m.fixture_id
        JOIN draws d ON d.id = f.draw_id
        JOIN odds_events o ON o.id = m.odds_id
        LEFT JOIN fixture_odds_match_reviews r
          ON r.fixture_id = m.fixture_id AND r.odds_id = m.odds_id
        WHERE f.position <= 14
          AND f.result_1x2 IN ('1', 'X', '2')
          AND o.result_1x2 = f.result_1x2
          AND (r.status = 'accepted' OR (r.status IS NULL AND m.method = 'exact'))
        ORDER BY d.draw_date, f.position, d.provider_key, o.provider_key
        """
    ).fetchall()
    return EvaluationDataset.build(
        EvaluationSample(
            fixture_id=row["fixture_id"],
            odds_id=row["odds_id"],
            draw_key=row["draw_key"],
            draw_date=date.fromisoformat(row["draw_date"]),
            position=row["position"],
            odds_key=row["odds_key"],
            odd_home=row["odd_home"],
            odd_draw=row["odd_draw"],
            odd_away=row["odd_away"],
            odds_timing=row["odds_timing"],
            actual_sign=cast(Sign, row["actual_sign"]),
        )
        for row in rows
    )


def _fingerprint_payload(sample: EvaluationSample) -> dict[str, object]:
    """Select the source and outcome fields used to identify a sample."""
    return {
        "actual_sign": sample.actual_sign,
        "draw_date": sample.draw_date.isoformat(),
        "draw_key": sample.draw_key,
        "odd_away": sample.odd_away,
        "odd_draw": sample.odd_draw,
        "odd_home": sample.odd_home,
        "odds_key": sample.odds_key,
        "odds_timing": sample.odds_timing,
        "position": sample.position,
    }


def _canonical_record(sample: EvaluationSample) -> str:
    """Serialize a sample in the format used for fingerprinting."""
    return json.dumps(
        _fingerprint_payload(sample),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sort_key(sample: EvaluationSample) -> tuple[str, int, str, str, str]:
    """Order samples by draw date, position and stable source identifiers."""
    return (
        sample.draw_date.isoformat(),
        sample.position,
        sample.draw_key,
        sample.odds_key,
        _canonical_record(sample),
    )
