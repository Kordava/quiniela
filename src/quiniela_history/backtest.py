"""Forecast evaluation, run storage and CSV reporting."""

from __future__ import annotations

import csv
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from quiniela_history.core.probabilities import (
    brier_score,
    log_loss,
)
from quiniela_history.core.tickets import top_k_tickets
from quiniela_history.db import Database
from quiniela_history.forecasting.dataset import (
    DATASET_ORDERING,
    DATASET_SELECTION,
    FINGERPRINT_VERSION,
    EvaluationDataset,
    TemporalSplit,
    load_evaluation_dataset,
)
from quiniela_history.forecasting.interface import FittedForecastModel
from quiniela_history.forecasting.logit import fit_market_logit
from quiniela_history.forecasting.market import MarketFavoriteModel

EVALUATION_PROTOCOL = "fixed_temporal_holdout_v1"


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Run identifiers and report location for a two-model comparison."""

    market_run_id: int
    logit_run_id: int
    report_path: Path


def run_market_backtest(
    db: Database,
    allow_match_closing_proxy: bool = False,
    ticket_counts: tuple[int, ...] = (1, 5, 10, 20),
) -> int:
    """Score the market favorite on matched historical fixtures and store the run."""
    if not allow_match_closing_proxy:
        raise ValueError(
            "Football-Data odds are a match-closing proxy. Pass --allow-match-closing-proxy "
            "to acknowledge that this is not a draw-cutoff backtest."
        )
    with db.connect() as conn:
        dataset = load_evaluation_dataset(conn)
        return _persist_model_run(
            conn,
            dataset,
            MarketFavoriteModel(),
            {"ticket_counts": ticket_counts},
        )


def run_model_comparison(
    db: Database,
    train_fraction: float = 0.7,
    allow_match_closing_proxy: bool = False,
    report_path: Path = Path("reports/model-comparison.csv"),
) -> ComparisonResult:
    """Fit on earlier draws and evaluate both models on the same later draws."""
    if not allow_match_closing_proxy:
        raise ValueError(
            "Football-Data odds are a match-closing proxy. Pass --allow-match-closing-proxy "
            "to acknowledge that this is not a draw-cutoff backtest."
        )

    report_created = False
    try:
        with db.connect() as conn:
            dataset = load_evaluation_dataset(conn)
            split = TemporalSplit.build(dataset, train_fraction)
            logit_model = fit_market_logit(split.train)
            evaluation = _evaluation_config(split)
            market_run_id = _persist_model_run(
                conn,
                split.test,
                MarketFavoriteModel(),
                {"evaluation": evaluation},
            )
            logit_run_id = _persist_model_run(
                conn,
                split.test,
                logit_model,
                {"evaluation": evaluation},
            )
            _write_comparison_report(
                conn,
                market_run_id,
                logit_run_id,
                split,
                report_path,
            )
            report_created = True
    except Exception:
        if report_created:
            report_path.unlink(missing_ok=True)
        raise

    return ComparisonResult(
        market_run_id=market_run_id,
        logit_run_id=logit_run_id,
        report_path=report_path,
    )


def _persist_model_run(
    conn: sqlite3.Connection,
    dataset: EvaluationDataset,
    model: FittedForecastModel,
    extra_config: dict[str, object] | None = None,
) -> int:
    """Store the model settings, predictions and scores for one evaluation."""
    config: dict[str, object] = {
        "model": model.model_version,
        **model.config,
        "odds_timing": "match_closing_proxy",
        "match_review_status": "accepted",
        "result_check": "agree",
        "dataset": _dataset_config(dataset),
    }
    if extra_config:
        config.update(extra_config)

    cursor = conn.execute(
        "INSERT INTO backtest_runs(model_version, config_json) VALUES (?, ?)",
        (model.model_version, Database.dumps(config)),
    )
    if cursor.lastrowid is None:
        raise RuntimeError("Could not determine the created backtest run ID")
    run_id = cursor.lastrowid
    for sample in dataset.samples:
        forecast = model.forecast(sample.odd_home, sample.odd_draw, sample.odd_away)
        probabilities = forecast.probabilities
        actual = sample.actual_sign
        conn.execute(
            """
            INSERT INTO predictions(
                run_id, fixture_id, odds_id, p_home, p_draw, p_away,
                predicted_sign, actual_sign, correct, log_loss, brier
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                sample.fixture_id,
                sample.odds_id,
                *probabilities,
                forecast.predicted_sign,
                actual,
                int(forecast.predicted_sign == actual),
                log_loss(probabilities, actual),
                brier_score(probabilities, actual),
            ),
        )
    return run_id


def _dataset_config(dataset: EvaluationDataset) -> dict[str, object]:
    """Describe the sample selection, ordering and fingerprint used by a run."""
    return {
        "fingerprint_sha256": dataset.fingerprint_sha256,
        "fingerprint_version": FINGERPRINT_VERSION,
        "ordering": DATASET_ORDERING,
        "sample_count": len(dataset.samples),
        "selection": DATASET_SELECTION,
    }


def _evaluation_config(split: TemporalSplit) -> dict[str, object]:
    """Record the draw dates and sample identities for a chronological split."""
    return {
        "protocol": EVALUATION_PROTOCOL,
        "train_fraction": split.train_fraction,
        "draw_count": split.draw_count,
        "train_draw_count": split.train_draw_count,
        "test_draw_count": split.test_draw_count,
        "train_sample_count": len(split.train.samples),
        "test_sample_count": len(split.test.samples),
        "train_fingerprint_sha256": split.train.fingerprint_sha256,
        "test_fingerprint_sha256": split.test.fingerprint_sha256,
        "cutoff_date": split.cutoff_date.isoformat(),
        "first_test_date": split.first_test_date.isoformat(),
    }


def _write_comparison_report(
    conn: sqlite3.Connection,
    market_run_id: int,
    logit_run_id: int,
    split: TemporalSplit,
    path: Path,
) -> None:
    """Write the split details and both models' scores to a CSV report."""
    summaries = conn.execute(
        """
        SELECT r.id AS run_id, r.model_version, COUNT(p.id) AS matches,
               AVG(p.correct) AS accuracy, AVG(p.log_loss) AS avg_log_loss,
               AVG(p.brier) AS avg_brier
        FROM backtest_runs r
        JOIN predictions p ON p.run_id = r.id
        WHERE r.id IN (?, ?)
        GROUP BY r.id
        ORDER BY r.id
        """,
        (market_run_id, logit_run_id),
    ).fetchall()
    details = conn.execute(
        """
        SELECT f.id AS fixture_id, d.provider_key AS draw_key, d.draw_date, f.position,
               market.actual_sign,
               market.p_home AS market_p_home, market.p_draw AS market_p_draw,
               market.p_away AS market_p_away,
               market.predicted_sign AS market_predicted_sign,
               logit.p_home AS logit_p_home, logit.p_draw AS logit_p_draw,
               logit.p_away AS logit_p_away,
               logit.predicted_sign AS logit_predicted_sign
        FROM predictions market
        JOIN predictions logit ON logit.fixture_id = market.fixture_id
        JOIN fixtures f ON f.id = market.fixture_id
        JOIN draws d ON d.id = f.draw_id
        WHERE market.run_id = ? AND logit.run_id = ?
        ORDER BY d.draw_date, f.position, f.id
        """,
        (market_run_id, logit_run_id),
    ).fetchall()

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
            writer.writerow(["evaluation_protocol", EVALUATION_PROTOCOL])
            writer.writerow(["train_fraction", split.train_fraction])
            writer.writerow(["train_draw_count", split.train_draw_count])
            writer.writerow(["test_draw_count", split.test_draw_count])
            writer.writerow(["train_sample_count", len(split.train.samples)])
            writer.writerow(["test_sample_count", len(split.test.samples)])
            writer.writerow(["cutoff_date", split.cutoff_date.isoformat()])
            writer.writerow(["first_test_date", split.first_test_date.isoformat()])
            writer.writerow(["train_fingerprint_sha256", split.train.fingerprint_sha256])
            writer.writerow(["test_fingerprint_sha256", split.test.fingerprint_sha256])
            writer.writerow([])
            writer.writerow(
                [
                    "run_id",
                    "model_version",
                    "matches",
                    "accuracy",
                    "avg_log_loss",
                    "avg_brier",
                ]
            )
            for row in summaries:
                writer.writerow(list(row))
            writer.writerow([])
            writer.writerow(details[0].keys() if details else [])
            for row in details:
                writer.writerow(list(row))
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def export_report(db: Database, run_id: int, path: Path) -> Path:
    """Export the predictions and scores for a stored backtest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with db.connect() as conn:
        summary = conn.execute(
            """
            SELECT COUNT(*) AS matches,
                   AVG(correct) AS accuracy,
                   AVG(log_loss) AS avg_log_loss,
                   AVG(brier) AS avg_brier
            FROM predictions WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        draws = conn.execute(
            """
            SELECT d.provider_key, d.draw_date,
                   COUNT(p.id) AS covered_matches,
                   SUM(p.correct) AS favorite_hits,
                   AVG(p.log_loss) AS avg_log_loss,
                   AVG(p.brier) AS avg_brier
            FROM draws d
            JOIN fixtures f ON f.draw_id = d.id AND f.position <= 14
            LEFT JOIN predictions p ON p.fixture_id = f.id AND p.run_id = ?
            GROUP BY d.id
            HAVING covered_matches > 0
            ORDER BY d.draw_date
            """,
            (run_id,),
        ).fetchall()
        details = conn.execute(
            """
            SELECT d.provider_key, d.draw_date, f.position, f.home_team, f.away_team,
                   p.p_home, p.p_draw, p.p_away, p.predicted_sign, p.actual_sign,
                   p.correct, p.log_loss, p.brier, o.odds_columns, o.odds_timing
            FROM predictions p
            JOIN fixtures f ON f.id = p.fixture_id
            JOIN draws d ON d.id = f.draw_id
            JOIN odds_events o ON o.id = p.odds_id
            WHERE p.run_id = ?
            ORDER BY d.draw_date, f.position
            """,
            (run_id,),
        ).fetchall()

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run_id", run_id])
        writer.writerow(["matches", summary["matches"]])
        writer.writerow(["accuracy", summary["accuracy"]])
        writer.writerow(["avg_log_loss", summary["avg_log_loss"]])
        writer.writerow(["avg_brier", summary["avg_brier"]])
        writer.writerow([])
        writer.writerow(
            [
                "draw_key",
                "draw_date",
                "covered_matches",
                "favorite_hits",
                "avg_log_loss",
                "avg_brier",
            ]
        )
        for row in draws:
            writer.writerow(list(row))
        writer.writerow([])
        writer.writerow(details[0].keys() if details else [])
        for row in details:
            writer.writerow(list(row))
    return path


def calculate_ticket_metrics(
    db: Database, run_id: int, k_values: tuple[int, ...] = (1, 5, 10, 20)
) -> list[dict[str, object]]:
    """Measure ticket hits at each requested portfolio size."""
    results: list[dict[str, object]] = []
    with db.connect() as conn:
        draw_rows = conn.execute(
            """
            SELECT d.id, d.provider_key, d.draw_date
            FROM draws d
            ORDER BY d.draw_date
            """
        ).fetchall()
        for draw in draw_rows:
            rows = conn.execute(
                """
                SELECT f.position, p.p_home, p.p_draw, p.p_away, p.actual_sign
                FROM fixtures f
                JOIN predictions p ON p.fixture_id = f.id AND p.run_id = ?
                WHERE f.draw_id = ? AND f.position <= 14
                ORDER BY f.position
                """,
                (run_id, draw["id"]),
            ).fetchall()
            if len(rows) != 14:
                continue
            probabilities = [(r["p_home"], r["p_draw"], r["p_away"]) for r in rows]
            actual = tuple(r["actual_sign"] for r in rows)
            for k in k_values:
                tickets = top_k_tickets(probabilities, k)
                results.append(
                    {
                        "draw_key": draw["provider_key"],
                        "draw_date": draw["draw_date"],
                        "k": k,
                        "best_hits": max(ticket.hits(actual) for ticket in tickets),
                    }
                )
    return results
