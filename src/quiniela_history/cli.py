"""Command-line entry points for historical data and forecast evaluation."""

from __future__ import annotations

import argparse
import math
from datetime import date
from pathlib import Path

from quiniela_history.backtest import (
    calculate_ticket_metrics,
    export_report,
    run_market_backtest,
    run_model_comparison,
)
from quiniela_history.coverage import export_coverage
from quiniela_history.db import Database
from quiniela_history.diversity_economics import (
    evaluate_diverse_market_portfolios,
    export_diversity_report,
)
from quiniela_history.economics import evaluate_single_market_favorite, export_economic_report
from quiniela_history.matching import match_fixtures, review_match
from quiniela_history.multiples_economics import (
    evaluate_uncertainty_multiples,
    export_multiples_report,
)
from quiniela_history.portfolio_economics import (
    evaluate_fixed_market_portfolios,
    export_portfolio_report,
)
from quiniela_history.providers.football_data import FootballDataIngestor
from quiniela_history.providers.quiniela_futbol import QuinielaFutbolIngestor
from quiniela_history.providers.quiniela_resultados import QuinielaResultadosIngestor
from quiniela_history.providers.selae import SelaeIngestor


def parse_date(value: str | None) -> date | None:
    """Parse an optional ISO calendar date."""
    return date.fromisoformat(value) if value else None


def positive_int(value: str) -> int:
    """Require a positive integer on the command line."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def fraction(value: str) -> float:
    """Require a finite training fraction strictly between zero and one."""
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from error
    if not math.isfinite(parsed) or not 0.0 < parsed < 1.0:
        raise argparse.ArgumentTypeError("must be a finite number between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Define the commands and options accepted by the research CLI."""
    parser = argparse.ArgumentParser(description="Historical La Quiniela research CLI")
    parser.add_argument("--db", type=Path, default=Path("data/quiniela.sqlite3"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db")

    selae = sub.add_parser("fetch-selae")
    selae.add_argument("--start-date")
    selae.add_argument("--end-date")
    selae.add_argument("--max-pages", type=int)
    selae.add_argument("--refresh", action="store_true")

    results = sub.add_parser("fetch-results")
    results.add_argument(
        "--provider",
        choices=("quinielafutbol", "quinielaresultados", "selae"),
        default="quinielafutbol",
    )
    results.add_argument("--dates-file", type=Path)
    results.add_argument("--start-date")
    results.add_argument("--end-date")
    results.add_argument("--limit", type=positive_int)
    results.add_argument("--refresh", action="store_true")
    results.add_argument("--continue-on-error", action="store_true")

    football = sub.add_parser("fetch-football-data")
    football.add_argument("--seasons", nargs="+", required=True, help="e.g. 2024-2025 2025-2026")
    football.add_argument("--divisions", nargs="+", default=["SP1", "SP2"])
    football.add_argument("--refresh", action="store_true")

    football_file = sub.add_parser("import-football-data")
    football_file.add_argument("path", type=Path)
    football_file.add_argument("--season", required=True)
    football_file.add_argument("--division", required=True)

    matching = sub.add_parser("match")
    matching.add_argument("--max-days", type=int, default=2)
    matching.add_argument("--fuzzy-threshold", type=float, default=0.84)

    review = sub.add_parser("review-match")
    review.add_argument("--fixture-id", type=positive_int, required=True)
    review.add_argument("--odds-id", type=positive_int, required=True)
    review.add_argument("--status", choices=("accepted", "rejected", "pending"), required=True)

    coverage = sub.add_parser("coverage")
    coverage.add_argument("--report", type=Path, default=Path("reports/coverage.csv"))

    backtest = sub.add_parser("backtest")
    backtest.add_argument("--allow-match-closing-proxy", action="store_true")
    backtest.add_argument("--report", type=Path, default=Path("reports/backtest.csv"))

    comparison = sub.add_parser("compare-models")
    comparison.add_argument("--train-fraction", type=fraction, default=0.7)
    comparison.add_argument("--allow-match-closing-proxy", action="store_true")
    comparison.add_argument("--report", type=Path, default=Path("reports/model-comparison.csv"))

    economics = sub.add_parser("economic-baseline")
    economics.add_argument("--allow-match-closing-proxy", action="store_true")
    economics.add_argument("--report", type=Path, default=Path("reports/economic-baseline.csv"))

    portfolios = sub.add_parser("portfolio-baseline")
    portfolios.add_argument("--allow-match-closing-proxy", action="store_true")
    portfolios.add_argument("--report", type=Path, default=Path("reports/portfolio-baseline.csv"))

    multiples = sub.add_parser("multiples-baseline")
    multiples.add_argument("--allow-match-closing-proxy", action="store_true")
    multiples.add_argument("--report", type=Path, default=Path("reports/multiples-baseline.csv"))

    diversity = sub.add_parser("diversity-baseline")
    diversity.add_argument("--allow-match-closing-proxy", action="store_true")
    diversity.add_argument("--report", type=Path, default=Path("reports/diversity-baseline.csv"))

    tickets = sub.add_parser("ticket-metrics")
    tickets.add_argument("--run-id", type=int, required=True)
    tickets.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 20])
    return parser


def main() -> None:
    """Dispatch the selected research command."""
    parser = build_parser()
    args = parser.parse_args()
    db = Database(args.db)
    if args.command not in {
        "economic-baseline",
        "portfolio-baseline",
        "multiples-baseline",
        "diversity-baseline",
    }:
        db.initialize()

    if args.command == "init-db":
        print(f"Initialized {args.db}")
    elif args.command == "fetch-selae":
        count = SelaeIngestor(db, args.raw_dir).ingest(
            start_date=parse_date(args.start_date),
            end_date=parse_date(args.end_date),
            max_pages=args.max_pages,
            refresh=args.refresh,
        )
        print(f"Ingested {count} SELAE draws")
    elif args.command == "fetch-results":
        if args.provider == "quinielafutbol":
            if args.dates_file is not None:
                parser.error("--dates-file is only valid for provider quinielaresultados")
            if args.continue_on_error:
                parser.error("--continue-on-error is only valid for provider quinielaresultados")
            count = QuinielaFutbolIngestor(db, args.raw_dir).ingest(
                start_date=parse_date(args.start_date),
                end_date=parse_date(args.end_date),
                limit=args.limit,
                refresh=args.refresh,
            )
        elif args.provider == "selae":
            if args.dates_file is not None:
                parser.error("--dates-file is only valid for provider quinielaresultados")
            if args.continue_on_error:
                parser.error("--continue-on-error is only valid for provider quinielaresultados")
            count = SelaeIngestor(db, args.raw_dir).ingest(
                start_date=parse_date(args.start_date),
                end_date=parse_date(args.end_date),
                limit=args.limit,
                refresh=args.refresh,
            )
        else:
            if args.dates_file is None:
                parser.error("--dates-file is required for provider quinielaresultados")
            ingest_result = QuinielaResultadosIngestor(db, args.raw_dir).ingest_manifest(
                args.dates_file,
                start_date=parse_date(args.start_date),
                end_date=parse_date(args.end_date),
                limit=args.limit,
                refresh=args.refresh,
                continue_on_error=args.continue_on_error,
            )
            count = ingest_result.ingested_count
            for failure in ingest_result.failures:
                print(
                    "Skipped "
                    f"{failure.source.season}/J{failure.source.jornada}/"
                    f"{failure.source.draw_date.isoformat()}: "
                    f"{failure.error_type}: {failure.message}"
                )
        print(f"Ingested {count} draws from provider {args.provider}")
    elif args.command == "fetch-football-data":
        count = FootballDataIngestor(db, args.raw_dir).ingest(
            args.seasons, args.divisions, refresh=args.refresh
        )
        print(f"Ingested {count} Football-Data matches with usable odds")
    elif args.command == "import-football-data":
        count = FootballDataIngestor(db, args.raw_dir).ingest_file(
            args.path, args.season, args.division
        )
        print(f"Imported {count} Football-Data matches with usable odds")
    elif args.command == "match":
        print(match_fixtures(db, args.max_days, args.fuzzy_threshold))
    elif args.command == "review-match":
        print(review_match(db, args.fixture_id, args.odds_id, args.status))
    elif args.command == "coverage":
        report = export_coverage(db, args.report)
        print(f"Coverage report: {report}")
    elif args.command == "backtest":
        run_id = run_market_backtest(db, args.allow_match_closing_proxy)
        export_report(db, run_id, args.report)
        print(f"Created backtest run {run_id}; report: {args.report}")
    elif args.command == "compare-models":
        result = run_model_comparison(
            db,
            train_fraction=args.train_fraction,
            allow_match_closing_proxy=args.allow_match_closing_proxy,
            report_path=args.report,
        )
        print(
            f"Created comparison runs {result.market_run_id} and {result.logit_run_id}; "
            f"report: {result.report_path}"
        )
    elif args.command == "economic-baseline":
        evaluation = evaluate_single_market_favorite(
            db,
            allow_match_closing_proxy=args.allow_match_closing_proxy,
        )
        report = export_economic_report(evaluation, args.report)
        print(
            f"Economic baseline: {evaluation.evaluated_draw_count} draws, "
            f"cost={evaluation.total_cost_cents} cents, "
            f"revenue={evaluation.total_revenue_cents} cents, "
            f"roi={evaluation.roi}; report: {report}"
        )
    elif args.command == "portfolio-baseline":
        portfolio_comparison = evaluate_fixed_market_portfolios(
            db,
            allow_match_closing_proxy=args.allow_match_closing_proxy,
        )
        report = export_portfolio_report(portfolio_comparison, args.report)
        summaries = "; ".join(
            f"K={evaluation.k}: cost={evaluation.total_cost_cents}, "
            f"revenue={evaluation.total_revenue_cents}, roi={evaluation.roi}"
            for evaluation in portfolio_comparison.evaluations
        )
        print(
            f"Portfolio baseline: {portfolio_comparison.evaluated_draw_count} draws; "
            f"{summaries}; report: {report}"
        )
    elif args.command == "multiples-baseline":
        multiples_comparison = evaluate_uncertainty_multiples(
            db,
            allow_match_closing_proxy=args.allow_match_closing_proxy,
        )
        report = export_multiples_report(multiples_comparison, args.report)
        summaries = "; ".join(
            f"{pair.config.label}/K={pair.config.column_count}: "
            f"system_roi={pair.system.roi}, top_k_roi={pair.top_k.roi}"
            for pair in multiples_comparison.pairs
        )
        print(
            f"Multiples baseline: {multiples_comparison.evaluated_draw_count} draws; "
            f"{summaries}; report: {report}"
        )
    elif args.command == "diversity-baseline":
        diversity_comparison = evaluate_diverse_market_portfolios(
            db,
            allow_match_closing_proxy=args.allow_match_closing_proxy,
        )
        report = export_diversity_report(diversity_comparison, args.report)
        summaries = "; ".join(
            f"K={budget.config.column_count}: diverse_roi={budget.diverse.roi}, "
            f"top_k_roi={budget.top_k.roi}, multiples_roi={budget.multiples.roi}"
            for budget in diversity_comparison.budgets
        )
        print(
            f"Diversity baseline: {diversity_comparison.evaluated_draw_count} draws; "
            f"{summaries}; report: {report}"
        )
    elif args.command == "ticket-metrics":
        for item in calculate_ticket_metrics(db, args.run_id, tuple(args.k)):
            print(item)


if __name__ == "__main__":
    main()
