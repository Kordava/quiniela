# Quiniela

Quiniela is a Python toolkit for studying Spain's La Quiniela football pools. It links historical draw results to bookmaker odds and compares two ways to predict a match: picking the market favorite or fitting a logistic regression to earlier results. The three outcomes are a home win (1), a draw (X) and an away win (2).

## Install

Use Python 3.12 or later with venv and pip. On Debian or Ubuntu, the matching Python venv package supplies pip for new environments. Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Import your first matches

The repository includes a two-match Football-Data sample. Import it into a local SQLite database to try the CLI offline:

```bash
quiniela-history --db data/demo.sqlite3 import-football-data \
  tests/fixtures/football_data.csv --season 2025-2026 --division SP1
```

Expected output:

```text
Imported 2 Football-Data matches with usable odds
```

The first row contains home, draw and away closing prices of 2.60, 3.20 and 2.55. The away team is the market favorite because it has the shortest price. The sample import gives you odds and final scores. A draw-level backtest also needs the corresponding La Quiniela fixtures.

## Backtest historical draws

1. Load draws with `fetch-results --provider quinielaresultados --dates-file PATH`. The [2023–24 manifest](data/manifests/quiniela-2023-2024.csv) and [2024–25 manifest](data/manifests/quiniela-2024-2025.csv) list the historical pages to fetch. Use `fetch-football-data` to load odds for the same seasons.
2. Run `match` to link fixtures to odds. Exact team matches with agreeing results are accepted automatically. Inspect unresolved fixtures with `coverage` and record a decision with `review-match`.
3. Run `backtest` to score the market favorite, or `compare-models` to compare it with the logistic model on the same held-out fixtures. By default, the comparison trains on the earliest 70% of draw dates and evaluates on the remaining dates. SQLite stores the runs, and the CLI writes a CSV report.

Both evaluation commands require `--allow-match-closing-proxy`. Closing prices are recorded for individual matches and may include information that became available after the pool's submission deadline. Interpret the scores and payout reports with that timing in mind.

To inspect the available commands and model comparison options:

```bash
quiniela-history --help
quiniela-history compare-models --help
```

## Tests

The suite uses bundled provider samples and temporary SQLite databases. Run it offline from the repository root:

```bash
python -m pytest -q
```
