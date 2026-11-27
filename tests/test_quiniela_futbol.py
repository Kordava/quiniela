"""QuinielaFutbol draw discovery, parsing, validation and ingestion tests."""

import hashlib
import sqlite3
from dataclasses import replace
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from bs4 import BeautifulSoup

from quiniela_history.cli import build_parser
from quiniela_history.db import Database
from quiniela_history.http import HttpClient
from quiniela_history.models import PaidPrizeCategory
from quiniela_history.providers.quiniela_futbol import (
    SITEMAP_URL,
    QuinielaFutbolIngestor,
    parse_detail,
    parse_settlement,
    parse_sitemap,
)
from quiniela_history.providers.results import (
    persist_draw,
    pleno_category,
    validate_parsed_draw,
    validate_parsed_settlement,
)

DETAIL_URL = (
    "https://www.quinielafutbol.info/resultados/jornada-quiniela-domingo-2-de-agosto-de-2026.html"
)


def fixture_text(name: str) -> str:
    """Read a named provider fixture as UTF-8 text."""
    return (Path("tests/fixtures") / name).read_text(encoding="utf-8")


def test_parse_detail_uses_semantic_fields_and_explicit_provenance() -> None:
    """Check fixture fields and trace the draw back to its source."""
    parsed = parse_detail(fixture_text("quiniela_futbol_detail.html"), DETAIL_URL)

    assert parsed.draw.provider == "quinielafutbol"
    assert parsed.draw.provider_key.startswith("quinielafutbol:2026-08-02:")
    assert parsed.draw.source_url == DETAIL_URL
    assert [fixture.position for fixture in parsed.fixtures] == list(range(1, 16))
    assert parsed.fixtures[0].home_team == "VPS"
    assert parsed.fixtures[7].sign == "X"
    assert parsed.fixtures[14].away_team == "Örgryte"
    assert parsed.fixtures[14].sign is None
    assert (parsed.fixtures[14].pleno_home, parsed.fixtures[14].pleno_away) == ("0", "M")


def test_parse_settlement_normalizes_real_paid_and_unpaid_categories() -> None:
    """Distinguish paid and unpaid categories in a recorded settlement."""
    settlement = parse_settlement(fixture_text("quiniela_futbol_settlement_2025-10-22.html"))
    categories = {prize.category: prize for prize in settlement.categories}

    assert settlement.accepted_bets == 1_537_655
    assert settlement.reported_revenue_cents == 115_324_125
    assert settlement.reported_prize_total_cents == 63_428_269
    assert settlement.totals_status == "verified"
    assert tuple(categories) == ("p15", "14", "13", "12", "11", "10")
    assert (categories["p15"].state, categories["p15"].winner_count) == ("paid", 67)
    assert categories["p15"].unit_payout_cents == 129_094
    assert (categories["11"].state, categories["11"].winner_count) == ("unpaid", 243_286)
    assert categories["11"].unit_payout_cents == 0


def test_parse_settlement_normalizes_real_old_labels_rollover_and_no_winners() -> None:
    """Recognize legacy prize labels, rollovers and categories with no winners."""
    settlement = parse_settlement(fixture_text("quiniela_futbol_settlement_2025-08-17.html"))
    categories = {prize.category: prize for prize in settlement.categories}

    assert settlement.totals_status == "verified"
    assert categories["p15"].state == "rollover"
    assert categories["p15"].winner_count == 0
    assert categories["p15"].unit_payout_cents is None
    assert categories["14"].state == "no_winners"
    assert categories["14"].unit_payout_cents == 0
    assert categories["13"].unit_payout_cents == 792_099


def test_parse_settlement_keeps_provider_pending_state_explicit() -> None:
    """Preserve pending prize categories during parsing."""
    settlement = parse_settlement(
        fixture_text("quiniela_futbol_settlement_2025-10-19-pending.html")
    )
    categories = {prize.category: prize for prize in settlement.categories}

    assert settlement.totals_status == "verified"
    assert categories["p15"].state == "pending"
    assert categories["p15"].winner_count is None
    assert categories["14"].state == "pending"


def test_parse_settlement_marks_conflicting_and_missing_totals() -> None:
    """Distinguish conflicting settlement totals from missing ones."""
    html = fixture_text("quiniela_futbol_detail.html")
    conflict = parse_settlement(html.replace("750,00 €</p>", "412,50 €</p>", 1))
    missing = parse_settlement(html.replace("1.000</p>", "</p>", 1))

    assert conflict.totals_status == "conflict"
    assert conflict.reported_revenue_cents == 41_250
    assert missing.totals_status == "missing"
    assert missing.accepted_bets is None
    assert missing.reported_revenue_cents == 75_000


def test_parse_settlement_rejects_unknown_duplicate_missing_and_malformed_values() -> None:
    """Reject settlement data with ambiguous categories or malformed values."""
    html = fixture_text("quiniela_futbol_settlement_2025-10-22.html")

    with pytest.raises(ValueError, match="Unsupported QuinielaFutbol prize category"):
        parse_settlement(html.replace("Elige 8", "Super 8", 1))
    with pytest.raises(ValueError, match="Duplicate QuinielaFutbol prize category: 14"):
        parse_settlement(html.replace("13 Aciertos", "14 Aciertos", 1))

    soup = BeautifulSoup(html, "html.parser")
    soup.select("table.tabla-escrutinio tbody > tr")[-2].decompose()
    with pytest.raises(ValueError, match="prize table is missing categories: 10"):
        parse_settlement(str(soup))

    with pytest.raises(ValueError, match="Invalid Spanish euro amount"):
        parse_settlement(html.replace("1.290,94 €", "1.290,9 €", 1))


def test_settlement_validation_rejects_inconsistent_domain_values() -> None:
    """Reject prize records with contradictory states or amounts."""
    settlement = parse_settlement(fixture_text("quiniela_futbol_settlement_2025-10-22.html"))
    invalid_categories = (
        PaidPrizeCategory("p15", -1, 100),
        *settlement.categories[1:],
    )

    with pytest.raises(ValueError, match="Paid category p15 requires positive values"):
        validate_parsed_settlement(replace(settlement, categories=invalid_categories))
    with pytest.raises(ValueError, match="totals status does not match"):
        validate_parsed_settlement(replace(settlement, totals_status="conflict"))


def test_parse_detail_rejects_a_displayed_sign_that_disagrees_with_score() -> None:
    """Reject a reported result that conflicts with the final score."""
    html = fixture_text("quiniela_futbol_detail.html").replace(
        '<div class="signo-resultado">2</div>',
        '<div class="signo-resultado">X</div>',
        1,
    )

    with pytest.raises(ValueError, match="Displayed sign does not match score at position 1"):
        parse_detail(html, DETAIL_URL)


def test_adjudicated_sign_without_score_persists_null_goals(tmp_path: Path) -> None:
    """Preserve an adjudicated result with unknown goal counts in storage."""
    soup = BeautifulSoup(fixture_text("quiniela_futbol_detail.html"), "html.parser")
    first_row = soup.select("table.quiniela-table tbody > tr")[0]
    first_row.select_one(".resultado-partido").string = "-"
    first_row.select_one(".signo-resultado").string = "1"
    html = str(soup)
    parsed = parse_detail(html, DETAIL_URL)
    raw_path = tmp_path / "adjudicated.html"
    raw_path.write_text(html, encoding="utf-8")
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()

    persist_draw(db, parsed, raw_path, hashlib.sha256(raw_path.read_bytes()).hexdigest())

    assert parsed.fixtures[0].home_goals is None
    assert parsed.fixtures[0].away_goals is None
    assert parsed.fixtures[0].sign == "1"
    with db.connect() as conn:
        stored = conn.execute(
            "SELECT home_goals, away_goals, result_1x2 FROM fixtures WHERE position = 1"
        ).fetchone()
        columns = {row[1]: row[3] for row in conn.execute("PRAGMA table_info(fixtures)")}
    assert tuple(stored) == (None, None, "1")
    assert columns["home_goals"] == 0
    assert columns["away_goals"] == 0


def test_pleno_ordinary_sign_falls_back_to_categories_from_exact_score() -> None:
    """Derive Pleno al 15 goal categories from an available exact score."""
    soup = BeautifulSoup(fixture_text("quiniela_futbol_detail.html"), "html.parser")
    pleno_row = soup.select("table.quiniela-table tbody > tr")[-1]
    pleno_row.select_one(".resultado-partido").string = "2-1"
    pleno_row.select_one(".signo-resultado").string = "1"

    parsed = parse_detail(str(soup), DETAIL_URL)

    assert parsed.fixtures[-1].sign is None
    assert (parsed.fixtures[-1].pleno_home, parsed.fixtures[-1].pleno_away) == ("2", "1")


def test_pleno_ordinary_sign_must_agree_with_exact_score() -> None:
    """Reject a Pleno al 15 result that contradicts the exact score."""
    soup = BeautifulSoup(fixture_text("quiniela_futbol_detail.html"), "html.parser")
    pleno_row = soup.select("table.quiniela-table tbody > tr")[-1]
    pleno_row.select_one(".resultado-partido").string = "2-1"
    pleno_row.select_one(".signo-resultado").string = "X"

    with pytest.raises(ValueError, match="Invalid Pleno al 15 result"):
        parse_detail(str(soup), DETAIL_URL)


def test_validation_rejects_partial_score_and_incomplete_category_only_pleno() -> None:
    """Reject partial scores and incomplete Pleno al 15 category pairs."""
    parsed = parse_detail(fixture_text("quiniela_futbol_detail.html"), DETAIL_URL)
    partial_score = replace(parsed.fixtures[0], home_goals=None)
    category_only_pleno = replace(
        parsed.fixtures[-1], home_goals=None, away_goals=None, pleno_home="M", pleno_away="0"
    )
    incomplete_pleno = replace(category_only_pleno, pleno_away=None)

    with pytest.raises(ValueError, match="Fixture 1 has a partial score"):
        validate_parsed_draw(replace(parsed, fixtures=[partial_score, *parsed.fixtures[1:]]))
    validate_parsed_draw(replace(parsed, fixtures=[*parsed.fixtures[:-1], category_only_pleno]))
    with pytest.raises(ValueError, match="numeric score or both categories"):
        validate_parsed_draw(replace(parsed, fixtures=[*parsed.fixtures[:-1], incomplete_pleno]))


def test_parse_sitemap_filters_host_path_duplicates_and_orders_newest_first() -> None:
    """Keep unique supported draw URLs in reverse chronological order."""
    urls = parse_sitemap(fixture_text("quiniela_futbol_sitemap.xml"))

    assert urls == [
        DETAIL_URL,
        (
            "https://www.quinielafutbol.info/"
            "resultados/jornada-quiniela-domingo-26-de-julio-de-2026.html"
        ),
    ]


def test_parse_sitemap_rejects_a_document_without_supported_details() -> None:
    """Reject sitemaps containing no supported draw pages."""
    with pytest.raises(ValueError, match="contains no supported detail URLs"):
        parse_sitemap("<urlset><url><loc>https://evil.example/draw</loc></url></urlset>")


def test_fetch_results_defaults_to_the_automatic_provider() -> None:
    """Check the default provider for automatic draw discovery."""
    args = build_parser().parse_args(["fetch-results", "--limit", "3"])

    assert args.provider == "quinielafutbol"
    assert args.limit == 3


@pytest.mark.parametrize(("goals", "expected"), [(0, "0"), (1, "1"), (2, "2"), (3, "M"), (8, "M")])
def test_pleno_category(goals: int, expected: str) -> None:
    """Map exact goal counts to the official Pleno al 15 categories."""
    assert pleno_category(goals) == expected


def test_ingest_is_idempotent_and_reuses_cached_detail(tmp_path: Path) -> None:
    """Import cached draw details twice and check the stored result."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    sitemap = fixture_text("quiniela_futbol_sitemap.xml").replace(
        "  <url><loc>https://www.quinielafutbol.info/resultados/"
        "jornada-quiniela-domingo-26-de-julio-de-2026.html</loc></url>\n",
        "",
    )
    detail = fixture_text("quiniela_futbol_detail.html").replace("\n", "\r\n")
    http = create_autospec(HttpClient, instance=True)
    http.get_text.side_effect = lambda url: sitemap if url == SITEMAP_URL else detail
    ingestor = QuinielaFutbolIngestor(db, tmp_path / "raw", http=http)

    assert ingestor.ingest(limit=1) == 1
    with db.connect() as conn:
        first_raw_sha256 = conn.execute("SELECT raw_sha256 FROM draws").fetchone()[0]

    assert ingestor.ingest(limit=1) == 1

    with db.connect() as conn:
        draw = conn.execute("SELECT * FROM draws").fetchone()
        fixture_count = conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0]
        settlement = conn.execute("SELECT * FROM draw_settlements").fetchone()
        prizes = conn.execute(
            "SELECT category, state FROM draw_prize_categories ORDER BY category"
        ).fetchall()
    assert draw["provider"] == "quinielafutbol"
    assert draw["source_url"] == DETAIL_URL
    assert draw["raw_sha256"] == first_raw_sha256
    assert draw["raw_sha256"] == hashlib.sha256(Path(draw["raw_path"]).read_bytes()).hexdigest()
    assert fixture_count == 15
    assert settlement["totals_status"] == "verified"
    assert settlement["accepted_bets"] == 1_000
    assert len(prizes) == 6
    assert (prizes[0]["category"], prizes[0]["state"]) == ("10", "unpaid")
    assert http.get_text.call_args_list[0].args == (SITEMAP_URL,)
    assert http.get_text.call_args_list[1].args == (DETAIL_URL,)
    assert http.get_text.call_args_list[2].args == (SITEMAP_URL,)


def test_settlement_refresh_atomically_replaces_all_categories(tmp_path: Path) -> None:
    """Replace all prize categories together when refreshing a settlement."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    parsed = parse_detail(fixture_text("quiniela_futbol_detail.html"), DETAIL_URL)
    pending = parse_settlement(fixture_text("quiniela_futbol_settlement_2025-10-19-pending.html"))
    final = parse_settlement(fixture_text("quiniela_futbol_settlement_2025-08-17.html"))
    raw_path = tmp_path / "detail.html"
    raw_path.write_text(fixture_text("quiniela_futbol_detail.html"), encoding="utf-8")
    raw_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    persist_draw(db, parsed, raw_path, raw_sha256, settlement=pending)
    persist_draw(db, parsed, raw_path, raw_sha256, settlement=final)

    with db.connect() as conn:
        settlement = conn.execute("SELECT * FROM draw_settlements").fetchone()
        categories = conn.execute(
            "SELECT category, state FROM draw_prize_categories ORDER BY category"
        ).fetchall()
    assert settlement["accepted_bets"] == 3_097_988
    assert len(categories) == 6
    assert {row["category"]: row["state"] for row in categories} == {
        "p15": "rollover",
        "14": "no_winners",
        "13": "paid",
        "12": "paid",
        "11": "paid",
        "10": "paid",
    }


def test_settlement_persistence_rolls_back_the_entire_draw_on_failure(tmp_path: Path) -> None:
    """Roll back draw and prize changes together when persistence fails."""
    db = Database(tmp_path / "test.sqlite3")
    db.initialize()
    with db.connect() as conn:
        conn.execute(
            """
            CREATE TRIGGER reject_ten_hit_prize
            BEFORE INSERT ON draw_prize_categories
            WHEN NEW.category = '10'
            BEGIN
                SELECT RAISE(ABORT, 'test category failure');
            END
            """
        )
    parsed = parse_detail(fixture_text("quiniela_futbol_detail.html"), DETAIL_URL)
    settlement = parse_settlement(fixture_text("quiniela_futbol_detail.html"))
    raw_path = tmp_path / "detail.html"
    raw_path.write_text(fixture_text("quiniela_futbol_detail.html"), encoding="utf-8")

    with pytest.raises(sqlite3.IntegrityError, match="test category failure"):
        persist_draw(
            db,
            parsed,
            raw_path,
            hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            settlement=settlement,
        )

    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM draws").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM draw_settlements").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM draw_prize_categories").fetchone()[0] == 0
