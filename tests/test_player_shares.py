"""SELAE player-share parsing, validation and snapshot persistence."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from quiniela_history.db import Database
from quiniela_history.models import ParsedPlayerShareSnapshot
from quiniela_history.providers.player_shares import (
    parse_player_share_document,
    persist_player_share_snapshot,
)

FIXTURE_PATH = Path("tests/fixtures/selae_player_shares_2017-05-14.txt")
SOURCE_URL = (
    "https://www.loteriasyapuestas.es/f/loterias/documentos/Quiniela/"
    "Estad%C3%ADsticas%20de%20pron%C3%B3sticos/Pronos_54_16-17_1X2_S.pdf"
)


def _parse_fixture() -> ParsedPlayerShareSnapshot:
    """Load the bundled SELAE player-share document as a parsed snapshot."""
    return parse_player_share_document(FIXTURE_PATH.read_text(encoding="utf-8"), SOURCE_URL)


def test_parse_official_player_share_document() -> None:
    """Check the draw identity, team names and reported betting shares."""
    parsed = _parse_fixture()

    assert parsed.snapshot.provider_key == "selae:player-shares:16-17:54:2017-05-13"
    assert parsed.snapshot.draw_date.isoformat() == "2017-05-14"
    assert parsed.snapshot.cutoff_date.isoformat() == "2017-05-13"
    assert len(parsed.positions) == 14
    assert parsed.positions[0].home_team == "ESPANYOL"
    assert (parsed.positions[0].share_1_bp, parsed.positions[0].share_x_bp) == (5300, 2600)
    assert parsed.positions[-1].away_team == "R. OVIEDO"
    assert parsed.positions[-1].share_2_bp == 3400


def test_parse_supports_decimal_percentages_with_rounding_tolerance() -> None:
    """Accept fractional percentages within the permitted rounding tolerance."""
    text = FIXTURE_PATH.read_text(encoding="utf-8").replace(
        "ESPANYOL-VALENCIA.................................. 1 53 26 21",
        "ESPANYOL-VALENCIA.................................. 1 53,3 25,9 20,7",
    )

    parsed = parse_player_share_document(text, SOURCE_URL)

    assert (
        parsed.positions[0].share_1_bp,
        parsed.positions[0].share_x_bp,
        parsed.positions[0].share_2_bp,
    ) == (5330, 2590, 2070)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("JORNADA 54ª", "JORNADA", "jornada"),
        (
            "ESPANYOL-VALENCIA.................................. 1 53 26 21\n",
            "",
            "exactly 14 positions",
        ),
        (
            "ESPANYOL-VALENCIA.................................. 1 53 26 21",
            "ESPANYOL-VALENCIA.................................. 1 53 26 20",
            "does not total 100%",
        ),
    ],
)
def test_parse_rejects_incomplete_or_invalid_documents(old: str, new: str, message: str) -> None:
    """Reject malformed or incomplete source documents."""
    text = FIXTURE_PATH.read_text(encoding="utf-8").replace(old, new)

    with pytest.raises(ValueError, match=message):
        parse_player_share_document(text, SOURCE_URL)


def test_persist_player_share_snapshot_is_idempotent(tmp_path: Path) -> None:
    """Import the same snapshot twice and check its stored position count."""
    db = Database(tmp_path / "shares.sqlite3")
    db.initialize()
    parsed = _parse_fixture()
    raw_sha256 = hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()

    persist_player_share_snapshot(db, parsed, FIXTURE_PATH, raw_sha256)
    first = parsed.positions[0]
    updated = replace(
        parsed,
        positions=(
            replace(first, share_1_bp=5200, share_x_bp=2700),
            *parsed.positions[1:],
        ),
    )
    persist_player_share_snapshot(db, updated, FIXTURE_PATH, raw_sha256)

    with db.connect_readonly() as conn:
        snapshots = conn.execute("SELECT COUNT(*) FROM player_share_snapshots").fetchone()[0]
        positions = conn.execute("SELECT COUNT(*) FROM player_share_positions").fetchone()[0]
        stored = conn.execute(
            """
            SELECT p.share_1_bp, p.share_x_bp, p.share_2_bp, p.home_team_norm
            FROM player_share_positions p
            JOIN player_share_snapshots s ON s.id = p.snapshot_id
            WHERE s.provider_key = ? AND p.position = 1
            """,
            (parsed.snapshot.provider_key,),
        ).fetchone()

    assert snapshots == 1
    assert positions == 14
    assert stored is not None
    assert tuple(stored) == (5200, 2700, 2100, "espanyol")


def test_invalid_snapshot_does_not_leave_partial_state(tmp_path: Path) -> None:
    """Reject an invalid snapshot without leaving partially stored positions."""
    db = Database(tmp_path / "shares.sqlite3")
    db.initialize()
    parsed = _parse_fixture()
    incomplete = replace(parsed, positions=parsed.positions[:-1])

    with pytest.raises(ValueError, match="exactly 14 positions"):
        persist_player_share_snapshot(db, incomplete, FIXTURE_PATH, "0" * 64)

    with db.connect_readonly() as conn:
        assert conn.execute("SELECT COUNT(*) FROM player_share_snapshots").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM player_share_positions").fetchone()[0] == 0


def test_persist_rejects_noncanonical_snapshot_identity(tmp_path: Path) -> None:
    """Reject a snapshot whose recorded identity disagrees with its source."""
    db = Database(tmp_path / "shares.sqlite3")
    db.initialize()
    parsed = _parse_fixture()
    invalid = replace(
        parsed,
        snapshot=replace(parsed.snapshot, provider_key="selae:player-shares:other"),
    )

    with pytest.raises(ValueError, match="does not match snapshot identity"):
        persist_player_share_snapshot(db, invalid, FIXTURE_PATH, "0" * 64)
