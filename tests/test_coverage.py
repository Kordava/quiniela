"""Coverage reports for databases with no historical draws."""

from pathlib import Path

from quiniela_history.coverage import export_coverage
from quiniela_history.db import Database


def test_empty_coverage_report(tmp_path: Path) -> None:
    """Check the report sections produced for an empty database."""
    db = Database(tmp_path / "empty.sqlite3")
    db.initialize()
    report = export_coverage(db, tmp_path / "coverage.csv")
    assert "DRAW COVERAGE" in report.read_text()
