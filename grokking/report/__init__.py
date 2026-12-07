"""Turn the results store into figures, tables and explorer data."""
from __future__ import annotations

from pathlib import Path

from grokking.report.explorer import write_explorer_data
from grokking.report.figures import FIGURES
from grokking.report.tables import write_tables
from grokking.store import Store


def build_report(store: Store, runs_dir: Path, results: Path, quiet: bool = False) -> list[str]:
    results = Path(results)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    written = [figure(store, Path(runs_dir), results / "figures") for figure in FIGURES]
    write_tables(store, results)
    write_explorer_data(store, Path(runs_dir), results)
    if not quiet:
        print(f"wrote {len(written)} figures, tables.md, summary.json and explorer_data.json to {results}")
    return written
