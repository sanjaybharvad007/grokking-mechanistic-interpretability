"""SQLite store for runs and measurements.

Training artifacts (weights, histories) live on disk as files. This database
holds what analysis and reporting need to query: one row per run, and one row
per measured quantity, so that "grokking epoch by weight decay" or "all
measurements of experiment E5" is a SQL query rather than a directory walk.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    name        TEXT PRIMARY KEY,
    grp         TEXT NOT NULL,             -- which sweep the run belongs to: main, seeds, weight_decay, ...
    config      TEXT NOT NULL,             -- JSON
    summary     TEXT NOT NULL,             -- JSON
    path        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS measurements (
    experiment  TEXT NOT NULL,             -- e.g. "spectrum", "interventions"
    run         TEXT NOT NULL REFERENCES runs(name) ON DELETE CASCADE,
    key         TEXT NOT NULL,             -- e.g. "key_frequencies", "ablate_key/test_acc"
    value       REAL,                      -- scalar measurements
    detail      TEXT,                      -- JSON for anything that is not a scalar
    PRIMARY KEY (experiment, run, key)
);

CREATE INDEX IF NOT EXISTS measurements_key_idx ON measurements (experiment, key);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ runs
    def put_run(self, name: str, group: str, config: dict, summary: dict, path: str | Path) -> None:
        self.db.execute(
            "INSERT INTO runs (name, grp, config, summary, path) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (name) DO UPDATE SET grp = excluded.grp, config = excluded.config, "
            "summary = excluded.summary, path = excluded.path",
            (name, group, json.dumps(config), json.dumps(summary), str(path)))
        self.db.commit()

    def runs(self, group: str | None = None) -> list[dict]:
        sql = "SELECT name, grp, config, summary, path FROM runs"
        args: tuple = ()
        if group is not None:
            sql, args = sql + " WHERE grp = ?", (group,)
        rows = self.db.execute(sql + " ORDER BY name", args).fetchall()
        return [{"name": n, "group": g, "config": json.loads(c), "summary": json.loads(s), "path": p}
                for n, g, c, s, p in rows]

    def run(self, name: str) -> dict:
        found = [r for r in self.runs() if r["name"] == name]
        if not found:
            raise KeyError(f"no run named {name!r}")
        return found[0]

    # ------------------------------------------------------------------ measurements
    def put(self, experiment: str, run: str, key: str, value=None, detail=None) -> None:
        """Record one measurement. ``value`` is a number; ``detail`` is any JSON-serialisable object."""
        self.db.execute(
            "INSERT INTO measurements (experiment, run, key, value, detail) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (experiment, run, key) DO UPDATE SET value = excluded.value, detail = excluded.detail",
            (experiment, run, key, None if value is None else float(value), None if detail is None else json.dumps(detail)))
        self.db.commit()

    def put_many(self, experiment: str, run: str, values: dict) -> None:
        """Scalars go to ``value``; lists and dicts go to ``detail``."""
        for key, v in values.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.put(experiment, run, key, value=v)
            else:
                self.put(experiment, run, key, detail=v)

    def get(self, experiment: str, run: str, key: str):
        row = self.db.execute("SELECT value, detail FROM measurements WHERE experiment = ? AND run = ? AND key = ?",
                              (experiment, run, key)).fetchone()
        if row is None:
            raise KeyError(f"no measurement {experiment}/{run}/{key}")
        return row[0] if row[1] is None else json.loads(row[1])

    def experiment(self, experiment: str, run: str | None = None) -> dict:
        """All measurements of an experiment: ``{run: {key: value}}``, or ``{key: value}`` for one run."""
        rows = self.db.execute("SELECT run, key, value, detail FROM measurements WHERE experiment = ? ORDER BY run, key",
                               (experiment,)).fetchall()
        out: dict = {}
        for r, key, value, detail in rows:
            out.setdefault(r, {})[key] = value if detail is None else json.loads(detail)
        return out.get(run, {}) if run is not None else out

    def query(self, sql: str, args: tuple = ()) -> list[tuple]:
        """Read-only escape hatch for ad-hoc analysis."""
        if not sql.lstrip().lower().startswith("select"):
            raise ValueError("query() only runs SELECT statements")
        return self.db.execute(sql, args).fetchall()
