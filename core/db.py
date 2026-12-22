"""Real SQLite persistence layer for Fireline (stdlib sqlite3, WAL mode, ACID transactions).

Stores:
  - ember_runs: user-executed and clearly-tagged seed_demo Ember Spread Model runs
  - blackout_runs: metadata & validation metrics for executed THE BLACKOUT pipeline runs
  - audit_log: append-only log of mutating API operations & outcomes
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import config

DB_PATH = config.BASE_DIR / "data" / "fireline.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ember_runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('processing', 'completed', 'failed')),
    origin_tag TEXT NOT NULL CHECK(origin_tag IN ('user_run', 'seed_demo')),
    date TEXT NOT NULL,
    date_tag TEXT NOT NULL,
    wind_layer_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    hotspots_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    overlays_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ember_runs_created ON ember_runs(created_at DESC);

CREATE TABLE IF NOT EXISTS blackout_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    params_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    blind_rows INTEGER NOT NULL,
    cal01_rows INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS stage4_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_ids_json TEXT NOT NULL,
    holdout_metrics_json TEXT NOT NULL,
    redteam_gates_json TEXT NOT NULL,
    artifact_hashes_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage5_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    holdout_metrics_json TEXT NOT NULL,
    containment_summary_json TEXT NOT NULL,
    redteam_passed INTEGER NOT NULL,
    runtime_ms_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage6_7_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    policy TEXT NOT NULL,
    partial_observability INTEGER NOT NULL,
    start_step INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    units_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    action TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FirelineDB:
    """Thread-safe SQLite repository with explicit transactions and zero silent failures."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def health_check(self) -> dict:
        with self.connect() as conn:
            ember_count = conn.execute("SELECT COUNT(*) FROM ember_runs").fetchone()[0]
            seed_count = conn.execute(
                "SELECT COUNT(*) FROM ember_runs WHERE origin_tag='seed_demo'"
            ).fetchone()[0]
            user_count = conn.execute(
                "SELECT COUNT(*) FROM ember_runs WHERE origin_tag='user_run'"
            ).fetchone()[0]
            blackout_count = conn.execute("SELECT COUNT(*) FROM blackout_runs").fetchone()[0]
            stage4_count = conn.execute("SELECT COUNT(*) FROM stage4_runs").fetchone()[0]
            stage5_count = conn.execute("SELECT COUNT(*) FROM stage5_runs").fetchone()[0]
            stage6_7_count = conn.execute("SELECT COUNT(*) FROM stage6_7_runs").fetchone()[0]
            audit_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "db_ok": True,
            "ember_runs_total": int(ember_count),
            "ember_runs_seed_demo": int(seed_count),
            "ember_runs_user": int(user_count),
            "blackout_runs_total": int(blackout_count),
            "stage4_runs_total": int(stage4_count),
            "stage5_runs_total": int(stage5_count),
            "stage6_7_runs_total": int(stage6_7_count),
            "audit_events": int(audit_count),
        }

    def save_ember_run(self, record: dict, origin_tag: str = "user_run") -> dict:
        if origin_tag != "user_run":
            raise ValueError(f"Invalid origin_tag: {origin_tag} (only 'user_run' is permitted)")
        status = record.get("status", "completed")
        if status not in ("processing", "completed", "failed"):
            raise ValueError(f"Invalid status: {status}")

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO ember_runs (
                    id, name, status, origin_tag, date, date_tag,
                    wind_layer_name, created_at, hotspots_json, metrics_json, overlays_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    status=excluded.status,
                    origin_tag=excluded.origin_tag,
                    date=excluded.date,
                    date_tag=excluded.date_tag,
                    wind_layer_name=excluded.wind_layer_name,
                    hotspots_json=excluded.hotspots_json,
                    metrics_json=excluded.metrics_json,
                    overlays_json=excluded.overlays_json
                """,
                (
                    record["id"],
                    record["name"],
                    status,
                    origin_tag,
                    record.get("date", ""),
                    record.get("date_tag", ""),
                    record.get("wind_layer_name", "wind_vectors_60_meters_agl"),
                    record.get("created_at", _utc_now()),
                    json.dumps(record.get("hotspots", [])),
                    json.dumps(record.get("metrics", {})),
                    json.dumps(record.get("overlays", {})),
                ),
            )
        out = dict(record)
        out["origin_tag"] = origin_tag
        return out

    def list_ember_runs(self, limit: int = 50) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, status, origin_tag, date, date_tag,
                       wind_layer_name, created_at, hotspots_json, metrics_json
                FROM ember_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        out = []
        for row in rows:
            hotspots = json.loads(row["hotspots_json"])
            out.append({
                "id": row["id"],
                "name": row["name"],
                "status": row["status"],
                "origin_tag": row["origin_tag"],
                "date": row["date"],
                "date_tag": row["date_tag"],
                "wind_layer_name": row["wind_layer_name"],
                "created_at": row["created_at"],
                "hotspot_count": len(hotspots),
                "metrics": json.loads(row["metrics_json"]),
            })
        return out

    def get_ember_run(self, run_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM ember_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "status": row["status"],
            "origin_tag": row["origin_tag"],
            "date": row["date"],
            "date_tag": row["date_tag"],
            "wind_layer_name": row["wind_layer_name"],
            "created_at": row["created_at"],
            "hotspots": json.loads(row["hotspots_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "overlays": json.loads(row["overlays_json"]),
        }

    def delete_ember_run(self, run_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM ember_runs WHERE id = ?", (run_id,))
            return cur.rowcount > 0

    def purge_seed_demo_runs(self) -> int:
        """Removes any legacy demo/seed rows so production tables never mix seed data with real runs."""
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM ember_runs WHERE origin_tag != 'user_run' OR id LIKE 'seed_%'"
            )
            return int(cur.rowcount)

    def count_ember_runs(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM ember_runs").fetchone()[0])

    def log_audit(self, action: str, endpoint: str, status: str, detail: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (timestamp, action, endpoint, status, detail) VALUES (?, ?, ?, ?, ?)",
                (_utc_now(), action, endpoint, status, detail[:500]),
            )

    def list_audit_log(self, limit: int = 50) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, timestamp, action, endpoint, status, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_blackout_run(
        self, run_id: str, params: dict, metrics: dict, blind_rows: int, cal01_rows: int
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO blackout_runs (run_id, created_at, params_json, metrics_json, blind_rows, cal01_rows)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    params_json=excluded.params_json,
                    metrics_json=excluded.metrics_json,
                    blind_rows=excluded.blind_rows,
                    cal01_rows=excluded.cal01_rows
                """,
                (run_id, _utc_now(), json.dumps(params), json.dumps(metrics), int(blind_rows), int(cal01_rows)),
            )

    def list_blackout_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, params_json, metrics_json, blind_rows, cal01_rows FROM blackout_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "params": json.loads(r["params_json"]),
                "metrics": json.loads(r["metrics_json"]),
                "blind_rows": int(r["blind_rows"]),
                "cal01_rows": int(r["cal01_rows"]),
            }
            for r in rows
        ]

    def record_stage4_run(
        self,
        run_id: str,
        model_ids: dict,
        holdout_metrics: dict,
        redteam_gates: dict,
        artifact_hashes: dict,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO stage4_runs (run_id, created_at, model_ids_json, holdout_metrics_json, redteam_gates_json, artifact_hashes_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    model_ids_json=excluded.model_ids_json,
                    holdout_metrics_json=excluded.holdout_metrics_json,
                    redteam_gates_json=excluded.redteam_gates_json,
                    artifact_hashes_json=excluded.artifact_hashes_json
                """,
                (
                    run_id,
                    _utc_now(),
                    json.dumps(model_ids),
                    json.dumps(holdout_metrics),
                    json.dumps(redteam_gates),
                    json.dumps(artifact_hashes),
                ),
            )

    def list_stage4_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, model_ids_json, holdout_metrics_json, redteam_gates_json, artifact_hashes_json FROM stage4_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "model_ids": json.loads(r["model_ids_json"]),
                "holdout_metrics": json.loads(r["holdout_metrics_json"]),
                "redteam_gates": json.loads(r["redteam_gates_json"]),
                "artifact_hashes": json.loads(r["artifact_hashes_json"]),
            }
            for r in rows
        ]

    def record_stage5_run(
        self,
        run_id: str,
        cfg: dict,
        holdout_metrics: dict,
        containment_summary: dict,
        redteam_passed: bool,
        runtime_ms: dict,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO stage5_runs (run_id, created_at, config_json, holdout_metrics_json, containment_summary_json, redteam_passed, runtime_ms_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    config_json=excluded.config_json,
                    holdout_metrics_json=excluded.holdout_metrics_json,
                    containment_summary_json=excluded.containment_summary_json,
                    redteam_passed=excluded.redteam_passed,
                    runtime_ms_json=excluded.runtime_ms_json
                """,
                (
                    run_id,
                    _utc_now(),
                    json.dumps(cfg),
                    json.dumps(holdout_metrics),
                    json.dumps(containment_summary),
                    1 if redteam_passed else 0,
                    json.dumps(runtime_ms),
                ),
            )

    def list_stage5_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, config_json, holdout_metrics_json, containment_summary_json, redteam_passed, runtime_ms_json FROM stage5_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "config": json.loads(r["config_json"]),
                "holdout_metrics": json.loads(r["holdout_metrics_json"]),
                "containment_summary": json.loads(r["containment_summary_json"]),
                "redteam_passed": bool(r["redteam_passed"]),
                "runtime_ms": json.loads(r["runtime_ms_json"]),
            }
            for r in rows
        ]

    def record_stage6_7_run(
        self,
        run_id: str,
        scenario_id: str,
        policy: str,
        partial_observability: bool,
        start_step: int,
        metrics: dict,
        units: list[dict],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO stage6_7_runs (run_id, created_at, scenario_id, policy, partial_observability, start_step, metrics_json, units_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    scenario_id=excluded.scenario_id,
                    policy=excluded.policy,
                    partial_observability=excluded.partial_observability,
                    start_step=excluded.start_step,
                    metrics_json=excluded.metrics_json,
                    units_json=excluded.units_json
                """,
                (
                    run_id,
                    _utc_now(),
                    scenario_id,
                    policy,
                    1 if partial_observability else 0,
                    int(start_step),
                    json.dumps(metrics),
                    json.dumps(units),
                ),
            )

    def list_stage6_7_runs(self, limit: int = 20) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, scenario_id, policy, partial_observability, start_step, metrics_json, units_json FROM stage6_7_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "scenario_id": r["scenario_id"],
                "policy": r["policy"],
                "partial_observability": bool(r["partial_observability"]),
                "start_step": int(r["start_step"]),
                "metrics": json.loads(r["metrics_json"]),
                "units": json.loads(r["units_json"]),
            }
            for r in rows
        ]

    def migrate_legacy_ember_json(self, json_path: Path) -> int:
        """One-time safe import of genuine user runs from legacy ember_runs.json (skips seed_demo rows)."""
        if not json_path.exists() or self.count_ember_runs() > 0:
            return 0
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return 0
        migrated = 0
        for rec in raw:
            if not isinstance(rec, dict) or "id" not in rec:
                continue
            if str(rec["id"]).startswith("seed_") or rec.get("origin_tag") == "seed_demo":
                continue
            self.save_ember_run(rec, origin_tag="user_run")
            migrated += 1
        return migrated
