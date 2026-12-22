import asyncio
import hmac
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from api.benchmark import run_benchmark
from core.agents import MultiAgentCoordinator
from core.blackout_pipeline import (
    BLACKOUT_CAL_PRED_PATH,
    BLACKOUT_CONTAIN_PATH,
    BLACKOUT_DASH_CACHE,
    BLACKOUT_PRED_PATH,
    BLACKOUT_REPORT_PATH,
    reconstruct_causal_wind,
)
from containment.mas_engine import Stage6MultiAgentSystem, load_official_resources
from containment.optimiser import OBJECTIVE_WEIGHT_PROFILES, run_stage7_policy
from simulation.blackout_stage8 import STAGE8_BLIND_CSV, STAGE8_CAL_CSV
from core.db import FirelineDB
from core.perception import PerceptionGrid
from core.preprocess import load_processed_world
from core.sim import (
    FireSimulator,
    compute_terrain_wind_field,
    generate_viirs_hotspots,
    run_ember_analysis,
)
from core.train_models import predict_grid_risk, train_and_evaluate
from predictive.engine import PREDICTIVE_MODEL_DIR, TARGETS, target_artifact_path
from predictive.integration import Stage4RuntimeService, load_stage4_reports_summary
from predictive.transition_model import TRANSITION_MODEL_PATH
from simulation.hybrid_engine import SIMULATION_MODES, STAGE5_CONFIG_PATH, Stage5SimulationEngine

app = FastAPI(title="Fireline — Wildfire Simulation, Ember Spread & THE BLACKOUT Intelligence")

ALLOWED_UPLOAD_EXTS = {".csv", ".json", ".parquet"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit
VALID_SCENARIOS = ("CAL01", "BLIND01", "BLIND02")
VALID_CUTOFFS = (18, 30, 42, 54, 66)


def verify_optional_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Real API-key enforcement when FIRELINE_API_KEY env var is configured.

    - Unset: local offline single-user mode (explicitly disclosed in /api/health).
    - Set: requires exact X-API-Key match via constant-time hmac.compare_digest; else HTTP 401.
    """
    expected = os.environ.get("FIRELINE_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Unauthorized: valid X-API-Key header required.")


class EngineState:
    def __init__(self, db_path: Path | None = None):
        self.db = FirelineDB(db_path=db_path)
        purged = self.db.purge_seed_demo_runs()
        if purged > 0:
            self.db.log_audit("purge_seed_demo", "startup", "ok", f"Purged {purged} seed_demo rows")
        self.world = load_processed_world()
        self.weather = dict(config.DEFAULT_WEATHER)
        self.strategy = "optimised_mas"
        self.running = False
        self.static_risk = predict_grid_risk(self.world, self.weather)
        self.reset()

    def reset(self, ignition_r: int = 34, ignition_c: int = 24, strategy: str | None = None):
        if strategy in ("none", "greedy", "optimised_mas"):
            self.strategy = strategy
        self.sim = FireSimulator(self.world, weather=self.weather, seed=config.RANDOM_SEED)
        self.sim.ignite(ignition_r, ignition_c, radius=1)
        self.perception = PerceptionGrid()
        self.coord = MultiAgentCoordinator(self.world, strategy=self.strategy)
        self.risk_cone = self.sim.predict_future_cone(horizon_ticks=6, runs=8)
        self.perception.update(self.sim.state, self.weather["fog_level"], self.coord.get_drone_positions())

    def step(self):
        self.perception.update(self.sim.state, self.weather["fog_level"], self.coord.get_drone_positions())
        if self.sim.tick % 2 == 0:
            self.risk_cone = self.sim.predict_future_cone(horizon_ticks=6, runs=6)
        self.coord.step(self.sim, self.perception.belief_state, self.perception.uncertainty,
                        self.risk_cone, self.static_risk)
        self.sim.step()

    def snapshot(self) -> dict:
        wf = self.sim.get_wind_field()
        return {
            "tick": self.sim.tick,
            "running": self.running,
            "strategy": self.strategy,
            "weather": self.weather,
            "stats": self.sim.get_stats(),
            "telemetry": self.coord.get_telemetry(),
            "state_grid": self.sim.state.tolist(),
            "burn_intensity": np.round(self.sim.burn_intensity, 2).tolist(),
            "ember_field": np.round(self.sim.ember_field, 2).tolist(),
            "risk_cone": np.round(self.risk_cone, 2).tolist(),
            "uncertainty": np.round(self.perception.uncertainty, 2).tolist(),
            "static_risk": np.round(self.static_risk, 2).tolist(),
            "wind_vectors": wf["vectors"],
        }


engine = EngineState()


# ==================== STRICT PYDANTIC SCHEMAS ====================
class ControlPayload(BaseModel):
    temp_c: float | None = Field(default=None, ge=0.0, le=55.0)
    humidity_pct: float | None = Field(default=None, ge=5.0, le=100.0)
    wind_speed_ms: float | None = Field(default=None, ge=0.0, le=35.0)
    wind_dir_deg: float | None = Field(default=None, ge=0.0, le=360.0)
    fog_level: float | None = Field(default=None, ge=0.0, le=1.0)
    strategy: Literal["none", "greedy", "optimised_mas"] | None = None
    running: bool | None = None


class IntervenePayload(BaseModel):
    action: Literal["firebreak", "ignite", "water"]
    r: int = Field(ge=0, lt=config.GRID_ROWS)
    c: int = Field(ge=0, lt=config.GRID_COLS)


class HotspotPoint(BaseModel):
    r: int = Field(ge=0, lt=config.GRID_ROWS)
    c: int = Field(ge=0, lt=config.GRID_COLS)
    lat: float | None = None
    lon: float | None = None
    frp_mw: float | None = Field(default=None, ge=0.0, le=5000.0)
    brightness_k: float | None = Field(default=None, ge=200.0, le=600.0)
    confidence: str | None = "nominal"
    sensor: str | None = "MANUAL_PIN"


class ViewingArea(BaseModel):
    r0: int = Field(ge=0, lt=config.GRID_ROWS)
    r1: int = Field(ge=0, lt=config.GRID_ROWS)
    c0: int = Field(ge=0, lt=config.GRID_COLS)
    c1: int = Field(ge=0, lt=config.GRID_COLS)

    @field_validator("r1")
    @classmethod
    def check_r_order(cls, v, info):
        r0 = info.data.get("r0", 0)
        if v < r0:
            raise ValueError("r1 must be >= r0")
        return v

    @field_validator("c1")
    @classmethod
    def check_c_order(cls, v, info):
        c0 = info.data.get("c0", 0)
        if v < c0:
            raise ValueError("c1 must be >= c0")
        return v


class ViirsPayload(BaseModel):
    date: str | None = Field(default=None, max_length=20)
    count: int = Field(default=5, ge=1, le=12)
    seed: int | None = Field(default=None, ge=0, le=2_000_000_000)


class EmberAnalyzePayload(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    date: str | None = Field(default=None, max_length=20)
    hotspots: list[HotspotPoint] = Field(default_factory=list, max_length=32)
    viewing_area: ViewingArea | None = None
    temp_c: float | None = Field(default=None, ge=0.0, le=55.0)
    humidity_pct: float | None = Field(default=None, ge=5.0, le=100.0)
    wind_speed_ms: float | None = Field(default=None, ge=0.0, le=35.0)
    wind_dir_deg: float | None = Field(default=None, ge=0.0, le=360.0)
    runs: int = Field(default=10, ge=3, le=30)
    horizon_ticks: int = Field(default=18, ge=6, le=30)


def _sanitize_run_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_name.strip())
    return cleaned[:64] or "ember_run"


def _load_blackout_cache() -> dict:
    if not BLACKOUT_DASH_CACHE.exists():
        raise HTTPException(
            status_code=503,
            detail="Blackout pipeline cache not found. Run: python core/blackout_pipeline.py",
        )
    try:
        return json.loads(BLACKOUT_DASH_CACHE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Corrupt blackout cache JSON: {exc}")


# ==================== ENDPOINTS ====================
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = config.UI_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    db_info = engine.db.health_check()
    auth_enabled = bool(os.environ.get("FIRELINE_API_KEY", "").strip())
    model_ok = (config.MODELS_DIR / "active_risk_model.joblib").exists()
    blackout_ready = BLACKOUT_DASH_CACHE.exists() and BLACKOUT_PRED_PATH.exists()
    stage4_ready = (
        all(target_artifact_path(t, PREDICTIVE_MODEL_DIR).exists() for t in TARGETS)
        and TRANSITION_MODEL_PATH.exists()
    )
    stage5_ready = STAGE5_CONFIG_PATH.exists()
    rep_dir = config.BASE_DIR / "reports"
    import sklearn as _sk
    return {
        "status": "ok" if (db_info["db_ok"] and model_ok) else "degraded",
        "auth_mode": "api_key_enforced" if auth_enabled else "disabled_local_offline_mode",
        "runtime": {
            "python": platform.python_version(),
            "scikit_learn": _sk.__version__,
            "numpy": np.__version__,
        },
        "engine_separation": {
            "engine_a_interactive": "core/sim.py interactive semi-empirical simulator (ignition (34, 24), synthetic DEM fallback)",
            "engine_b_official_blackout": "simulation/hybrid_engine.py + core/blackout_pipeline.py (official 64x64 grid, C2015=(31,31), 10 CSVs)",
        },
        "database": db_info,
        "ml_model_loaded": model_ok,
        "main_terrain_origin": engine.world.get("report", {}).get("data_origin", "UNKNOWN"),
        "viirs_integration": "offline_physics_simulation (no live NASA FIRMS API key configured)",
        "blackout_official_artifacts_ready": blackout_ready,
        "stage4_predictive_models_ready": stage4_ready,
        "stage5_hybrid_simulation_ready": stage5_ready,
        "stage6_mas_ready": (rep_dir / "stage6_mas_report.json").exists(),
        "stage7_optimisation_ready": (rep_dir / "stage7_optimisation_report.json").exists(),
        "stage8_blackout_ready": (rep_dir / "stage8_blackout_report.json").exists() and STAGE8_BLIND_CSV.exists(),
        "stage10_final_report_ready": (rep_dir / "stage10_final_evaluation_report.json").exists(),
    }


@app.get("/api/audit", dependencies=[Depends(verify_optional_api_key)])
def get_audit_log(limit: int = Query(default=50, ge=1, le=200)):
    return {"events": engine.db.list_audit_log(limit=limit)}


@app.get("/api/terrain")
def get_terrain():
    wf = compute_terrain_wind_field(engine.world["elevation"], engine.weather)
    return {
        "rows": config.GRID_ROWS,
        "cols": config.GRID_COLS,
        "cell_size_m": config.CELL_SIZE_M,
        "bbox": config.BBOX,
        "elevation": np.round(engine.world["elevation"], 1).tolist(),
        "slope": np.round(engine.world.get("slope", np.zeros((64, 64))), 1).tolist(),
        "fuel": np.round(engine.world["fuel"], 2).tolist(),
        "moisture": np.round(engine.world["moisture"], 2).tolist(),
        "water": engine.world["water"].tolist(),
        "roads": engine.world["roads"].tolist(),
        "asset_value": engine.world["asset_value"].tolist(),
        "wind_vectors": wf["vectors"],
        "data_origin": engine.world.get("report", {}).get("data_origin", "UNKNOWN"),
    }


@app.post("/api/control", dependencies=[Depends(verify_optional_api_key)])
def update_control(payload: ControlPayload):
    weather_changed = False
    for k in ("temp_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg", "fog_level"):
        val = getattr(payload, k)
        if val is not None:
            engine.weather[k] = float(val)
            engine.sim.weather[k] = float(val)
            weather_changed = True
    if weather_changed:
        engine.static_risk = predict_grid_risk(engine.world, engine.weather)
    if payload.strategy is not None:
        engine.strategy = payload.strategy
        engine.coord.strategy = payload.strategy
    if payload.running is not None:
        engine.running = payload.running
    return {"ok": True, "weather": engine.weather, "strategy": engine.strategy, "running": engine.running}


@app.post("/api/reset", dependencies=[Depends(verify_optional_api_key)])
def reset_sim(strategy: Literal["none", "greedy", "optimised_mas"] | None = Query(default=None)):
    engine.running = False
    engine.reset(strategy=strategy)
    engine.db.log_audit("reset_sim", "/api/reset", "ok", f"strategy={engine.strategy}")
    return engine.snapshot()


@app.post("/api/intervene", dependencies=[Depends(verify_optional_api_key)])
def manual_intervene(payload: IntervenePayload):
    if payload.action == "firebreak":
        affected = engine.sim.cut_firebreak(payload.r, payload.c, radius=1)
    elif payload.action == "ignite":
        engine.sim.ignite(payload.r, payload.c, radius=1)
        affected = 9
    else:
        affected = engine.sim.drop_water(payload.r, payload.c, radius=1, amount=0.95)
    engine.db.log_audit("intervene", "/api/intervene", "ok", f"{payload.action} ({payload.r},{payload.c}) affected={affected}")
    return {"ok": True, "affected_cells": affected, "stats": engine.sim.get_stats()}


@app.get("/api/ember/runs")
def list_ember_runs(limit: int = Query(default=50, ge=1, le=200)):
    return {"runs": engine.db.list_ember_runs(limit=limit)}


@app.get("/api/ember/runs/{run_id}")
def get_ember_run(run_id: str):
    rec = engine.db.get_ember_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Ember run not found")
    return rec


@app.delete("/api/ember/runs/{run_id}", dependencies=[Depends(verify_optional_api_key)])
def delete_ember_run(run_id: str):
    deleted = engine.db.delete_ember_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Ember run not found")
    engine.db.log_audit("delete_ember_run", f"/api/ember/runs/{run_id}", "ok", f"deleted {run_id}")
    return {"ok": True, "remaining": engine.db.count_ember_runs()}


@app.post("/api/ember/viirs", dependencies=[Depends(verify_optional_api_key)])
def fetch_viirs_hotspots(payload: ViirsPayload):
    """Generates physics-grounded simulated thermal hotspots (NOT live NASA FIRMS API)."""
    seed = payload.seed if payload.seed is not None else int(datetime.now().timestamp()) % 10000
    if payload.date:
        digits = "".join(ch for ch in payload.date if ch.isdigit())
        if digits:
            seed = int(digits) % 100000 + (seed % 37)
    hotspots = generate_viirs_hotspots(engine.world, weather=engine.weather, seed=seed, count=payload.count)
    return {
        "ok": True,
        "source": "OFFLINE_PHYSICS_SIMULATION",
        "is_live_satellite": False,
        "note": "No NASA FIRMS API key configured; generated synthetic hotspots over terrain DEM.",
        "date": payload.date or datetime.now().strftime("%Y-%m-%d"),
        "hotspots": hotspots,
    }


@app.post("/api/ember/analyze", dependencies=[Depends(verify_optional_api_key)])
def analyze_ember_spread(payload: EmberAnalyzePayload):
    w = dict(engine.weather)
    for k in ("temp_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg"):
        val = getattr(payload, k)
        if val is not None:
            w[k] = float(val)

    date_str = payload.date or datetime.now().strftime("%Y-%m-%d")
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=422, detail="date must use YYYY-MM-DD format.")

    now = datetime.now(timezone.utc)
    date_tag = f"{dt.strftime('%m-%d-%Y')}_{now.strftime('%H%M')}"
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_name = _sanitize_run_name(payload.name or f"nilgiris_{dt.strftime('%Y%m%d')}_{now.strftime('%H%M')}")
    seed = int(now.timestamp() * 10) % 100000
    hs_list = [h.model_dump(exclude_none=True) for h in payload.hotspots]
    va_dict = payload.viewing_area.model_dump() if payload.viewing_area else None

    res = run_ember_analysis(
        engine.world,
        hotspots=hs_list,
        weather=w,
        seed=seed,
        runs=payload.runs,
        horizon_ticks=payload.horizon_ticks,
        viewing_area=va_dict,
    )

    record = {
        "id": run_id,
        "name": run_name,
        "status": "completed",
        "origin_tag": "user_run",
        "date": dt.strftime("%Y-%m-%d"),
        "date_tag": date_tag,
        "wind_layer_name": f"wind_vectors_{date_tag}_60_meters_agl",
        "created_at": now.isoformat(timespec="seconds"),
        "hotspots": res["hotspots"],
        "metrics": res["metrics"],
        "overlays": {
            "emberspread": res["emberspread"],
            "ember_markers": res["ember_markers"],
            "fireperim_0": res["fireperim_0"],
            "fireperim_1": res["fireperim_1"],
            "fireperim_2": res["fireperim_2"],
            "wind_vectors": res["wind_vectors"],
        },
    }
    saved = engine.db.save_ember_run(record, origin_tag="user_run")
    engine.db.log_audit("analyze_ember", "/api/ember/analyze", "ok", f"run_id={run_id} area={res['metrics']['total_area_ha']}ha")
    return saved


@app.get("/api/metrics")
def get_metrics():
    prep_path = config.DATA_PROCESSED_DIR / "preprocessing_report.json"
    meta_path = config.MODELS_DIR / "model_metadata.json"
    bench_path = config.DATA_PROCESSED_DIR / "benchmark_results.json"
    return {
        "preprocessing": json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {},
        "model": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {},
        "benchmark": json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {},
    }


@app.post("/api/benchmark", dependencies=[Depends(verify_optional_api_key)])
def trigger_benchmark():
    res = run_benchmark(weather=engine.weather)
    engine.db.log_audit("run_benchmark", "/api/benchmark", "ok", f"saved={res['improvements']['hectares_saved_vs_none']}ha")
    return JSONResponse(content=res)


@app.post("/api/upload_dataset", dependencies=[Depends(verify_optional_api_key)])
async def upload_12th_hour_dataset(file: UploadFile = File(...), target_col: str = Form(default="")):
    """Hardened dataset upload: blocks path traversal, enforces extension/size limits, rolls back on failure."""
    raw_name = file.filename or ""
    safe_name = Path(raw_name).name  # strips any directory traversal segments
    # Extra explicit check rejecting traversal characters or hidden files
    if not safe_name or safe_name != raw_name or ".." in raw_name or "/" in raw_name or "\\" in raw_name:
        engine.db.log_audit("upload_dataset", "/api/upload_dataset", "rejected", f"invalid filename: {raw_name}")
        raise HTTPException(status_code=400, detail="Invalid filename (path separators and '..' are rejected).")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        engine.db.log_audit("upload_dataset", "/api/upload_dataset", "rejected", f"bad ext: {ext}")
        raise HTTPException(status_code=400, detail=f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTS)}")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    # Backup active model artifacts before attempting retrain for atomic rollback on failure
    model_path = config.MODELS_DIR / "active_risk_model.joblib"
    base_path = config.MODELS_DIR / "baseline_model.joblib"
    meta_path = config.MODELS_DIR / "model_metadata.json"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        upload_tmp = tmp_path / safe_name
        upload_tmp.write_bytes(content)

        backups = {}
        for p in (model_path, base_path, meta_path):
            if p.exists():
                b = tmp_path / (p.name + ".bak")
                shutil.copy2(p, b)
                backups[p] = b

        try:
            meta = train_and_evaluate(dataset_path=upload_tmp, target_col=target_col.strip() or None)
            dest = config.DATA_RAW_DIR / f"upload_{uuid.uuid4().hex[:8]}_{safe_name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            engine.static_risk = predict_grid_risk(engine.world, engine.weather)
            engine.db.log_audit("upload_dataset", "/api/upload_dataset", "ok", f"saved={dest.name} best={meta['best_model']}")
            return {"ok": True, "saved_as": dest.name, "message": "Schema harmonized & model hot-reloaded", "metadata": meta}
        except Exception as exc:
            # Roll back active model artifacts cleanly on failure
            for orig, bak in backups.items():
                shutil.copy2(bak, orig)
            engine.db.log_audit("upload_dataset", "/api/upload_dataset", "failed", str(exc))
            raise HTTPException(status_code=400, detail=f"Auto-retrain failed (previous model preserved): {exc}")


@app.get("/api/blackout/summary")
def blackout_summary():
    data = _load_blackout_cache()
    scenarios = {
        sid: {
            "checkpoints": sorted(int(k) for k in sdata["checkpoints"].keys()),
            "wind_timeline": sdata["wind_timeline"],
        }
        for sid, sdata in data["scenarios"].items()
    }
    return {"report": data["report"], "scenarios": scenarios}


@app.get("/api/blackout/terrain")
def blackout_terrain():
    return _load_blackout_cache()["terrain"]


@app.get("/api/blackout/state")
def blackout_state(
    scenario: Literal["CAL01", "BLIND01", "BLIND02"] = Query(default="BLIND01"),
    cutoff: int = Query(default=30),
):
    if cutoff not in VALID_CUTOFFS:
        raise HTTPException(status_code=422, detail=f"cutoff must be one of {list(VALID_CUTOFFS)}")
    data = _load_blackout_cache()
    cps = data["scenarios"][scenario]["checkpoints"]
    return {
        "scenario_id": scenario,
        "checkpoint": cps[str(cutoff)],
        "wind_timeline": data["scenarios"][scenario]["wind_timeline"],
    }


@app.get("/api/blackout/download/{kind}")
def blackout_download(kind: Literal["blind", "cal01", "containment", "report", "stage8_blind", "stage8_cal01"]):
    mapping = {
        "blind": (BLACKOUT_PRED_PATH, "blackout_predictions_blind.csv"),
        "cal01": (BLACKOUT_CAL_PRED_PATH, "blackout_predictions_cal01.csv"),
        "containment": (BLACKOUT_CONTAIN_PATH, "blackout_containment_plan.csv"),
        "report": (BLACKOUT_REPORT_PATH, "blackout_validation_report.json"),
        "stage8_blind": (STAGE8_BLIND_CSV, "stage8_blackout_blind_predictions.csv"),
        "stage8_cal01": (STAGE8_CAL_CSV, "stage8_blackout_cal01_predictions.csv"),
    }
    path, fname = mapping[kind]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file not generated yet")
    return FileResponse(path=str(path), filename=fname)


stage4_service = Stage4RuntimeService()


@app.get("/api/blackout/runs")
def blackout_and_stage4_db_runs(limit: int = Query(default=20, ge=1, le=100)):
    """Real SQLite read-back of persisted BLACKOUT, predictive, hybrid and containment runs."""
    return {
        "blackout_runs": engine.db.list_blackout_runs(limit=limit),
        "stage4_runs": engine.db.list_stage4_runs(limit=limit),
        "stage5_runs": engine.db.list_stage5_runs(limit=limit),
        "stage6_7_runs": engine.db.list_stage6_7_runs(limit=limit),
    }


@app.get("/api/stage4/summary")
def stage4_summary():
    """Returns persisted Stage 4 comparison, calibration, holdout & REDTEAM validation summaries."""
    try:
        reports = load_stage4_reports_summary()
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Corrupt Stage 4 report file: {exc}")
    if not reports:
        raise HTTPException(status_code=503, detail="Stage 4 reports not found. Run: python predictive/evaluate.py")
    reports["db_stage4_runs"] = engine.db.list_stage4_runs(limit=10)
    return reports


@app.get("/api/stage4/predict")
def stage4_predict(
    scenario: Literal["CAL01", "BLIND01", "BLIND02"] = Query(default="BLIND01"),
    cutoff: int = Query(default=30),
):
    """Causal Stage 4 ML prediction grids separated cleanly from physics ensemble outputs."""
    if cutoff not in VALID_CUTOFFS:
        raise HTTPException(status_code=422, detail=f"cutoff must be one of {list(VALID_CUTOFFS)}")
    try:
        return stage4_service.predict_checkpoint_for_api(scenario_id=scenario, cutoff_step=cutoff)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stage 4 inference failed: {exc}")


_stage5_engine_cache: Stage5SimulationEngine | None = None


def _get_stage5_engine() -> Stage5SimulationEngine:
    global _stage5_engine_cache
    if _stage5_engine_cache is None:
        _stage5_engine_cache = Stage5SimulationEngine()
    return _stage5_engine_cache


@app.get("/api/stage5/summary")
def stage5_summary():
    """Returns persisted Stage 5 physics audit, hybrid comparison, REDTEAM, containment & runtime reports."""
    rep_dir = config.BASE_DIR / "reports"
    files = {
        "physics_audit": "stage5_physics_audit.json",
        "hybrid_architecture": "stage5_hybrid_architecture.json",
        "model_comparison": "stage5_model_comparison.json",
        "redteam": "stage5_redteam_report.json",
        "containment": "stage5_containment_integration.json",
        "runtime": "stage5_runtime_benchmark.json",
    }
    out = {}
    for k, fname in files.items():
        p = rep_dir / fname
        if p.exists():
            try:
                out[k] = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise HTTPException(status_code=500, detail=f"Corrupt Stage 5 report {fname}: {exc}")
    if not out:
        raise HTTPException(status_code=503, detail="Stage 5 reports not found. Run: python simulation/evaluate.py")
    out["db_stage5_runs"] = engine.db.list_stage5_runs(limit=10)
    return out


@app.get("/api/stage5/simulate")
def stage5_simulate(
    scenario: Literal["CAL01", "BLIND01", "BLIND02"] = Query(default="BLIND01"),
    cutoff: int = Query(default=30),
    mode: Literal["physics_only", "ml_only", "hybrid_physics_ml", "sensor_assimilated_hybrid"] = Query(default="sensor_assimilated_hybrid"),
    n_ensemble: int = Query(default=24, ge=4, le=48),
    seed: int = Query(default=42),
):
    """Causal 4-mode Stage 5 wildfire propagation & hybrid simulation endpoint."""
    if cutoff not in VALID_CUTOFFS:
        raise HTTPException(status_code=422, detail=f"cutoff must be one of {list(VALID_CUTOFFS)}")
    if mode not in SIMULATION_MODES:
        raise HTTPException(status_code=422, detail=f"Invalid simulation mode: {mode}")
    try:
        eng = _get_stage5_engine()
        res = eng.run_checkpoint_simulation(scenario_id=scenario, cutoff_step=cutoff, mode=mode, n_ensemble=n_ensemble, seed=seed)
        return {
            "source": "stage5_hybrid_simulation_engine",
            "engine_id": "ENGINE_B_BLACKOUT_HYBRID",
            "ignition_cell": "C2015 (31,31)",
            "mode": res["mode"],
            "scenario_id": res["scenario_id"],
            "cutoff_step": res["cutoff_step"],
            "is_complete_physical_simulation": res["is_complete_physical_simulation"],
            "truth_available": scenario == "CAL01",
            "effective_weights": res["effective_weights"],
            "expected_burned_area_ha": res["expected_burned_area_ha"],
            "expected_burning_cells": res["expected_burning_cells"],
            "expected_new3_cells": res["expected_new3_cells"],
            "expected_new6_cells": res["expected_new6_cells"],
            "mean_state_uncertainty": round(float(res["state_uncertainty"].mean()), 4),
            "mean_observation_reliability": round(float(res["observation_reliability"].mean()), 4),
            "obs_coverage_pct": round(float(100.0 * (res["obs_coverage"] > 0).mean()), 2),
            "high_conflict_cells_gt_0_20": int((res["sensor_disagreement"] > 0.20).sum()),
            "downwind_extent_m": res["downwind_extent_m"],
            "spread_rate_m_per_min": res["spread_rate_m_per_min"],
            "perimeter_edges_count": res["perimeter_edges_count"],
            "spread_arrival_summary": res["spread_arrival_summary"],
            "wind_at_cutoff": res["wind_at_cutoff"],
            "grids": {
                "p_burning_now": np.round(res["p_burning_now"], 4).tolist(),
                "p_affected_now": np.round(res["p_affected_now"], 4).tolist(),
                "p_new_affected_3": np.round(res["p_new_affected_3"], 4).tolist(),
                "p_new_affected_6": np.round(res["p_new_affected_6"], 4).tolist(),
                "physical_spread_prob": np.round(res["physical_spread_prob"], 4).tolist(),
                "ml_forecast_new6": np.round(res["ml_forecast_prob"]["new_affected_6"], 4).tolist(),
                "hybrid_transition_prob": np.round(res["hybrid_transition_prob"], 4).tolist(),
                "observation_reliability": np.round(res["observation_reliability"], 4).tolist(),
                "state_uncertainty": np.round(res["state_uncertainty"], 4).tolist(),
                "uncertainty": np.round(res["state_uncertainty"], 4).tolist(),
                "sensor_disagreement": np.round(res["sensor_disagreement"], 4).tolist(),
                "obs_coverage": np.round(res["obs_coverage"], 4).tolist(),
            },
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stage 5 simulation failed: {exc}")


def _load_report_json(filename: str) -> dict:
    p = config.BASE_DIR / "reports" / filename
    if not p.exists():
        raise HTTPException(status_code=503, detail=f"Report {filename} not generated yet.")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Corrupt report file {filename}: {exc}")


@app.get("/api/stage6/summary")
def stage6_summary():
    """Returns persisted Stage 6 six-unit MAS results and immutable resources.csv specs."""
    rep = _load_report_json("stage6_mas_report.json")
    rep["db_stage6_7_runs"] = engine.db.list_stage6_7_runs(limit=10)
    return rep


@app.get("/api/stage6/run", dependencies=[Depends(verify_optional_api_key)])
def stage6_run(
    scenario: Literal["CAL01", "BLIND01", "BLIND02"] = Query(default="BLIND01"),
    policy: Literal["none", "baseline_nearest", "priority_risk_aware"] = Query(default="priority_risk_aware"),
    start_step: int = Query(default=18, ge=0, le=60),
    max_ticks: int = Query(default=72, ge=18, le=100),
    seed: int = Query(default=42),
):
    """Executes real Stage 6 U1..U6 simulation, logs SQLite run, and returns telemetry & paths."""
    eng = _get_stage5_engine()
    res_df = load_official_resources()
    wp_s = eng.wp_clean[eng.wp_clean["scenario_id"] == scenario]
    wind_true = reconstruct_causal_wind(wp_s, cutoff_step=max_ticks, max_step=max_ticks)
    causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(max_ticks + 1)]
    mas = Stage6MultiAgentSystem(res_df)
    res = mas.step_simulation_with_policy(
        eng.terrain, eng.transition_lr, wind_true,
        policy=policy, burn_life=int(eng.cfg["burn_life_ticks"]),
        prob_scale=float(eng.cfg["spread_prob_scale"]),
        max_ticks=max_ticks, seed=seed, start_intervention_step=start_step,
        causal_wind_by_step=causal_ws,
    )
    run_id = f"s6_{scenario}_{policy}_t{start_step}_s{seed}"
    summary = {k: v for k, v in res.items() if k not in ("final_state_grid", "area_curve", "action_log", "unit_snapshots")}
    engine.db.record_stage6_7_run(
        run_id=run_id, scenario_id=scenario, policy=policy,
        partial_observability=False, start_step=start_step,
        metrics={k: summary[k] for k in ("burned_area_ha", "containment_time_min", "contained", "total_travel_km", "cells_suppressed")},
        units=res["units_final"],
    )
    engine.db.log_audit("stage6_run", "/api/stage6/run", "ok", run_id)
    summary["final_state_grid"] = res["final_state_grid"].tolist()
    summary["area_curve"] = res["area_curve"]
    summary["scenario_id"] = scenario
    return summary


@app.get("/api/stage7/summary")
def stage7_summary():
    """Returns persisted Stage 7 multi-objective optimisation report and weight sensitivity."""
    rep = _load_report_json("stage7_optimisation_report.json")
    rep["db_stage6_7_runs"] = engine.db.list_stage6_7_runs(limit=10)
    return rep


@app.get("/api/stage7/run", dependencies=[Depends(verify_optional_api_key)])
def stage7_run(
    scenario: Literal["CAL01", "BLIND01", "BLIND02"] = Query(default="BLIND01"),
    policy: Literal["none", "baseline_nearest", "greedy_risk_aware", "hungarian_optimised"] = Query(default="hungarian_optimised"),
    start_step: int = Query(default=18, ge=0, le=60),
    partial_obs: bool = Query(default=True),
    weight_profile: Literal["balanced_default", "area_first", "travel_conserving"] = Query(default="balanced_default"),
    max_ticks: int = Query(default=72, ge=18, le=100),
    seed: int = Query(default=42),
):
    """Runs live Stage 7 multi-objective policy evaluation and persists record in SQLite."""
    eng = _get_stage5_engine()
    res_df = load_official_resources()
    wp_s = eng.wp_clean[eng.wp_clean["scenario_id"] == scenario]
    tp_s = eng.tp_clean[eng.tp_clean["scenario_id"] == scenario]
    wind_true = reconstruct_causal_wind(wp_s, cutoff_step=max_ticks, max_step=max_ticks)
    causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(max_ticks + 1)]
    weights = OBJECTIVE_WEIGHT_PROFILES[weight_profile]
    res = run_stage7_policy(
        eng.terrain, eng.transition_lr, res_df, wind_true, causal_ws, tp_s,
        policy=policy, weights=weights, partial_observability=partial_obs,
        burn_life=int(eng.cfg["burn_life_ticks"]),
        prob_scale=float(eng.cfg["spread_prob_scale"]),
        max_ticks=max_ticks, seed=seed, start_intervention_step=start_step,
        return_grid=True,
    )
    run_id = f"s7_{scenario}_{policy}_{'po' if partial_obs else 'fo'}_t{start_step}_{weight_profile}"
    engine.db.record_stage6_7_run(
        run_id=run_id, scenario_id=scenario, policy=policy,
        partial_observability=partial_obs, start_step=start_step,
        metrics={k: res[k] for k in ("burned_area_ha", "containment_time_min", "contained", "cells_suppressed", "total_travel_km", "objective_J")},
        units=res["units_final"],
    )
    engine.db.log_audit("stage7_run", "/api/stage7/run", "ok", run_id)
    res["scenario_id"] = scenario
    res["weight_profile"] = weight_profile
    res["weights"] = weights
    return res


@app.get("/api/stage8/summary")
def stage8_summary():
    """Returns unified Stage 8 THE BLACKOUT report."""
    return _load_report_json("stage8_blackout_report.json")


@app.get("/api/stage10/summary")
def stage10_summary():
    """Returns Stage 10 quantitative verification matrix report."""
    return _load_report_json("stage10_final_evaluation_report.json")


@app.websocket("/ws/sim")
async def sim_websocket(ws: WebSocket):
    await ws.accept()
    try:
        await ws.send_json(engine.snapshot())
        while True:
            if engine.running and not engine.sim.get_stats()["contained"]:
                engine.step()
            await ws.send_json(engine.snapshot())
            await asyncio.sleep(0.18)
    except WebSocketDisconnect:
        pass
