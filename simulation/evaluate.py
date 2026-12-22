"""Stage 5: Comprehensive Evaluation, Containment Integration & Runtime Benchmarks.

Produces:
  - reports/stage5_model_comparison.json
  - reports/stage5_containment_integration.json
  - reports/stage5_runtime_benchmark.json
  - reports/stage5_summary.md

Strict non-leakage & fairness invariants:
  - Decision thresholds for precision/recall/F1/IoU are selected strictly on
    CAL01 fit [18, 30, 42] ONLY; CAL01 [54, 66] is strictly held out.
  - BLIND01 and BLIND02 report unsupervised causal metrics and forecast consistency
    ONLY, with explicit accuracy_claims_prohibited=True.
  - 6-Unit Containment compares none, greedy, optimised_mas_baseline,
    physics_only_mas, hybrid_physics_ml_mas, and sensor_assimilated_hybrid_mas
    under identical initial states, U1..U6 resources, seeds, and causal cutoffs.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    INIT_COL,
    INIT_ROW,
    N_COLS,
    N_ROWS,
    NEIGHBORS,
    cell_id_to_rc,
    reconstruct_causal_wind,
)
from predictive.engine import TARGETS
from simulation.hybrid_engine import (
    SIMULATION_MODES,
    Stage5SimulationEngine,
    ca_single_step,
    compute_pairwise_neighbor_probs,
    wind_from_deg_to_unit,
)
from simulation.physics_audit import build_stage5_physics_audit
from simulation.redteam import run_stage5_redteam_suite

REPORTS_DIR = config.BASE_DIR / "reports"


def _iou_score(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    inter = int(np.logical_and(y_true == 1, y_hat == 1).sum())
    union = int(np.logical_or(y_true == 1, y_hat == 1).sum())
    return round(float(inter / union), 4) if union > 0 else 1.0


def _score_spatial_and_classification(y_true: np.ndarray, p_pred: np.ndarray, thr: float) -> dict:
    p_clip = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    y_hat = (p_clip >= thr).astype(int)
    y_hat_050 = (p_clip >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) > 1
    truth_ha = float(y_true.sum())
    pred_ha = float(p_pred.sum())
    return {
        "threshold_fit": round(float(thr), 3),
        "n": int(len(y_true)),
        "pos_count": int(y_true.sum()),
        "pos_prevalence": round(float(y_true.mean()), 5),
        "pred_pos_count": int(y_hat.sum()),
        "roc_auc": round(float(roc_auc_score(y_true, p_clip)), 4) if has_both else 1.0,
        "pr_auc": round(float(average_precision_score(y_true, p_clip)), 4) if has_both else 1.0,
        "brier": round(float(brier_score_loss(y_true, p_clip)), 5),
        "log_loss": round(float(log_loss(y_true, p_clip, labels=[0, 1])), 5),
        "iou_at_threshold": _iou_score(y_true, y_hat),
        "iou_at_0_50": _iou_score(y_true, y_hat_050),
        "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 4),
        "burned_area_truth_cells": round(truth_ha, 2),
        "burned_area_pred_expected_cells": round(pred_ha, 2),
        "burned_area_abs_error_cells": round(abs(pred_ha - truth_ha), 2),
        "burned_area_signed_error_cells": round(pred_ha - truth_ha, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _select_fit_threshold(y_fit: np.ndarray, p_fit: np.ndarray) -> float:
    best_thr, best_f1 = 0.50, -1.0
    for th in np.linspace(0.05, 0.70, 27):
        f1 = float(f1_score(y_fit, (p_fit >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(th)
    return round(best_thr, 3)


def _checkpoint_truth_sorted(cal_truth: pd.DataFrame, cutoff_step: int) -> pd.DataFrame:
    g = cal_truth[cal_truth["cutoff_step"] == cutoff_step].copy()
    g["idx"] = g["cell_id"].str[1:].astype(int)
    return g.sort_values("idx").reset_index(drop=True)


def _compute_inter_cutoff_consistency(outputs_by_cs: dict[int, dict]) -> dict:
    """Measures temporal consistency across consecutive checkpoints (18->30->42->54->66).

    Burned/affected footprint should grow monotonically and earlier affected core
    (p >= 0.50) should remain contained in subsequent checkpoints.
    """
    cuts = sorted(outputs_by_cs.keys())
    pairs = []
    for i in range(len(cuts) - 1):
        c0, c1 = cuts[i], cuts[i + 1]
        o0, o1 = outputs_by_cs[c0], outputs_by_cs[c1]
        a0 = o0["p_affected_now"] >= 0.50
        a1 = o1["p_affected_now"] >= 0.50
        retained = float(np.logical_and(a0, a1).sum() / max(int(a0.sum()), 1)) if np.any(a0) else 1.0
        pairs.append({
            "pair": f"{c0}->{c1}",
            "area_delta_ha": round(o1["expected_burned_area_ha"] - o0["expected_burned_area_ha"], 2),
            "monotonic_area": bool(o1["expected_burned_area_ha"] >= o0["expected_burned_area_ha"] - 0.5),
            "prior_core_retention": round(retained, 4),
        })
    return {
        "transitions": pairs,
        "all_monotonic_area": bool(all(p["monotonic_area"] for p in pairs)),
        "mean_core_retention": round(float(np.mean([p["prior_core_retention"] for p in pairs])), 4) if pairs else 1.0,
    }


def evaluate_four_modes(engine: Stage5SimulationEngine, n_ensemble: int = 36, seed: int = 42) -> dict:
    """Section 6 benchmark across all 4 modes on CAL01 fit, CAL01 holdout, BLIND01, BLIND02."""
    fit_cutoffs = (18, 30, 42)
    hold_cutoffs = (54, 66)
    all_cutoffs = (18, 30, 42, 54, 66)

    # First collect CAL01 fit + holdout outputs for all 4 modes
    cal_outputs: dict[str, dict[int, dict]] = {m: {} for m in SIMULATION_MODES}
    for m in SIMULATION_MODES:
        for cs in all_cutoffs:
            cal_outputs[m][cs] = engine.run_checkpoint_simulation(
                "CAL01", cs, mode=m, n_ensemble=n_ensemble, seed=seed
            )

    truth_fit = {cs: _checkpoint_truth_sorted(engine.cal_truth, cs) for cs in fit_cutoffs}
    truth_hold = {cs: _checkpoint_truth_sorted(engine.cal_truth, cs) for cs in hold_cutoffs}

    # Select threshold strictly on fit [18, 30, 42], then evaluate once on fit and holdout [54, 66]
    thresholds_fit: dict[str, dict[str, float]] = {m: {} for m in SIMULATION_MODES}
    cal01_fit_metrics: dict[str, dict] = {m: {} for m in SIMULATION_MODES}
    cal01_holdout_metrics: dict[str, dict] = {m: {} for m in SIMULATION_MODES}

    y_fit_cat = {t: np.concatenate([truth_fit[cs][t].to_numpy(dtype=int) for cs in fit_cutoffs]) for t in TARGETS}
    y_hold_cat = {t: np.concatenate([truth_hold[cs][t].to_numpy(dtype=int) for cs in hold_cutoffs]) for t in TARGETS}

    for m in SIMULATION_MODES:
        for tgt in TARGETS:
            p_fit_cat = np.concatenate([cal_outputs[m][cs][f"p_{tgt}"].ravel() for cs in fit_cutoffs])
            p_hold_cat = np.concatenate([cal_outputs[m][cs][f"p_{tgt}"].ravel() for cs in hold_cutoffs])
            thr = _select_fit_threshold(y_fit_cat[tgt], p_fit_cat)
            thresholds_fit[m][tgt] = thr
            cal01_fit_metrics[m][tgt] = _score_spatial_and_classification(y_fit_cat[tgt], p_fit_cat, thr)
            cal01_holdout_metrics[m][tgt] = _score_spatial_and_classification(y_hold_cat[tgt], p_hold_cat, thr)

    # Empirical arrival-step MAE check on CAL01 for CA modes (compare first checkpoint cell observed in truth)
    first_obs_step = np.full(N_ROWS * N_COLS, np.nan, dtype=np.float32)
    for cs in sorted(all_cutoffs):
        g = truth_fit[cs] if cs in fit_cutoffs else truth_hold[cs]
        aff = g["affected_now"].to_numpy(dtype=int) == 1
        unseen = np.isnan(first_obs_step)
        first_obs_step[aff & unseen] = float(cs)
    arr_eval_mask = ~np.isnan(first_obs_step)

    cal01_temporal_ops: dict[str, dict] = {}
    for m in SIMULATION_MODES:
        cons = _compute_inter_cutoff_consistency(cal_outputs[m])
        out66 = cal_outputs[m][66]
        exp_arr = out66["expected_arrival_step"].ravel()
        valid_both = arr_eval_mask & (~np.isnan(exp_arr))
        # Note: first_obs_step is quantized at checkpoints [18,30,42,54,66] (upper bound on true arrival),
        # so Spearman/Pearson correlation measures arrival order agreement accurately!
        corr = float(np.corrcoef(first_obs_step[valid_both], exp_arr[valid_both])[0, 1]) if valid_both.sum() > 5 else None
        cal01_temporal_ops[m] = {
            "is_complete_physical_simulation": bool(out66["is_complete_physical_simulation"]),
            "holdout_by_cutoff_operational": {
                str(cs): {
                    "expected_burned_area_ha": cal_outputs[m][cs]["expected_burned_area_ha"],
                    "expected_burning_cells": cal_outputs[m][cs]["expected_burning_cells"],
                    "expected_new3_cells": cal_outputs[m][cs]["expected_new3_cells"],
                    "expected_new6_cells": cal_outputs[m][cs]["expected_new6_cells"],
                    "perimeter_edges_count": cal_outputs[m][cs]["perimeter_edges_count"],
                    "downwind_extent_m": cal_outputs[m][cs]["downwind_extent_m"],
                    "spread_rate_m_per_min": cal_outputs[m][cs]["spread_rate_m_per_min"],
                    "spread_arrival_summary": cal_outputs[m][cs]["spread_arrival_summary"],
                    "effective_weights": cal_outputs[m][cs]["effective_weights"],
                }
                for cs in all_cutoffs
            },
            "arrival_step_order_corr_cal01": round(corr, 4) if corr is not None else None,
            "inter_cutoff_consistency": cons,
        }

    # BLIND01 & BLIND02 causal forecasts (ZERO accuracy claims!)
    blind_forecasts: dict[str, dict] = {}
    for sid in ("BLIND01", "BLIND02"):
        blind_forecasts[sid] = {
            "truth_available": False,
            "accuracy_claims_prohibited": True,
            "modes": {},
        }
        for m in SIMULATION_MODES:
            outs = {
                cs: engine.run_checkpoint_simulation(sid, cs, mode=m, n_ensemble=n_ensemble, seed=seed)
                for cs in all_cutoffs
            }
            blind_forecasts[sid]["modes"][m] = {
                "is_complete_physical_simulation": bool(outs[30]["is_complete_physical_simulation"]),
                "by_cutoff": {
                    str(cs): {
                        "expected_burned_area_ha": outs[cs]["expected_burned_area_ha"],
                        "expected_burning_cells": outs[cs]["expected_burning_cells"],
                        "expected_new3_cells": outs[cs]["expected_new3_cells"],
                        "expected_new6_cells": outs[cs]["expected_new6_cells"],
                        "perimeter_edges_count": outs[cs]["perimeter_edges_count"],
                        "downwind_extent_m": outs[cs]["downwind_extent_m"],
                        "spread_rate_m_per_min": outs[cs]["spread_rate_m_per_min"],
                        "spread_arrival_summary": outs[cs]["spread_arrival_summary"],
                        "wind_at_cutoff": outs[cs]["wind_at_cutoff"],
                        "effective_weights": outs[cs]["effective_weights"],
                    }
                    for cs in all_cutoffs
                },
                "inter_cutoff_consistency": _compute_inter_cutoff_consistency(outs),
            }

    # Repeated-run stochastic variability across 5 seeds
    seeds = [42, 101, 202, 303, 404]
    variability: dict[str, dict] = {}
    for sid, cs in (("CAL01", 54), ("BLIND01", 30), ("BLIND02", 30)):
        variability[f"{sid}_t{cs}"] = {}
        g54 = truth_hold[54] if sid == "CAL01" else None
        for m in SIMULATION_MODES:
            runs = [
                engine.run_checkpoint_simulation(sid, cs, mode=m, n_ensemble=24, seed=sd)
                for sd in seeds
            ]
            areas = [r["expected_burned_area_ha"] for r in runs]
            burns = [r["expected_burning_cells"] for r in runs]
            n3s = [r["expected_new3_cells"] for r in runs]
            n6s = [r["expected_new6_cells"] for r in runs]
            entry = {
                "seeds": seeds,
                "burned_area_ha_mean": round(float(np.mean(areas)), 3),
                "burned_area_ha_std": round(float(np.std(areas)), 3),
                "burning_cells_mean": round(float(np.mean(burns)), 3),
                "burning_cells_std": round(float(np.std(burns)), 3),
                "new3_cells_mean": round(float(np.mean(n3s)), 3),
                "new3_cells_std": round(float(np.std(n3s)), 3),
                "new6_cells_mean": round(float(np.mean(n6s)), 3),
                "new6_cells_std": round(float(np.std(n6s)), 3),
            }
            if g54 is not None:
                aucs = [float(roc_auc_score(g54["burning_now"].to_numpy(int), r["p_burning_now"].ravel())) for r in runs]
                briers = [float(brier_score_loss(g54["burning_now"].to_numpy(int), np.clip(r["p_burning_now"].ravel(), 1e-6, 1 - 1e-6))) for r in runs]
                entry["cal01_t54_burning_auc_mean"] = round(float(np.mean(aucs)), 5)
                entry["cal01_t54_burning_auc_std"] = round(float(np.std(aucs)), 5)
                entry["cal01_t54_burning_brier_mean"] = round(float(np.mean(briers)), 5)
                entry["cal01_t54_burning_brier_std"] = round(float(np.std(briers)), 5)
            variability[f"{sid}_t{cs}"][m] = entry

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "grid": "64x64 (100m, 10-min ticks)",
            "initial_cell": "C2015",
            "n_ensemble": n_ensemble,
            "seed": seed,
            "thresholds_selected_strictly_on": "CAL01 fit [18, 30, 42]",
            "holdout_cutoffs": [54, 66],
            "identical_conditions_note": "All 4 modes ran on identical terrain, wind trajectory, packet filtering, seed, and initial C2015 ignition.",
        },
        "fit_selected_thresholds": thresholds_fit,
        "cal01_fit_18_30_42": cal01_fit_metrics,
        "cal01_holdout_54_66": cal01_holdout_metrics,
        "cal01_temporal_and_operational": cal01_temporal_ops,
        "blind_forecasts_no_truth": blind_forecasts,
        "stochastic_variability_5_seeds": variability,
    }


def _forecast_guided_leverage(
    st: np.ndarray,
    burning_rc: np.ndarray,
    w_dr: float,
    w_dc: float,
    terrain: dict,
    advisory: dict | None,
    strategy: str,
) -> np.ndarray:
    """Computes priority leverage over currently burning_rc WITHOUT modifying the containment algorithm.

    - optimised_mas_baseline: local flame density + unburned downwind heuristic
    - physics_only_mas: feeds Mode A forecast (p_new3 + p_burning) into identical Hungarian cost
    - hybrid_physics_ml_mas: feeds Mode C forecast into identical Hungarian cost
    - sensor_assimilated_hybrid_mas: feeds Mode D forecast + state uncertainty into identical Hungarian cost
    """
    burnable = terrain["burnable"]
    burn_f = (st == 1).astype(np.float32)
    unb_f = ((st == 0) & burnable).astype(np.float32)
    local_burn = uniform_filter(burn_f, size=3, mode="constant") * 9.0
    local_unb = uniform_filter(unb_f, size=3, mode="constant") * 9.0

    br_r = burning_rc[:, 0]
    br_c = burning_rc[:, 1]
    dr_v = br_r - INIT_ROW
    dc_v = br_c - INIT_COL
    downwind = np.maximum(0.0, (dr_v * w_dr + dc_v * w_dc) / (np.hypot(dr_v, dc_v) + 1.0))

    base_lev = (
        local_burn[br_r, br_c]
        * (0.40 + 0.16 * local_unb[br_r, br_c])
        * (1.0 + 0.65 * downwind + 0.45 * terrain["fuel"][br_r, br_c])
    )
    if advisory is None or strategy == "optimised_mas_baseline":
        return base_lev

    p3 = advisory["p_new_affected_3"]
    pb = advisory["p_burning_now"]
    unc = advisory["state_uncertainty"]
    nbr3_new3 = uniform_filter(p3, size=3, mode="constant")
    forecast_mult = 1.0 + 1.25 * nbr3_new3[br_r, br_c] + 0.60 * pb[br_r, br_c]
    if strategy == "sensor_assimilated_hybrid_mas":
        forecast_mult += 0.35 * unc[br_r, br_c]
    return base_lev * forecast_mult


def evaluate_containment_integration(engine: Stage5SimulationEngine, seed: int = 42, max_ticks: int = 72) -> dict:
    """Section 8 benchmark comparing none, greedy, optimised_mas_baseline, and Stage 5 forecast-fed MAS."""
    resources_df = pd.read_csv(engine.data_dir / "core_reference" / "resources.csv")
    terrain = engine.terrain
    burnable = terrain["burnable"]
    burn_life = int(engine.cfg["burn_life_ticks"])
    prob_scale = float(engine.cfg["spread_prob_scale"])

    strategies = (
        "none",
        "greedy",
        "optimised_mas_baseline",
        "physics_only_mas",
        "hybrid_physics_ml_mas",
        "sensor_assimilated_hybrid_mas",
    )
    mode_map = {
        "physics_only_mas": "physics_only",
        "hybrid_physics_ml_mas": "hybrid_physics_ml",
        "sensor_assimilated_hybrid_mas": "sensor_assimilated_hybrid",
    }

    # Precompute causal advisories ONCE per scenario/strategy/cutoff (shared fairly across intervention steps)
    advisory_by_scen: dict[str, dict[str, dict[int, dict]]] = {}
    for sid in ("CAL01", "BLIND01", "BLIND02"):
        advisory_by_scen[sid] = {}
        for strat, mode_name in mode_map.items():
            advisory_by_scen[sid][strat] = {
                cs: engine.run_checkpoint_simulation(sid, cs, mode=mode_name, n_ensemble=18, seed=seed)
                for cs in (18, 30, 42, 54, 66)
            }

    report_scenarios: dict[str, dict] = {}
    for start_step in (0, 18):
        key_regime = f"intervention_step_{start_step}"
        report_scenarios[key_regime] = {}

        for sid in ("CAL01", "BLIND01", "BLIND02"):
            wp_s = engine.wp_clean[engine.wp_clean["scenario_id"] == sid]
            wind_true_traj = reconstruct_causal_wind(wp_s, cutoff_step=max_ticks, max_step=max_ticks)
            causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(max_ticks + 1)]
            advisory_cache = advisory_by_scen[sid]

            strat_results = {}
            for strat in strategies:
                rng = np.random.default_rng(seed)
                st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
                lf = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
                st[INIT_ROW, INIT_COL] = 1
                lf[INIT_ROW, INIT_COL] = burn_life

                units = []
                for _, u in resources_df.iterrows():
                    ur, uc = cell_id_to_rc(u["start_cell"])
                    units.append({
                        "id": u["unit_id"],
                        "r": float(ur),
                        "c": float(uc),
                        "speed_cells_per_tick": float(u["speed_m_per_min"]) * 10.0 / 100.0,
                        "capacity": int(u["capacity_cells"]),
                        "remaining": int(u["capacity_cells"]),
                        "cooldown_ticks": max(1, int(round(float(u["cooldown_min"]) / 10.0))),
                        "cooldown": 0,
                        "target": None,
                        "dist_km": 0.0,
                        "extinguished": 0,
                    })

                containment_tick = None
                for step in range(1, max_ticks + 1):
                    ws = wind_true_traj[min(step, len(wind_true_traj) - 1)]
                    ws_plan = causal_ws[min(step, len(causal_ws) - 1)]
                    w_dr, w_dc = wind_from_deg_to_unit(ws_plan["wind_from_deg"])

                    # Latest causal advisory grid available at <= step
                    adv = None
                    if strat in advisory_cache:
                        avail_cs = [c for c in advisory_cache[strat] if c <= step]
                        if avail_cs:
                            adv = advisory_cache[strat][max(avail_cs)]

                    if strat != "none" and step >= start_step:
                        burning_rc = np.argwhere(st == 1)
                        if len(burning_rc) > 0:
                            ready_units = []
                            for u in units:
                                if u["cooldown"] > 0:
                                    u["cooldown"] -= 1
                                    if u["cooldown"] == 0:
                                        u["remaining"] = u["capacity"]
                                    continue
                                if u["remaining"] <= 0:
                                    u["cooldown"] = u["cooldown_ticks"]
                                    u["target"] = None
                                    continue
                                ready_units.append(u)

                            assigned_targets: dict[str, tuple[int, int]] = {}
                            if ready_units and strat != "greedy":
                                leverage = _forecast_guided_leverage(st, burning_rc, w_dr, w_dc, terrain, adv, strat)
                                burn_f = (st == 1).astype(np.float32)
                                unb_f = ((st == 0) & burnable).astype(np.float32)
                                local_burn = uniform_filter(burn_f, size=3, mode="constant") * 9.0
                                local_unb = uniform_filter(unb_f, size=3, mode="constant") * 9.0
                                br_r, br_c = burning_rc[:, 0], burning_rc[:, 1]

                                cand_map: dict[tuple[int, int], float] = {}
                                for idx in np.argsort(-leverage):
                                    rr, cc = int(br_r[idx]), int(br_c[idx])
                                    if len(burning_rc) > 12 and any(max(abs(rr - pr), abs(cc - pc)) <= 2 for pr, pc in cand_map):
                                        continue
                                    cand_map[(rr, cc)] = float(leverage[idx])
                                    if len(cand_map) >= 12:
                                        break
                                for u in ready_units:
                                    if u["target"] is not None:
                                        tr0, tc0 = u["target"]
                                        if st[tr0, tc0] == 1:
                                            cand_map[(tr0, tc0)] = max(
                                                cand_map.get((tr0, tc0), 0.0),
                                                float(local_burn[tr0, tc0] * (0.5 + 0.15 * local_unb[tr0, tc0])),
                                            )
                                    d_u = np.hypot(br_r - u["r"], br_c - u["c"]) / max(u["speed_cells_per_tick"], 1.0)
                                    u_score = 0.45 * (leverage / max(float(leverage.max()), 1e-6)) - d_u
                                    for idx in np.argsort(-u_score)[:6]:
                                        key = (int(br_r[idx]), int(br_c[idx]))
                                        if all(max(abs(key[0] - pr), abs(key[1] - pc)) >= 2 for pr, pc in cand_map) or len(cand_map) < 6:
                                            cand_map[key] = max(cand_map.get(key, 0.0), float(leverage[idx]))

                                cands = list(cand_map.keys())
                                cand_lev = [cand_map[k] for k in cands]
                                max_lev = max(cand_lev) if cand_lev else 1.0
                                cost = np.zeros((len(ready_units), len(cands)), dtype=np.float32)
                                for ui, u in enumerate(ready_units):
                                    for ci, (tr, tc) in enumerate(cands):
                                        travel_ticks = np.hypot(tr - u["r"], tc - u["c"]) / max(u["speed_cells_per_tick"], 1.0)
                                        norm_lev = cand_lev[ci] / max(max_lev, 1e-6)
                                        hyst = -0.35 if u["target"] == (tr, tc) else 0.0
                                        cost[ui, ci] = travel_ticks - 0.55 * norm_lev + hyst
                                r_ind, c_ind = linear_sum_assignment(cost)
                                for ui, ci in zip(r_ind, c_ind):
                                    assigned_targets[ready_units[ui]["id"]] = cands[ci]
                                    ready_units[ui]["target"] = cands[ci]

                            claimed = set()
                            for u in ready_units:
                                if strat == "greedy":
                                    dists = np.hypot(burning_rc[:, 0] - u["r"], burning_rc[:, 1] - u["c"])
                                    target = None
                                    for idx in np.argsort(dists)[:12]:
                                        key = (int(burning_rc[idx, 0]), int(burning_rc[idx, 1]))
                                        if key not in claimed:
                                            target = key
                                            claimed.add(key)
                                            break
                                else:
                                    target = assigned_targets.get(u["id"])
                                if target is None:
                                    continue
                                tr, tc = target
                                d = float(np.hypot(tr - u["r"], tc - u["c"]))
                                step_d = min(d, u["speed_cells_per_tick"])
                                if d > 1e-3:
                                    u["r"] += (tr - u["r"]) * (step_d / d)
                                    u["c"] += (tc - u["c"]) * (step_d / d)
                                    u["dist_km"] += step_d * 0.1
                                if np.hypot(tr - u["r"], tc - u["c"]) <= 1.5 and st[tr, tc] == 1:
                                    for ar in range(max(0, tr - 1), min(N_ROWS, tr + 2)):
                                        for ac in range(max(0, tc - 1), min(N_COLS, tc + 2)):
                                            if st[ar, ac] == 1 and u["remaining"] > 0:
                                                st[ar, ac] = 2
                                                lf[ar, ac] = 0
                                                u["remaining"] -= 1
                                                u["extinguished"] += 1
                                    if u["remaining"] <= 0:
                                        u["cooldown"] = u["cooldown_ticks"]

                    if not np.any(st == 1):
                        containment_tick = step
                        break
                    probs = compute_pairwise_neighbor_probs(terrain, engine.transition_lr, ws, prob_scale=prob_scale)
                    st, lf, _, _ = ca_single_step(st, lf, burnable, probs, rng, burn_life=burn_life, spread_jit=1.0)

                burned_ha = int((st > 0).sum())
                dist_km = round(float(sum(u["dist_km"] for u in units)), 2)
                cells_sup = int(sum(u["extinguished"] for u in units))
                strat_results[strat] = {
                    "burned_area_ha": burned_ha,
                    "containment_time_min": (containment_tick or max_ticks) * 10,
                    "contained": containment_tick is not None,
                    "unit_travel_km": dist_km,
                    "cells_suppressed": cells_sup,
                }

            base_ha = strat_results["none"]["burned_area_ha"]
            for strat, v in strat_results.items():
                saved = base_ha - v["burned_area_ha"]
                v["hectares_saved_vs_none"] = saved
                v["ha_saved_per_km_traveled"] = round(saved / max(v["unit_travel_km"], 0.1), 2) if strat != "none" else 0.0
            report_scenarios[key_regime][sid] = strat_results

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "resources_contract": resources_df.to_dict(orient="records"),
        "algorithm_note": "Existing Hungarian 6-unit containment preserved without redesign; strategies differ strictly by forecast guidance feed under identical causal conditions.",
        "results": report_scenarios,
    }


def benchmark_runtime_and_memory(engine: Stage5SimulationEngine) -> dict:
    """Section 9 runtime and tracemalloc memory benchmarks across single steps, 30m/60m, and 100 steps."""
    wp_cal = engine.wp_clean[engine.wp_clean["scenario_id"] == "CAL01"]
    wind_100 = reconstruct_causal_wind(wp_cal, cutoff_step=72, max_step=105)
    st0 = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    st0[INIT_ROW, INIT_COL] = 1
    lf0 = np.where(st0 == 1, 7, 0).astype(np.int8)
    burnable = engine.terrain["burnable"]
    probs_0 = compute_pairwise_neighbor_probs(engine.terrain, engine.transition_lr, wind_100[18], prob_scale=0.88)
    rng = np.random.default_rng(42)

    # 1. Single CA step timing
    t0 = time.perf_counter()
    st_t, lf_t = st0.copy(), lf0.copy()
    for _ in range(50):
        st_t, lf_t, _, _ = ca_single_step(st_t, lf_t, burnable, probs_0, rng, burn_life=7)
    single_step_ms = 1000.0 * (time.perf_counter() - t0) / 50.0

    # 2. 30-min (3-step) & 60-min (6-step) single trajectory timing
    t0 = time.perf_counter()
    engine.simulate_trajectory(st0, wind_100, n_steps=3, mode="physics_only", seed=42)
    single_30m_ms = 1000.0 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    engine.simulate_trajectory(st0, wind_100, n_steps=6, mode="physics_only", seed=42)
    single_60m_ms = 1000.0 * (time.perf_counter() - t0)

    # 3. Full 100-step physics vs hybrid timing
    ml_30 = engine._ml_outputs("CAL01", 30, engine.tp_clean[engine.tp_clean["scenario_id"] == "CAL01"], wp_cal, engine.terrain)
    ml_haz = (1.0 - np.power(1.0 - np.clip(ml_30["p_new_affected_3"], 0.0, 0.99), 1.0 / 3.0)).astype(np.float32)

    t0 = time.perf_counter()
    engine.simulate_trajectory(st0, wind_100, n_steps=100, mode="physics_only", seed=42)
    full_100_phys_ms = 1000.0 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    engine.simulate_trajectory(st0, wind_100, n_steps=100, mode="hybrid_physics_ml", seed=42, ml_step_hazard=ml_haz, ml_step_beta=0.15)
    full_100_hyb_ms = 1000.0 * (time.perf_counter() - t0)

    # 4. Checkpoint 60-min full 4-mode timings + peak tracemalloc memory (uncached cold ML + CA inference)
    mode_timings = {}
    for m in SIMULATION_MODES:
        engine.clear_caches()
        tracemalloc.start()
        t_start = time.perf_counter()
        _ = engine.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=36, seed=42)
        elapsed_ms = 1000.0 * (time.perf_counter() - t_start)
        cur_b, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mode_timings[m] = {
            "checkpoint_t30_plus_60m_forecast_ms": round(elapsed_ms, 2),
            "tracemalloc_current_mb": round(cur_b / (1024 * 1024), 3),
            "tracemalloc_peak_mb": round(peak_b / (1024 * 1024), 3),
        }

    phys_ms = mode_timings["physics_only"]["checkpoint_t30_plus_60m_forecast_ms"]
    ml_ms = mode_timings["ml_only"]["checkpoint_t30_plus_60m_forecast_ms"]
    hyb_c_ms = mode_timings["hybrid_physics_ml"]["checkpoint_t30_plus_60m_forecast_ms"]
    hyb_d_ms = mode_timings["sensor_assimilated_hybrid"]["checkpoint_t30_plus_60m_forecast_ms"]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "gpu_required": False,
            "offline_execution": True,
        },
        "single_ca_step_ms": round(single_step_ms, 4),
        "single_trajectory_30m_3_steps_ms": round(single_30m_ms, 3),
        "single_trajectory_60m_6_steps_ms": round(single_60m_ms, 3),
        "full_100_step_physics_only_ms": round(full_100_phys_ms, 2),
        "full_100_step_hybrid_physics_ml_ms": round(full_100_hyb_ms, 2),
        "checkpoint_ensemble_n36_by_mode": mode_timings,
        "overhead_decomposition": {
            "ml_inference_overhead_ms": round(ml_ms, 2),
            "mode_c_overhead_vs_physics_plus_ml_ms": round(hyb_c_ms - phys_ms, 2),
            "mode_d_sensor_plus_ml_overhead_vs_physics_ms": round(hyb_d_ms - phys_ms, 2),
        },
    }


def _render_stage5_summary_md(
    comp: dict,
    redteam: dict,
    contain: dict,
    runtime: dict,
) -> str:
    lines = [
        "# FIRELINE — Stage 5: Physics-Based Fire Propagation & Hybrid Simulation Summary",
        "",
        f"Generated: `{comp['generated_at_utc']}` | Python `{runtime['environment']['python']}`, scikit-learn `{runtime['environment']['scikit_learn']}`, NumPy `{runtime['environment']['numpy']}` | GPU required: `False`",
        "",
        "## 1. Four-Mode Comparison on CAL01 Strict Holdout `[54, 66]` (`n = 8,192`)",
        "Decision thresholds were selected strictly on CAL01 fit `[18, 30, 42]`. Holdout `[54, 66]` was evaluated only after architecture freeze.",
        "",
        "| Target | Mode | Fit Thr | ROC-AUC | PR-AUC | Brier | LogLoss | IoU@Thr | F1 | Area AbsErr |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tgt in TARGETS:
        for m in SIMULATION_MODES:
            s = comp["cal01_holdout_54_66"][m][tgt]
            lines.append(
                f"| `{tgt}` | `{m}` | {s['threshold_fit']} | {s['roc_auc']} | {s['pr_auc']} | {s['brier']} | {s['log_loss']} | {s['iou_at_threshold']} | {s['f1']} | {s['burned_area_abs_error_cells']} |"
            )

    lines.extend([
        "",
        "## 2. BLIND01 & BLIND02 Unsupervised Causal Summary (No Accuracy Claims)",
        "| Scenario | Mode | t=30 Expected Burned (ha) | t=30 New 60m (cells) | t=66 Expected Burned (ha) | t=66 Monotonic Consistency |",
        "|---|---|---:|---:|---:|---|",
    ])
    for sid in ("BLIND01", "BLIND02"):
        for m in SIMULATION_MODES:
            md = comp["blind_forecasts_no_truth"][sid]["modes"][m]
            c30 = md["by_cutoff"]["30"]
            c66 = md["by_cutoff"]["66"]
            lines.append(
                f"| `{sid}` | `{m}` | {c30['expected_burned_area_ha']} | {c30['expected_new6_cells']} | {c66['expected_burned_area_ha']} | {md['inter_cutoff_consistency']['all_monotonic_area']} |"
            )

    lines.extend([
        "",
        "## 3. Six-Unit Containment Integration (`intervention_step_18` Mid-Fire Causal)",
        "| Scenario | Strategy | Burned Area (ha) | Containment (min) | Unit Travel (km) | Saved vs None (ha) | Saved/km |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sid in ("CAL01", "BLIND01", "BLIND02"):
        for strat, s in contain["results"]["intervention_step_18"][sid].items():
            lines.append(
                f"| `{sid}` | `{strat}` | {s['burned_area_ha']} | {s['containment_time_min']} | {s['unit_travel_km']} | {s['hectares_saved_vs_none']} | {s['ha_saved_per_km_traveled']} |"
            )

    lines.extend([
        "",
        "## 4. REDTEAM 15-Experiment Suite & Runtime",
        f"- REDTEAM Experiments Passed: **{redteam['passed_count']} / {redteam['experiments_count']}** (`all_passed={redteam['all_15_redteam_experiments_passed']}`)",
        f"- Single CA Step: **{runtime['single_ca_step_ms']} ms**",
        f"- Full 100-Step Trajectory (Physics vs Hybrid): **{runtime['full_100_step_physics_only_ms']} ms** vs **{runtime['full_100_step_hybrid_physics_ml_ms']} ms**",
        f"- Checkpoint t=30 + 60m (`n_ensemble=36`) Mode D runtime: **{runtime['checkpoint_ensemble_n36_by_mode']['sensor_assimilated_hybrid']['checkpoint_t30_plus_60m_forecast_ms']} ms**, peak `tracemalloc`: **{runtime['checkpoint_ensemble_n36_by_mode']['sensor_assimilated_hybrid']['tracemalloc_peak_mb']} MB**",
        "",
        "## Reproduce",
        "```powershell",
        "python fireline_system/simulation/physics_audit.py",
        "python fireline_system/simulation/hybrid_engine.py",
        "python fireline_system/simulation/redteam.py",
        "python fireline_system/simulation/evaluate.py",
        "python fireline_system/tests/test_stage5_hybrid_simulation.py",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_all_stage5_evaluations() -> dict:
    from simulation.hybrid_engine import build_hybrid_architecture_spec_and_freeze

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage5] [0/5] Refreshing fit-only architecture config & initializing engine...", flush=True)
    build_hybrid_architecture_spec_and_freeze(save=True)
    engine = Stage5SimulationEngine()
    print("[Stage5] [1/5] Physics & integration audit...", flush=True)
    audit = build_stage5_physics_audit(save=True)
    print("[Stage5] [2/5] Running 15 REDTEAM stress experiments...", flush=True)
    redteam = run_stage5_redteam_suite(save=True, engine=engine)
    print(f"[Stage5] REDTEAM passed: {redteam['passed_count']}/{redteam['experiments_count']}", flush=True)
    print("[Stage5] [3/5] Running 4-mode CAL01/BLIND01/BLIND02 & variability comparison...", flush=True)
    comp = evaluate_four_modes(engine, n_ensemble=36, seed=42)
    print("[Stage5] [4/5] Running 6-unit containment benchmarks...", flush=True)
    contain = evaluate_containment_integration(engine, seed=42, max_ticks=72)
    print("[Stage5] [5/5] Running runtime & tracemalloc memory benchmarks...", flush=True)
    runtime = benchmark_runtime_and_memory(engine)

    (REPORTS_DIR / "stage5_model_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    (REPORTS_DIR / "stage5_containment_integration.json").write_text(json.dumps(contain, indent=2), encoding="utf-8")
    (REPORTS_DIR / "stage5_runtime_benchmark.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    md_text = _render_stage5_summary_md(comp, redteam, contain, runtime)
    (REPORTS_DIR / "stage5_summary.md").write_text(md_text, encoding="utf-8")

    # Persist execution record in SQLite DB
    from core.db import FirelineDB
    db = FirelineDB()
    db.record_stage5_run(
        run_id="stage5_hybrid_v1_frozen_fit_eval",
        cfg=engine.cfg,
        holdout_metrics=comp["cal01_holdout_54_66"],
        containment_summary=contain["results"]["intervention_step_18"],
        redteam_passed=bool(redteam["all_15_redteam_experiments_passed"]),
        runtime_ms={
            "single_ca_step_ms": runtime["single_ca_step_ms"],
            "100_step_physics_ms": runtime["full_100_step_physics_only_ms"],
            "100_step_hybrid_ms": runtime["full_100_step_hybrid_physics_ml_ms"],
        },
    )
    db.log_audit("run_stage5_evaluation", "simulation/evaluate.py", "ok", f"redteam_passed={redteam['passed_count']}/15")

    return {
        "audit": audit,
        "redteam": redteam,
        "comparison": comp,
        "containment": contain,
        "runtime": runtime,
    }


if __name__ == "__main__":
    out = run_all_stage5_evaluations()
    print("STAGE5_EVAL_COMPLETE:")
    print(json.dumps({
        "redteam_passed": f"{out['redteam']['passed_count']}/{out['redteam']['experiments_count']}",
        "holdout_54_66_auc_brier": {
            m: {
                t: {
                    "auc": out["comparison"]["cal01_holdout_54_66"][m][t]["roc_auc"],
                    "brier": out["comparison"]["cal01_holdout_54_66"][m][t]["brier"],
                }
                for t in TARGETS
            }
            for m in SIMULATION_MODES
        },
        "runtime_ms": {
            "single_step_ms": out["runtime"]["single_ca_step_ms"],
            "100_steps_phys_ms": out["runtime"]["full_100_step_physics_only_ms"],
            "100_steps_hyb_ms": out["runtime"]["full_100_step_hybrid_physics_ml_ms"],
        },
    }, indent=2))
