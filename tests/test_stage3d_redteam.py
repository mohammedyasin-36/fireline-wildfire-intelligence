"""Stage 3D Automated Red-Team Invariant Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from state_estimation.redteam_validation import (
    REDTEAM_JSON_PATH,
    REDTEAM_MD_PATH,
    run_stage3d_validation,
)


def test_stage3d_redteam_all_gates():
    rep = run_stage3d_validation(regenerate_stage3=False)
    assert REDTEAM_JSON_PATH.exists() and REDTEAM_MD_PATH.exists()

    # Task 1: strict fit-CV threshold (< 0.50 due to low prevalence) improves recall/F1 on holdout
    t1 = rep["task1_burning_f1_investigation"]
    assert t1["holdout_at_default_0_50"]["roc_auc"] > 0.78
    assert t1["fit_cv_selected_threshold"] < 0.50
    assert t1["holdout_at_fit_cv_threshold"]["f1"] > t1["holdout_at_default_0_50"]["f1"] + 0.25
    assert len(t1["holdout_calibration_curve"]) >= 3

    # Task 2: bit-identical features & outputs under future corruption
    for sid in ("CAL01", "BLIND01"):
        t2 = rep["task2_temporal_causality"][sid]
        assert t2["all_31_features_including_spatial_smoothing_bit_identical"] is True
        assert t2["all_4_estimator_outputs_bit_identical"] is True

    # Task 3: spatial stress patterns behave physically & unobserved != 0 when surrounded
    syn = rep["task3_redteam_spatial_patterns"]["synthetic_stress_patterns"]
    assert syn["1_isolated_missing_cells"]["mean_est_aff"] > 0.35
    assert syn["2_large_12x12_contiguous_blackout"]["border_missing_mean_est_burn"] > syn["2_large_12x12_contiguous_blackout"]["deep_interior_missing_mean_est_burn"]
    assert syn["2_large_12x12_contiguous_blackout"]["deep_interior_missing_mean_est_burn"] > syn["3_entirely_unobserved_neighborhood"]["mean_est_burn"]
    assert syn["3_entirely_unobserved_neighborhood"]["mean_est_burn"] < 0.15
    assert syn["4_conflicting_sensor_neighborhood"]["mean_disagreement"] > 0.30
    assert syn["5_delayed_observations_gate"]["at_cutoff_34_after_arrival_est_burn"] > syn["5_delayed_observations_gate"]["at_cutoff_30_before_arrival_est_burn"]

    # Task 4: uncertainty monotonicity strictly passes all 3 axes
    mt = rep["task4_uncertainty_validation"]["monotonicity_tests"]
    assert mt["coverage_decrease_increases_uncertainty"]["passed"] is True
    assert mt["disagreement_increase_increases_uncertainty"]["passed"] is True
    assert mt["age_increase_increases_uncertainty"]["passed"] is True
    print("[PASS] Stage 3D Red-Team Validation gates all verified")


if __name__ == "__main__":
    test_stage3d_redteam_all_gates()
