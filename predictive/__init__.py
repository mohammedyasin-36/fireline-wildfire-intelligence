"""Stage 4: Predictive AI Engine (Transition Model + 0/30/60-Min Wildfire Forecasting)."""

from predictive.transition_model import (
    TRANSITION_FEATURES,
    TRANSITION_MODEL_PATH,
    load_transition_bundle,
    predict_transition_probs,
    train_and_compare_transition_models,
)
from predictive.features import (
    STAGE4_FEATURE_SCHEMA,
    STAGE4_FEATURE_COLS,
    build_stage4_checkpoint_features,
    compute_causal_loco_state_features,
)
from predictive.engine import (
    PREDICTIVE_MODEL_DIR,
    PredictiveEngine,
    TARGETS,
    TARGET_HORIZONS,
)
from predictive.integration import Stage4RuntimeService, load_stage4_reports_summary

__all__ = [
    "TRANSITION_FEATURES",
    "TRANSITION_MODEL_PATH",
    "load_transition_bundle",
    "predict_transition_probs",
    "train_and_compare_transition_models",
    "STAGE4_FEATURE_SCHEMA",
    "STAGE4_FEATURE_COLS",
    "build_stage4_checkpoint_features",
    "compute_causal_loco_state_features",
    "PREDICTIVE_MODEL_DIR",
    "PredictiveEngine",
    "TARGETS",
    "TARGET_HORIZONS",
    "Stage4RuntimeService",
    "load_stage4_reports_summary",
]
