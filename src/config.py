# ==========================================================
# CONFIG FILE — 100% MATCHES utils.py REQUIREMENTS
# ==========================================================

from pathlib import Path

# ----------------------------------------------------------
# ROOT PATHS
# ----------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
RAW_DIR = DATA_DIR / "Raw"
RAW_DATA_TRAIN_PATH = DATA_DIR / "Raw" / "train.csv"
RAW_DATA_TEST_PATH = DATA_DIR / "Raw" / "test.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned" / "data_cleaned.pkl"

RESULTS_DIR = ROOT / "results"
TRAIN_RESULTS_DIR = RESULTS_DIR / "train"
TEST_RESULTS_DIR = RESULTS_DIR / "test"

TRAIN_PLOT_DIR = TRAIN_RESULTS_DIR / "plot"
TEST_PLOT_DIR = TEST_RESULTS_DIR / "plot"

MODELS_DIR = RESULTS_DIR / "models"
TRANSFORMERS_DIR = ROOT / "transformers"

TABLEAU_DATA_TEST_PATH = ROOT / "Tableau" / "prediction_data.csv"

CALIBRATED_THRESHOLDS_FILE = MODELS_DIR / "calibrated_thresholds.json"
COMBINED_RESULTS_FILE = TRAIN_RESULTS_DIR / "combined_model_results.csv"
MODEL_RESULTS_SUMMARY_FILE = TEST_RESULTS_DIR / "models_prediction_summary.csv"
PREDICTION_OUTPUT_FILE = TEST_RESULTS_DIR / "prediction_data.csv"


# ----------------------------------------------------------
# GENERAL SETTINGS
# ----------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.25      # 25% of train_full
CORR_THRESHOLD = 0.80


# ----------------------------------------------------------
# PREPROCESSING
# ----------------------------------------------------------
ONE_HOT_ENCODER_PARAMS = {
    "handle_unknown": "ignore",
    "sparse_output": False
}

SMOTE_PARAMS = {
    "sampling_strategy": 0.25,
    "k_neighbors": 3
}

# ----------------------------------------------------------
# THRESHOLD GRID SEARCH
# ----------------------------------------------------------
THRESHOLD_SEARCH = {
    "start": 0.05,
    "end": 0.95,
    "step": 0.05
}

# ----------------------------------------------------------
# BASELINE MODELS
# ----------------------------------------------------------
RF_BASELINE_PARAMS = {
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "class_weight": None,
    "n_jobs": -1
}

XGB_BASELINE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1
}

LGBM_BASELINE_PARAMS = {
    "random_state": RANDOM_STATE,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": -1,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "metric": "binary_logloss",
    "n_jobs": -1,
    "verbose": -1
}

# ----------------------------------------------------------
# SMOTE MODELS
# ----------------------------------------------------------
RF_SMOTE_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

XGB_SMOTE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1
}

LGBM_SMOTE_PARAMS = {
    "random_state": RANDOM_STATE,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": -1,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "metric": "binary_logloss",
    "n_jobs": -1,
    "verbose": -1
}

# ----------------------------------------------------------
# RANDOM SEARCH SPACES
# ----------------------------------------------------------
RF_SEARCH_SPACE = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [None, 10, 15, 20],
    "model__min_samples_split": [2, 4, 6, 8],
}

XGB_SEARCH_SPACE = {
    "model__learning_rate": [0.02, 0.05, 0.1],
    "model__max_depth": [3, 4, 5, 6],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    "model__n_estimators": [200, 300, 400],
}

LGBM_SEARCH_SPACE = {
    "model__learning_rate": [0.02, 0.05, 0.1],
    "model__num_leaves": [31, 40, 50, 60],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    "model__n_estimators": [200, 300, 400],
}


# ----------------------------------------------------------
# RandomizedSearchCV settings
# ----------------------------------------------------------
RANDOM_SEARCH_PARAMS = {
    "n_iter": 20,
    "scoring": "f1",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbose": 1,
    "refit": True
}

CV_SETTINGS = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": RANDOM_STATE
}
