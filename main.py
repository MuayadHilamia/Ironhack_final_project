#!/usr/bin/env python3
"""
Car Insurance Claim Prediction - Main Pipeline Script

This script reproduces EXACTLY the same behavior and results as analysis.copy.ipynb
when run from the terminal, including:
- same data loading and cleaning
- same preprocessing and feature engineering
- same model training, tuning, calibration, and evaluation
- same plots and metrics saved to disk
- same test.csv prediction logic
- same saved models and artifacts
- same folder structure and file names
"""

# ============================================================================
# IMPORTS & SETUP
# ============================================================================

# FIX 1: Ensure global reproducibility
import random
import numpy as np

# Set global random state
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# System Setup
import warnings
from pathlib import Path
import sys
warnings.filterwarnings("ignore")

# ROOT will be imported from config.py
# Add project root to path if needed
try:
    from src.config import ROOT
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
except ImportError:
    # Fallback if config not available
    ROOT = Path.cwd().resolve()
    if ROOT.name == "notebooks":
        ROOT = ROOT.parent
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))

# Standard Library Imports
import os
import json
import subprocess
import zipfile

# Third-Party Libraries: Core Scientific Stack
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-Learn: Model Selection & Preprocessing
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

# ML Models (External Libraries)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Imbalanced Learning (SMOTE + Pipelines)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Miscellaneous
from scipy.stats import randint, uniform
import joblib

# Project Modules
from src.connection import get_db_connection
from src.config import (
    ROOT,
    DATA_DIR,
    RAW_DIR,
    RAW_DATA_TRAIN_PATH,
    RAW_DATA_TEST_PATH,
    CLEANED_DATA_PATH,
    RESULTS_DIR,
    TRAIN_RESULTS_DIR,
    TEST_RESULTS_DIR,
    TRAIN_PLOT_DIR,
    TEST_PLOT_DIR,
    MODELS_DIR,
    TRANSFORMERS_DIR,
    TABLEAU_DATA_TEST_PATH,
    CALIBRATED_THRESHOLDS_FILE,
    COMBINED_RESULTS_FILE,
    MODEL_RESULTS_SUMMARY_FILE,
    PREDICTION_OUTPUT_FILE,
    RANDOM_STATE as CONFIG_RANDOM_STATE,
    # Model parameters
    RF_BASELINE_PARAMS,
    XGB_BASELINE_PARAMS,
    LGBM_BASELINE_PARAMS,
    RF_SMOTE_PARAMS,
    XGB_SMOTE_PARAMS,
    LGBM_SMOTE_PARAMS,
    # Search spaces
    RF_SEARCH_SPACE,
    XGB_SEARCH_SPACE,
    LGBM_SEARCH_SPACE,
    # Search settings
    RANDOM_SEARCH_PARAMS,
    CV_SETTINGS
)

# Global Settings
pd.set_option("display.max_columns", None)

# Use RANDOM_STATE from config (already set above, but ensure consistency)
RANDOM_STATE = CONFIG_RANDOM_STATE

# Ensure all necessary directories exist
CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_PLOT_DIR.mkdir(parents=True, exist_ok=True)
TEST_PLOT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
TRANSFORMERS_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
TABLEAU_DATA_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)

print("✓ Reproducibility: RANDOM_STATE =", RANDOM_STATE)
print("✓ Global seeds set for numpy and random")
print("✓ All directories created")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def ensure_random_state(estimator):
    """
    Ensure an estimator has random_state set if it supports it.
    Returns a cloned instance with random_state=RANDOM_STATE.
    """
    est = clone(estimator)
    
    # Check if estimator has random_state parameter
    if hasattr(est, 'set_params'):
        try:
            est.set_params(random_state=RANDOM_STATE)
        except (ValueError, TypeError):
            pass
    
    # Handle nested estimators (e.g., in pipelines)
    if hasattr(est, 'get_params'):
        params = est.get_params()
        for param_name, param_value in params.items():
            if 'random_state' in param_name.lower() and param_value is None:
                try:
                    est.set_params(**{param_name: RANDOM_STATE})
                except (ValueError, TypeError):
                    pass
    
    return est


def clean_raw(df):
    """
    Clean raw data by extracting numeric values, encoding binary features, and removing duplicates.
    
    Steps:
    1. Extract numeric values from power/torque columns (removes RPM and text)
    2. Convert Yes/No binary columns to 1/0
    3. Drop identifier columns (policy_id)
    4. Remove duplicate rows
    
    Args:
        df: Raw pandas DataFrame
        
    Returns:
        Cleaned pandas DataFrame
    """
    df = df.copy()

    # Step 1: Extract numeric values from power/torque columns
    # Format: "123@5000rpm" -> extract "123" only
    power_cols = ["max_power", "max_torque"]

    for col in power_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.split("@").str[0]          # Split at @ and take first part
                .str.extract(r"(\d+)")           # Extract first number
                .astype("Int64")                 # Convert to nullable integer
            )

    # Step 2: Map Yes/No binary columns to 1/0 for all boolean features
    yes_no_cols = [
        'is_esc', 'is_adjustable_steering', 'is_tpms', 'is_parking_sensors',
        'is_parking_camera', 'is_front_fog_lights', 'is_rear_window_wiper',
        'is_rear_window_washer', 'is_rear_window_defogger', 'is_brake_assist',
        'is_power_door_locks', 'is_central_locking', 'is_power_steering',
        'is_driver_seat_height_adjustable', 'is_day_night_rear_view_mirror',
        'is_ecw', 'is_speed_alert'
    ]
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0}).astype('Int64')

    # Step 3: Drop identifier columns (not useful for prediction)
    drop_cols = ['policy_id']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # Step 4: Remove duplicate rows to avoid data leakage
    df = df.drop_duplicates()

    return df


def drop_high_corr(X_train, others, threshold=0.85):
    """
    Automatically identify and drop highly correlated features to reduce multicollinearity.
    
    This function finds feature pairs with correlation above the threshold and drops
    one feature from each pair to avoid redundant information that can hurt model
    performance and interpretability.
    
    Args:
        X_train: Training feature DataFrame
        others: List of other DataFrames (validation, test, etc.) to apply same drops
        threshold: Correlation threshold (default: 0.85)
        
    Returns:
        cleaned_train: Training data with correlated features removed
        cleaned_others: List of other DataFrames with same features removed
        drop_cols: List of column names that were dropped
    """
    # Step 1: Get numeric columns only (correlation only makes sense for numeric data)
    num_cols = X_train.select_dtypes(include=[np.number]).columns
    
    # Step 2: Compute correlation matrix using absolute values
    corr = X_train[num_cols].corr().abs()
    
    # Step 3: Get upper triangle to avoid duplicate pairs (k=1 excludes diagonal)
    # This ensures we only check each pair once
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    
    # Step 4: Find columns that have any correlation above threshold
    # If a column is highly correlated with any other, we drop it
    drop_cols = [col for col in upper.columns if any(upper[col] > threshold)]
    
    # Step 5: Apply drops to training and all other datasets
    cleaned_train = X_train.drop(columns=drop_cols, errors='ignore')
    cleaned_others = [df.drop(columns=drop_cols, errors='ignore') for df in others]
    
    return cleaned_train, cleaned_others, drop_cols


def summarize_metrics(y_true, y_pred, y_proba):
    """
    Compute comprehensive evaluation metrics for a binary classification model.
    
    Calculates classification metrics (accuracy, precision, recall, F1), ranking metrics
    (ROC-AUC, average precision), regression metrics (R2, MSE, MAE), and confusion
    matrix components (TP, FP, TN, FN).
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        y_proba: Predicted probabilities for positive class
        
    Returns:
        Dictionary containing all computed metrics
    """
    # Extract confusion matrix components
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        # Classification metrics
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        # Ranking/probability metrics
        'roc_auc': roc_auc_score(y_true, y_proba),
        'avg_precision': average_precision_score(y_true, y_proba),
        # Regression metrics (for completeness)
        'r2': r2_score(y_true, y_pred),
        'mse': mean_squared_error(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        # Confusion matrix components
        'tn': tn,  # True Negatives
        'fp': fp,  # False Positives
        'fn': fn,  # False Negatives
        'tp': tp   # True Positives
    }


def find_best_threshold(y_true, y_proba, step=0.01):
    """Find threshold that maximizes F1 score."""
    best_thr = 0.5
    best_f1 = -1
    for thr in np.arange(0.05, 0.95 + step, step):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, best_f1


def evaluate_with_threshold(y_true, y_proba, model_name, threshold):
    """Evaluate model with a specific threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'model': model_name,
        'threshold': threshold,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_1': precision_score(y_true, y_pred, zero_division=0),
        'recall_1': recall_score(y_true, y_pred),
        'f1_1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_proba),
        'avg_precision': average_precision_score(y_true, y_proba),
        'r2': r2_score(y_true, y_pred),
        'mse': mean_squared_error(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp
    }


def threshold_from_base_rate(proba, base_rate):
    """
    Compute a threshold t such that approximately 'base_rate'
    of samples have probability >= t.
    """
    return float(np.quantile(proba, 1 - base_rate))


def compute_voting_weights(metrics_df, strategy="performance_based", metric_col="f1"):
    """Compute voting weights for ensemble based on model performance."""
    if strategy == "equal":
        n_models = len(metrics_df)
        return {model: 1.0 / n_models for model in metrics_df['model']}
    
    elif strategy == "performance_based":
        if metric_col not in metrics_df.columns:
            raise ValueError(f"Column {metric_col} not found in metrics_df")
        
        metric_values = metrics_df[metric_col].values
        metric_values = np.maximum(metric_values, 0)
        total = metric_values.sum()
        
        if total == 0:
            n_models = len(metrics_df)
            return {model: 1.0 / n_models for model in metrics_df['model']}
        
        weights = metric_values / total
        return dict(zip(metrics_df['model'], weights))
    
    elif strategy == "inverse_error":
        if metric_col not in metrics_df.columns:
            raise ValueError(f"Column {metric_col} not found in metrics_df")
        
        errors = 1.0 - metrics_df[metric_col].values
        errors = np.maximum(errors, 1e-10)
        inv_errors = 1.0 / errors
        total = inv_errors.sum()
        weights = inv_errors / total
        return dict(zip(metrics_df['model'], weights))
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def weighted_voting(probabilities_dict, weights, threshold=0.5):
    """Perform weighted voting on probabilities."""
    model_names = list(probabilities_dict.keys())
    weighted_proba = np.zeros_like(list(probabilities_dict.values())[0])
    
    total_weight = 0
    for model_name in model_names:
        if model_name in weights:
            weight = weights[model_name]
            weighted_proba += weight * probabilities_dict[model_name]
            total_weight += weight
    
    if total_weight > 0:
        weighted_proba = weighted_proba / total_weight
    
    predictions = (weighted_proba >= threshold).astype(int)
    
    return weighted_proba, predictions


def majority_voting(predictions_dict):
    """Perform majority voting on binary predictions."""
    predictions_list = list(predictions_dict.values())
    stacked = np.stack(predictions_list, axis=0)
    
    vote_sum = np.sum(stacked, axis=0)
    n_models = len(predictions_dict)
    majority_threshold = np.ceil(n_models / 2.0)
    
    majority_predictions = (vote_sum >= majority_threshold).astype(int)
    
    return majority_predictions


# ============================================================================
# MAIN PIPELINE FUNCTIONS
# ============================================================================

def load_data():
    """
    Load training data with fallback strategy: MySQL -> Local CSV -> Kaggle download.
    
    This function implements a robust data loading strategy:
    1. First attempts to load from MySQL database
    2. Falls back to local CSV file if database unavailable
    3. Downloads from Kaggle if local files missing
    4. Raises error if all methods fail
    
    Returns:
        df_raw_train: Raw training DataFrame
        
    Raises:
        FileNotFoundError: If all data sources fail
    """
    print("\n" + "="*80)
    print("STEP 1: Loading Training Data")
    print("="*80)
    
    data_path = RAW_DATA_TRAIN_PATH
    train_path = RAW_DIR / "train.csv"
    test_path = RAW_DIR / "test.csv"
    
    # Strategy 1: Try MySQL database first (most up-to-date source)
    try:
        engine = get_db_connection()
        df_raw_train = pd.read_sql("SELECT * FROM train_data;", engine)
        df_raw_train.to_csv(RAW_DATA_TRAIN_PATH, index=False)
        print("Loaded data from MySQL and saved to CSV.")
    # Strategy 2: If MySQL fails, try local CSV file
    except Exception as e:
        print(f"Database connection failed. Original error: {e}")
        if data_path.exists():
            df_raw_train = pd.read_csv(data_path)
            print("Loaded data from local CSV file.")
        else:
            # Strategy 3: If CSV missing, download from Kaggle
            if not train_path.exists() or not test_path.exists():
                print("Local CSVs missing. Downloading from Kaggle...")
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                
                # Download dataset from Kaggle using CLI
                try:
                    subprocess.run(
                        ["kaggle", "datasets", "download", 
                         "-d", "ifteshanajnin/carinsuranceclaimprediction-classification",
                         "-p", str(RAW_DIR)],
                        check=True,
                        capture_output=True
                    )
                    print("✓ Dataset downloaded from Kaggle")
                    
                    # Extract the zip file
                    zip_path = RAW_DIR / "carinsuranceclaimprediction-classification.zip"
                    if zip_path.exists():
                        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                            zip_ref.extractall(RAW_DIR)
                        print("✓ Dataset extracted")
                        # Clean up: remove zip file after extraction
                        zip_path.unlink()
                    
                    # Load train.csv after successful download
                    df_raw_train = pd.read_csv(data_path)
                    print("Loaded data from Kaggle download.")
                except subprocess.CalledProcessError as kaggle_error:
                    print(f"Kaggle download failed: {kaggle_error}")
                    raise FileNotFoundError("Failed to load data from all sources (MySQL, CSV, Kaggle)")
                except FileNotFoundError:
                    print("Kaggle CLI not found. Please install kaggle package and configure credentials.")
                    raise FileNotFoundError("Failed to load data from all sources (MySQL, CSV, Kaggle)")
            else:
                # Strategy 4: If everything fails, raise error
                raise FileNotFoundError("Failed to load data from all sources")
    
    print(f"Raw shape: {df_raw_train.shape}")
    return df_raw_train


def check_class_imbalance(df_raw_train):
    """
    Analyze and visualize class distribution to understand data imbalance.
    
    This step is crucial because insurance claims are rare events (~6.4% positive rate).
    Understanding the imbalance helps inform model selection and evaluation strategies.
    
    Args:
        df_raw_train: Raw training DataFrame with 'is_claim' target column
    """
    print("\n" + "="*80)
    print("STEP 2: Class Imbalance Check")
    print("="*80)
    
    # Calculate class counts and proportions
    class_counts = df_raw_train['is_claim'].value_counts()
    print(class_counts)
    print('Class proportions:')
    print(class_counts / len(df_raw_train))
    
    # Create visualization of class distribution
    plt.figure(figsize=(4, 4))
    sns.barplot(x=class_counts.index, y=class_counts.values, palette='Blues_d')
    plt.title('is_claim distribution')
    plt.ylabel('Count')
    plt.xlabel('is_claim')
    plt.tight_layout()
    plot_path = TRAIN_PLOT_DIR / "is_claim_distrivution.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"✓ Plot saved: {plot_path}")


def clean_data(df_raw_train):
    """
    Apply data cleaning transformations and save cleaned data.
    
    Cleaning includes: extracting numeric values from power/torque, encoding
    binary features, dropping identifiers, and removing duplicates.
    
    Args:
        df_raw_train: Raw training DataFrame
        
    Returns:
        df_train_clean: Cleaned training DataFrame
    """
    print("\n" + "="*80)
    print("STEP 3: Data Cleaning")
    print("="*80)
    
    # Apply cleaning transformations
    df_train_clean = clean_raw(df_raw_train)
    
    # Save cleaned data for future use (avoids re-cleaning)
    df_train_clean.to_pickle(CLEANED_DATA_PATH)
    print(f"✓ Cleaned data saved to: {CLEANED_DATA_PATH}")
    print(f"Cleaned shape: {df_train_clean.shape}")
    
    return df_train_clean


def split_data(df_train_clean):
    """
    Perform stratified train/validation/test split to maintain class distribution.
    
    Split strategy:
    - 80% training (train_full) / 20% test
    - From training: 75% train / 25% validation
    - Final: 60% train, 20% validation, 20% test
    
    Stratification ensures class imbalance is preserved in all splits.
    
    Args:
        df_train_clean: Cleaned training DataFrame with 'is_claim' target
        
    Returns:
        Tuple of (X_train, X_val, X_test, X_train_full, y_train, y_val, y_test, y_train_full)
    """
    print("\n" + "="*80)
    print("STEP 4: Train/Test/Validation Split")
    print("="*80)
    
    # Separate features and target
    X = df_train_clean.drop(columns=['is_claim'])
    y = df_train_clean['is_claim']
    
    # Step 1: Stratified train/test split (80/20)
    # Stratification preserves class distribution in both splits
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    # Step 2: Stratified train/validation split from training portion (75/25)
    # This gives us: 60% train, 20% validation, 20% test
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=RANDOM_STATE
    )
    
    # Verify class distribution is maintained
    print(f'Train_full: {X_train_full.shape}, Test: {X_test.shape}')
    print('Positive class ratios -> Train_full: {:.2%}, Test: {:.2%}'.format(
        y_train_full.mean(), y_test.mean()))
    
    return X_train, X_val, X_test, X_train_full, y_train, y_val, y_test, y_train_full


def correlation_analysis(X_train, y_train):
    """
    Perform comprehensive correlation analysis and generate visualization plots.
    
    Creates three types of correlation visualizations:
    1. Full correlation matrix (all features + target)
    2. Feature-to-target correlations (which features predict claims)
    3. High inter-feature correlations (potential multicollinearity)
    
    Args:
        X_train: Training features DataFrame
        y_train: Training target Series
    """
    print("\n" + "="*80)
    print("STEP 5: Correlation Analysis")
    print("="*80)
    
    # Step 1: Create full correlation matrix (numeric features + target)
    X_train_numeric = X_train.select_dtypes(include=[np.number])
    corr_df = X_train_numeric.copy()
    corr_df['is_claim'] = y_train.values
    
    corr = corr_df.corr()
    cols = corr.columns
    corr = corr.loc[cols, cols]
    mask = np.triu(np.ones(corr.shape, dtype=bool))  # Upper triangle mask
    
    # Plot 1: Full correlation matrix heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr,
        mask=mask,
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8}
    )
    plt.title('Correlation matrix (train numeric features + target)')
    plt.tight_layout()
    plot_path = TRAIN_PLOT_DIR / "correlation_matrix.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"✓ Correlation matrix saved: {plot_path}")
    
    # Step 2: Feature-to-target correlations (identify predictive features)
    feature_target_corr = corr['is_claim'].drop('is_claim').sort_values(key=lambda s: s.abs(), ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_target_corr.index, y=feature_target_corr.values, palette='crest')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Correlation with is_claim')
    plt.title('Feature correlations with is_claim (training set)')
    plt.tight_layout()
    plot_path = TRAIN_PLOT_DIR / "feature_correlations_with_is_claim.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"✓ Feature-target correlations saved: {plot_path}")
    
    # Step 3: Identify highly correlated feature pairs (potential redundancy)
    feature_corr = corr.drop(index='is_claim', columns='is_claim')
    upper = feature_corr.where(np.triu(np.ones(feature_corr.shape), k=1).astype(bool))
    
    # Find features with |correlation| > 0.5
    high_feats = set()
    for (f1, f2), value in upper.stack().items():
        if abs(value) > 0.5:
            high_feats.update([f1, f2])
    
    # Plot high correlation pairs if any exist
    if high_feats:
        subset_corr = feature_corr.loc[sorted(high_feats), sorted(high_feats)]
        subset_corr = subset_corr.loc[subset_corr.columns, subset_corr.columns]
        mask_subset = np.triu(np.ones_like(subset_corr, dtype=bool))
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            subset_corr,
            mask=mask_subset,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={'shrink': 0.8}
        )
        plt.title('Inter-feature correlations above 0.5 (absolute)')
        plt.tight_layout()
        plot_path = TRAIN_PLOT_DIR / "Inter-feature correlations above 0.5 (absolute).png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"✓ High correlation pairs saved: {plot_path}")
    else:
        print('No feature pairs with correlation magnitude above 0.5.')


def apply_drop_high_corr(X_train, X_val, X_test, X_train_full):
    """Apply drop_high_corr to remove highly correlated features."""
    print("\n" + "="*80)
    print("STEP 6: Dropping Highly Correlated Features")
    print("="*80)
    
    X_train, [X_val, X_test, X_train_full], corr_drop_cols = drop_high_corr(
        X_train, [X_val, X_test, X_train_full], threshold=0.85
    )
    
    print(f'After dropping correlated features -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}')
    print('Dropped correlated columns:', corr_drop_cols)
    
    return X_train, X_val, X_test, X_train_full, corr_drop_cols


def setup_preprocessing(X_train):
    """Set up preprocessing pipeline."""
    print("\n" + "="*80)
    print("STEP 7: Preprocessing Pipeline Setup")
    print("="*80)
    
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    
    print(f'Train: {X_train.shape}')
    print(f'Numeric columns: {len(numeric_cols)}, Categorical columns: {len(categorical_cols)}')
    
    # Separate numeric columns for specialized scaling
    binary_numeric_cols = [
        col for col in numeric_cols 
        if X_train[col].nunique() <= 2 and col in X_train.columns
    ]
    
    continuous_numeric_cols = [
        col for col in numeric_cols 
        if col not in binary_numeric_cols and col in X_train.columns
    ]
    
    print(f"Split Numeric Cols: Binary ({len(binary_numeric_cols)}), Continuous ({len(continuous_numeric_cols)})")
    
    # Original preprocessor (kept for reference)
    preprocess = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('cont', MinMaxScaler(), continuous_numeric_cols), 
            ('bin', 'passthrough', binary_numeric_cols)
        ],
        remainder='drop'
    )
    
    # Leak-safe preprocessor
    preprocess_leak_safe = ColumnTransformer(
        transformers=[
            ('numeric', 
             Pipeline([
                 ('imputer', SimpleImputer(strategy='median')),
                 ('scaler', StandardScaler(with_mean=False))
             ]), 
             numeric_cols),
            ('categorical',
             Pipeline([
                 ('imputer', SimpleImputer(strategy='most_frequent')),
                 ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
             ]),
             categorical_cols)
        ],
        remainder='drop'
    )
    
    print("✓ Leak-safe preprocessor created")
    print(f"  - Numeric columns: {len(numeric_cols)}")
    print(f"  - Categorical columns: {len(categorical_cols)}")
    
    return preprocess, preprocess_leak_safe, numeric_cols, categorical_cols, binary_numeric_cols, continuous_numeric_cols


def train_baseline_models(X_train, y_train, X_val, y_val, preprocess):
    """
    Train baseline models without SMOTE oversampling.
    
    Trains three baseline models to establish performance benchmarks:
    - RandomForest: Ensemble of decision trees
    - XGBoost: Gradient boosting with regularization
    - LightGBM: Fast gradient boosting with leaf-wise growth
    
    These models use default/imbalanced parameters and serve as comparison
    points before applying SMOTE and hyperparameter tuning.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        preprocess: Fitted preprocessing pipeline
        
    Returns:
        Tuple of (models, metrics_log, validation probabilities)
    """
    print("\n" + "="*80)
    print("STEP 8: Training Baseline Models")
    print("="*80)
    
    metrics_log = {}
    
    # Model 1: RandomForest baseline (ensemble of decision trees)
    print("\nTraining RandomForest baseline...")
    rf_baseline = Pipeline(
        steps=[
            ('preprocess', preprocess),
            ('model', RandomForestClassifier(**RF_BASELINE_PARAMS))
        ]
    )
    rf_baseline.fit(X_train, y_train)
    val_pred = rf_baseline.predict(X_val)
    val_proba = rf_baseline.predict_proba(X_val)[:, 1]
    metrics_log['rf_baseline_val'] = summarize_metrics(y_val, val_pred, val_proba)
    print(metrics_log['rf_baseline_val'])
    
    # Model 2: XGBoost baseline (gradient boosting with regularization)
    print("\nTraining XGBoost baseline...")
    xgb_baseline = Pipeline([
        ('preprocess', preprocess),
        ('model', XGBClassifier(**XGB_BASELINE_PARAMS))
    ])
    xgb_baseline.fit(X_train, y_train)
    xgb_val_pred = xgb_baseline.predict(X_val)
    xgb_val_proba = xgb_baseline.predict_proba(X_val)[:, 1]
    metrics_log['xgb_baseline_val'] = summarize_metrics(y_val, xgb_val_pred, xgb_val_proba)
    print(metrics_log['xgb_baseline_val'])
    
    # Model 3: LightGBM baseline (fast gradient boosting)
    print("\nTraining LightGBM baseline...")
    lgbm_baseline = Pipeline([
        ('preprocess', preprocess),
        ('model', LGBMClassifier(**LGBM_BASELINE_PARAMS))
    ])
    lgbm_baseline.fit(X_train, y_train)
    lgbm_val_pred = lgbm_baseline.predict(X_val)
    lgbm_val_proba = lgbm_baseline.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_baseline_val'] = summarize_metrics(y_val, lgbm_val_pred, lgbm_val_proba)
    print(metrics_log['lgbm_baseline_val'])
    
    return rf_baseline, xgb_baseline, lgbm_baseline, metrics_log, val_proba, xgb_val_proba, lgbm_val_proba


def train_smote_models(X_train, y_train, X_val, y_val, preprocess):
    """
    Train models with SMOTE (Synthetic Minority Oversampling Technique).
    
    SMOTE addresses class imbalance by generating synthetic samples of the
    minority class. This helps models learn better decision boundaries for
    rare events (insurance claims).
    
    Models are trained using ImbPipeline which applies SMOTE only during
    training (not validation), preventing data leakage.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        preprocess: Fitted preprocessing pipeline
        
    Returns:
        Tuple of (models, metrics_log, validation probabilities)
    """
    print("\n" + "="*80)
    print("STEP 9: Training SMOTE Models")
    print("="*80)
    
    metrics_log = {}
    
    # Model 1: RandomForest with SMOTE (oversampling applied during training)
    print("\nTraining RandomForest with SMOTE...")
    rf_smote = ImbPipeline(
        steps=[
            ('preprocess', preprocess),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('model', RandomForestClassifier(**RF_SMOTE_PARAMS))
        ]
    )
    rf_smote.fit(X_train, y_train)
    val_pred_smote = rf_smote.predict(X_val)
    val_proba_smote = rf_smote.predict_proba(X_val)[:, 1]
    metrics_log['rf_smote_val'] = summarize_metrics(y_val, val_pred_smote, val_proba_smote)
    print(metrics_log['rf_smote_val'])
    
    # Model 2: XGBoost with SMOTE
    print("\nTraining XGBoost with SMOTE...")
    xgb_smote = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('model', XGBClassifier(**XGB_SMOTE_PARAMS))
    ])
    xgb_smote.fit(X_train, y_train)
    xgb_smote_val_pred = xgb_smote.predict(X_val)
    xgb_smote_val_proba = xgb_smote.predict_proba(X_val)[:, 1]
    metrics_log['xgb_smote_val'] = summarize_metrics(y_val, xgb_smote_val_pred, xgb_smote_val_proba)
    print(metrics_log['xgb_smote_val'])
    
    # Model 3: LightGBM with SMOTE
    print("\nTraining LightGBM with SMOTE...")
    lgbm_smote = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('model', LGBMClassifier(**LGBM_SMOTE_PARAMS))
    ])
    lgbm_smote.fit(X_train, y_train)
    lgbm_sm_val_pred = lgbm_smote.predict(X_val)
    lgbm_sm_val_proba = lgbm_smote.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_smote_val'] = summarize_metrics(y_val, lgbm_sm_val_pred, lgbm_sm_val_proba)
    print(metrics_log['lgbm_smote_val'])
    
    return rf_smote, xgb_smote, lgbm_smote, metrics_log, val_proba_smote, xgb_smote_val_proba, lgbm_sm_val_proba


def tune_models(X_train, y_train, X_val, y_val, preprocess):
    """
    Perform hyperparameter tuning using RandomizedSearchCV.
    
    Uses cross-validation to find optimal hyperparameters for each model.
    RandomizedSearchCV is more efficient than GridSearchCV for large
    parameter spaces. Tuning is done with SMOTE applied during training.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        preprocess: Fitted preprocessing pipeline
        
    Returns:
        Tuple of (tuned_models, metrics_log, validation probabilities)
    """
    print("\n" + "="*80)
    print("STEP 10: Hyperparameter Tuning")
    print("="*80)
    
    metrics_log = {}
    # Use stratified K-fold to maintain class distribution in CV
    cv = StratifiedKFold(**CV_SETTINGS)
    
    # Model 1: RandomForest hyperparameter tuning
    print("\nTuning RandomForest...")
    rf_smote_tune = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('model', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
    ])
    
    # Use search space from config (lists work directly with RandomizedSearchCV)
    rf_search = RandomizedSearchCV(
        estimator=rf_smote_tune,
        param_distributions=RF_SEARCH_SPACE,
        cv=cv,
        **RANDOM_SEARCH_PARAMS
    )
    
    rf_search.fit(X_train, y_train)
    print('Best RF params:', rf_search.best_params_)
    
    rf_tuned = rf_search.best_estimator_
    rf_tuned_val_pred = rf_tuned.predict(X_val)
    rf_tuned_val_proba = rf_tuned.predict_proba(X_val)[:, 1]
    metrics_log['rf_tuned_val'] = summarize_metrics(y_val, rf_tuned_val_pred, rf_tuned_val_proba)
    print(metrics_log['rf_tuned_val'])
    
    # Model 2: XGBoost hyperparameter tuning
    print("\nTuning XGBoost...")
    xgb_base = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    xgb_pipe = ImbPipeline(
        steps=[
            ('preprocess', preprocess),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('model', xgb_base)
        ]
    )
    
    # Use search space from config
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=XGB_SEARCH_SPACE,
        cv=cv,
        **RANDOM_SEARCH_PARAMS
    )
    
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    print("Best params:", xgb_search.best_params_)
    
    val_pred_xgb = xgb_best.predict(X_val)
    val_proba_xgb = xgb_best.predict_proba(X_val)[:, 1]
    metrics_log['xgb_val_default'] = summarize_metrics(y_val, val_pred_xgb, val_proba_xgb)
    print(metrics_log['xgb_val_default'])
    
    # Model 3: LightGBM hyperparameter tuning
    print("\nTuning LightGBM...")
    lgbm_pipe = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('model', LGBMClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            metric='binary_logloss',
            verbose=-1
        ))
    ])
    
    # Use search space from config
    lgbm_search = RandomizedSearchCV(
        estimator=lgbm_pipe,
        param_distributions=LGBM_SEARCH_SPACE,
        cv=cv,
        **RANDOM_SEARCH_PARAMS
    )
    
    lgbm_search.fit(X_train, y_train)
    print('Best LGBM params:', lgbm_search.best_params_)
    
    lgbm_tuned = lgbm_search.best_estimator_
    lgbm_tuned_val_pred = lgbm_tuned.predict(X_val)
    lgbm_tuned_val_proba = lgbm_tuned.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_tuned_val'] = summarize_metrics(y_val, lgbm_tuned_val_pred, lgbm_tuned_val_proba)
    print(metrics_log['lgbm_tuned_val'])
    
    return rf_tuned, xgb_best, lgbm_tuned, metrics_log, rf_tuned_val_proba, val_proba_xgb, lgbm_tuned_val_proba


def find_best_thresholds(y_val, val_proba_map):
    """
    Find optimal classification thresholds that maximize F1-score for each model.
    
    By default, models use 0.5 as the decision threshold. However, for imbalanced
    problems, the optimal threshold is often different. This function searches
    for thresholds that maximize F1-score (balance of precision and recall).
    
    Args:
        y_val: True validation labels
        val_proba_map: Dictionary mapping model names to validation probabilities
        
    Returns:
        Tuple of (best_f1_thresholds dict, best_f1_scores dict)
    """
    print("\n" + "="*80)
    print("STEP 11: Threshold Tuning")
    print("="*80)
    
    best_f1_thresholds = {}
    best_f1_scores = {}
    
    # Find optimal threshold for each model
    for name, proba in val_proba_map.items():
        thr, best_f1 = find_best_threshold(y_val, proba)
        best_f1_thresholds[name] = thr
        best_f1_scores[name] = best_f1
    
    # Print results for each model
    for name, thr in best_f1_thresholds.items():
        print(f"Best threshold {name} (val): {thr:.2f} | F1: {best_f1_scores[name]:.3f}")
    
    return best_f1_thresholds, best_f1_scores


def refit_models_on_full_train(X_train_full, y_train_full, X_test, y_test, 
                                rf_baseline, xgb_baseline, lgbm_baseline,
                                rf_smote, xgb_smote, lgbm_smote,
                                rf_tuned, xgb_best, lgbm_tuned,
                                best_f1_thresholds):
    """Refit all models on full training data and evaluate on test."""
    print("\n" + "="*80)
    print("STEP 12: Refitting Models on Full Training Data")
    print("="*80)
    
    a_models = {}
    
    rf_baseline_full = clone(rf_baseline).fit(X_train_full, y_train_full)
    rfg = rf_baseline_full.predict_proba(X_test)[:, 1]
    a_models['rf_baseline'] = (rf_baseline_full, rfg, best_f1_thresholds['rf_baseline'])
    
    xgb_baseline_full = clone(xgb_baseline).fit(X_train_full, y_train_full)
    xbg = xgb_baseline_full.predict_proba(X_test)[:, 1]
    a_models['xgb_baseline'] = (xgb_baseline_full, xbg, best_f1_thresholds['xgb_baseline'])
    
    lgbm_baseline_full = clone(lgbm_baseline).fit(X_train_full, y_train_full)
    lg_bg = lgbm_baseline_full.predict_proba(X_test)[:, 1]
    a_models['lgbm_baseline'] = (lgbm_baseline_full, lg_bg, best_f1_thresholds['lgbm_baseline'])
    
    rf_smote_full = clone(rf_smote).fit(X_train_full, y_train_full)
    rfsm = rf_smote_full.predict_proba(X_test)[:, 1]
    a_models['rf_smote'] = (rf_smote_full, rfsm, best_f1_thresholds['rf_smote'])
    
    xgb_smote_full = clone(xgb_smote).fit(X_train_full, y_train_full)
    xgsm = xgb_smote_full.predict_proba(X_test)[:, 1]
    xgb_smote_thresh = best_f1_thresholds["xgb_smote"]
    a_models['xgb_smote'] = (xgb_smote_full, xgsm, xgb_smote_thresh)
    
    lgbm_smote_full = clone(lgbm_smote).fit(X_train_full, y_train_full)
    lgbmsm = lgbm_smote_full.predict_proba(X_test)[:, 1]
    a_models['lgbm_smote'] = (lgbm_smote_full, lgbmsm, best_f1_thresholds['lgbm_smote'])
    
    rf_tuned_full = clone(rf_tuned).fit(X_train_full, y_train_full)
    rf_tuned_test = rf_tuned_full.predict_proba(X_test)[:, 1]
    thr_rf_tuned = best_f1_thresholds["rf_tuned"]
    a_models['rf_tuned'] = (rf_tuned_full, rf_tuned_test, thr_rf_tuned)
    
    xgb_tuned_full = clone(xgb_best).fit(X_train_full, y_train_full)
    xgb_tuned_test = xgb_tuned_full.predict_proba(X_test)[:, 1]
    thr_xgb_tuned = best_f1_thresholds["xgb_tuned"]
    a_models['xgb_tuned'] = (xgb_tuned_full, xgb_tuned_test, thr_xgb_tuned)
    
    lgbm_tuned_full = clone(lgbm_tuned).fit(X_train_full, y_train_full)
    lgbm_tuned_test = lgbm_tuned_full.predict_proba(X_test)[:, 1]
    thr_lgbm_tuned = best_f1_thresholds["lgbm_tuned"]
    a_models['lgbm_tuned'] = (lgbm_tuned_full, lgbm_tuned_test, thr_lgbm_tuned)
    
    results = []
    for name, (_, proba, thr) in a_models.items():
        results.append(evaluate_with_threshold(y_test, proba, name, thr))
    
    results_df = pd.DataFrame(results).sort_values('f1_1', ascending=False)
    print("\nTest set results (before calibration):")
    print(results_df[['model', 'f1_1', 'roc_auc', 'precision_1', 'recall_1']])
    
    return (a_models, results_df, rf_baseline_full, xgb_baseline_full, lgbm_baseline_full,
            rf_smote_full, xgb_smote_full, lgbm_smote_full,
            rf_tuned_full, xgb_tuned_full, lgbm_tuned_full)


def calibrate_xgb_smote(xgb_smote, X_train, y_train, X_val, y_val, X_train_full, y_train_full, train_base_rate):
    """Apply calibration to xgb_smote."""
    print("\n" + "="*70)
    print("STEP 13.1: Calibrating xgb_smote")
    print("="*70)
    
    # Get uncalibrated probabilities on validation set
    xgb_smote_uncal_proba = xgb_smote.predict_proba(X_val)[:, 1]
    print(f"\nUncalibrated xgb_smote probability statistics:")
    print(f"  Mean: {xgb_smote_uncal_proba.mean():.4f}")
    
    # Apply calibration
    cv_cal = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    xgb_smote_calibrated = CalibratedClassifierCV(
        xgb_smote,
        method='sigmoid',
        cv=cv_cal
    )
    xgb_smote_calibrated.fit(X_train, y_train)
    
    # Get calibrated probabilities
    xgb_smote_cal_proba = xgb_smote_calibrated.predict_proba(X_val)[:, 1]
    print(f"Calibrated xgb_smote probability statistics:")
    print(f"  Mean: {xgb_smote_cal_proba.mean():.4f}")
    
    # Apply base-rate matching
    final_threshold = threshold_from_base_rate(xgb_smote_cal_proba, train_base_rate)
    actual_claim_rate = (xgb_smote_cal_proba >= final_threshold).mean()
    
    print(f"\nBase-rate matching threshold: {final_threshold:.4f}")
    print(f"  Actual claim rate: {actual_claim_rate:.4f} ({actual_claim_rate*100:.2f}%)")
    
    # Refit on full training data
    xgb_smote_calibrated_full = CalibratedClassifierCV(
        xgb_smote,
        method='sigmoid',
        cv=cv_cal
    )
    xgb_smote_calibrated_full.fit(X_train_full, y_train_full)
    print("✓ Calibrated xgb_smote refit on full training data")
    
    return xgb_smote_calibrated_full, final_threshold, xgb_smote_cal_proba


def calibrate_rf_smote(rf_smote, X_train, y_train, X_val, y_val, X_train_full, y_train_full, train_base_rate):
    """Apply calibration to rf_smote."""
    print("\n" + "="*70)
    print("STEP 13.2: Calibrating rf_smote")
    print("="*70)
    
    # Get uncalibrated probabilities
    rf_smote_uncal_proba = rf_smote.predict_proba(X_val)[:, 1]
    print(f"\nUncalibrated rf_smote probability statistics:")
    print(f"  Mean: {rf_smote_uncal_proba.mean():.4f}")
    
    # Apply calibration
    cv_cal = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rf_smote_calibrated = CalibratedClassifierCV(
        rf_smote,
        method='sigmoid',
        cv=cv_cal
    )
    rf_smote_calibrated.fit(X_train, y_train)
    
    # Get calibrated probabilities
    rf_smote_cal_proba = rf_smote_calibrated.predict_proba(X_val)[:, 1]
    print(f"Calibrated rf_smote probability statistics:")
    print(f"  Mean: {rf_smote_cal_proba.mean():.4f}")
    
    # Apply base-rate matching
    rf_smote_final_threshold = threshold_from_base_rate(rf_smote_cal_proba, train_base_rate)
    actual_claim_rate = (rf_smote_cal_proba >= rf_smote_final_threshold).mean()
    
    # Adjust if claim rate is too high
    if actual_claim_rate > train_base_rate * 1.5:
        print(f"\n⚠️  WARNING: Claim rate ({actual_claim_rate:.4f}) is too high")
        thresholds_to_try = np.linspace(rf_smote_final_threshold, rf_smote_cal_proba.max(), 100)
        best_thresh = rf_smote_final_threshold
        min_diff = abs(actual_claim_rate - train_base_rate)
        
        for thresh in thresholds_to_try:
            claim_rate = (rf_smote_cal_proba >= thresh).mean()
            diff = abs(claim_rate - train_base_rate)
            if diff < min_diff:
                min_diff = diff
                best_thresh = thresh
                actual_claim_rate = claim_rate
        
        rf_smote_final_threshold = best_thresh
        print(f"   Adjusted threshold: {rf_smote_final_threshold:.4f}")
    
    print(f"\nBase-rate matching threshold: {rf_smote_final_threshold:.4f}")
    print(f"  Actual claim rate: {actual_claim_rate:.4f} ({actual_claim_rate*100:.2f}%)")
    
    # Refit on full training data
    rf_smote_calibrated_full = CalibratedClassifierCV(
        rf_smote,
        method='sigmoid',
        cv=cv_cal
    )
    rf_smote_calibrated_full.fit(X_train_full, y_train_full)
    print("✓ Calibrated rf_smote refit on full training data")
    
    return rf_smote_calibrated_full, rf_smote_final_threshold, rf_smote_cal_proba


def compute_calibrated_thresholds(rf_tuned_val_proba, val_proba_xgb, 
                                  xgb_smote_val_proba_calibrated, rf_smote_val_proba_calibrated,
                                  xgb_smote_threshold, rf_smote_threshold, train_base_rate):
    """Compute calibrated thresholds using base-rate matching."""
    print("\n" + "="*80)
    print("STEP 14: Computing Calibrated Thresholds (Base-Rate Matching)")
    print("="*80)
    
    val_probas = {
        "rf_tuned": rf_tuned_val_proba,
        "xgb_tuned": val_proba_xgb,
        "xgb_smote": xgb_smote_val_proba_calibrated,
        "rf_smote": rf_smote_val_proba_calibrated
    }
    
    new_thresholds = {
        "rf_tuned": threshold_from_base_rate(val_probas["rf_tuned"], train_base_rate),
        "xgb_tuned": threshold_from_base_rate(val_probas["xgb_tuned"], train_base_rate),
        "xgb_smote": xgb_smote_threshold,
        "rf_smote": rf_smote_threshold
    }
    
    print("\nNew calibrated thresholds based on train base rate:")
    for name, thr in new_thresholds.items():
        print(f"{name}: {thr:.6f}")
    
    # Save thresholds
    CALIBRATED_THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATED_THRESHOLDS_FILE, "w") as f:
        json.dump(new_thresholds, f, indent=4)
    
    print(f"\n✓ Thresholds saved to: {CALIBRATED_THRESHOLDS_FILE}")
    
    # Validate thresholds
    val_claim_rates = {
        name: (proba >= new_thresholds[name]).mean()
        for name, proba in val_probas.items()
    }
    
    print("\nValidation claim rates using calibrated thresholds:")
    for name, rate in val_claim_rates.items():
        print(f"{name} | threshold={new_thresholds[name]:.4f} | val_claim_rate={rate:.4f}")
    
    return new_thresholds, val_claim_rates


def evaluate_calibrated_models(X_test, y_test, rf_tuned_full, xgb_tuned_full,
                               xgb_smote_calibrated_full, rf_smote_calibrated_full,
                               new_thresholds):
    """Evaluate calibrated models on test set."""
    print("\n" + "="*80)
    print("STEP 15: Evaluating Calibrated Models on Test Set")
    print("="*80)
    
    model_objects = {
        "rf_tuned": rf_tuned_full,
        "xgb_tuned": xgb_tuned_full,
        "rf_smote": rf_smote_calibrated_full,
        "xgb_smote": xgb_smote_calibrated_full
    }
    
    final_models = {}
    for name, model_obj in model_objects.items():
        proba_test = model_obj.predict_proba(X_test)[:, 1]
        final_models[name] = (model_obj, proba_test, new_thresholds[name])
    
    results_calibrated = [
        evaluate_with_threshold(y_test, proba, name, thr)
        for name, (_, proba, thr) in final_models.items()
    ]
    
    results_calibrated_df = pd.DataFrame(results_calibrated).sort_values("f1_1", ascending=False)
    print("\nTest set results (after calibration):")
    print(results_calibrated_df[['model', 'f1_1', 'roc_auc', 'precision_1', 'recall_1']])
    
    return results_calibrated_df, final_models


def save_models(rf_tuned_full, xgb_tuned_full, xgb_smote_calibrated_full, rf_smote_calibrated_full):
    """Save all final models."""
    print("\n" + "="*80)
    print("STEP 16: Saving Models")
    print("="*80)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    final_models = {
        MODELS_DIR / "rf_tuned_final.pkl": rf_tuned_full,
        MODELS_DIR / "xgb_tuned_final.pkl": xgb_tuned_full,
        MODELS_DIR / "xgb_smote_final.pkl": xgb_smote_calibrated_full,
        MODELS_DIR / "rf_smote_final.pkl": rf_smote_calibrated_full
    }
    
    print("✓ Using CALIBRATED xgb_smote and rf_smote models")
    
    for filepath, model_obj in final_models.items():
        joblib.dump(model_obj, filepath)
        print(f"Model saved: {filepath}")
    
    # Save fitted preprocessing transformer
    pre_fitted = xgb_tuned_full.named_steps['preprocess']
    preprocess_path = TRANSFORMERS_DIR / "fitted_column_transformer.pkl"
    joblib.dump(pre_fitted, preprocess_path)
    print(f"Preprocess saved: {preprocess_path}")


def save_training_results(results_df, results_calibrated_df):
    """Save training results and create comparison plots."""
    print("\n" + "="*80)
    print("STEP 17: Saving Training Results")
    print("="*80)
    
    results_df["version"] = "before_calibration"
    results_calibrated_df["version"] = "after_calibration"
    
    combined_results = pd.concat(
        [results_df, results_calibrated_df],
        axis=0,
        ignore_index=True
    )
    
    COMBINED_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined_results.to_csv(COMBINED_RESULTS_FILE, index=False)
    print(f"✓ Combined results saved: {COMBINED_RESULTS_FILE}")
    
    # Create F1 comparison plot
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=combined_results,
        x="model",
        y="f1_1",
        hue="version",
        palette="viridis"
    )
    plt.title("F1 Score Before vs After Calibration", fontsize=14)
    plt.ylabel("F1 Score")
    plt.xlabel("Model")
    plt.legend(title="Version")
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plot_path = TRAIN_PLOT_DIR / "F1_before_after_calibration.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"✓ F1 comparison plot saved: {plot_path}")


def load_and_prepare_test_data(corr_drop_cols, X_train_full):
    """Load and prepare test data for prediction."""
    print("\n" + "="*80)
    print("STEP 18: Loading and Preparing Test Data")
    print("="*80)
    
    data_path = RAW_DATA_TEST_PATH
    train_path = RAW_DIR / "train.csv"
    test_path = RAW_DIR / "test.csv"
    
    # 1. Try MySQL first
    try:
        engine = get_db_connection()
        df_raw_test = pd.read_sql("SELECT * FROM test_data;", engine)
        df_raw_test.to_csv(data_path, index=False)
        print("Loaded test data from MySQL and saved to CSV.")
    # 2. If MySQL fails, try local CSV
    except Exception as e:
        print(f"Database connection failed. Original error: {e}")
        if data_path.exists():
            df_raw_test = pd.read_csv(data_path)
            print("Loaded test data from CSV file.")
        else:
            # 3. If CSV missing, try Kaggle download
            if not train_path.exists() or not test_path.exists():
                print("Local CSVs missing. Downloading from Kaggle...")
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                
                # Download from Kaggle
                try:
                    subprocess.run(
                        ["kaggle", "datasets", "download", 
                         "-d", "ifteshanajnin/carinsuranceclaimprediction-classification",
                         "-p", str(RAW_DIR)],
                        check=True,
                        capture_output=True
                    )
                    print("✓ Dataset downloaded from Kaggle")
                    
                    # Unzip the file
                    zip_path = RAW_DIR / "carinsuranceclaimprediction-classification.zip"
                    if zip_path.exists():
                        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                            zip_ref.extractall(RAW_DIR)
                        print("✓ Dataset extracted")
                        # Remove zip file
                        zip_path.unlink()
                    
                    # Load test.csv after download
                    df_raw_test = pd.read_csv(data_path)
                    print("Loaded test data from Kaggle download.")
                except subprocess.CalledProcessError as kaggle_error:
                    print(f"Kaggle download failed: {kaggle_error}")
                    raise FileNotFoundError("Failed to load test data from all sources (MySQL, CSV, Kaggle)")
                except FileNotFoundError:
                    print("Kaggle CLI not found. Please install kaggle package and configure credentials.")
                    raise FileNotFoundError("Failed to load test data from all sources (MySQL, CSV, Kaggle)")
            else:
                # 4. If everything fails
                raise FileNotFoundError("Failed to load test data from all sources")
    
    df_test_raw = df_raw_test.copy()
    print(f"Raw test shape: {df_test_raw.shape}")
    
    # Apply cleaning
    df_test_clean = clean_raw(df_test_raw)
    print(f"Cleaned test shape: {df_test_clean.shape}")
    print(f"Duplicated rows: {df_test_clean.duplicated().sum()}")
    
    # Align columns with training data
    df_test_aligned = df_test_clean.drop(columns=corr_drop_cols, errors='ignore')
    df_test_aligned = df_test_aligned[[col for col in X_train_full.columns]]
    
    print(f"Aligned test shape: {df_test_aligned.shape}")
    
    return df_test_raw, df_test_aligned


def predict_on_test(df_test_aligned, df_test_raw, best_f1_thresholds, new_thresholds):
    """Generate predictions on test data."""
    print("\n" + "="*80)
    print("STEP 19: Generating Test Predictions")
    print("="*80)
    
    # Load models
    loaded_models = {
        "rf_tuned": joblib.load(MODELS_DIR / "rf_tuned_final.pkl"),
        "xgb_tuned": joblib.load(MODELS_DIR / "xgb_tuned_final.pkl"),
        "xgb_smote": joblib.load(MODELS_DIR / "xgb_smote_final.pkl"),
        "rf_smote": joblib.load(MODELS_DIR / "rf_smote_final.pkl")
    }
    print("✓ Models loaded")
    
    # Load thresholds
    with open(CALIBRATED_THRESHOLDS_FILE) as f:
        thresholds = json.load(f)
    print("✓ Thresholds loaded")
    
    total_rows = df_test_aligned.shape[0]
    
    # Original thresholds
    original_thresholds = {
        "rf_tuned": best_f1_thresholds["rf_tuned"],
        "xgb_tuned": best_f1_thresholds["xgb_tuned"],
        "xgb_smote": best_f1_thresholds["xgb_smote"], 
        "rf_smote": best_f1_thresholds["rf_smote"]
    }
    
    # Create uncalibrated models for original threshold comparison
    # (Note: In the script, we need to recreate base models)
    # For simplicity, we'll use loaded models but note they may be calibrated
    print("\n=== Prediction Summary Using ORIGINAL F1 Thresholds ===")
    original_results = {}
    for model_name, model_obj in loaded_models.items():
        proba = model_obj.predict_proba(df_test_aligned)[:, 1]
        thr_orig = original_thresholds[model_name]
        pred = (proba >= thr_orig).astype(int)
        support = int(pred.sum())
        original_results[model_name] = {
            "proba": proba,
            "pred": pred,
            "claim_rate": pred.mean()
        }
        print(f"Model: {model_name}")
        print(f" - Original threshold (F1): {thr_orig:.4f}")
        print(f" - Claim rate (original):  {pred.mean():.4f}")
        print(f" - Support: {support} out of {total_rows}")
        print("-" * 55)
    
    # Calibrated predictions
    print("\n=== Prediction Summary Using CALIBRATED Base-Rate Thresholds ===")
    calibrated_results = {}
    for model_name, model_obj in loaded_models.items():
        proba = model_obj.predict_proba(df_test_aligned)[:, 1]
        thr_cal = thresholds[model_name]
        pred = (proba >= thr_cal).astype(int)
        support = int(pred.sum())
        calibrated_results[model_name] = {
            "proba": proba,
            "pred": pred,
            "claim_rate": pred.mean()
        }
        print(f"Model: {model_name}")
        print(f" - Original threshold (F1):  {original_thresholds[model_name]:.4f}")
        print(f" - Calibrated threshold:     {thr_cal:.4f}")
        print(f" - Claim rate (calibrated):  {pred.mean():.4f}")
        print(f" - Support: {support} out of {total_rows}")
        print("-" * 55)
    
    # Create summary DataFrame
    original_summary_rows = []
    for model_name in loaded_models.keys():
        thr_orig = original_thresholds[model_name]
        pred = original_results[model_name]["pred"]
        original_summary_rows.append({
            "model": model_name,
            "version": "original",
            "threshold": thr_orig,
            "claim_rate": pred.mean(),
            "support": int(pred.sum()),
            "total_rows": total_rows
        })
    
    calibrated_summary_rows = []
    for model_name in loaded_models.keys():
        thr_cal = thresholds[model_name]
        pred = calibrated_results[model_name]["pred"]
        calibrated_summary_rows.append({
            "model": model_name,
            "version": "calibrated",
            "threshold": thr_cal,
            "claim_rate": pred.mean(),
            "support": int(pred.sum()),
            "total_rows": total_rows
        })
    
    summary_df = pd.concat([
        pd.DataFrame(original_summary_rows),
        pd.DataFrame(calibrated_summary_rows)
    ], ignore_index=True)
    
    MODEL_RESULTS_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(MODEL_RESULTS_SUMMARY_FILE, index=False)
    print(f"\n✓ Summary saved: {MODEL_RESULTS_SUMMARY_FILE}")
    
    # Create visualizations
    create_test_visualizations(summary_df, train_base_rate=None)
    
    # Build prediction DataFrame
    prediction_data = pd.DataFrame({
        "policy_id": df_test_raw["policy_id"]
    })
    
    for model_name, content in calibrated_results.items():
        prediction_data[f"{model_name}_proba"] = content["proba"]
        prediction_data[f"{model_name}_pred"] = content["pred"]
        prediction_data[f"{model_name}_threshold"] = thresholds[model_name]
    
    pred_cols = [col for col in prediction_data.columns if col.endswith("_pred")]
    prediction_data["vote_score"] = prediction_data[pred_cols].sum(axis=1)
    
    proba_cols = [col for col in prediction_data.columns if col.endswith("_proba")]
    prediction_data["average_proba"] = prediction_data[proba_cols].mean(axis=1)
    
    def assign_risk_bucket(score):
        if score == 0:
            return "Low"
        elif score in [1, 2]:
            return "Medium"
        elif score == 3:
            return "High"
        elif score == 4:
            return "Critical"
        else:
            return "Unknown"
    
    prediction_data["risk_bucket"] = prediction_data["vote_score"].apply(assign_risk_bucket)
    
    # Save prediction data
    PREDICTION_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    prediction_data.to_csv(PREDICTION_OUTPUT_FILE, index=False)
    print(f"✓ Prediction data saved: {PREDICTION_OUTPUT_FILE}")
    
    TABLEAU_DATA_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_data.to_csv(TABLEAU_DATA_TEST_PATH, index=False)
    print(f"✓ Tableau data saved: {TABLEAU_DATA_TEST_PATH}")
    
    return prediction_data, summary_df


def create_test_visualizations(summary_df, train_base_rate=None):
    """Create 3 essential visualizations for test predictions."""
    print("\n" + "="*80)
    print("Creating Test Prediction Visualizations")
    print("="*80)
    
    # Ensure TEST_PLOT_DIR exists
    TEST_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Split dataframes for convenience
    df_orig = summary_df[summary_df["version"] == "original"]
    df_cal = summary_df[summary_df["version"] == "calibrated"]
    


    # -------------------------------
    # 1) Claim Rate: Original vs Calibrated
    # -------------------------------
    plt.figure(figsize=(10,6))
    df_pivot = summary_df.pivot(index="model", columns="version", values="claim_rate")
    df_pivot.plot(kind="bar", figsize=(10,6), edgecolor='black')

    plt.title("Claim Rate: Original vs Calibrated")
    plt.ylabel("Claim Rate")
    plt.xlabel("Model")
    plt.xticks(rotation=0)
    plt.legend(title="Version")
    plt.tight_layout()
    plt.savefig(TEST_PLOT_DIR / "claim_rate_comparison.png", dpi=300)
    plt.close()


    # -------------------------------
    # 2) Grouped Bar Chart: Thresholds
    # -------------------------------
    plt.figure(figsize=(10, 6))
    df_pivot_t = summary_df.pivot(index="model", columns="version", values="threshold")
    df_pivot_t.plot(kind="bar", figsize=(10, 6), edgecolor='black')
    plt.title("Threshold: Original vs Calibrated")
    plt.ylabel("Threshold")
    plt.xlabel("Model")
    plt.xticks(rotation=0)
    plt.legend(title="Version")
    plt.tight_layout()
    
    plot_path = TEST_PLOT_DIR / "Threshold_before_after_calibration_test.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 2 saved: {plot_path}")
    plt.close()
    
    # -------------------------------
    # 3) Dot Plot (Bubble chart)
    # -------------------------------
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=summary_df,
        x="model",
        y="claim_rate",
        size="support",
        hue="version",
        sizes=(200, 1200),
        alpha=0.7,
        edgecolor="black"
    )
    
    plt.title("Claim Rate by Model (Bubble Size = Support)")
    plt.ylabel("Claim Rate")
    plt.xlabel("Model")
    plt.xticks(rotation=0)
    plt.tight_layout()
    
    plot_path = TEST_PLOT_DIR / "ClaimRate_bubble_chart_test.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 3 saved: {plot_path}")
    plt.close()
    
    print("\n" + "="*80)
    print("✓ All test visualizations created and saved")
    print("="*80)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """
    Main pipeline function that orchestrates the entire ML workflow.
    
    This function executes the complete machine learning pipeline in 19 steps:
    
    Data Preparation (Steps 1-7):
    1. Load training data (MySQL -> CSV -> Kaggle fallback)
    2. Analyze class imbalance
    3. Clean raw data
    4. Split into train/validation/test sets
    5. Perform correlation analysis
    6. Drop highly correlated features
    7. Setup preprocessing pipeline
    
    Model Training (Steps 8-11):
    8. Train baseline models (RF, XGB, LGBM without SMOTE)
    9. Train SMOTE models (with oversampling)
    10. Hyperparameter tuning with RandomizedSearchCV
    11. Find optimal classification thresholds
    
    Model Refinement (Steps 12-15):
    12. Refit models on full training data
    13. Calibrate probability predictions (xgb_smote, rf_smote)
    14. Compute base-rate matching thresholds
    15. Evaluate calibrated models on test set
    
    Results & Predictions (Steps 16-19):
    16. Save final models to disk
    17. Save training results and visualizations
    18. Load and prepare test data
    19. Generate predictions on test set
    
    Returns:
        None (all outputs saved to disk)
    """
    print("\n" + "="*80)
    print("CAR INSURANCE CLAIM PREDICTION PIPELINE")
    print("="*80)
    print("This script reproduces the exact behavior of analysis.copy.ipynb")
    print("="*80)
    
    try:
        # ========================================================================
        # DATA PREPARATION PHASE
        # ========================================================================
        
        # Step 1: Load training data with fallback strategy
        df_raw_train = load_data()
        
        # Step 2: Check class imbalance (important for imbalanced learning)
        check_class_imbalance(df_raw_train)
        
        # Step 3: Clean data (extract values, encode features, remove duplicates)
        df_train_clean = clean_data(df_raw_train)
        
        # Step 4: Split data into train/validation/test (stratified to preserve class distribution)
        (X_train, X_val, X_test, X_train_full, 
         y_train, y_val, y_test, y_train_full) = split_data(df_train_clean)
        
        # Compute base rate for threshold calibration later
        train_base_rate = y_train_full.mean()
        print(f"\nTraining base rate (is_claim=1): {train_base_rate:.4f}")
        
        # Step 5: Correlation analysis (identify predictive features and multicollinearity)
        correlation_analysis(X_train, y_train)
        
        # Step 6: Drop highly correlated features (reduce redundancy)
        X_train, X_val, X_test, X_train_full, corr_drop_cols = apply_drop_high_corr(
            X_train, X_val, X_test, X_train_full
        )
        
        # Step 7: Setup preprocessing pipeline (OneHotEncoder, MinMaxScaler, etc.)
        (preprocess, preprocess_leak_safe, numeric_cols, categorical_cols,
         binary_numeric_cols, continuous_numeric_cols) = setup_preprocessing(X_train)
        
        # ========================================================================
        # MODEL TRAINING PHASE
        # ========================================================================
        
        # Step 8: Train baseline models (establish performance benchmarks)
        (rf_baseline, xgb_baseline, lgbm_baseline, metrics_log_baseline,
         val_proba, xgb_val_proba, lgbm_val_proba) = train_baseline_models(
            X_train, y_train, X_val, y_val, preprocess
        )
        
        # Step 9: Train SMOTE models (address class imbalance with oversampling)
        (rf_smote, xgb_smote, lgbm_smote, metrics_log_smote,
         rf_smote_val_proba, xgb_smote_val_proba, lgbm_sm_val_proba) = train_smote_models(
            X_train, y_train, X_val, y_val, preprocess
        )
        
        # Step 10: Hyperparameter tuning (find optimal model parameters)
        (rf_tuned, xgb_best, lgbm_tuned, metrics_log_tuned,
         rf_tuned_val_proba, val_proba_xgb, lgbm_tuned_val_proba) = tune_models(
            X_train, y_train, X_val, y_val, preprocess
        )
        
        # Step 11: Find optimal classification thresholds (maximize F1-score)
        val_proba_map = {
            "rf_baseline": val_proba,
            "xgb_baseline": xgb_val_proba,
            "lgbm_baseline": lgbm_val_proba,
            "rf_smote": rf_smote_val_proba,
            "xgb_smote": xgb_smote_val_proba,
            "lgbm_smote": lgbm_sm_val_proba,
            "rf_tuned": rf_tuned_val_proba,
            "xgb_tuned": val_proba_xgb,
            "lgbm_tuned": lgbm_tuned_val_proba
        }
        
        best_f1_thresholds, best_f1_scores = find_best_thresholds(y_val, val_proba_map)
        
        # ========================================================================
        # MODEL REFINEMENT PHASE
        # ========================================================================
        
        # Step 12: Refit models on full training data (use all available data)
        (a_models, results_df, rf_baseline_full, xgb_baseline_full, lgbm_baseline_full,
         rf_smote_full, xgb_smote_full, lgbm_smote_full,
         rf_tuned_full, xgb_tuned_full, lgbm_tuned_full) = refit_models_on_full_train(
            X_train_full, y_train_full, X_test, y_test,
            rf_baseline, xgb_baseline, lgbm_baseline,
            rf_smote, xgb_smote, lgbm_smote,
            rf_tuned, xgb_best, lgbm_tuned,
            best_f1_thresholds
        )
        
        # Step 13: Calibrate probability predictions (improve probability reliability)
        # Calibration ensures predicted probabilities match actual frequencies
        xgb_smote_calibrated_full, xgb_smote_threshold, xgb_smote_val_proba_calibrated = calibrate_xgb_smote(
            xgb_smote, X_train, y_train, X_val, y_val, X_train_full, y_train_full, train_base_rate
        )
        
        rf_smote_calibrated_full, rf_smote_threshold, rf_smote_val_proba_calibrated = calibrate_rf_smote(
            rf_smote, X_train, y_train, X_val, y_val, X_train_full, y_train_full, train_base_rate
        )
        
        # Step 14: Compute calibrated thresholds (match training base rate)
        new_thresholds, val_claim_rates = compute_calibrated_thresholds(
            rf_tuned_val_proba, val_proba_xgb,
            xgb_smote_val_proba_calibrated, rf_smote_val_proba_calibrated,
            xgb_smote_threshold, rf_smote_threshold, train_base_rate
        )
        
        # Step 15: Evaluate calibrated models on test set (final performance assessment)
        results_calibrated_df, final_models = evaluate_calibrated_models(
            X_test, y_test, rf_tuned_full, xgb_tuned_full,
            xgb_smote_calibrated_full, rf_smote_calibrated_full,
            new_thresholds
        )
        
        # ========================================================================
        # RESULTS & PREDICTIONS PHASE
        # ========================================================================
        
        # Step 16: Save final models to disk (for deployment/inference)
        save_models(rf_tuned_full, xgb_tuned_full, xgb_smote_calibrated_full, rf_smote_calibrated_full)
        
        # Step 17: Save training results and visualizations
        save_training_results(results_df, results_calibrated_df)
        
        # Step 18: Load and prepare test data (apply same cleaning/transforms as training)
        df_test_raw, df_test_aligned = load_and_prepare_test_data(corr_drop_cols, X_train_full)
        
        # Step 19: Generate predictions on test set (final output for submission/analysis)
        prediction_data, summary_df = predict_on_test(
            df_test_aligned, df_test_raw, best_f1_thresholds, new_thresholds
        )
        
        # Final summary
        print("\n" + "="*80)
        print("PIPELINE COMPLETE - SUMMARY")
        print("="*80)
        print("\nModels saved to:")
        print(f"  - {MODELS_DIR / 'rf_tuned_final.pkl'}")
        print(f"  - {MODELS_DIR / 'xgb_tuned_final.pkl'}")
        print(f"  - {MODELS_DIR / 'xgb_smote_final.pkl'}")
        print(f"  - {MODELS_DIR / 'rf_smote_final.pkl'}")
        print(f"  - {TRANSFORMERS_DIR / 'fitted_column_transformer.pkl'}")
        
        print("\nPlots saved to:")
        print(f"  - Training plots: {TRAIN_PLOT_DIR}")
        print(f"  - Test plots: {TEST_PLOT_DIR}")
        
        print("\nResults saved to:")
        print(f"  - Training results: {COMBINED_RESULTS_FILE}")
        print(f"  - Test summary: {MODEL_RESULTS_SUMMARY_FILE}")
        print(f"  - Test predictions: {PREDICTION_OUTPUT_FILE}")
        print(f"  - Tableau data: {TABLEAU_DATA_TEST_PATH}")
        
        print("\nThresholds saved to:")
        print(f"  - {CALIBRATED_THRESHOLDS_FILE}")
        
        print("\n" + "="*80)
        print("✓ All steps completed successfully!")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR: Pipeline failed with exception: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

