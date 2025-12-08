import warnings
from pathlib import Path
import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
    StratifiedShuffleSplit
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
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
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import randint, uniform
import joblib
from src.connection import get_db_connection
from src.config import (
    ROOT,
    DATA_DIR,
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
    RANDOM_STATE,
)


# Initialize environment, paths, and global settings.
def setup_environment():
    print("Initializing environment and ensuring paths exist...")
    warnings.filterwarnings("ignore")
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    pd.set_option("display.max_columns", None)
    np.random.seed(RANDOM_STATE)

    # Ensure all necessary directories exist
    for path in [
        CLEANED_DATA_PATH.parent,
        RESULTS_DIR,
        TRAIN_RESULTS_DIR,
        TEST_RESULTS_DIR,
        TRAIN_PLOT_DIR,
        TEST_PLOT_DIR,
        MODELS_DIR,
        TRANSFORMERS_DIR,
        RAW_DATA_TEST_PATH.parent,
        TABLEAU_DATA_TEST_PATH.parent,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    return (
        ROOT,
        DATA_DIR,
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
        RANDOM_STATE,
    )


# Load raw training data from MySQL or CSV fallback.
def load_training_data(raw_data_path=RAW_DATA_TRAIN_PATH):
    print("Loading raw training data...")
    data_path = raw_data_path

    try:
        engine = get_db_connection()
        df_raw_train = pd.read_sql("SELECT * FROM train_data;", engine)
        df_raw_train.to_csv(raw_data_path, index=False)
        print("Loaded data from MySQL and saved to CSV.")

    except Exception as e:
        print(f"Database connection failed. Original error: {e}")
        if data_path.exists():
            df_raw_train = pd.read_csv(data_path)
            print("Loaded data from CSV file.")
        else:
            raise FileNotFoundError("faild to load data from both sources")

    print(f"Raw shape: {df_raw_train.shape}")
    df_raw_train.head()
    return df_raw_train


# Plot and log class imbalance for the target variable.
def check_class_imbalance(df_raw_train, train_plot_dir=TRAIN_PLOT_DIR):
    print("Plotting class imbalance...")
    class_counts = df_raw_train['is_claim'].value_counts()
    print(class_counts)
    print('Class proportions:')
    print(class_counts / len(df_raw_train))

    plt.figure(figsize=(4, 4))
    sns.barplot(x=class_counts.index, y=class_counts.values, palette='Blues_d')
    plt.title('is_claim distribution')
    plt.ylabel('Count')
    plt.xlabel('is_claim')
    plt.tight_layout()
    plot_path = train_plot_dir / "is_claim_distrivution.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"Saving plot: {plot_path}")
    plt.close()
    return class_counts


# Deterministic cleaning function shared by train and test.
def clean_raw(df):
    df = df.copy()

    # extracting only the first numbers and leaving text and rpm
    power_cols = ["max_power", "max_torque"]

    for col in power_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.split("@").str[0]
                .str.extract(r"(\d+)")
                .astype("Int64")
            )

    # ---------------------------
    # Map Yes/No → 1/0
    # ---------------------------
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

    # ---------------------------
    # Drop deterministic columns
    # (same as original code)
    # ---------------------------
    drop_cols = [
        'policy_id', 'length', 'width', 'height', 'gross_weight'
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # ---------------------------
    # Remove duplicates
    # ---------------------------
    df = df.drop_duplicates()

    return df


# Clean the training data and persist the cleaned dataset.
def clean_training_data(df_raw_train, cleaned_data_path=CLEANED_DATA_PATH):
    print("Cleaning training data and saving cleaned file...")
    df_train_clean = clean_raw(df_raw_train)
    df_train_clean.head()
    df_train_clean.to_pickle(cleaned_data_path)
    print(f"Saved cleaned data to: {cleaned_data_path}")
    return df_train_clean


# Drop highly correlated columns from training and associated datasets.
def drop_high_corr(X_train, others, threshold=0.85):
    num_cols = X_train.select_dtypes(include=[np.number]).columns
    corr = X_train[num_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_cols = [col for col in upper.columns if any(upper[col] > threshold)]
    cleaned_train = X_train.drop(columns=drop_cols, errors='ignore')
    cleaned_others = [df.drop(columns=drop_cols, errors='ignore') for df in others]
    return cleaned_train, cleaned_others, drop_cols


# Split dataset into train, validation, and test sets.
def split_train_test_data(df_train_clean, random_state=RANDOM_STATE):
    print("Splitting data into train, validation, and test sets...")
    X = df_train_clean.drop(columns=['is_claim'])
    y = df_train_clean['is_claim']

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=random_state
    )

    print(f'Train_full: {X_train_full.shape}, Test: {X_test.shape}')
    print('Positive class ratios -> Train_full: {:.2%}, Test: {:.2%}'.format(
        y_train_full.mean(), y_test.mean()))
    return X, y, X_train_full, X_test, y_train_full, y_test, X_train, X_val, y_train, y_val


# Plot correlation matrix of numeric features and target.
def plot_correlation_matrix(X_train, y_train, train_plot_dir=TRAIN_PLOT_DIR):
    print("Plotting correlation matrix...")
    X_train_numeric = X_train.select_dtypes(include=[np.number])
    corr_df = X_train_numeric.copy()
    corr_df['is_claim'] = y_train.values

    corr = corr_df.corr()
    cols = corr.columns
    corr = corr.loc[cols, cols]
    mask = np.triu(np.ones(corr.shape, dtype=bool))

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
    plot_path = train_plot_dir / "correlation_matrix.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"Saving plot: {plot_path}")
    plt.close()
    return corr


# Plot correlation of features with the target.
def plot_feature_correlations(corr, train_plot_dir=TRAIN_PLOT_DIR):
    print("Plotting feature correlations with target...")
    feature_target_corr = corr['is_claim'].drop('is_claim').sort_values(key=lambda s: s.abs(), ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_target_corr.index, y=feature_target_corr.values, palette='crest')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Correlation with is_claim')
    plt.title('Feature correlations with is_claim (training set)')
    plt.tight_layout()
    plot_path = train_plot_dir / "feature_correlations_with_is_claim.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"Saving plot: {plot_path}")
    plt.close()
    return feature_target_corr


# Plot highly correlated feature pairs.
def plot_high_corr_pairs(corr, train_plot_dir=TRAIN_PLOT_DIR):
    print("Plotting high correlation pairs...")
    feature_corr = corr.drop(index='is_claim', columns='is_claim')
    upper = feature_corr.where(np.triu(np.ones(feature_corr.shape), k=1).astype(bool))

    high_feats = set()
    for (f1, f2), value in upper.stack().items():
        if abs(value) > 0.5:
            high_feats.update([f1, f2])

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
        plot_path = train_plot_dir / "Inter-feature correlations above 0.5 (absolute).png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=300)
        print(f"Saving plot: {plot_path}")
        plt.close()
    else:
        print('No feature pairs with correlation magnitude above 0.5.')
    return high_feats


# Drop correlated columns and report shapes.
def apply_corr_drop(X_train, X_val, X_test, X_train_full):
    print("Applying correlated feature drop...")
    X_train, [X_val, X_test, X_train_full], corr_drop_cols = drop_high_corr(
        X_train, [X_val, X_test, X_train_full], threshold=0.85
    )

    print(f'After dropping correlated features -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}')
    print('Dropped correlated columns:', corr_drop_cols)
    return X_train, X_val, X_test, X_train_full, corr_drop_cols


# Summarize splits and column types.
def summarize_splits(X_train, X_val, X_test, y_train, y_val, y_test, corr_drop_cols):
    print("Summarizing dataset splits...")
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()

    print(f'Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}')
    print('Positive class ratios -> Train: {:.2%}, Val: {:.2%}, Test: {:.2%}'.format(
        y_train.mean(), y_val.mean(), y_test.mean()))
    print('Dropped correlated columns:', corr_drop_cols)
    return numeric_cols, categorical_cols


# Split numeric columns into binary and continuous sets.
def split_numeric_columns(numeric_cols, X_train):
    print("Splitting numeric columns into binary and continuous...")
    binary_numeric_cols = [
        col for col in numeric_cols
        if X_train[col].nunique() <= 2 and col in X_train.columns
    ]

    continuous_numeric_cols = [
        col for col in numeric_cols
        if col not in binary_numeric_cols and col in X_train.columns
    ]

    print(f"Split Numeric Cols: Binary ({len(binary_numeric_cols)}), Continuous ({len(continuous_numeric_cols)})")
    return binary_numeric_cols, continuous_numeric_cols


# Compute base positive rate of training data.
def compute_train_base_rate(y_train_full):
    print("Computing training base rate...")
    train_base_rate = y_train_full.mean()
    print(f"Training base rate (is_claim=1): {train_base_rate:.4f}")
    return train_base_rate


# Build preprocessing pipeline for categorical and numeric features.
def build_preprocess_pipeline(categorical_cols, continuous_numeric_cols, binary_numeric_cols):
    print("Building preprocessing pipeline...")
    preprocess = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('cont', MinMaxScaler(), continuous_numeric_cols),
            ('bin', 'passthrough', binary_numeric_cols)
        ],
        remainder='drop'
    )
    return preprocess


# Initialize metrics log dictionary.
def init_metrics_log():
    print("Initializing metrics log...")
    metrics_log = {}
    return metrics_log


# Compute confusion-matrix-based metrics for predictions.
def summarize_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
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


# Find the threshold that maximizes F1.
def find_best_threshold(y_true, y_proba, step=0.01):
    best_thr = 0.5
    best_f1 = -1
    for thr in np.arange(0.05, 0.95 + step, step):
        preds = (y_proba >= thr).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr, best_f1


# Evaluate predictions using a supplied threshold.
def evaluate_with_threshold(y_true, y_proba, model_name, threshold):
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


# Compute threshold based on base rate.
def threshold_from_base_rate(proba, base_rate):
    """
    Compute a threshold t such that approximately 'base_rate'
    of samples have probability >= t.
    """
    return float(np.quantile(proba, 1 - base_rate))


# Train RandomForest baseline model.
def train_rf_baseline_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training RandomForest baseline model...")
    rf_baseline = Pipeline(
        steps=[
            ('preprocess', preprocess),
            ('model', RandomForestClassifier(
                n_estimators=3,
                random_state=random_state,
                class_weight='balanced',
                n_jobs=-1
            ))
        ]
    )

    rf_baseline.fit(X_train, y_train)
    val_pred = rf_baseline.predict(X_val)
    val_proba = rf_baseline.predict_proba(X_val)[:, 1]

    metrics_log['rf_baseline_val'] = summarize_metrics(y_val, val_pred, val_proba)
    print(metrics_log['rf_baseline_val'])
    print("Classification report (val):", classification_report(y_val, val_pred))
    return rf_baseline, val_pred, val_proba, metrics_log


# Train XGBoost baseline model.
def train_xgb_baseline_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training XGBoost baseline model...")
    xgb_baseline = Pipeline([
        ('preprocess', preprocess),
        ('model', XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            random_state=random_state,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1
        ))
    ])

    xgb_baseline.fit(X_train, y_train)
    xgb_val_pred = xgb_baseline.predict(X_val)
    xgb_val_proba = xgb_baseline.predict_proba(X_val)[:, 1]
    metrics_log['xgb_baseline_val'] = summarize_metrics(y_val, xgb_val_pred, xgb_val_proba)
    print(metrics_log['xgb_baseline_val'])
    print("Classification report (val):", classification_report(y_val, xgb_val_pred))
    return xgb_baseline, xgb_val_pred, xgb_val_proba, metrics_log


# Train LightGBM baseline model.
def train_lgbm_baseline_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training LightGBM baseline model...")
    lgbm_baseline = Pipeline([
        ('preprocess', preprocess),
        ('model', LGBMClassifier(
            random_state=random_state,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            metric='binary_logloss',
            num_leaves=31,
            verbose=-1
        ))
    ])

    lgbm_baseline.fit(X_train, y_train)
    lgbm_val_pred = lgbm_baseline.predict(X_val)
    lgbm_val_proba = lgbm_baseline.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_baseline_val'] = summarize_metrics(y_val, lgbm_val_pred, lgbm_val_proba)
    print(metrics_log['lgbm_baseline_val'])
    print("Classification report (val):", classification_report(y_val, lgbm_val_pred))
    return lgbm_baseline, lgbm_val_pred, lgbm_val_proba, metrics_log


# Train RandomForest with SMOTE.
def train_rf_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training RandomForest with SMOTE...")
    rf_smote = ImbPipeline(
        steps=[
            ('preprocess', preprocess),
            ('smote', SMOTE(random_state=random_state)),
            ('model', RandomForestClassifier(
                max_depth=5,
                n_estimators=10,
                random_state=random_state,
                n_jobs=-1
            ))
        ]
    )

    rf_smote.fit(X_train, y_train)
    val_pred_smote = rf_smote.predict(X_val)
    val_proba_smote = rf_smote.predict_proba(X_val)[:, 1]

    metrics_log['rf_smote_val'] = summarize_metrics(y_val, val_pred_smote, val_proba_smote)
    print(metrics_log['rf_smote_val'])
    print("Classification report (val):", classification_report(y_val, val_pred_smote))
    return rf_smote, val_pred_smote, val_proba_smote, metrics_log


# Train XGBoost with SMOTE.
def train_xgb_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training XGBoost with SMOTE...")
    xgb_smote = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=random_state)),
        ('model', XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            random_state=random_state,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1
        ))
    ])

    xgb_smote.fit(X_train, y_train)

    xgb_smote_val_pred = xgb_smote.predict(X_val)
    xgb_smote_val_proba = xgb_smote.predict_proba(X_val)[:, 1]

    metrics_log['xgb_smote_val'] = summarize_metrics(y_val, xgb_smote_val_pred, xgb_smote_val_proba)
    print(metrics_log['xgb_smote_val'])
    print("Classification report (val):", classification_report(y_val, xgb_smote_val_pred))
    return xgb_smote, xgb_smote_val_pred, xgb_smote_val_proba, metrics_log


# Train LightGBM with SMOTE.
def train_lgbm_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Training LightGBM with SMOTE...")
    lgbm_smote = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=random_state)),
        ('model', LGBMClassifier(
            random_state=random_state,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            metric='binary_logloss',
            num_leaves=31,
            verbose=-1
        ))
    ])

    lgbm_smote.fit(X_train, y_train)
    lgbm_sm_val_pred = lgbm_smote.predict(X_val)
    lgbm_sm_val_proba = lgbm_smote.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_smote_val'] = summarize_metrics(y_val, lgbm_sm_val_pred, lgbm_sm_val_proba)
    print(metrics_log['lgbm_smote_val'])
    print("Classification report (val):", classification_report(y_val, lgbm_sm_val_pred))
    return lgbm_smote, lgbm_sm_val_pred, lgbm_sm_val_proba, metrics_log


# Tune RandomForest with SMOTE via RandomizedSearchCV.
def tune_rf_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state, rf_smote):
    print("Tuning RandomForest with SMOTE via RandomizedSearchCV...")
    rf_smote_tune = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=random_state)),
        ('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))
    ])

    rf_param_dist = {
        'model__n_estimators': randint(200, 600),
        'model__max_depth': randint(3, 12),
        'model__min_samples_split': randint(2, 6),
        'model__min_samples_leaf': randint(1, 3),
        'model__max_features': ['sqrt', 'log2', None]
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    rf_search = RandomizedSearchCV(
        estimator=rf_smote_tune,
        param_distributions=rf_param_dist,
        n_iter=20,
        scoring='f1',
        cv=3,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
        refit=True
    )

    rf_search.fit(X_train, y_train)
    print('Best RF params:', rf_search.best_params_)

    rf_tuned = rf_search.best_estimator_
    rf_tuned_val_pred = rf_tuned.predict(X_val)
    rf_tuned_val_proba = rf_tuned.predict_proba(X_val)[:, 1]
    metrics_log['rf_tuned_val'] = summarize_metrics(y_val, rf_tuned_val_pred, rf_tuned_val_proba)
    print(metrics_log['rf_tuned_val'])

    rf_smote_val_pred = rf_smote.predict(X_val)
    rf_smote_val_proba = rf_smote.predict_proba(X_val)[:, 1]

    metrics_log['rf_smote_val'] = summarize_metrics(y_val, rf_smote_val_pred, rf_smote_val_proba)
    print(metrics_log['rf_smote_val'])
    print("Classification report (val):", classification_report(y_val, rf_smote_val_pred))
    return (
        rf_smote_tune,
        rf_param_dist,
        cv,
        rf_search,
        rf_tuned,
        rf_tuned_val_pred,
        rf_tuned_val_proba,
        rf_smote_val_pred,
        rf_smote_val_proba,
        metrics_log,
    )


# Tune XGBoost with SMOTE via RandomizedSearchCV.
def tune_xgb_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Tuning XGBoost with SMOTE via RandomizedSearchCV...")
    xgb_base = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',
        random_state=random_state,
        n_estimators=50,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1
    )

    xgb_pipe = ImbPipeline(
        steps=[
            ('preprocess', preprocess),
            ('smote', SMOTE(random_state=random_state)),
            ('model', xgb_base)
        ]
    )

    param_dist = {
        'model__n_estimators': randint(300, 900),
        'model__max_depth': randint(3, 7),
        'model__learning_rate': uniform(0.03, 0.06),
        'model__subsample': uniform(0.7, 0.2),
        'model__colsample_bytree': uniform(0.7, 0.2),
        'model__min_child_weight': randint(1, 10)
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=param_dist,
        n_iter=20,
        scoring='f1',
        cv=3,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
        refit=True
    )

    xgb_search.fit(X_train, y_train)

    xgb_best = xgb_search.best_estimator_
    print("Best params:", xgb_search.best_params_)

    val_pred_xgb = xgb_best.predict(X_val)
    val_proba_xgb = xgb_best.predict_proba(X_val)[:, 1]
    metrics_log['xgb_val_default'] = summarize_metrics(y_val, val_pred_xgb, val_proba_xgb)
    print(metrics_log['xgb_val_default'])
    print("Classification report (val):", classification_report(y_val, val_pred_xgb))
    return (
        xgb_base,
        xgb_pipe,
        param_dist,
        cv,
        xgb_search,
        xgb_best,
        val_pred_xgb,
        val_proba_xgb,
        metrics_log,
    )


# Tune LightGBM with SMOTE via RandomizedSearchCV.
def tune_lgbm_smote_model(preprocess, X_train, y_train, X_val, y_val, metrics_log, random_state=RANDOM_STATE):
    print("Tuning LightGBM with SMOTE via RandomizedSearchCV...")
    lgbm_pipe = ImbPipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=random_state)),
        ('model', LGBMClassifier(
            random_state=random_state,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            metric='binary_logloss',
            verbose=-1
        ))
    ])

    lgbm_param_dist = {
        'model__n_estimators': randint(300, 800),
        'model__learning_rate': uniform(0.02, 0.08),
        'model__max_depth': randint(3, 10),
        'model__subsample': uniform(0.7, 0.25),
        'model__colsample_bytree': uniform(0.7, 0.25),
        'model__num_leaves': randint(16, 64)
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    lgbm_search = RandomizedSearchCV(
        estimator=lgbm_pipe,
        param_distributions=lgbm_param_dist,
        n_iter=20,
        scoring='f1',
        cv=3,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
        refit=True
    )

    lgbm_search.fit(X_train, y_train)
    print('Best LGBM params:', lgbm_search.best_params_)

    lgbm_tuned = lgbm_search.best_estimator_
    lgbm_tuned_val_pred = lgbm_tuned.predict(X_val)
    lgbm_tuned_val_proba = lgbm_tuned.predict_proba(X_val)[:, 1]
    metrics_log['lgbm_tuned_val'] = summarize_metrics(y_val, lgbm_tuned_val_pred, lgbm_tuned_val_proba)
    print(metrics_log['lgbm_tuned_val'])
    return (
        lgbm_pipe,
        lgbm_param_dist,
        cv,
        lgbm_search,
        lgbm_tuned,
        lgbm_tuned_val_pred,
        lgbm_tuned_val_proba,
        metrics_log,
    )


# Compute best thresholds per model based on validation data.
def compute_best_thresholds(
    y_val,
    val_proba,
    xgb_val_proba,
    lgbm_val_proba,
    rf_smote_val_proba,
    xgb_smote_val_proba,
    lgbm_sm_val_proba,
    rf_tuned_val_proba,
    val_proba_xgb,
    lgbm_tuned_val_proba,
):
    print("Computing best thresholds for all models...")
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

    best_f1_thresholds = {}
    best_f1_scores = {}

    for name, proba in val_proba_map.items():
        thr, best_f1 = find_best_threshold(y_val, proba)
        best_f1_thresholds[name] = thr
        best_f1_scores[name] = best_f1

    for name, thr in best_f1_thresholds.items():
        print(f"Best threshold {name} (val): {thr:.2f} | F1: {best_f1_scores[name]:.3f}")

    thr_rf_tuned = best_f1_thresholds["rf_tuned"]
    thr_xgb_tuned = best_f1_thresholds["xgb_tuned"]
    thr_lgbm_tuned = best_f1_thresholds["lgbm_tuned"]
    return (
        val_proba_map,
        best_f1_thresholds,
        best_f1_scores,
        thr_rf_tuned,
        thr_xgb_tuned,
        thr_lgbm_tuned,
    )


# Refit models on full training data and score on test set.
def refit_and_score_models(
    X_train_full,
    y_train_full,
    X_test,
    y_test,
    best_f1_thresholds,
    rf_baseline,
    xgb_baseline,
    lgbm_baseline,
    rf_smote,
    xgb_smote,
    lgbm_smote,
    rf_tuned,
    xgb_best,
    lgbm_tuned,
    thr_rf_tuned,
    thr_xgb_tuned,
    thr_lgbm_tuned,
):
    print("Refitting models on full training data and scoring on test set...")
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
    a_models['xgb_smote'] = (xgb_smote_full, xgsm, best_f1_thresholds['xgb_smote'])

    lgbm_smote_full = clone(lgbm_smote).fit(X_train_full, y_train_full)
    lgbmsm = lgbm_smote_full.predict_proba(X_test)[:, 1]
    a_models['lgbm_smote'] = (lgbm_smote_full, lgbmsm, best_f1_thresholds['lgbm_smote'])

    rf_tuned_full = clone(rf_tuned).fit(X_train_full, y_train_full)
    rf_tuned_test = rf_tuned_full.predict_proba(X_test)[:, 1]
    a_models['rf_tuned'] = (rf_tuned_full, rf_tuned_test, thr_rf_tuned)

    xgb_tuned_full = clone(xgb_best).fit(X_train_full, y_train_full)
    xgb_tuned_test = xgb_tuned_full.predict_proba(X_test)[:, 1]
    a_models['xgb_tuned'] = (xgb_tuned_full, xgb_tuned_test, thr_xgb_tuned)

    lgbm_tuned_full = clone(lgbm_tuned).fit(X_train_full, y_train_full)
    lgbm_tuned_test = lgbm_tuned_full.predict_proba(X_test)[:, 1]
    a_models['lgbm_tuned'] = (lgbm_tuned_full, lgbm_tuned_test, thr_lgbm_tuned)

    results = []
    for name, (_, proba, thr) in a_models.items():
        results.append(evaluate_with_threshold(y_test, proba, name, thr))

    results_df = pd.DataFrame(results).sort_values('f1_1', ascending=False)
    results_df
    return (
        a_models,
        results_df,
        rf_baseline_full,
        xgb_baseline_full,
        lgbm_baseline_full,
        rf_smote_full,
        xgb_smote_full,
        lgbm_smote_full,
        rf_tuned_full,
        xgb_tuned_full,
        lgbm_tuned_full,
    )


# Plot test results (F1, Recall, ROC-AUC).
def plot_test_results(results_df, test_plot_dir=TEST_PLOT_DIR):
    print("Returning test results without generating plots...")
    results_table = results_df
    results_table
    return results_table


# Compute calibrated thresholds based on base rate.
def compute_calibrated_thresholds(train_base_rate, rf_tuned_val_proba, val_proba_xgb, xgb_smote_val_proba, rf_smote_val_proba):
    print("Computing calibrated thresholds based on base rate...")
    val_probas = {
        "rf_tuned": rf_tuned_val_proba,
        "xgb_tuned": val_proba_xgb,
        "xgb_smote": xgb_smote_val_proba,
        "rf_smote": rf_smote_val_proba
    }

    new_thresholds = {
        name: threshold_from_base_rate(proba, train_base_rate)
        for name, proba in val_probas.items()
    }

    print("New calibrated thresholds based on train base rate:\n")
    for name, thr in new_thresholds.items():
        print(f"{name}: {thr:.4f}")

    CALIBRATED_THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATED_THRESHOLDS_FILE, "w") as f:
        json.dump(new_thresholds, f, indent=4)
    print(f"Saved calibrated thresholds to: {CALIBRATED_THRESHOLDS_FILE}")
    return val_probas, new_thresholds


# Validate calibrated thresholds on validation set.
def validate_calibrated_thresholds(val_probas, new_thresholds):
    print("Validating calibrated thresholds on validation set...")
    val_claim_rates = {
        name: (proba >= new_thresholds[name]).mean()
        for name, proba in val_probas.items()
    }

    for name, rate in val_claim_rates.items():
        print(f"{name} | threshold={new_thresholds[name]:.4f} | val_claim_rate={rate:.4f}")
    return val_claim_rates


# Refit calibrated models on full training data and evaluate on test.
def refit_calibrated_models(X_train_full, y_train_full, X_test, y_test, rf_tuned, xgb_best, rf_smote, xgb_smote):
    print("Refitting calibrated models on full training data...")
    model_objects = {
        "rf_tuned": rf_tuned,
        "xgb_tuned": xgb_best,
        "rf_smote": rf_smote,
        "xgb_smote": xgb_smote
    }

    with open(CALIBRATED_THRESHOLDS_FILE) as f:
        calibrated_thresholds = json.load(f)

    final_models = {}
    for name, model_obj in model_objects.items():
        m = clone(model_obj).fit(X_train_full, y_train_full)
        proba_test = m.predict_proba(X_test)[:, 1]
        final_models[name] = (m, proba_test, calibrated_thresholds[name])

    print("Evaluating calibrated models on TEST set (reporting only)...")
    results_calibrated = [
        evaluate_with_threshold(y_test, proba, name, thr)
        for name, (_, proba, thr) in final_models.items()
    ]

    results_calibrated_df = pd.DataFrame(results_calibrated).sort_values("f1_1", ascending=False)
    results_calibrated_df
    return final_models, results_calibrated_df


# Extract feature importances from tuned XGBoost model.
def extract_feature_importances(xgb_tuned_full):
    print("Extracting feature importances from XGBoost tuned model...")
    pre_fitted = xgb_tuned_full.named_steps['preprocess']
    feature_names = pre_fitted.get_feature_names_out()
    importances = pd.Series(xgb_tuned_full.named_steps['model'].feature_importances_, index=feature_names)
    importances.sort_values(ascending=False).head(20)

    return pre_fitted, feature_names, importances.sort_values(ascending=False).head(20)


# Save final models and preprocessing transformer.
def save_models_and_transformer(rf_tuned_full, xgb_tuned_full, xgb_smote_full, rf_smote_full, pre_fitted):
    print("Saving trained models and preprocessing transformer...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    final_models = {
        MODELS_DIR / "rf_tuned_final.pkl": rf_tuned_full,
        MODELS_DIR / "xgb_tuned_final.pkl": xgb_tuned_full,
        MODELS_DIR / "xgb_smote_final.pkl": xgb_smote_full,
        MODELS_DIR / "rf_smote_final.pkl": rf_smote_full
    }

    for filepath, model_obj in final_models.items():
        joblib.dump(model_obj, filepath)
        print(f"Saving model: {filepath}")

    preprocess_path = TRANSFORMERS_DIR / "fitted_column_transformer.pkl"
    joblib.dump(pre_fitted, preprocess_path)
    print(f"Preprocess saved: {preprocess_path}")
    return final_models, preprocess_path


# Save combined model results and plot comparison.
def save_combined_results(results_df, results_calibrated_df, train_plot_dir=TRAIN_PLOT_DIR):
    print("Saving combined results and plotting F1 comparison...")
    results_df["version"] = "before_calibration"
    results_calibrated_df["version"] = "after_calibration"

    combined_results = pd.concat(
        [results_df, results_calibrated_df],
        axis=0,
        ignore_index=True
    )
    COMBINED_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined_results.to_csv(
        COMBINED_RESULTS_FILE,
        index=False
    )
    plt.figure(figsize=(10,6))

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

    plot_path = train_plot_dir / "F1_before_after_calibration.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"Saving plot: {plot_path}")
    plt.close()
    combined_results
    return combined_results


# Load Kaggle test data from MySQL or CSV fallback.
def load_test_data(raw_data_test_path=RAW_DATA_TEST_PATH):
    print("Loading test data...")
    data_path = raw_data_test_path

    try:
        engine = get_db_connection()
        df_raw_test = pd.read_sql("SELECT * FROM test_data;", engine)
        df_raw_test.to_csv(data_path, index=False)
        print("Loaded data from MySQL and saved to CSV.")

    except Exception as e:
        print(f"Database connection failed. Original error: {e}")
        if data_path.exists():
            df_raw_test = pd.read_csv(data_path)
            print("Loaded data from CSV file.")
        else:
            raise FileNotFoundError("faild to load data from both sources")

    df_test_raw = df_raw_test.copy()

    print(f"Raw shape: {df_test_raw.shape}")
    df_test_raw.head()
    return df_test_raw


# Clean the Kaggle test data.
def clean_test_data(df_test_raw):
    print("Cleaning test data...")
    df_test_clean = clean_raw(df_test_raw)

    print(df_test_clean.info())
    print("duplicated:", df_test_clean.duplicated().sum())
    print(df_test_clean.shape)
    df_test_clean.head()
    return df_test_clean


# Align test columns to training set schema.
def align_test_columns(df_test_clean, corr_drop_cols, X_train_full):
    print("Aligning test columns to training schema...")
    df_test_aligned = df_test_clean.drop(columns=corr_drop_cols, errors='ignore')
    df_test_aligned = df_test_aligned[[col for col in X_train_full.columns]]
    print("Aligned test shape:", df_test_aligned.shape)
    df_test_aligned.head()
    return df_test_aligned


# Load saved trained models from disk.
def load_saved_models():
    print("Loading saved models from disk...")
    models_dir = MODELS_DIR

    loaded_models = {
        "rf_tuned": joblib.load(models_dir / "rf_tuned_final.pkl"),
        "xgb_tuned": joblib.load(models_dir / "xgb_tuned_final.pkl"),
        "xgb_smote": joblib.load(models_dir / "xgb_smote_final.pkl"),
        "rf_smote": joblib.load(models_dir / "rf_smote_final.pkl")
    }

    print("Loaded models ready for evaluation.")
    return loaded_models


# Prepare original and calibrated thresholds plus row counts.
def prepare_thresholds(best_f1_thresholds, df_test_aligned):
    print("Preparing thresholds for prediction summaries...")
    original_thresholds = {
        "rf_tuned": best_f1_thresholds["rf_tuned"],
        "xgb_tuned": best_f1_thresholds["xgb_tuned"],
        "xgb_smote": best_f1_thresholds["xgb_smote"],
        "rf_smote": best_f1_thresholds["rf_smote"]
    }

    with open(CALIBRATED_THRESHOLDS_FILE) as f:
        thresholds = json.load(f)

    total_rows = df_test_aligned.shape[0]

    print("Models, thresholds, and row count loaded successfully.")
    return original_thresholds, thresholds, total_rows


# Summarize predictions using original and calibrated thresholds.
def summarize_predictions(loaded_models, original_thresholds, thresholds, df_test_aligned, total_rows):
    print("Summarizing predictions for original and calibrated thresholds...")
    original_results = {}

    print("\n=== Prediction Summary Using ORIGINAL F1 Thresholds ===\n")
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

    print("\n=== Prediction Summary Using CALIBRATED Base-Rate Thresholds ===\n")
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
    return original_results, calibrated_results


# Build summary dataframe for original and calibrated predictions.
def build_summary_dataframe(loaded_models, original_results, calibrated_results, original_thresholds, thresholds, total_rows):
    print("Building summary dataframe for prediction comparisons...")
    original_summary_rows = []
    for model_name in loaded_models.keys():
        thr_orig = original_thresholds[model_name]
        proba = original_results[model_name]["proba"]
        pred = original_results[model_name]["pred"]
        original_summary_rows.append({
            "model": model_name,
            "version": "original",
            "threshold": thr_orig,
            "claim_rate": pred.mean(),
            "support": int(pred.sum()),
            "total_rows": total_rows
        })

    df_original_summary = pd.DataFrame(original_summary_rows)

    calibrated_summary_rows = []
    for model_name in loaded_models.keys():
        thr_cal = thresholds[model_name]
        proba = calibrated_results[model_name]["proba"]
        pred = calibrated_results[model_name]["pred"]
        calibrated_summary_rows.append({
            "model": model_name,
            "version": "calibrated",
            "threshold": thr_cal,
            "claim_rate": pred.mean(),
            "support": int(pred.sum()),
            "total_rows": total_rows
        })

    df_calibrated_summary = pd.DataFrame(calibrated_summary_rows)

    summary_df = pd.concat([df_original_summary, df_calibrated_summary], ignore_index=True)
    MODEL_RESULTS_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(MODEL_RESULTS_SUMMARY_FILE)
    print(f"Saved model prediction summary to: {MODEL_RESULTS_SUMMARY_FILE}")

    summary_df
    return summary_df


# Plot claim rate comparison before/after calibration.
def plot_claim_rate_comparison(summary_df, test_plot_dir=TEST_PLOT_DIR):
    print("Plotting claim rate comparison before and after calibration...")
    plt.figure(figsize=(10,6))

    sns.barplot(
        data=summary_df,
        x="model",
        y="claim_rate",
        hue="version",
        palette="viridis"
    )

    plt.title("Claim Rate Before vs After Calibration", fontsize=14)
    plt.ylabel("Claim Rate (Predicted)")
    plt.xlabel("Model")
    plt.legend(title="Version")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plot_path = test_plot_dir / "ClaimRate_before_after_calibration.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"Saving plot: {plot_path}")
    plt.close()
    return summary_df


# Build prediction dataframe with probabilities, thresholds, and risk buckets.
def build_prediction_output(df_test_raw, calibrated_results, thresholds):
    print("Building prediction output dataframe...")
    predicion_data = pd.DataFrame({
        "policy_id": df_test_raw["policy_id"]
    })

    for model_name, content in calibrated_results.items():
        predicion_data[f"{model_name}_proba"] = content["proba"]
        predicion_data[f"{model_name}_pred"] = content["pred"]
        predicion_data[f"{model_name}_threshold"] = thresholds[model_name]

    pred_cols = [col for col in predicion_data.columns if col.endswith("_pred")]
    predicion_data["vote_score"] = predicion_data[pred_cols].sum(axis=1)

    proba_cols = [col for col in predicion_data.columns if col.endswith("_proba")]
    predicion_data["average_proba"] = predicion_data[proba_cols].mean(axis=1)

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

    predicion_data["risk_bucket"] = predicion_data["vote_score"].apply(assign_risk_bucket)
    return predicion_data


# Save prediction outputs to disk and Tableau location.
def save_prediction_outputs(predicion_data):
    print("Saving prediction outputs...")
    PREDICTION_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    predicion_data.to_csv(PREDICTION_OUTPUT_FILE)
    print(f"Saving prediction CSV: {PREDICTION_OUTPUT_FILE}")

    TABLEAU_DATA_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    predicion_data.to_csv(TABLEAU_DATA_TEST_PATH, index=False)
    print(f"Saving Tableau CSV: {TABLEAU_DATA_TEST_PATH}")
    return PREDICTION_OUTPUT_FILE


# Count vote scores for predictions.
def count_vote_scores(predicion_data):
    print("Counting vote scores in prediction output...")
    predicion_data["vote_score"].value_counts()
    return predicion_data["vote_score"].value_counts()
