# Car Insurance Claim Prediction

A machine learning project to predict which auto insurance policies will file a claim at renewal. The project emphasizes recall, precision, F1-score, and ROC-AUC metrics to balance capturing true claims while minimizing false alarms, given the rare occurrence of claims (~6.4% base rate).

## Project Overview

This project implements a complete ML pipeline for binary classification of insurance claims, including:
- Data ingestion from MySQL with CSV fallback
- Deterministic data cleaning and preprocessing
- Feature engineering and correlation analysis
- Multiple model training (RandomForest, XGBoost, LightGBM)
- SMOTE for handling class imbalance
- Hyperparameter tuning via RandomizedSearchCV
- Probability calibration and threshold optimization
- Ensemble voting and risk bucket assignment
- Comprehensive evaluation and visualization

## Dataset Description

The dataset contains policyholder information and vehicle characteristics. The target variable `is_claim` indicates whether a claim was filed (1) or not (0). The dataset exhibits significant class imbalance with approximately 6.4% positive cases.

**Key Features:**
- Policy information (tenure, policyholder age, area cluster)
- Vehicle characteristics (make, model, fuel type, engine specs)
- Safety features (airbags, ESC, parking sensors, etc.)
- Performance metrics (max power, max torque)

## ML Pipeline Steps

1. **Data Loading**: Load training data from MySQL or CSV fallback
2. **Data Cleaning**: Parse power/torque values, normalize binary fields, remove duplicates
3. **Train/Test Split**: Stratified split (80/20) followed by train/validation split (75/25)
4. **Correlation Analysis**: Identify and drop highly correlated features (threshold: 0.85)
5. **Preprocessing**: ColumnTransformer with OneHotEncoder for categoricals, MinMaxScaler for continuous numerics, passthrough for binary features
6. **Baseline Models**: Train RandomForest, XGBoost, and LightGBM without SMOTE
7. **SMOTE Models**: Train same models with SMOTE oversampling for imbalance handling
8. **Hyperparameter Tuning**: RandomizedSearchCV with 3-fold stratified CV
9. **Threshold Optimization**: Find F1-maximizing thresholds on validation set
10. **Model Calibration**: Apply CalibratedClassifierCV (sigmoid method) to xgb_smote and rf_smote
11. **Base-Rate Matching**: Compute thresholds that match training base rate (~6.4%)
12. **Final Evaluation**: Refit models on full training data and evaluate on test set
13. **Test Predictions**: Generate predictions on Kaggle test data with ensemble voting

## Model Evaluation Summary

The project evaluates models using multiple metrics:
- **F1-Score**: Primary metric for balancing precision and recall
- **ROC-AUC**: Ranking quality assessment
- **Precision/Recall**: Trade-off analysis for claim detection
- **Confusion Matrix**: TP, FP, TN, FN breakdown

Models are evaluated both before and after calibration to assess the impact of probability calibration on performance.

## How to Run

### Prerequisites

1. **Python Environment**: Python 3.10 or higher
2. **MySQL Database** (optional): For data loading. If not available, the pipeline falls back to CSV files.
3. **Environment Variables**: Create a `.env` file in the project root with:
   ```
   MYSQL_USER=your_username
   MYSQL_PASSWORD=your_password
   MYSQL_HOST=localhost
   MYSQL_PORT=3306
   MYSQL_DB=car_insurance
   ```

### Installation

#### Option 1: Using requirements.txt

```bash
pip install -r requirements.txt
```

#### Option 2: Using environment.yml (Conda)

```bash
conda env create -f environment.yml
conda activate car_insurance_env
```

### Running the Analysis Notebook

1. Start Jupyter:
   ```bash
   jupyter notebook
   ```

2. Open `notebooks/analysis.ipynb`

3. Run all cells sequentially (Cell → Run All)

The notebook will:
- Load and clean data
- Train and tune models
- Generate calibration plots
- Save models and results
- Generate test predictions

**Note**: The `analysis.ipynb` notebook is configured manually and uses reduced parameters for faster execution. If you need full model performance, consider using `main.py` instead.

### Running main.py from Terminal

Execute the complete pipeline from the command line:

```bash
python main.py
```

The script will:
- Execute all pipeline steps in order
- Print progress messages for each step
- Save all artifacts (models, plots, CSVs) to their respective directories
- Print a final summary of where everything was saved

**Expected Runtime**: 30-60 minutes depending on hardware (includes hyperparameter tuning)

**Performance Optimization**: If you want to make the procedure faster, you can update the parameters in `src/config.py`. The configuration file controls:
- `n_iter`: Number of iterations for RandomizedSearchCV (currently 20)
- `n_splits`: Number of CV folds (currently 5)
- `n_estimators`: Number of trees in ensemble models
- Search space ranges for hyperparameter tuning

Reducing these values will speed up training but may impact model performance. The current settings are optimized for a good balance between performance and computation time.

## Predictions and Results

### Saved Artifacts

**Models** (`results/models/`):
- `rf_tuned_final.pkl` - Tuned RandomForest model
- `xgb_tuned_final.pkl` - Tuned XGBoost model
- `xgb_smote_final.pkl` - Calibrated XGBoost with SMOTE
- `rf_smote_final.pkl` - Calibrated RandomForest with SMOTE
- `calibrated_thresholds.json` - Base-rate matching thresholds

**Preprocessing** (`transformers/`):
- `fitted_column_transformer.pkl` - Fitted preprocessing pipeline

**Training Results** (`results/train/`):
- `combined_model_results.csv` - Metrics for all models (before/after calibration)
- `plot/` - Training visualizations:
  - `correlation_matrix.png`
  - `feature_correlations_with_is_claim.png`
  - `Inter-feature correlations above 0.5 (absolute).png`
  - `is_claim_distrivution.png`
  - `F1_before_after_calibration.png`

**Test Results** (`results/test/`):
- `models_prediction_summary.csv` - Summary of predictions with original vs calibrated thresholds
- `prediction_data.csv` - Full prediction output with probabilities, predictions, vote scores, and risk buckets
- `plot/` - Test visualizations:
  - `ClaimRate_before_after_calibration_test.png`
  - `Support_before_after_calibration_test.png`
  - `Threshold_before_after_calibration_test.png`

**Tableau Export** (`Tableau/`):
- `prediction_data.csv` - Copy of prediction data formatted for Tableau consumption

### Prediction Output Format

The `prediction_data.csv` contains:
- `policy_id`: Original policy identifier
- `{model}_proba`: Probability of claim for each model
- `{model}_pred`: Binary prediction (0/1) for each model
- `{model}_threshold`: Threshold used for each model
- `vote_score`: Sum of predictions across all models (0-4)
- `average_proba`: Mean probability across all models
- `risk_bucket`: Risk category (Low, Medium, High, Critical) based on vote_score

## Folder Structure

```
Final_Project/
├── Data/
│   ├── Raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── cleaned/
│       └── data_cleaned.pkl
├── artifacts/
│   └── *.joblib  # Saved pipeline artifacts
├── notebooks/
│   └── analysis.ipynb  # Main analysis notebook
├── results/
│   ├── models/
│   │   ├── *.pkl  # Saved models
│   │   ├── calibrated_thresholds.json
│   │   └── calibration_metrics_fixed.json
│   ├── train/
│   │   ├── combined_model_results.csv
│   │   └── plot/  # Training visualizations
│   └── test/
│       ├── models_prediction_summary.csv
│       ├── prediction_data.csv
│       └── plot/  # Test visualizations
├── src/
│   ├── config.py  # Centralized configuration (paths, constants)
│   ├── connection.py  # MySQL database connection
│   └── utils.py  # Utility functions
├── transformers/
│   └── fitted_column_transformer.pkl
├── mysql/
│   └── create_database.sql
├── Tableau/
│   ├── prediction_data.csv
│   ├── car_insurence_claim_prediction.twbx
│   └── Tableau_link.txt
├── slids/
│   └── car_insurence_claaim_predicion.pdf
├── main.py  # Executable pipeline script
├── requirements.txt  # Python dependencies
├── environment.yml  # Conda environment
└── README.md  # This file
```

## Requirements and Installation

### Python Dependencies

All required packages are listed in `requirements.txt`:

- **Core Scientific Stack**: numpy, pandas, matplotlib, seaborn, scipy
- **Machine Learning**: scikit-learn, xgboost, lightgbm, imbalanced-learn
- **Database**: sqlalchemy, pymysql
- **Utilities**: joblib, python-dotenv

### Installation Methods

**Method 1: pip**
```bash
pip install -r requirements.txt
```

**Method 2: conda (Recommended)**
```bash
conda env create -f environment.yml
conda activate car_insurance_env
```

This creates a conda environment named `car_insurance_env` with all dependencies.

## Configuration

All paths and settings are centralized in `src/config.py`. The main configuration includes:

- **Paths**: Data directories, model save locations, plot directories
- **Random State**: Set to 42 for reproducibility
- **Split Ratios**: Test size (0.2), validation size (0.25)
- **Correlation Threshold**: 0.85 for feature dropping
- **Model Parameters**: Baseline and SMOTE model configurations
- **Search Spaces**: Hyperparameter tuning ranges

The `main.py` script imports all paths from `config.py` to ensure consistency across the project.

## Usage Notes

1. **Data Source**: The pipeline attempts to load data from MySQL first, then falls back to CSV files if the database connection fails.

2. **Reproducibility**: All random seeds are set to 42 (`RANDOM_STATE` in `config.py`) to ensure reproducible results.

3. **Model Calibration**: The `xgb_smote` and `rf_smote` models are calibrated using `CalibratedClassifierCV` with sigmoid method to improve probability calibration.

4. **Threshold Selection**: Two threshold strategies are used:
   - **F1-Optimized**: Thresholds that maximize F1-score on validation set
   - **Base-Rate Matching**: Thresholds that match the training base rate (~6.4%)

5. **Ensemble Voting**: Final predictions use majority voting across all four models, with risk buckets assigned based on vote scores.

## Technical Details

- **Preprocessing**: ColumnTransformer with OneHotEncoder (handle_unknown='ignore') and MinMaxScaler
- **Imbalance Handling**: SMOTE applied inside ImbPipeline (only on training data)
- **Cross-Validation**: StratifiedKFold with 3-5 folds depending on the step
- **Hyperparameter Tuning**: RandomizedSearchCV with 20 iterations, F1 scoring
- **Calibration**: CalibratedClassifierCV with sigmoid method (3-fold CV)
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier Score

## License

This project is for educational/portfolio purposes.
