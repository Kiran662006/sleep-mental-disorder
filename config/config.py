"""Project Configuration and Path Settings."""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Data paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Model paths
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Database
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "sleep_health.db"

# Reports
REPORTS_DIR = BASE_DIR / "reports"

# Logs
LOGS_DIR = BASE_DIR / "logs"
LOG_FILE = LOGS_DIR / "app.log"

# Streamlit app
STREAMLIT_DIR = BASE_DIR / "streamlit_app"

# Config constants
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
CV_FOLDS = 5
N_ITER_OPTUNA = 50

# Target column name
TARGET_COLUMN = "Sleep Disorder"

# Feature categories
DEMOGRAPHIC_FEATURES = ["Age", "Gender"]
LIFESTYLE_FEATURES = [
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Daily Steps"
]
SLEEP_FEATURES = [
    "Sleep Duration",
    "Quality of Sleep",
    "Heart Rate"
]
OCCUPATION_FEATURES = ["Occupation"]
MENTAL_HEALTH_FEATURES = [
    "Depression Score",
    "Anxiety Score",
    "Panic Attack Score"
]

# All features for model training
NUMERIC_FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Depression Score",
    "Anxiety Score",
    "Panic Attack Score",
    "BMI",
    "Systolic BP",
    "Diastolic BP"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Blood Pressure Category"
]

# ML Model configurations
MODEL_CONFIGS = {
    "Logistic Regression": {
        "enabled": True,
        "params": {
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
            "n_jobs": -1
        }
    },
    "Decision Tree": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE
        }
    },
    "Random Forest": {
        "enabled": True,
        "params": {
            "n_estimators": 200,
            "random_state": RANDOM_STATE,
            "n_jobs": -1
        }
    },
    "SVM": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE,
            "probability": True
        }
    },
    "Gradient Boosting": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE
        }
    },
    "XGBoost": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE,
            "verbosity": 0,
            "n_jobs": -1
        }
    },
    "LightGBM": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE,
            "verbose": -1,
            "n_jobs": -1
        }
    },
    "CatBoost": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE,
            "verbose": 0
        }
    },
    "MLP": {
        "enabled": True,
        "params": {
            "random_state": RANDOM_STATE,
            "max_iter": 500
        }
    }
}

# Hyperparameter tuning grids
HYPERPARAM_GRIDS = {
    "Logistic Regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "solver": ["liblinear", "lbfgs"],
        "penalty": ["l2"]
    },
    "Decision Tree": {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },
    "SVM": {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["rbf", "poly", "sigmoid"],
        "gamma": ["scale", "auto"]
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 0.9, 1.0]
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0]
    },
    "LightGBM": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [15, 31, 63],
        "subsample": [0.8, 0.9, 1.0]
    },
    "CatBoost": {
        "iterations": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "depth": [4, 6, 8, 10]
    },
    "MLP": {
        "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
        "activation": ["relu", "tanh"],
        "learning_rate_init": [0.001, 0.01],
        "alpha": [0.0001, 0.001]
    }
}

# Risk scoring weights
RISK_WEIGHTS = {
    "sleep_disorder": 0.35,
    "stress_level": 0.20,
    "mental_health_score": 0.25,
    "physical_activity": 0.10,
    "bmi": 0.10
}

# Recommendation thresholds
RECOMMENDATION_THRESHOLDS = {
    "low_stress": 3,
    "moderate_stress": 6,
    "low_sleep_quality": 6,
    "low_physical_activity": 30,
    "high_bmi": 30,
    "low_sleep_duration": 6,
    "high_heart_rate": 80
}

# Streamlit configuration
STREAMLIT_CONFIG = {
    "page_title": "Sleep & Mental Health Predictor",
    "page_icon": " SLEEP",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Logging configuration
LOGGING_CONFIG = {
    "version": 1,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
    },
    "handlers": {
        "file": {
            "class": "logging.FileHandler",
            "filename": str(LOG_FILE),
            "formatter": "default"
        },
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default"
        }
    },
    "root": {
        "level": "INFO",
        "handlers": ["file", "console"]
    }
}
