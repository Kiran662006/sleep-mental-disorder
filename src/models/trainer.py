"""Comprehensive ML model training, evaluation, and selection module."""

import os
import json
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, GridSearchCV
)
from sklearn.preprocessing import LabelBinarizer
import joblib

from src.utils.logger import setup_logger
from config.config import (
    MODEL_CONFIGS, HYPERPARAM_GRIDS, RANDOM_STATE,
    CV_FOLDS, MODELS_DIR, BEST_MODEL_PATH, MODEL_METADATA_PATH
)

warnings.filterwarnings("ignore")
logger = setup_logger(__name__)


@dataclass
class ModelMetrics:
    """Container for model evaluation metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: np.ndarray
    classification_report: str
    cv_scores: Optional[List[float]] = None
    cv_mean: Optional[float] = None
    cv_std: Optional[float] = None
    fpr: Optional[np.ndarray] = None
    tpr: Optional[np.ndarray] = None
    thresholds: Optional[np.ndarray] = None


@dataclass
class ModelResult:
    """Container for complete model training result."""
    name: str
    model: Any
    metrics: ModelMetrics
    hyperparams: Dict[str, Any]
    training_time: float
    feature_importance: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None


class ModelTrainer:
    """Trains and evaluates multiple ML models for sleep disorder classification."""

    MODELS = {
        "Logistic Regression": LogisticRegression,
        "Decision Tree": DecisionTreeClassifier,
        "Random Forest": RandomForestClassifier,
        "SVM": SVC,
        "Gradient Boosting": GradientBoostingClassifier,
        "XGBoost": None,
        "LightGBM": None,
        "CatBoost": None,
        "MLP": MLPClassifier
    }

    def __init__(self, random_state: int = RANDOM_STATE,
                 cv_folds: int = CV_FOLDS):
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.results: Dict[str, ModelResult] = {}
        self.best_model: Optional[Any] = None
        self.best_model_name: Optional[str] = None
        self.feature_names: List[str] = []
        self.class_names: List[str] = []

    def _get_model_instance(self, name: str) -> Any:
        """Create model instance based on name."""
        if name == "XGBoost":
            import xgboost as xgb
            return xgb.XGBClassifier(**MODEL_CONFIGS[name]["params"])
        elif name == "LightGBM":
            import lightgbm as lgb
            return lgb.LGBMClassifier(**MODEL_CONFIGS[name]["params"])
        elif name == "CatBoost":
            import catboost as cb
            return cb.CatBoostClassifier(**MODEL_CONFIGS[name]["params"],
                                          verbose=False)
        else:
            model_class = self.MODELS[name]
            return model_class(**MODEL_CONFIGS[name]["params"])

    def _get_model(self, name: str, params: Dict) -> Any:
        """Create model with given parameters."""
        if name == "XGBoost":
            import xgboost as xgb
            p = params.copy()
            p.pop("verbosity", None)
            return xgb.XGBClassifier(**p)
        elif name == "LightGBM":
            import lightgbm as lgb
            p = params.copy()
            p.pop("verbose", None)
            return lgb.LGBMClassifier(**p)
        elif name == "CatBoost":
            import catboost as cb
            p = params.copy()
            p.pop("verbose", None)
            return cb.CatBoostClassifier(**p)
        elif name == "SVM":
            p = params.copy()
            p.pop("probability", None)
            return SVC(**p, probability=True)
        else:
            model_class = self.MODELS[name]
            return model_class(**params)

    def compute_metrics(
        self, model: Any, X_test: pd.DataFrame,
        y_test: pd.Series, y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> ModelMetrics:
        """Compute comprehensive evaluation metrics."""
        average_method = "weighted"

        metrics = ModelMetrics(
            accuracy=accuracy_score(y_test, y_pred),
            precision=precision_score(y_test, y_pred,
                                      average=average_method, zero_division=0),
            recall=recall_score(y_test, y_pred,
                                average=average_method, zero_division=0),
            f1_score=f1_score(y_test, y_pred,
                              average=average_method, zero_division=0),
            roc_auc=0.0,
            confusion_matrix=confusion_matrix(y_test, y_pred),
            classification_report=classification_report(
                y_test, y_pred, zero_division=0
            )
        )

        if y_prob is not None and len(self.class_names) > 2:
            try:
                metrics.roc_auc = roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="weighted"
                )
            except Exception:
                metrics.roc_auc = 0.0
        elif y_prob is not None and len(self.class_names) == 2:
            try:
                metrics.roc_auc = roc_auc_score(y_test, y_prob[:, 1])
                fpr, tpr, thresholds = roc_curve(y_test, y_prob[:, 1])
                metrics.fpr = fpr
                metrics.tpr = tpr
                metrics.thresholds = thresholds
            except Exception:
                metrics.roc_auc = 0.0

        return metrics

    def get_feature_importance(
        self, model: Any, feature_names: List[str]
    ) -> Optional[np.ndarray]:
        """Extract feature importance from model."""
        if hasattr(model, "feature_importances_"):
            return model.feature_importances_
        elif hasattr(model, "coef_"):
            if model.coef_.ndim == 2:
                return np.mean(np.abs(model.coef_), axis=0)
            else:
                return np.abs(model.coef_)
        return None

    def train_model(
        self, name: str, X_train: pd.DataFrame, y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> Any:
        """Train a single model.

        Args:
            name: Model name
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)

        Returns:
            Trained model
        """
        logger.info(f"Training {name}...")

        if name not in MODEL_CONFIGS or not MODEL_CONFIGS[name]["enabled"]:
            logger.warning(f"Model {name} is disabled, skipping")
            return None

        params = MODEL_CONFIGS[name]["params"].copy()
        model = self._get_model(name, params)

        model.fit(X_train, y_train)

        logger.info(f"{name} training complete")
        return model

    def tune_hyperparameters(
        self, name: str, X_train: pd.DataFrame, y_train: pd.Series,
        cv: int = 3, n_jobs: int = -1
    ) -> Tuple[Any, Dict[str, Any]]:
        """Perform hyperparameter tuning using GridSearchCV.

        Args:
            name: Model name
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
            n_jobs: Number of parallel jobs

        Returns:
            Tuple of (best_model, best_params)
        """
        logger.info(f"Tuning hyperparameters for {name}...")

        if name not in HYPERPARAM_GRIDS:
            logger.warning(f"No hyperparameter grid for {name}")
            params = MODEL_CONFIGS[name]["params"].copy()
            model = self._get_model(name, params)
            model.fit(X_train, y_train)
            return model, params

        param_grid = HYPERPARAM_GRIDS[name]
        base_model = self._get_model(name, MODEL_CONFIGS[name]["params"])

        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=min(n_jobs, 2),
            verbose=0,
            error_score="raise"
        )

        try:
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_

            logger.info(f"Best params for {name}: {best_params}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

            return best_model, best_params

        except Exception as e:
            logger.warning(f"Grid search failed for {name}: {e}")
            params = MODEL_CONFIGS[name]["params"].copy()
            model = self._get_model(name, params)
            model.fit(X_train, y_train)
            return model, params

    def cross_validate(
        self, model: Any, X: pd.DataFrame, y: pd.Series,
        cv: Optional[int] = None
    ) -> Tuple[List[float], float, float]:
        """Perform k-fold cross-validation.

        Args:
            model: Trained model
            X: Features
            y: Target
            cv: Number of folds

        Returns:
            Tuple of (scores, mean, std)
        """
        if cv is None:
            cv = self.cv_folds

        try:
            skf = StratifiedKFold(
                n_splits=cv, shuffle=True, random_state=self.random_state
            )
            scores = cross_val_score(
                model, X, y, cv=skf,
                scoring="f1_weighted", n_jobs=-1
            )
            mean_score = scores.mean()
            std_score = scores.std()

            logger.info(f"CV Scores: {scores}")
            logger.info(f"CV Mean: {mean_score:.4f} (+/- {std_score:.4f})")

            return scores.tolist(), mean_score, std_score

        except Exception as e:
            logger.warning(f"Cross-validation failed: {e}")
            return [], 0.0, 0.0

    def train_and_evaluate(
        self, name: str, X_train: pd.DataFrame, y_train: pd.Series,
        X_test: pd.DataFrame, y_test: pd.Series,
        tune: bool = True
    ) -> ModelResult:
        """Train, tune, and evaluate a single model.

        Args:
            name: Model name
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            tune: Whether to perform hyperparameter tuning

        Returns:
            ModelResult with all metrics
        """
        import time
        start_time = time.time()

        if tune and name in HYPERPARAM_GRIDS:
            model, best_params = self.tune_hyperparameters(
                name, X_train, y_train
            )
        else:
            best_params = MODEL_CONFIGS[name]["params"]
            model = self._get_model(name, best_params)
            model.fit(X_train, y_train)

        training_time = time.time() - start_time

        y_pred = model.predict(X_test)

        y_prob = None
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X_test)
            except Exception:
                y_prob = None

        metrics = self.compute_metrics(model, X_test, y_test, y_pred, y_prob)

        cv_scores, cv_mean, cv_std = self.cross_validate(
            model, X_train, y_train
        )
        metrics.cv_scores = cv_scores
        metrics.cv_mean = cv_mean
        metrics.cv_std = cv_std

        feature_importance = self.get_feature_importance(
            model, self.feature_names
        )

        result = ModelResult(
            name=name,
            model=model,
            metrics=metrics,
            hyperparams=best_params,
            training_time=training_time,
            feature_importance=feature_importance,
            feature_names=self.feature_names
        )

        self.results[name] = result
        logger.info(f"{name} - Accuracy: {metrics.accuracy:.4f}, "
                     f"F1: {metrics.f1_score:.4f}, "
                     f"ROC-AUC: {metrics.roc_auc:.4f}, "
                     f"Time: {training_time:.2f}s")

        return result

    def train_all_models(
        self, X_train: pd.DataFrame, y_train: pd.Series,
        X_test: pd.DataFrame, y_test: pd.Series,
        tune: bool = True
    ) -> Dict[str, ModelResult]:
        """Train and evaluate all enabled models.

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            tune: Whether to perform hyperparameter tuning

        Returns:
            Dictionary of ModelResult objects
        """
        self.feature_names = X_train.columns.tolist()
        self.class_names = sorted(y_train.unique().tolist())

        logger.info("=" * 60)
        logger.info("Training all models")
        logger.info(f"Training set: {X_train.shape}")
        logger.info(f"Test set: {X_test.shape}")
        logger.info(f"Classes: {self.class_names}")
        logger.info("=" * 60)

        enabled_models = [
            name for name, config in MODEL_CONFIGS.items()
            if config["enabled"]
        ]

        for model_name in enabled_models:
            try:
                self.train_and_evaluate(
                    model_name, X_train, y_train, X_test, y_test,
                    tune=tune
                )
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                import traceback
                logger.error(traceback.format_exc())

        return self.results

    def select_best_model(
        self, metric: str = "f1_score"
    ) -> Tuple[str, ModelResult]:
        """Select the best performing model based on metric.

        Args:
            metric: Metric to use for selection
                    ('accuracy', 'precision', 'recall', 'f1_score', 'roc_auc')

        Returns:
            Tuple of (model_name, ModelResult)
        """
        if not self.results:
            raise ValueError("No trained models available. "
                             "Run train_all_models first.")

        valid_metrics = ["accuracy", "precision", "recall",
                         "f1_score", "roc_auc"]
        if metric not in valid_metrics:
            logger.warning(f"Invalid metric '{metric}'. Using 'f1_score'")
            metric = "f1_score"

        best_name = max(
            self.results.keys(),
            key=lambda name: getattr(self.results[name].metrics, metric)
        )
        best_result = self.results[best_name]

        logger.info(f"Best model: {best_name} "
                     f"({metric}={getattr(best_result.metrics, metric):.4f})")

        self.best_model = best_result.model
        self.best_model_name = best_name

        return best_name, best_result

    def get_results_dataframe(self) -> pd.DataFrame:
        """Get model comparison results as a DataFrame."""
        records = []
        for name, result in self.results.items():
            records.append({
                "Model": name,
                "Accuracy": result.metrics.accuracy,
                "Precision": result.metrics.precision,
                "Recall": result.metrics.recall,
                "F1-Score": result.metrics.f1_score,
                "ROC-AUC": result.metrics.roc_auc,
                "CV Mean": result.metrics.cv_mean or 0,
                "CV Std": result.metrics.cv_std or 0,
                "Training Time (s)": round(result.training_time, 2)
            })
        return pd.DataFrame(records).sort_values("F1-Score", ascending=False)

    def save_best_model(self, path: Optional[Path] = None) -> Path:
        """Save the best model to disk.

        Args:
            path: Output path for model file

        Returns:
            Path to saved model
        """
        if self.best_model is None:
            raise ValueError("No best model selected. "
                             "Run select_best_model first.")

        save_path = path or BEST_MODEL_PATH
        save_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "model": self.best_model,
            "model_name": self.best_model_name,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "metrics": {
                name: {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in result.metrics.__dict__.items()
                }
                for name, result in self.results.items()
            }
        }

        joblib.dump(model_data, save_path)
        logger.info(f"Best model saved to {save_path}")

        metadata = {
            "best_model_name": self.best_model_name,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "n_features": len(self.feature_names),
            "n_classes": len(self.class_names),
            "performance": {
                name: {
                    "accuracy": result.metrics.accuracy,
                    "f1_score": result.metrics.f1_score,
                    "roc_auc": result.metrics.roc_auc
                }
                for name, result in self.results.items()
            }
        }

        with open(MODEL_METADATA_PATH, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Model metadata saved to {MODEL_METADATA_PATH}")

        return save_path

    def load_best_model(self, path: Optional[Path] = None) -> Any:
        """Load the best model from disk.

        Args:
            path: Path to saved model

        Returns:
            Loaded model
        """
        load_path = path or BEST_MODEL_PATH

        if not load_path.exists():
            logger.warning(f"Model not found at {load_path}")
            return None

        model_data = joblib.load(load_path)
        self.best_model = model_data["model"]
        self.best_model_name = model_data.get("model_name", "Unknown")
        self.feature_names = model_data.get("feature_names", [])
        self.class_names = model_data.get("class_names", [])

        logger.info(f"Model loaded from {load_path}: {self.best_model_name}")
        return self.best_model


def train_pipeline(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
    save_model: bool = True,
    tune: bool = True
) -> Tuple[ModelTrainer, str, ModelResult]:
    """Convenience function to run the full training pipeline.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Testing features
        y_test: Testing target
        save_model: Whether to save the best model
        tune: Whether to perform hyperparameter tuning

    Returns:
        Tuple of (trainer, best_model_name, best_result)
    """
    trainer = ModelTrainer()

    logger.info("Starting full training pipeline")
    logger.info(f"Training on {len(X_train)} samples, "
                 f"testing on {len(X_test)} samples")

    trainer.train_all_models(X_train, y_train, X_test, y_test, tune=tune)

    best_name, best_result = trainer.select_best_model(metric="f1_score")

    if save_model:
        trainer.save_best_model()

    results_df = trainer.get_results_dataframe()
    logger.info(f"\nModel Comparison:\n{results_df.to_string()}")

    return trainer, best_name, best_result


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    from src.data.preprocessing import DataPreprocessor
    from sklearn.model_selection import train_test_split

    df = create_sample_dataset(500, save=False)
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    trainer, best_name, best_result = train_pipeline(
        X_train, y_train, X_test, y_test, save_model=True, tune=False
    )
    print(f"\nBest model: {best_name}")
    print(f"Best F1-Score: {best_result.metrics.f1_score:.4f}")
    print(f"Best Accuracy: {best_result.metrics.accuracy:.4f}")
