"""SHAP-based model explainability module."""

import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import shap
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class SHAPExplainer:
    """SHAP-based model explanations for global and local interpretability."""

    def __init__(self, model: Any, X_train: pd.DataFrame,
                 feature_names: Optional[List[str]] = None,
                 model_type: str = "tree"):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or X_train.columns.tolist()
        self.model_type = model_type
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        self.n_outputs = self._get_n_outputs()

    def _get_n_outputs(self) -> int:
        """Determine number of model outputs."""
        if hasattr(self.model, "classes_"):
            return len(self.model.classes_)
        return 1

    def _create_explainer(self):
        """Create the appropriate SHAP explainer based on model type."""
        try:
            if self.model_type == "tree":
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("Created TreeExplainer")
            elif self.model_type == "linear":
                self.explainer = shap.LinearExplainer(self.model, self.X_train)
                logger.info("Created LinearExplainer")
            elif self.model_type == "deep":
                self.explainer = shap.DeepExplainer(self.model, self.X_train)
                logger.info("Created DeepExplainer")
            else:
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, self.X_train
                )
                logger.info("Created KernelExplainer")
        except Exception as e:
            logger.warning(f"Failed to create {self.model_type} explainer: {e}")
            try:
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba,
                    shap.sample(self.X_train, 100)
                )
                logger.info("Fallback to KernelExplainer")
            except Exception as e2:
                logger.error(f"All explainers failed: {e2}")
                raise

    def compute_shap_values(self, X: Optional[pd.DataFrame] = None):
        """Compute SHAP values for the given dataset.

        Args:
            X: Data to explain. If None, uses training data subset.
        """
        if X is None:
            X = self.X_train.sample(min(100, len(self.X_train)),
                                    random_state=42)

        if self.explainer is None:
            self._create_explainer()

        try:
            shap_vals = self.explainer.shap_values(X)

            if isinstance(shap_vals, list):
                self.shap_values = np.array(shap_vals)
            else:
                self.shap_values = shap_vals

            self.expected_value = self.explainer.expected_value

            logger.info(f"SHAP values computed: shape={self.shap_values.shape}")

        except Exception as e:
            logger.error(f"SHAP computation failed: {e}")
            raise

    def _get_shap_for_class(self, class_idx: int = 1) -> np.ndarray:
        """Get SHAP values for a specific class.

        For multi-class output, TreeExplainer returns shape
        (n_samples, n_features, n_classes).

        Args:
            class_idx: Class index (default 1)

        Returns:
            SHAP values for the selected class with shape (n_samples, n_features)
        """
        if self.shap_values is None:
            return None

        if self.shap_values.ndim == 3:
            return self.shap_values[:, :, class_idx]
        elif self.shap_values.ndim == 2:
            return self.shap_values
        return self.shap_values

    def get_global_feature_importance(self, class_idx: Optional[int] = None) -> pd.DataFrame:
        """Get global feature importance from SHAP values.

        Args:
            class_idx: Class index. If None, averages across all classes.

        Returns:
            DataFrame with feature names and mean absolute SHAP values
        """
        if self.shap_values is None:
            self.compute_shap_values()

        if self.shap_values.ndim == 3:
            if class_idx is not None:
                shap_array = self.shap_values[class_idx]
            else:
                shap_array = np.mean(np.abs(self.shap_values), axis=0)
        else:
            shap_array = self.shap_values

        mean_abs_shap = np.mean(np.abs(shap_array), axis=0)

        importance_df = pd.DataFrame({
            "Feature": self.feature_names[:len(mean_abs_shap)],
            "Mean |SHAP Value|": mean_abs_shap
        }).sort_values("Mean |SHAP Value|", ascending=False)

        return importance_df

    def plot_summary(self, max_display: int = 15,
                     save_path: Optional[Path] = None) -> str:
        """Create SHAP summary beeswarm plot."""
        if self.shap_values is None:
            self.compute_shap_values()

        shap_array = self._get_shap_for_class(class_idx=1)

        if shap_array.shape[0] > 200:
            idx = np.random.choice(shap_array.shape[0], 200, replace=False)
            shap_array = shap_array[idx]
            X_plot = self.X_train.iloc[idx]
        else:
            X_plot = self.X_train

        plt.figure(figsize=(12, max_display * 0.5 + 2))
        shap.summary_plot(
            shap_array, X_plot,
            feature_names=self.feature_names,
            max_display=max_display, show=False
        )
        plt.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(str(save_path), dpi=100, bbox_inches="tight")
            logger.info(f"SHAP summary plot saved to {save_path}")

        plt.close()

        return str(save_path) if save_path else "summary_plot"

    def plot_feature_importance(self, max_display: int = 15,
                                save_path: Optional[Path] = None) -> str:
        """Create SHAP feature importance bar plot."""
        importance_df = self.get_global_feature_importance()
        top_features = importance_df.head(max_display)

        plt.figure(figsize=(10, max_display * 0.4 + 1))
        plt.barh(
            range(len(top_features)),
            top_features["Mean |SHAP Value|"].values
        )
        plt.yticks(
            range(len(top_features)),
            top_features["Feature"].values
        )
        plt.xlabel("Mean |SHAP Value|")
        plt.title("SHAP Feature Importance")
        plt.gca().invert_yaxis()
        plt.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(str(save_path), dpi=100, bbox_inches="tight")
            logger.info(f"SHAP importance plot saved to {save_path}")

        plt.close()

        return str(save_path) if save_path else "feature_importance"

    def explain_instance(
        self, instance: pd.DataFrame,
        class_index: int = 1,
        max_display: int = 10
    ) -> Dict[str, Any]:
        """Explain a single prediction instance using SHAP.

        Args:
            instance: Single row DataFrame for explanation
            class_index: Class index to explain
            max_display: Maximum features to display

        Returns:
            Dictionary with explanation details
        """
        if self.shap_values is None:
            self.compute_shap_values(self.X_train.sample(
                min(100, len(self.X_train)), random_state=42
            ))

        try:
            instance_shap = self.explainer.shap_values(instance)

            if isinstance(instance_shap, list):
                instance_values = np.array(instance_shap)
            else:
                instance_values = instance_shap

            instance_values = np.squeeze(instance_values)

            if instance_values.ndim == 2:
                pass
            elif instance_values.ndim == 3:
                instance_values = instance_values[:, :, class_index].squeeze()
            elif instance_values.ndim == 1:
                pass

            if instance_values.ndim > 1:
                instance_values = instance_values[0] if instance_values.shape[0] == 1 else instance_values[:, 0]

            feature_contributions = []
            n_features = min(len(self.feature_names), len(instance_values))
            for i in range(n_features):
                val = instance[self.feature_names[i]].iloc[0]
                try:
                    val_float = float(val)
                except (ValueError, TypeError):
                    val_float = 0.0

                feature_contributions.append({
                    "feature": self.feature_names[i],
                    "value": val_float,
                    "shap_value": float(instance_values[i])
                })

            feature_contributions.sort(
                key=lambda x: abs(x["shap_value"]), reverse=True
            )

            if isinstance(self.expected_value, np.ndarray):
                expected_val = float(self.expected_value[class_index])
            elif isinstance(self.expected_value, list):
                expected_val = float(self.expected_value[class_index])
            else:
                expected_val = float(self.expected_value)

            prediction = self.model.predict(instance)[0]
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(instance)[0]
            else:
                proba = None

            pred_str = str(prediction)
            if isinstance(prediction, (np.integer, int)):
                if hasattr(self.model, "classes_"):
                    pred_str = str(self.model.classes_[prediction])

            return {
                "prediction": pred_str,
                "class_index": class_index,
                "probability": proba.tolist() if proba is not None else None,
                "expected_value": expected_val,
                "feature_contributions": feature_contributions[:max_display],
                "base_value": expected_val
            }

        except Exception as e:
            logger.error(f"Instance explanation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {"error": str(e)}

    def get_dependence_data(
        self, feature: str, interaction_feature: Optional[str] = None,
        class_idx: int = 1
    ) -> pd.DataFrame:
        """Get SHAP dependence data for a feature.

        Args:
            feature: Feature to analyze
            interaction_feature: Feature for interaction coloring
            class_idx: Class index for multi-class

        Returns:
            DataFrame with feature values and SHAP values
        """
        if self.shap_values is None:
            self.compute_shap_values()

        shap_array = self._get_shap_for_class(class_idx)

        if feature not in self.feature_names:
            raise ValueError(f"Feature '{feature}' not found")

        feat_idx = self.feature_names.index(feature)
        n_samples = min(len(self.X_train), shap_array.shape[0])
        feature_values = self.X_train[feature].values[:n_samples]
        shap_values_col = shap_array[:n_samples, feat_idx]

        if shap_values_col.ndim > 1:
            shap_values_col = shap_values_col.flatten()

        data = pd.DataFrame({
            "feature_value": feature_values,
            "shap_value": shap_values_col
        })

        if interaction_feature and interaction_feature in self.feature_names:
            data["interaction_value"] = self.X_train[interaction_feature].values

        return data


def get_shap_explanations(
    model: Any, X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_type: str = "tree"
) -> Dict[str, Any]:
    """Convenience function to get SHAP explanations."""
    explainer = SHAPExplainer(model, X_train, model_type=model_type)
    explainer.compute_shap_values(X_test)

    global_importance = explainer.get_global_feature_importance()

    instance_explanations = []
    for i in range(min(5, len(X_test))):
        instance = X_test.iloc[[i]]
        explanation = explainer.explain_instance(instance)
        instance_explanations.append(explanation)

    return {
        "global_importance": global_importance,
        "instance_explanations": instance_explanations,
        "explainer": explainer
    }


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    from src.data.preprocessing import DataPreprocessor
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier

    df = create_sample_dataset(300, save=False)
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(df, fit=True)
    y_encoded, le = preprocessor.encode_target(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    results = get_shap_explanations(model, X_train, X_test)
    print(f"Global importance:\n{results['global_importance'].head()}")
    print(f"\nInstance explanations: {len(results['instance_explanations'])}")
