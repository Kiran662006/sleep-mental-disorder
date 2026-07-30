"""LIME-based local model explanations module."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import lime
import lime.lime_tabular
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class LIMEExplainer:
    """LIME-based local explanations for individual predictions."""

    def __init__(self, model: Any, X_train: pd.DataFrame,
                 feature_names: Optional[List[str]] = None,
                 class_names: Optional[List[str]] = None,
                 mode: str = "classification"):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or X_train.columns.tolist()
        self.class_names = class_names
        self.mode = mode
        self.explainer = None

        categorical_features = []
        categorical_names = {}

        for i, col in enumerate(self.feature_names):
            if X_train[col].dtype in ["object", "category"] or \
               X_train[col].nunique() < 10:
                categorical_features.append(i)
                categorical_names[i] = sorted(X_train[col].unique().astype(str))

        self.categorical_features = categorical_features
        self.categorical_names = categorical_names

    def _create_explainer(self):
        """Create LIME tabular explainer."""
        if hasattr(self.model, "predict_proba"):
            predict_fn = self.model.predict_proba
        else:
            predict_fn = lambda x: self.model.predict(x)

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.X_train.values,
            feature_names=self.feature_names,
            class_names=self.class_names,
            categorical_features=self.categorical_features,
            categorical_names=self.categorical_names if self.categorical_names else None,
            mode=self.mode,
            random_state=42,
            discretize_continuous=True,
            sample_around_instance=True
        )
        logger.info("LIME explainer created")

    def explain_instance(
        self, instance: pd.DataFrame,
        num_features: int = 10,
        num_samples: int = 5000
    ) -> Dict[str, Any]:
        """Explain a single prediction using LIME.

        Args:
            instance: Single row DataFrame to explain
            num_features: Number of features to include in explanation
            num_samples: Number of perturbation samples

        Returns:
            Dictionary with explanation details
        """
        if self.explainer is None:
            self._create_explainer()

        instance_array = instance.values.flatten()
        instance_array = instance_array.astype(float)

        if hasattr(self.model, "predict_proba"):
            predict_fn = self.model.predict_proba
        else:
            predict_fn = lambda x: self.model.predict(x)

        try:
            explanation = self.explainer.explain_instance(
                data_row=instance_array,
                predict_fn=predict_fn,
                num_features=num_features,
                num_samples=num_samples,
                labels=(1,)
            )

            prediction = self.model.predict(instance)[0]
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(instance)[0]
            else:
                proba = None

            feature_weights = []
            for label in explanation.available_labels():
                feature_list, weight_list = explanation.as_list(label=label)
                for feat, weight in zip(feature_list, weight_list):
                    feature_weights.append({
                        "feature": feat,
                        "weight": round(weight, 4),
                        "label": int(label)
                    })

            feature_weights.sort(key=lambda x: abs(x["weight"]), reverse=True)

            result = {
                "prediction": str(prediction),
                "probability": proba.tolist() if proba is not None else None,
                "feature_weights": feature_weights,
                "explanation_html": explanation.as_html() if hasattr(explanation, "as_html") else ""
            }

            logger.info(f"LIME explanation generated for prediction: {prediction}")
            return result

        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return {"error": str(e), "prediction": "Unknown",
                    "feature_weights": []}

    def explain_batch(
        self, X: pd.DataFrame,
        num_features: int = 10,
        num_samples: int = 3000,
        max_instances: int = 10
    ) -> List[Dict[str, Any]]:
        """Explain multiple instances.

        Args:
            X: DataFrame of instances to explain
            num_features: Number of features per explanation
            num_samples: Number of perturbation samples
            max_instances: Maximum number of instances to explain

        Returns:
            List of explanation dictionaries
        """
        explanations = []
        n = min(max_instances, len(X))

        for i in range(n):
            instance = X.iloc[[i]]
            explanation = self.explain_instance(
                instance, num_features, num_samples
            )
            explanations.append(explanation)

        logger.info(f"Generated LIME explanations for {n} instances")
        return explanations

    def get_feature_importance_from_lime(
        self, X: pd.DataFrame, n_instances: int = 20
    ) -> pd.DataFrame:
        """Aggregate LIME feature importance across multiple instances.

        Args:
            X: Data to explain
            n_instances: Number of instances to sample

        Returns:
            DataFrame with aggregated feature importance
        """
        sample_indices = np.random.choice(
            len(X), size=min(n_instances, len(X)), replace=False
        )
        feature_weights = {}

        for idx in sample_indices:
            instance = X.iloc[[idx]]
            explanation = self.explain_instance(
                instance, num_features=10, num_samples=2000
            )

            for fw in explanation.get("feature_weights", []):
                feat_name = fw["feature"].split(" ")[0]
                if feat_name not in feature_weights:
                    feature_weights[feat_name] = []
                feature_weights[feat_name].append(abs(fw["weight"]))

        importance_list = []
        for feat, weights in feature_weights.items():
            importance_list.append({
                "Feature": feat,
                "Mean |Weight|": np.mean(weights),
                "Std Weight": np.std(weights),
                "Frequency": len(weights)
            })

        importance_df = pd.DataFrame(importance_list)
        importance_df = importance_df.sort_values(
            "Mean |Weight|", ascending=False
        )

        return importance_df


def get_lime_explanation(
    model: Any, X_train: pd.DataFrame,
    instance: pd.DataFrame,
    class_names: Optional[List[str]] = None,
    num_features: int = 10
) -> Dict[str, Any]:
    """Convenience function for quick LIME explanation.

    Args:
        model: Trained model
        X_train: Training data
        instance: Instance to explain
        class_names: Class name labels
        num_features: Number of features to show

    Returns:
        Explanation dictionary
    """
    explainer = LIMEExplainer(
        model, X_train,
        feature_names=X_train.columns.tolist(),
        class_names=class_names
    )
    return explainer.explain_instance(instance, num_features=num_features)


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

    instance = X_test.iloc[[0]]
    explanation = get_lime_explanation(
        model, X_train, instance,
        class_names=["None", "Sleep Apnea", "Insomnia"]
    )
    print(f"Prediction: {explanation['prediction']}")
    print(f"Top features:\n{explanation['feature_weights'][:5]}")
