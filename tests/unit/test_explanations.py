"""Unit tests for explainable AI modules."""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.collector import create_sample_dataset
from src.data.preprocessing import DataPreprocessor
from src.explanation.shap_explainer import SHAPExplainer
from src.explanation.lime_explainer import LIMEExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class TestSHAPExplainer(unittest.TestCase):
    """Test SHAP-based explanations."""

    @classmethod
    def setUpClass(cls):
        df = create_sample_dataset(n_samples=150, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        cls.X_train, cls.X_test, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        cls.model = RandomForestClassifier(n_estimators=50, random_state=42)
        cls.model.fit(cls.X_train, y[:len(cls.X_train)])

    def test_shap_global_importance(self):
        explainer = SHAPExplainer(
            self.model, self.X_train,
            feature_names=self.X_train.columns.tolist(),
            model_type="tree"
        )
        explainer.compute_shap_values(self.X_test)
        importance_df = explainer.get_global_feature_importance()
        self.assertIn("Feature", importance_df.columns)
        self.assertIn("Mean |SHAP Value|", importance_df.columns)
        self.assertGreater(len(importance_df), 0)

    def test_shap_local_explanation(self):
        explainer = SHAPExplainer(
            self.model, self.X_train,
            feature_names=self.X_train.columns.tolist(),
            model_type="tree"
        )
        explainer.compute_shap_values(self.X_test)
        instance = self.X_test.iloc[[0]]
        explanation = explainer.explain_instance(instance)
        self.assertIn("prediction", explanation)
        self.assertIn("feature_contributions", explanation)

    def test_shap_dependence_data(self):
        explainer = SHAPExplainer(
            self.model, self.X_train,
            feature_names=self.X_train.columns.tolist(),
            model_type="tree"
        )
        explainer.compute_shap_values(self.X_test)
        feature = self.X_train.columns[0]
        data = explainer.get_dependence_data(feature)
        self.assertIn("feature_value", data.columns)
        self.assertIn("shap_value", data.columns)


class TestLIMEExplainer(unittest.TestCase):
    """Test LIME-based explanations."""

    @classmethod
    def setUpClass(cls):
        df = create_sample_dataset(n_samples=150, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        cls.X_train, cls.X_test, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        cls.model = RandomForestClassifier(n_estimators=50, random_state=42)
        cls.model.fit(cls.X_train, y[:len(cls.X_train)])

    def test_lime_local_explanation(self):
        explainer = LIMEExplainer(
            self.model, self.X_train,
            feature_names=self.X_train.columns.tolist(),
            class_names=["None", "Sleep Apnea", "Insomnia"]
        )
        instance = self.X_test.iloc[[0]]
        explanation = explainer.explain_instance(instance)
        self.assertIn("prediction", explanation)
        self.assertIn("feature_weights", explanation)


if __name__ == "__main__":
    unittest.main()
