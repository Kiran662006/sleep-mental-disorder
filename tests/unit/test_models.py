"""Unit tests for model training and evaluation."""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.collector import create_sample_dataset
from src.data.preprocessing import DataPreprocessor
from src.models.trainer import ModelTrainer
from sklearn.model_selection import train_test_split


class TestModelTrainer(unittest.TestCase):
    """Test model training, evaluation, and selection."""

    @classmethod
    def setUpClass(cls):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        cls.feature_names = X.columns.tolist()
        cls.class_names = sorted(y.unique())

    def setUp(self):
        self.trainer = ModelTrainer()

    def test_train_logistic_regression(self):
        from sklearn.linear_model import LogisticRegression
        model = self.trainer.train_model(
            "Logistic Regression", self.X_train, self.y_train
        )
        self.assertIsNotNone(model)
        y_pred = model.predict(self.X_test)
        self.assertEqual(len(y_pred), len(self.y_test))

    def test_train_random_forest(self):
        model = self.trainer.train_model(
            "Random Forest", self.X_train, self.y_train
        )
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, "feature_importances_"))

    def test_train_all_models(self):
        results = self.trainer.train_all_models(
            self.X_train, self.y_train, self.X_test, self.y_test,
            tune=False
        )
        self.assertGreater(len(results), 0)

    def test_best_model_selection(self):
        self.trainer.train_all_models(
            self.X_train, self.y_train, self.X_test, self.y_test,
            tune=False
        )
        best_name, best_result = self.trainer.select_best_model(
            metric="f1_score"
        )
        self.assertIsNotNone(best_name)
        self.assertIsNotNone(best_result)
        self.assertGreater(best_result.metrics.f1_score, 0)

    def test_results_dataframe(self):
        self.trainer.train_all_models(
            self.X_train, self.y_train, self.X_test, self.y_test,
            tune=False
        )
        results_df = self.trainer.get_results_dataframe()
        self.assertIn("Model", results_df.columns)
        self.assertIn("F1-Score", results_df.columns)
        self.assertGreater(len(results_df), 0)

    def test_cross_validation(self):
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(self.X_train, self.y_train)
        scores, mean, std = self.trainer.cross_validate(
            model, self.X_train, self.y_train, cv=3
        )
        self.assertGreater(len(scores), 0)
        self.assertGreater(mean, 0)


if __name__ == "__main__":
    unittest.main()
