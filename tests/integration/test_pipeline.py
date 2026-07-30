"""Integration tests for the full pipeline."""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.collector import create_sample_dataset
from src.data.preprocessing import DataPreprocessor
from src.features.engineering import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.recommendation.engine import MentalHealthRiskPredictor
from src.report.generator import ReportGenerator
from src.database.db_manager import DatabaseManager
from sklearn.model_selection import train_test_split


class TestFullPipeline(unittest.TestCase):
    """End-to-end integration test of the complete pipeline."""

    @classmethod
    def setUpClass(cls):
        np.random.seed(42)

    def test_01_data_generation(self):
        df = create_sample_dataset(n_samples=200, save=False)
        self.assertEqual(len(df), 200)
        self.assertIn("Sleep Disorder", df.columns)

    def test_02_preprocessing(self):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        self.assertIsNotNone(X)
        self.assertIsNotNone(y)
        self.assertEqual(len(y), 200)
        self.assertGreater(X.shape[1], 5)

    def test_03_feature_engineering(self):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        engineer = FeatureEngineer()
        X_engineered = engineer.engineer_all(X)
        self.assertGreater(X_engineered.shape[1], X.shape[1])

    def test_04_model_training(self):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        trainer = ModelTrainer()
        results = trainer.train_all_models(
            X_train, y_train, X_test, y_test, tune=False
        )
        self.assertGreater(len(results), 0)

        best_name, best_result = trainer.select_best_model()
        self.assertIsNotNone(best_name)
        self.assertGreater(best_result.metrics.f1_score, 0)
        self.assertGreater(best_result.metrics.accuracy, 0)

        trainer.save_best_model()
        model_path = Path("models/best_model.pkl")
        self.assertTrue(model_path.exists())

    def test_05_prediction_pipeline(self):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        predictor = MentalHealthRiskPredictor(
            model,
            feature_names=X.columns.tolist(),
            class_names=sorted(y.unique())
        )

        assessment = predictor.assess(X_test.iloc[[0]])
        self.assertIn("sleep_disorder_prediction", assessment)
        self.assertIn("overall_risk_score", assessment)
        self.assertIn("risk_level", assessment)
        self.assertIn("recommendations", assessment)
        self.assertGreater(len(assessment["recommendations"]), 0)

    def test_06_database_integration(self):
        db = DatabaseManager(db_path=Path("database/test.db"))

        import hashlib
        pw_hash = hashlib.sha256("test".encode()).hexdigest()
        uid = db.register_user("testuser", "test@test.com", pw_hash,
                                "Test User", "patient")
        self.assertGreater(uid, 0)

        auth = db.authenticate_user("testuser", pw_hash)
        self.assertIsNotNone(auth)
        self.assertEqual(auth["username"], "testuser")

        features = {
            "Patient Name": "Test Patient",
            "Age": 30, "Gender": "Male",
            "Sleep Duration": 6.0,
            "Quality of Sleep": 5,
            "Physical Activity Level": 40,
            "Stress Level": 7,
            "BMI Category": "Overweight",
            "Heart Rate": 75,
            "Daily Steps": 6000
        }
        pid = db.save_prediction(
            uid, features, "Insomnia", 0.85, 6.5, "High",
            {"None": 0.1, "Sleep Apnea": 0.05, "Insomnia": 0.85},
            "Random Forest",
            ["Test recommendation"]
        )
        self.assertGreater(pid, 0)

        stats = db.get_prediction_stats()
        self.assertIn("total_predictions", stats)
        self.assertGreater(stats["total_predictions"], 0)

        history = db.get_prediction_history(uid)
        self.assertGreater(len(history), 0)

        import shutil
        shutil.rmtree(Path("database/test.db").parent, ignore_errors=True)

    def test_07_report_generation(self):
        df = create_sample_dataset(n_samples=200, save=False)
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df, fit=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        predictor = MentalHealthRiskPredictor(
            model, X.columns.tolist(), sorted(y.unique())
        )
        assessment = predictor.assess(X_test.iloc[[0]])

        patient_info = {
            "Patient Name": "Integration Test",
            "Age": 35, "Gender": "Male",
            "Occupation": "Engineer",
            "BMI Category": "Normal",
            "Sleep Duration": 6.5,
            "Quality of Sleep": 6,
            "Stress Level": 5,
            "Physical Activity Level": 40,
            "Heart Rate": 72
        }

        generator = ReportGenerator(output_dir=Path("reports"))
        html = generator.generate_html_report(
            patient_info, assessment, assessment["recommendations"]
        )
        self.assertIn("Sleep & Mental Health", html)

        path = generator.save_html_report(html, "test_report.html")
        self.assertTrue(path.exists())
        path.unlink()  # Clean up


if __name__ == "__main__":
    unittest.main()
