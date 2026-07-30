"""Unit tests for data preprocessing module."""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.collector import DataCollector, create_sample_dataset
from src.data.preprocessing import DataPreprocessor, PreprocessingConfig


class TestDataCollector(unittest.TestCase):
    """Test data collection and generation."""

    def setUp(self):
        self.collector = DataCollector()

    def test_generate_synthetic_data(self):
        df = self.collector.generate_synthetic_data(n_samples=100, seed=42)
        self.assertEqual(len(df), 100)
        self.assertIn("Sleep Disorder", df.columns)
        self.assertIn("Gender", df.columns)
        self.assertIn("Age", df.columns)

    def test_synthetic_target_distribution(self):
        df = self.collector.generate_synthetic_data(n_samples=500, seed=42)
        classes = df["Sleep Disorder"].unique()
        self.assertIn("None", classes)
        self.assertTrue(all(c in ["None", "Sleep Apnea", "Insomnia"]
                          for c in classes))

    def test_no_duplicate_person_ids(self):
        df = self.collector.generate_synthetic_data(n_samples=100, seed=42)
        self.assertEqual(df["Person ID"].nunique(), 100)


class TestDataPreprocessor(unittest.TestCase):
    """Test data preprocessing pipeline."""

    def setUp(self):
        self.preprocessor = DataPreprocessor()
        self.df = create_sample_dataset(n_samples=100, save=False)

    def test_preprocess_output_shape(self):
        X, y = self.preprocessor.preprocess(self.df, fit=True)
        self.assertGreater(X.shape[1], 5)
        self.assertIsNotNone(y)
        self.assertEqual(len(y), 100)

    def test_blood_pressure_parsing(self):
        df = self.df.copy()
        result = self.preprocessor.parse_blood_pressure(df)
        self.assertIn("Systolic BP", result.columns)
        self.assertIn("Diastolic BP", result.columns)
        self.assertNotIn("Blood Pressure", result.columns)

    def test_missing_value_handling(self):
        df = self.df.copy()
        df.loc[0, "Sleep Duration"] = np.nan
        result = self.preprocessor.handle_missing_values(df)
        self.assertFalse(result["Sleep Duration"].isnull().any())

    def test_target_encoding(self):
        y_encoded, le = self.preprocessor.encode_target(self.df["Sleep Disorder"])
        self.assertEqual(len(y_encoded), 100)
        self.assertEqual(len(le.classes_), 3)

    def test_train_val_test_split(self):
        X, y = self.preprocessor.preprocess(self.df, fit=True)
        split_result = self.preprocessor.get_train_val_test_split(X, y)
        X_train, X_val, X_test, y_train, y_val, y_test = split_result
        total = len(X_train) + len(X_val) + len(X_test)
        self.assertEqual(total, 100)


if __name__ == "__main__":
    unittest.main()
