"""Data collection and synthetic data generation module.

This module handles loading real datasets from CSV files and generating
realistic synthetic data when real datasets are unavailable.
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class DatasetInfo:
    """Dataset metadata container."""
    name: str
    source: str
    description: str
    n_samples: int
    n_features: int
    target_classes: list
    target_balance: Dict[str, float]


class DataCollector:
    """Handles data loading, validation, and synthetic generation."""

    REQUIRED_COLUMNS = [
        "Person ID", "Gender", "Age", "Occupation", "Sleep Duration",
        "Quality of Sleep", "Physical Activity Level", "Stress Level",
        "BMI Category", "Blood Pressure", "Heart Rate", "Daily Steps",
        "Sleep Disorder"
    ]

    CATEGORICAL_MAPPINGS = {
        "Gender": ["Male", "Female"],
        "Occupation": [
            "Doctor", "Engineer", "Nurse", "Teacher", "Sales Representative",
            "Software Engineer", "Accountant", "Scientist", "Lawyer",
            "Manager", "Student", "Unemployed", "Retired"
        ],
        "BMI Category": [
            "Normal", "Overweight", "Obese", "Normal Weight",
            "Underweight"
        ],
        "Sleep Disorder": ["None", "Sleep Apnea", "Insomnia"]
    }

    OCCUPATION_PROFILES = {
        "Doctor": {"stress_mean": 7.5, "stress_std": 1.5,
                   "sleep_mean": 6.0, "sleep_std": 1.0,
                   "activity_mean": 45, "activity_std": 20,
                   "heart_rate_mean": 72, "heart_rate_std": 8,
                   "steps_mean": 8000, "steps_std": 2500},
        "Engineer": {"stress_mean": 6.5, "stress_std": 1.8,
                     "sleep_mean": 6.5, "sleep_std": 1.2,
                     "activity_mean": 40, "activity_std": 25,
                     "heart_rate_mean": 70, "heart_rate_std": 7,
                     "steps_mean": 7000, "steps_std": 3000},
        "Nurse": {"stress_mean": 7.8, "stress_std": 1.3,
                  "sleep_mean": 5.8, "sleep_std": 1.1,
                  "activity_mean": 55, "activity_std": 20,
                  "heart_rate_mean": 74, "heart_rate_std": 8,
                  "steps_mean": 10000, "steps_std": 2500},
        "Teacher": {"stress_mean": 6.0, "stress_std": 1.6,
                    "sleep_mean": 6.8, "sleep_std": 1.0,
                    "activity_mean": 35, "activity_std": 20,
                    "heart_rate_mean": 68, "heart_rate_std": 6,
                    "steps_mean": 6500, "steps_std": 2500},
        "Sales Representative": {"stress_mean": 7.0, "stress_std": 1.7,
                                  "sleep_mean": 6.3, "sleep_std": 1.2,
                                  "activity_mean": 30, "activity_std": 20,
                                  "heart_rate_mean": 71, "heart_rate_std": 7,
                                  "steps_mean": 7500, "steps_std": 3000},
        "Software Engineer": {"stress_mean": 6.8, "stress_std": 1.5,
                              "sleep_mean": 6.4, "sleep_std": 1.3,
                              "activity_mean": 35, "activity_std": 25,
                              "heart_rate_mean": 69, "heart_rate_std": 7,
                              "steps_mean": 6000, "steps_std": 3000},
        "Accountant": {"stress_mean": 5.5, "stress_std": 1.4,
                       "sleep_mean": 7.0, "sleep_std": 0.9,
                       "activity_mean": 30, "activity_std": 18,
                       "heart_rate_mean": 67, "heart_rate_std": 6,
                       "steps_mean": 5500, "steps_std": 2000},
        "Scientist": {"stress_mean": 6.2, "stress_std": 1.6,
                      "sleep_mean": 6.8, "sleep_std": 1.1,
                      "activity_mean": 35, "activity_std": 22,
                      "heart_rate_mean": 68, "heart_rate_std": 7,
                      "steps_mean": 6500, "steps_std": 2800},
        "Lawyer": {"stress_mean": 8.0, "stress_std": 1.2,
                   "sleep_mean": 5.5, "sleep_std": 1.0,
                   "activity_mean": 25, "activity_std": 15,
                   "heart_rate_mean": 75, "heart_rate_std": 8,
                   "steps_mean": 5000, "steps_std": 2000},
        "Manager": {"stress_mean": 7.2, "stress_std": 1.5,
                    "sleep_mean": 6.2, "sleep_std": 1.1,
                    "activity_mean": 32, "activity_std": 20,
                    "heart_rate_mean": 70, "heart_rate_std": 7,
                    "steps_mean": 7000, "steps_std": 2500},
        "Student": {"stress_mean": 6.5, "stress_std": 1.8,
                    "sleep_mean": 6.5, "sleep_std": 1.5,
                    "activity_mean": 45, "activity_std": 25,
                    "heart_rate_mean": 72, "heart_rate_std": 8,
                    "steps_mean": 8000, "steps_std": 3000},
        "Unemployed": {"stress_mean": 4.5, "stress_std": 2.0,
                       "sleep_mean": 7.5, "sleep_std": 1.5,
                       "activity_mean": 25, "activity_std": 20,
                       "heart_rate_mean": 66, "heart_rate_std": 6,
                       "steps_mean": 4500, "steps_std": 2500},
        "Retired": {"stress_mean": 3.0, "stress_std": 1.5,
                    "sleep_mean": 7.2, "sleep_std": 1.0,
                    "activity_mean": 40, "activity_std": 25,
                    "heart_rate_mean": 65, "heart_rate_std": 5,
                    "steps_mean": 6000, "steps_std": 2500}
    }

    def __init__(self, raw_data_dir: Optional[Path] = None):
        self.raw_data_dir = raw_data_dir or Path("data/raw")
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    def load_csv(self, filepath: Path) -> pd.DataFrame:
        """Load a CSV file and validate columns."""
        logger.info(f"Loading dataset from {filepath}")
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset not found: {filepath}")

        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

        found_cols = [c for c in self.REQUIRED_COLUMNS if c in df.columns]
        logger.info(f"Found {len(found_cols)}/{len(self.REQUIRED_COLUMNS)} "
                     f"required columns")

        return df

    def generate_synthetic_data(
        self,
        n_samples: int = 500,
        seed: int = 42
    ) -> pd.DataFrame:
        """Generate realistic synthetic sleep health data.

        Creates a dataset that mimics the statistical properties of real
        sleep health and lifestyle datasets.

        Args:
            n_samples: Number of samples to generate
            seed: Random seed for reproducibility

        Returns:
            DataFrame with synthetic sleep health data
        """
        logger.info(f"Generating {n_samples} synthetic samples")
        np.random.seed(seed)
        data = []

        occupations = self.CATEGORICAL_MAPPINGS["Occupation"]
        occupation_weights = [0.10, 0.12, 0.10, 0.08, 0.07, 0.10, 0.06,
                              0.05, 0.04, 0.08, 0.10, 0.05, 0.05]

        for person_id in range(1, n_samples + 1):
            gender = np.random.choice(self.CATEGORICAL_MAPPINGS["Gender"],
                                       p=[0.52, 0.48])
            occupation = np.random.choice(occupations, p=occupation_weights)
            profile = self.OCCUPATION_PROFILES[occupation]

            age = int(np.random.normal(42, 12))
            age = np.clip(age, 18, 75)

            sleep_duration = max(3.0, min(10.0,
                np.random.normal(profile["sleep_mean"],
                                 profile["sleep_std"])))

            quality_of_sleep = max(1, min(10, int(
                10 - abs(sleep_duration - 7) * 1.5
                + np.random.normal(0, 1.5)
            )))
            quality_of_sleep = np.clip(quality_of_sleep, 1, 10)

            physical_activity = max(0, int(
                np.random.normal(profile["activity_mean"],
                                 profile["activity_std"])))
            physical_activity = min(physical_activity, 180)

            stress_level = max(1, min(10, int(
                np.random.normal(profile["stress_mean"],
                                 profile["stress_std"]))))

            bmi_value = np.random.normal(26.5, 4.5)
            bmi_value = max(16, min(45, bmi_value))

            if bmi_value < 18.5:
                bmi_category = "Underweight"
            elif bmi_value < 25:
                bmi_category = "Normal"
            elif bmi_value < 30:
                bmi_category = "Overweight"
            else:
                bmi_category = "Obese"

            systolic = int(np.random.normal(120 + (bmi_value - 25) * 0.8,
                                            10))
            diastolic = int(np.random.normal(80 + (bmi_value - 25) * 0.5,
                                             8))
            systolic = np.clip(systolic, 90, 180)
            diastolic = np.clip(diastolic, 60, 120)
            blood_pressure = f"{systolic}/{diastolic}"

            heart_rate = int(np.random.normal(profile["heart_rate_mean"],
                                               profile["heart_rate_std"]))
            heart_rate = np.clip(heart_rate, 50, 110)

            daily_steps = max(1000, int(
                np.random.normal(profile["steps_mean"],
                                 profile["steps_std"])))

            sleep_disorder = self._determine_sleep_disorder(
                sleep_duration, quality_of_sleep, stress_level,
                bmi_value, physical_activity, age, heart_rate
            )

            record = {
                "Person ID": person_id,
                "Gender": gender,
                "Age": age,
                "Occupation": occupation,
                "Sleep Duration": round(sleep_duration, 1),
                "Quality of Sleep": quality_of_sleep,
                "Physical Activity Level": physical_activity,
                "Stress Level": stress_level,
                "BMI Category": bmi_category,
                "Blood Pressure": blood_pressure,
                "Heart Rate": heart_rate,
                "Daily Steps": daily_steps,
                "Sleep Disorder": sleep_disorder
            }
            data.append(record)

        df = pd.DataFrame(data)
        logger.info(f"Generated synthetic dataset: {df.shape[0]} rows, "
                     f"{df.shape[1]} columns")
        logger.info(f"Target distribution:\n{df['Sleep Disorder'].value_counts(normalize=True)}")

        return df

    def _determine_sleep_disorder(
        self,
        sleep_duration: float,
        quality_of_sleep: int,
        stress_level: int,
        bmi_value: float,
        physical_activity: int,
        age: int,
        heart_rate: int
    ) -> str:
        """Determine sleep disorder based on health indicators.

        Uses realistic clinical relationships between features.
        """
        apnea_score = 0
        insomnia_score = 0

        if sleep_duration < 5.5:
            insomnia_score += 3
        elif sleep_duration < 6.5:
            insomnia_score += 1

        if quality_of_sleep <= 4:
            insomnia_score += 3
        elif quality_of_sleep <= 6:
            insomnia_score += 1

        if stress_level >= 7:
            insomnia_score += 2
        elif stress_level >= 5:
            insomnia_score += 1

        if bmi_value >= 30:
            apnea_score += 3
        elif bmi_value >= 25:
            apnea_score += 1

        if physical_activity < 30:
            apnea_score += 2
            insomnia_score += 1

        if age >= 50:
            apnea_score += 2
        elif age >= 35:
            apnea_score += 1

        if heart_rate > 80:
            apnea_score += 1
            insomnia_score += 1

        if sleep_duration > 8.5 and quality_of_sleep >= 7:
            return "None"

        no_disorder_chance = max(0, 1.0 - (apnea_score + insomnia_score) * 0.12
                                 + 0.1)

        if np.random.random() < no_disorder_chance:
            return "None"

        if apnea_score > insomnia_score:
            return "Sleep Apnea"
        elif insomnia_score > apnea_score:
            return "Insomnia"
        else:
            return np.random.choice(["Sleep Apnea", "Insomnia"])

    def save_dataset(
        self,
        df: pd.DataFrame,
        filename: str = "sleep_health_data.csv"
    ) -> Path:
        """Save DataFrame to the raw data directory."""
        filepath = self.raw_data_dir / filename
        df.to_csv(filepath, index=False)
        logger.info(f"Dataset saved to {filepath}")
        return filepath

    def get_dataset_info(self, df: pd.DataFrame) -> DatasetInfo:
        """Extract metadata information from a dataset."""
        target = df.get("Sleep Disorder", df.get(df.columns[-1]))
        target_counts = target.value_counts(normalize=True)

        return DatasetInfo(
            name="Sleep Health Dataset",
            source="Synthetic/Real",
            description=f"Sleep health data with {df.shape[0]} records",
            n_samples=df.shape[0],
            n_features=df.shape[1],
            target_classes=target.unique().tolist(),
            target_balance=target_counts.to_dict()
        )


def create_sample_dataset(
    n_samples: int = 500,
    save: bool = True,
    output_path: Optional[Path] = None
) -> pd.DataFrame:
    """Convenience function to create and optionally save a sample dataset."""
    collector = DataCollector()
    df = collector.generate_synthetic_data(n_samples=n_samples)
    if save:
        path = output_path or Path("data/raw/sleep_health_data.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Sample dataset saved to {path}")
    return df


if __name__ == "__main__":
    df = create_sample_dataset(500, save=True)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nTarget distribution:\n{df['Sleep Disorder'].value_counts()}")
