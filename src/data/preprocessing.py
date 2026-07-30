"""Data preprocessing module for cleaning and transforming sleep health data."""

import re
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing pipeline."""
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    scale_features: bool = True
    encode_categorical: bool = True
    handle_outliers: bool = True
    outlier_method: str = "iqr"
    fill_missing: str = "median"


class DataPreprocessor:
    """Comprehensive data preprocessing pipeline."""

    BLOOD_PRESSURE_PATTERN = re.compile(r"(\d+)/(\d+)")
    BMI_CATEGORY_MAPPING = {
        "Underweight": 0, "Normal": 1, "Normal Weight": 1,
        "Overweight": 2, "Obese": 3
    }

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []

    def parse_blood_pressure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Split Blood Pressure column into systolic and diastolic."""
        if "Blood Pressure" not in df.columns:
            return df

        bp_data = df["Blood Pressure"].astype(str).str.extract(
            self.BLOOD_PRESSURE_PATTERN
        )
        df["Systolic BP"] = pd.to_numeric(bp_data[0], errors="coerce")
        df["Diastolic BP"] = pd.to_numeric(bp_data[1], errors="coerce")

        def categorize_bp(systolic, diastolic):
            if pd.isna(systolic) or pd.isna(diastolic):
                return "Unknown"
            if systolic < 120 and diastolic < 80:
                return "Normal"
            elif systolic < 130 and diastolic < 80:
                return "Elevated"
            elif systolic < 140 or diastolic < 90:
                return "High BP Stage 1"
            elif systolic >= 140 or diastolic >= 90:
                return "High BP Stage 2"
            else:
                return "Unknown"

        df["Blood Pressure Category"] = df.apply(
            lambda r: categorize_bp(r["Systolic BP"], r["Diastolic BP"]),
            axis=1
        )
        df = df.drop(columns=["Blood Pressure"])
        logger.info("Blood Pressure parsed into Systolic BP, Diastolic BP, "
                     "and Blood Pressure Category")
        return df

    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names."""
        df.columns = df.columns.str.strip().str.replace(
            r'\s+', ' ', regex=True
        )
        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows excluding Person ID."""
        cols = [c for c in df.columns if c != "Person ID"]
        before = len(df)
        df = df.drop_duplicates(subset=cols, keep="first")
        after = len(df)
        if before > after:
            logger.info(f"Removed {before - after} duplicate rows")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values based on configuration."""
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0]
        if len(missing_cols) > 0:
            logger.info(f"Missing values found:\n{missing_cols}")

        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue

            if df[col].dtype in ["object", "category"]:
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else "Unknown"
                df[col] = df[col].fillna(fill_val)
                logger.info(f"Filled missing in '{col}' with mode: {fill_val}")
            else:
                if self.config.fill_missing == "median":
                    fill_val = df[col].median()
                elif self.config.fill_missing == "mean":
                    fill_val = df[col].mean()
                else:
                    fill_val = df[col].median()
                df[col] = df[col].fillna(fill_val)
                logger.info(f"Filled missing in '{col}' with {self.config.fill_missing}: {fill_val}")

        return df

    def handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect and cap outliers using IQR method."""
        if not self.config.handle_outliers:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols
                        if c not in ["Person ID"]]

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if outliers > 0:
                df[col] = df[col].clip(lower, upper)
                logger.info(f"Capped {outliers} outliers in '{col}'")

        return df

    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features."""
        if not self.config.encode_categorical:
            return df

        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        cat_cols = [c for c in cat_cols
                    if c not in ["Sleep Disorder", "Person ID"]]

        for col in cat_cols:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            logger.info(f"Encoded '{col}' -> '{col}_encoded' "
                         f"({len(le.classes_)} classes)")

        return df

    def encode_target(self, y: pd.Series) -> Tuple[pd.Series, LabelEncoder]:
        """Encode target variable."""
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        self.label_encoders["target"] = le
        logger.info(f"Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        return y_encoded, le

    def add_bmi_feature(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add numeric BMI if BMI Category exists."""
        if "BMI Category" in df.columns:
            df["BMI"] = df["BMI Category"].map(self.BMI_CATEGORY_MAPPING)
            df["BMI"] = df["BMI"].fillna(1)
            logger.info("Added numeric BMI feature from BMI Category")
        return df

    def add_sleep_quality_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite sleep quality index."""
        if all(c in df.columns for c in ["Sleep Duration", "Quality of Sleep",
                                          "Heart Rate"]):
            ideal_duration = 7
            duration_score = 10 - abs(df["Sleep Duration"] - ideal_duration) * 2
            duration_score = duration_score.clip(0, 10)

            hr_score = 10 - (abs(df["Heart Rate"] - 65) / 5)
            hr_score = hr_score.clip(0, 10)

            df["Sleep Quality Index"] = (
                duration_score * 0.4
                + df["Quality of Sleep"] * 0.4
                + hr_score * 0.2
            ).round(1)

            logger.info("Added Sleep Quality Index feature")
        return df

    def add_health_risk_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite health risk score."""
        score = 0
        weights = []
        used_cols = []

        if "Stress Level" in df.columns:
            score += df["Stress Level"].fillna(5) * 0.25
            weights.append(0.25)
            used_cols.append("Stress Level")

        if "BMI Category" in df.columns:
            bmi_risk = df["BMI Category"].map({
                "Underweight": 3, "Normal": 0,
                "Normal Weight": 0, "Overweight": 2,
                "Obese": 4
            }).fillna(1)
            score += bmi_risk * 0.20
            weights.append(0.20)
            used_cols.append("BMI Category")

        if "Physical Activity Level" in df.columns:
            activity_risk = (60 - df["Physical Activity Level"].fillna(30)).clip(0)
            score += (activity_risk / 60 * 10) * 0.20
            weights.append(0.20)
            used_cols.append("Physical Activity Level")

        if "Heart Rate" in df.columns:
            hr_risk = (abs(df["Heart Rate"].fillna(70) - 65) / 45 * 10)
            score += hr_risk * 0.15
            weights.append(0.15)
            used_cols.append("Heart Rate")

        if "Quality of Sleep" in df.columns:
            sleep_risk = (10 - df["Quality of Sleep"].fillna(7))
            score += sleep_risk * 0.20
            weights.append(0.20)
            used_cols.append("Quality of Sleep")

        if sum(weights) > 0:
            df["Health Risk Score"] = (score / sum(weights)).round(1)
            logger.info(f"Added Health Risk Score using {used_cols}")

        return df

    def scale_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numeric features using StandardScaler."""
        if not self.config.scale_features:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        exclude = ["Person ID", "Sleep Disorder"]
        if "Sleep Disorder_encoded" in df.columns:
            exclude.append("Sleep Disorder_encoded")

        scale_cols = [c for c in numeric_cols
                      if c not in exclude and "_encoded" not in c]

        if len(scale_cols) > 0:
            self.scaler = StandardScaler()
            df_scaled = self.scaler.fit_transform(df[scale_cols])
            df_scaled = pd.DataFrame(
                df_scaled, columns=scale_cols, index=df.index
            )
            df_scaled = df_scaled.add_suffix("_scaled")

            df = pd.concat([df, df_scaled], axis=1)
            logger.info(f"Scaled {len(scale_cols)} features: {scale_cols}")

        return df

    def prepare_features(
        self, df: pd.DataFrame, target_col: str = "Sleep Disorder"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Complete feature preparation pipeline.

        Args:
            df: Input DataFrame
            target_col: Name of target column

        Returns:
            Tuple of (features, target)
        """
        logger.info("Starting feature preparation pipeline")

        df = self.clean_column_names(df)
        df = self.parse_blood_pressure(df)
        df = self.add_bmi_feature(df)
        df = self.add_sleep_quality_index(df)
        df = self.add_health_risk_score(df)

        y = df[target_col].copy() if target_col in df.columns else None
        X = df.drop(columns=[target_col], errors="ignore")
        X = X.drop(columns=["Person ID"], errors="ignore")

        return X, y

    def preprocess(
        self, df: pd.DataFrame, target_col: str = "Sleep Disorder",
        fit: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Run the complete preprocessing pipeline.

        Args:
            df: Input DataFrame
            target_col: Target column name
            fit: Whether to fit encoders/scalers (True for training)

        Returns:
            Tuple of (processed_features, target_series)
        """
        logger.info("=" * 50)
        logger.info("Starting full preprocessing pipeline")
        logger.info(f"Input shape: {df.shape}")

        df = self.clean_column_names(df)
        df = self.remove_duplicates(df)
        df = self.handle_missing_values(df)

        if target_col in df.columns:
            y = df[target_col].copy()
            df = df.drop(columns=[target_col])
        else:
            y = None

        df = self.parse_blood_pressure(df)
        df = self.handle_outliers(df)
        df = self.add_bmi_feature(df)
        df = self.add_sleep_quality_index(df)
        df = self.add_health_risk_score(df)

        self.numeric_features = df.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        self.numeric_features = [
            c for c in self.numeric_features if c != "Person ID"
        ]

        self.categorical_features = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        df = self.encode_categorical(df)
        df = df.drop(columns=["Person ID"], errors="ignore")

        exclude_cols = ["Sleep Disorder"]
        drop_cols = []
        for col in df.columns:
            if col.endswith("_encoded") or col.endswith("_scaled"):
                continue
            if col in exclude_cols:
                continue
            if col in self.categorical_features and f"{col}_encoded" in df.columns:
                drop_cols.append(col)

        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        self.feature_names = df.columns.tolist()

        logger.info(f"Preprocessing complete. Output shape: {df.shape}")
        logger.info(f"Features: {len(self.feature_names)}")
        logger.info("=" * 50)

        return df, y

    def get_train_val_test_split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple:
        """Split data into train, validation, and test sets."""
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.config.test_size,
            random_state=self.config.random_state, stratify=y
        )

        val_ratio = self.config.val_size / (1 - self.config.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio,
            random_state=self.config.random_state, stratify=y_temp
        )

        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, "
                     f"Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_data_pipeline(
    df: pd.DataFrame, save: bool = True,
    output_path: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.Series, DataPreprocessor]:
    """Convenience function to run the full preprocessing pipeline.

    Args:
        df: Input DataFrame
        save: Whether to save processed data
        output_path: Custom output path

    Returns:
        Tuple of (processed_features, target, preprocessor)
    """
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(df, fit=True)

    if save:
        path = output_path or Path("data/processed/features.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        X.to_csv(path, index=False)
        logger.info(f"Processed features saved to {path}")

        if y is not None:
            target_path = path.parent / "target.csv"
            y.to_csv(target_path, index=False, header=["Sleep Disorder"])
            logger.info(f"Target saved to {target_path}")

    return X, y, preprocessor


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    df = create_sample_dataset(500, save=False)
    X, y, preprocessor = preprocess_data_pipeline(df, save=True)
    print(f"Processed features: {X.shape}")
    print(f"Feature names: {preprocessor.feature_names}")
