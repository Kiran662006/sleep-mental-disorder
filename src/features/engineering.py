"""Feature engineering module for creating advanced features."""

import logging
import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Tuple
from sklearn.feature_selection import (
    SelectKBest, chi2, mutual_info_classif, RFE, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import PolynomialFeatures
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class FeatureEngineer:
    """Advanced feature engineering and selection module."""

    def __init__(self):
        self.selected_features: List[str] = []
        self.feature_importances_: Optional[np.ndarray] = None
        self.selector: Optional[object] = None

    def create_interaction_features(
        self, df: pd.DataFrame,
        feature_pairs: Optional[List[Tuple[str, str]]] = None
    ) -> pd.DataFrame:
        """Create interaction features between numeric variables."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if "_scaled" not in c]

        if feature_pairs is None:
            important_pairs = [
                ("Sleep Duration", "Quality of Sleep"),
                ("Stress Level", "Quality of Sleep"),
                ("Physical Activity Level", "Sleep Duration"),
                ("Stress Level", "Heart Rate"),
                ("Age", "Sleep Duration"),
                ("BMI", "Physical Activity Level"),
                ("Daily Steps", "Physical Activity Level"),
                ("Heart Rate", "Stress Level")
            ]
            feature_pairs = [
                p for p in important_pairs
                if p[0] in df.columns and p[1] in df.columns
            ]

        for feat1, feat2 in feature_pairs:
            interaction_name = f"{feat1}_x_{feat2}".replace(" ", "_")
            df[interaction_name] = df[feat1] * df[feat2]
            logger.info(f"Created interaction: {interaction_name}")

        return df

    def create_ratio_features(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Create ratio features from related variables."""
        df = df.copy()

        if all(c in df.columns for c in
               ["Daily Steps", "Physical Activity Level"]):
            df["Steps_per_Activity"] = (
                df["Daily Steps"] / (df["Physical Activity Level"] + 1)
            ).round(2)
            logger.info("Created Steps_per_Activity ratio")

        if all(c in df.columns for c in
               ["Sleep Duration", "Quality of Sleep"]):
            df["Sleep_Efficiency"] = (
                df["Quality of Sleep"] / df["Sleep Duration"]
            ).round(3)
            logger.info("Created Sleep_Efficiency ratio")

        if all(c in df.columns for c in
               ["Heart Rate", "Quality of Sleep"]):
            df["Heart_Rate_Sleep_Ratio"] = (
                df["Heart Rate"] / (df["Quality of Sleep"] + 1)
            ).round(2)
            logger.info("Created Heart_Rate_Sleep_Ratio")

        if all(c in df.columns for c in
               ["Stress Level", "Physical Activity Level"]):
            df["Stress_Activity_Ratio"] = (
                df["Stress Level"] / (df["Physical Activity Level"] + 1)
            ).round(3)
            logger.info("Created Stress_Activity_Ratio")

        return df

    def create_polynomial_features(
        self, df: pd.DataFrame,
        features: Optional[List[str]] = None,
        degree: int = 2
    ) -> pd.DataFrame:
        """Generate polynomial features for selected columns."""
        df = df.copy()

        if features is None:
            features = [
                c for c in ["Age", "Stress Level", "Sleep Duration",
                           "Physical Activity Level"]
                if c in df.columns
            ]

        existing_cols = [c for c in features if c in df.columns]
        if len(existing_cols) < 2:
            return df

        poly = PolynomialFeatures(degree=degree, include_bias=False,
                                  interaction_only=False)
        poly_data = poly.fit_transform(df[existing_cols])
        poly_features = poly.get_feature_names_out(existing_cols)

        poly_df = pd.DataFrame(
            poly_data[:, len(existing_cols):],
            columns=[f"poly_{f}" for f in poly_features[len(existing_cols):]],
            index=df.index
        )

        df = pd.concat([df, poly_df], axis=1)
        logger.info(f"Created {len(poly_df.columns)} polynomial features "
                     f"from {len(existing_cols)} base features")
        return df

    def create_binned_features(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Create binned/categorized versions of numeric features."""
        df = df.copy()

        bin_configs = [
            ("Age", [0, 18, 30, 45, 60, 100],
             ["Child", "Young Adult", "Adult", "Middle Age", "Senior"]),
            ("Sleep Duration", [0, 5, 6, 7, 8, 12],
             ["Very Short", "Short", "Below Average", "Optimal", "Long"]),
            ("Stress Level", [0, 3, 5, 7, 10],
             ["Low", "Mild", "Moderate", "High"]),
            ("Physical Activity Level", [0, 30, 60, 90, 200],
             ["Sedentary", "Light", "Moderate", "High"]),
            ("Heart Rate", [0, 60, 70, 80, 100, 200],
             ["Very Low", "Low", "Normal", "Elevated", "High"]),
            ("BMI", [0, 18.5, 25, 30, 50],
             ["Underweight", "Normal", "Overweight", "Obese"])
        ]

        for col, bins, labels in bin_configs:
            if col in df.columns:
                bin_col = f"{col.replace(' ', '_')}_Category"
                df[bin_col] = pd.cut(
                    df[col], bins=bins, labels=labels, right=False
                )
                logger.info(f"Created binned feature: {bin_col}")

        return df

    def create_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite risk indicator features."""
        df = df.copy()

        if all(c in df.columns for c in ["Stress Level", "Quality of Sleep"]):
            df["High_Stress_Low_Sleep"] = (
                (df["Stress Level"] >= 7) & (df["Quality of Sleep"] <= 5)
            ).astype(int)
            logger.info("Created High_Stress_Low_Sleep indicator")

        if all(c in df.columns for c in
               ["BMI", "Physical Activity Level"]):
            df["Sedentary_Obese"] = (
                (df["BMI"] >= 30) & (df["Physical Activity Level"] < 30)
            ).astype(int)
            logger.info("Created Sedentary_Obese indicator")

        if all(c in df.columns for c in
               ["Sleep Duration", "Heart Rate"]):
            df["Poor_Sleep_High_HR"] = (
                (df["Sleep Duration"] < 6) & (df["Heart Rate"] > 80)
            ).astype(int)
            logger.info("Created Poor_Sleep_High_HR indicator")

        return df

    def select_features(
        self, X: pd.DataFrame, y: pd.Series,
        method: str = "mutual_info",
        k: int = 20
    ) -> pd.DataFrame:
        """Select most important features using various methods.

        Args:
            X: Feature DataFrame
            y: Target Series
            method: Selection method ('mutual_info', 'chi2', 'rfe', 'rf')
            k: Number of features to select

        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting top {k} features using {method}")

        cat_cols = X.select_dtypes(include=["object", "category"]).columns
        X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

        X_encoded = X_encoded.fillna(X_encoded.median())
        X_encoded = X_encoded.replace([np.inf, -np.inf], 0)

        if method == "mutual_info":
            selector = SelectKBest(
                score_func=mutual_info_classif, k=min(k, X_encoded.shape[1])
            )
            selector.fit(X_encoded, y)
            scores = selector.scores_

        elif method == "chi2":
            X_pos = X_encoded - X_encoded.min()
            selector = SelectKBest(
                score_func=chi2, k=min(k, X_encoded.shape[1])
            )
            selector.fit(X_pos, y)
            scores = selector.scores_

        elif method == "rfe":
            estimator = RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            )
            n_features = min(k, X_encoded.shape[1])
            selector = RFE(
                estimator=estimator, n_features_to_select=n_features
            )
            selector.fit(X_encoded, y)
            scores = selector.ranking_

        elif method == "rf":
            rf = RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            )
            rf.fit(X_encoded, y)
            scores = rf.feature_importances_
            selector = SelectFromModel(rf, threshold=-np.inf, max_features=k)

        else:
            raise ValueError(f"Unknown selection method: {method}")

        if method in ["rfe"]:
            selected_indices = np.where(scores == 1)[0]
        else:
            selected_indices = np.argsort(scores)[::-1][:k]

        selected_features = X_encoded.columns[selected_indices].tolist()
        self.selected_features = selected_features
        self.feature_importances_ = scores
        self.selector = selector

        logger.info(f"Selected {len(selected_features)} features: "
                     f"{selected_features[:5]}...")

        return X_encoded[selected_features]

    def get_feature_importance_df(
        self, feature_names: List[str], importance_values: np.ndarray
    ) -> pd.DataFrame:
        """Create a DataFrame with feature importance scores."""
        df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        }).sort_values("Importance", ascending=False)
        df["Cumulative"] = df["Importance"].cumsum()
        df["Importance_Pct"] = (
            df["Importance"] / df["Importance"].sum() * 100
        ).round(2)
        return df

    def engineer_all(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Apply all feature engineering steps.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with all engineered features
        """
        logger.info("Starting full feature engineering pipeline")
        logger.info(f"Input shape: {df.shape}")

        df = df.copy()
        df = self.create_binned_features(df)
        df = self.create_interaction_features(df)
        df = self.create_ratio_features(df)
        df = self.create_risk_features(df)
        df = self.create_polynomial_features(df)

        logger.info(f"Feature engineering complete. Output shape: {df.shape}")
        return df


def engineer_features_pipeline(
    df: pd.DataFrame,
    select_features: bool = False,
    y: Optional[pd.Series] = None,
    selection_method: str = "mutual_info",
    k: int = 20
) -> pd.DataFrame:
    """Convenience function to run the full feature engineering pipeline.

    Args:
        df: Input DataFrame
        select_features: Whether to perform feature selection
        y: Target Series (required if select_features=True)
        selection_method: Feature selection method
        k: Number of features to select

    Returns:
        DataFrame with engineered features
    """
    engineer = FeatureEngineer()
    df = engineer.engineer_all(df)

    if select_features and y is not None:
        df = engineer.select_features(df, y, method=selection_method, k=k)

    return df


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    from src.data.preprocessing import preprocess_data_pipeline

    df = create_sample_dataset(200, save=False)
    X, y, _ = preprocess_data_pipeline(df, save=False)
    X_engineered = engineer_features_pipeline(
        X, select_features=True, y=y, k=15
    )
    print(f"After feature engineering: {X_engineered.shape}")
    print(f"Features: {X_engineered.columns.tolist()}")
