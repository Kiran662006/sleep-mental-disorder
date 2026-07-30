"""Streamlit utility helpers for session state, styling, and common functions."""

import os
import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

from config.config import MODELS_DIR, BEST_MODEL_PATH


def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def initialize_session_state():
    """Initialize all session state variables."""
    defaults = {
        "authenticated": False,
        "username": None,
        "user_id": None,
        "user_role": None,
        "full_name": None,
        "model_loaded": False,
        "model": None,
        "model_name": None,
        "feature_names": None,
        "class_names": None,
        "preprocessor": None,
        "current_page": "Home",
        "predictions": [],
        "data_loaded": False,
        "data": None,
        "shap_explanations": None,
        "lime_explanations": None
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def get_model_path() -> Path:
    """Get the best model path from config."""
    path = BEST_MODEL_PATH
    if not path.exists():
        alt_paths = [
            MODELS_DIR / "best_model.pkl",
            MODELS_DIR / "best_model.joblib"
        ]
        for alt in alt_paths:
            if alt.exists():
                return alt
    return path


def load_model():
    """Load the trained model into session state."""
    try:
        import joblib
        model_path = get_model_path()
        if model_path.exists():
            model_data = joblib.load(model_path)
            st.session_state.model = model_data.get("model") or model_data
            st.session_state.model_name = model_data.get("model_name", "Unknown")
            st.session_state.feature_names = model_data.get("feature_names", [])
            st.session_state.class_names = model_data.get("class_names", [])
            st.session_state.model_loaded = True
            return True
        else:
            st.warning("No trained model found. Please train a model first.")
            return False
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return False


def validate_uploaded_data(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate uploaded CSV data has required columns.

    Args:
        df: Uploaded DataFrame

    Returns:
        Tuple of (is_valid, error_message)
    """
    required_columns = [
        "Gender", "Age", "Sleep Duration", "Quality of Sleep",
        "Physical Activity Level", "Stress Level", "BMI Category",
        "Heart Rate", "Daily Steps"
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"

    return True, "Valid"


def preprocess_input_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess user input data for prediction.

    Args:
        df: Input DataFrame

    Returns:
        Preprocessed DataFrame
    """
    from src.data.preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor()
    if "Sleep Disorder" not in df.columns:
        df["Sleep Disorder"] = "None"

    X, _ = preprocessor.preprocess(df, fit=not st.session_state.model_loaded)

    if st.session_state.feature_names:
        missing_features = [
            f for f in st.session_state.feature_names if f not in X.columns
        ]
        for feat in missing_features:
            X[feat] = 0

        X = X[[f for f in st.session_state.feature_names if f in X.columns]]

    st.session_state.preprocessor = preprocessor
    return X


def get_metrics_display(metrics_dict: Dict[str, float]) -> Dict[str, str]:
    """Format metrics for display with colors.

    Args:
        metrics_dict: Dictionary of metric names and values

    Returns:
        Dict with formatted HTML strings
    """
    display = {}
    for name, value in metrics_dict.items():
        if value >= 0.8:
            color = "#2ECC71"
        elif value >= 0.6:
            color = "#F39C12"
        else:
            color = "#E74C3C"
        display[name] = f'<span style="color:{color}; font-weight:bold;">{value:.3f}</span>'
    return display


def format_risk_level(score: float) -> Tuple[str, str, str]:
    """Format risk score with level and emoji.

    Args:
        score: Risk score (0-10)

    Returns:
        Tuple of (level, color, emoji)
    """
    if score <= 2:
        return "Low", "#2ECC71", "🟢"
    elif score <= 4:
        return "Mild", "#F1C40F", "🟡"
    elif score <= 6:
        return "Moderate", "#E67E22", "🟠"
    elif score <= 8:
        return "High", "#E74C3C", "🔴"
    else:
        return "Critical", "#8E44AD", "🟣"


def create_disorder_color(disorder: str) -> str:
    """Get color for sleep disorder type.

    Args:
        disorder: Sleep disorder name

    Returns:
        Hex color string
    """
    colors = {
        "None": "#2ECC71",
        "Insomnia": "#F39C12",
        "Sleep Apnea": "#E74C3C"
    }
    return colors.get(disorder, "#3498DB")


def load_css() -> str:
    """Get custom CSS for Streamlit app.

    Returns:
        CSS string
    """
    return """
    <style>
        .main-header { font-size: 2.5rem; font-weight: bold; color: #2C3E50; }
        .sub-header { font-size: 1.5rem; color: #7F8C8D; }
        .card { padding: 20px; border-radius: 10px; background: #f8f9fa;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 10px 0; }
        .metric-card { text-align: center; padding: 15px; border-radius: 8px;
                        background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .metric-value { font-size: 2rem; font-weight: bold; }
        .metric-label { font-size: 0.9rem; color: #7F8C8D; }
        .risk-low { color: #2ECC71; }
        .risk-moderate { color: #E67E22; }
        .risk-high { color: #E74C3C; }
        .stButton button { border-radius: 5px; font-weight: 500; }
        .recommendation-box { padding: 12px; margin: 5px 0;
                              border-left: 4px solid #3498DB;
                              background: #f8f9fa; border-radius: 4px; }
    </style>
    """


def generate_sample_data_csv() -> pd.DataFrame:
    """Generate a sample CSV template for users to download.

    Returns:
        Sample DataFrame
    """
    data = {
        "Gender": ["Male", "Female", "Male"],
        "Age": [35, 28, 45],
        "Occupation": ["Engineer", "Teacher", "Doctor"],
        "Sleep Duration": [6.5, 7.2, 5.8],
        "Quality of Sleep": [6, 8, 4],
        "Physical Activity Level": [40, 50, 30],
        "Stress Level": [7, 4, 8],
        "BMI Category": ["Overweight", "Normal", "Obese"],
        "Heart Rate": [72, 68, 78],
        "Daily Steps": [6000, 8500, 5000]
    }
    return pd.DataFrame(data)
