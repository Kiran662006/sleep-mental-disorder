"""Home page - Dashboard with overview and quick stats."""

import streamlit as st
import pandas as pd
from pathlib import Path


def show():
    st.markdown("<h1 class='main-header'>🛌 Sleep & Mental Health Dashboard</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Explainable AI-Based Prediction System</p>",
                unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value' style='color:#3498DB;'>10</div>
            <div class='metric-label'>ML Models</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value' style='color:#2ECC71;'>SHAP</div>
            <div class='metric-label'>+ LIME</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value' style='color:#E67E22;'>Real-time</div>
            <div class='metric-label'>Predictions</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-value' style='color:#9B59B6;'>PDF</div>
            <div class='metric-label'>Reports</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.markdown("""
        <div class='card'>
            <h3>🎯 System Overview</h3>
            <p>This intelligent system leverages <b>multi-modal health data</b>
            and <b>explainable AI</b> to:
            <ul>
                <li>Predict sleep disorders (Insomnia, Sleep Apnea)</li>
                <li>Assess mental health risk scores</li>
                <li>Provide personalized recommendations</li>
                <li>Generate interpretable SHAP & LIME explanations</li>
            </ul>
            </p>
            <h4>How It Works</h4>
            <ol>
                <li><b>Upload</b> patient health data or enter manually</li>
                <li><b>Analyze</b> - EDA and feature analysis</li>
                <li><b>Predict</b> - ML model predicts sleep disorder</li>
                <li><b>Explain</b> - SHAP & LIME explain predictions</li>
                <li><b>Recommend</b> - Get personalized interventions</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

    with row1_col2:
        st.markdown("""
        <div class='card'>
            <h3>📊 Supported ML Models</h3>
            <ul>
                <li>Logistic Regression</li>
                <li>Decision Tree</li>
                <li>Random Forest</li>
                <li>Support Vector Machine (SVM)</li>
                <li>Gradient Boosting</li>
                <li>XGBoost</li>
                <li>LightGBM</li>
                <li>CatBoost</li>
                <li>Multi-Layer Perceptron (MLP)</li>
            </ul>
            <p>The <b>best model</b> is automatically selected based on
            F1-score, accuracy, and ROC-AUC performance.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; padding:20px;'>
        <h3>🚀 Getting Started</h3>
        <p>Navigate to <b>Data Upload</b> to upload patient data,
        or go to <b>Prediction</b> to enter patient details manually.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.data_loaded and st.session_state.data is not None:
        st.markdown("---")
        st.subheader("📋 Current Dataset Summary")
        df = st.session_state.data
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", df.shape[0])
        col2.metric("Features", df.shape[1])
        if "Sleep Disorder" in df.columns:
            disorders = df["Sleep Disorder"].value_counts().to_dict()
            col3.metric("Target Classes", len(disorders))
            st.dataframe(
                pd.DataFrame(list(disorders.items()),
                            columns=["Disorder", "Count"]),
                use_container_width=True, hide_index=True
            )
