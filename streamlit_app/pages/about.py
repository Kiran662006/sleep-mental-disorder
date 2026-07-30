"""About page with project information, architecture, and tech stack."""

import streamlit as st


def show():
    st.markdown("<h1 class='main-header'>ℹ️ About</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Sleep & Mental Health Prediction System</p>",
                unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class='card'>
            <h3>🎯 Project Overview</h3>
            <p>This project leverages <b>Machine Learning</b> and <b>Explainable AI</b>
            to predict sleep disorders and assess their impact on mental health.</p>
            <p><b>Key Features:</b></p>
            <ul>
                <li><b>Multi-Modal Data Integration</b> - Combines demographics, lifestyle,
                    vitals, and psychological data</li>
                <li><b>9 ML Models</b> - Logistic Regression to MLP, auto-selects best</li>
                <li><b>SHAP & LIME</b> - Explainable AI for model interpretability</li>
                <li><b>Risk Scoring</b> - Quantified mental health risk assessment</li>
                <li><b>Personalized Recommendations</b> - Tailored health interventions</li>
                <li><b>Interactive Dashboard</b> - Professional Streamlit UI</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='card'>
            <h3>🏗️ System Architecture</h3>
            <pre style='font-size:12px;'>
        Health Data → Data Cleaning → Feature Engineering
                ↓
        Multi-modal Data Integration
                ↓
        Train 10 ML Models → Select Best Model
                ↓
        SHAP + LIME Explanations
                ↓
        Mental Health Risk Prediction
                ↓
        Recommendation Engine → Streamlit Dashboard
            </pre>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='card'>
            <h3>📊 Tech Stack</h3>
            <p><b>Languages:</b> Python 3.10+</p>
            <p><b>ML:</b> Scikit-learn, XGBoost, LightGBM, CatBoost</p>
            <p><b>Deep Learning:</b> TensorFlow/Keras (MLP)</p>
            <p><b>XAI:</b> SHAP, LIME</p>
            <p><b>Visualization:</b> Plotly, Matplotlib, Seaborn</p>
            <p><b>Web App:</b> Streamlit</p>
            <p><b>Database:</b> SQLite</p>
            <p><b>Reports:</b> HTML/CSS, ReportLab</p>
            <p><b>Deployment:</b> Docker, GitHub Actions</p>
            <p><b>Testing:</b> Pytest</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='card'>
            <h3>📁 Project Structure</h3>
            <pre style='font-size:11px;'>
        src/
        ├── data/         # Data loading & preprocessing
        ├── features/     # Feature engineering
        ├── models/       # ML model training
        ├── explanation/  # SHAP & LIME
        ├── recommendation/ # Recommendations
        ├── report/       # Report generation
        ├── database/     # SQLite operations
        └── visualization/# Charts & plots
        streamlit_app/
        ├── app.py        # Main application
        └── pages/        # App pages
        tests/            # Test cases
        config/           # Configuration
        deployment/       # Docker & K8s
            </pre>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style='text-align:center;'>
        <h3>🧠 Research & References</h3>
        <p>
        <b>Datasets:</b> Sleep Health and Lifestyle Dataset (Kaggle),
        Student Mental Health Dataset (Kaggle)<br>
        <b>Techniques:</b> SHAP (Lundberg & Lee, 2017),
        LIME (Ribeiro et al., 2016)<br>
        <b>Framework:</b> Built with Python, Streamlit, and scikit-learn
        </p>
        <p style='color:#95A5A6; font-size:12px;'>
        © 2026 Explainable AI-Based Prediction of Sleep Disorders
        and Their Impact on Mental Health Using Multi-Modal Health Data
        </p>
    </div>
    """, unsafe_allow_html=True)
