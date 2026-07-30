<<<<<<< HEAD
# Explainable AI-Based Prediction of Sleep Disorders and Their Impact on Mental Health Using Multi-Modal Health Data

## Overview
This project leverages machine learning and explainable AI (XAI) techniques to predict sleep disorders and assess their impact on mental health. By integrating multi-modal health data (demographics, lifestyle, vitals, psychological scores), the system provides accurate predictions, interpretable explanations (SHAP & LIME), and personalized recommendations.

## System Architecture

```mermaid
graph TD
    A[Health Data Collection] --> B[Data Cleaning & Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Multi-modal Data Integration]
    D --> E[Train Multiple ML Models]
    E --> F[Select Best Model]
    F --> G[Explain Predictions with SHAP & LIME]
    G --> H[Mental Health Risk Prediction]
    H --> I[Recommendation Engine]
    I --> J[Streamlit Web Application]
    J --> K[Doctor / Patient Dashboard]
```

## Features
- **Multi-Modal Data Integration**: Combines demographic, lifestyle, physiological, and psychological data
- **10 ML Models Compared**: Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting, XGBoost, LightGBM, CatBoost, MLP
- **Explainable AI**: SHAP (global/local) and LIME explanations
- **Mental Health Risk Scoring**: Quantified risk assessment with interpretable factors
- **Personalized Recommendations**: Tailored interventions based on individual profiles
- **Professional Dashboard**: Streamlit-based UI for doctors and patients
- **PDF Report Generation**: Downloadable comprehensive reports
- **User Authentication**: Secure login for patients and healthcare providers

## Tech Stack

| Component | Technology | Reason |
|-----------|-----------|--------|
| Language | Python 3.10+ | Industry standard for ML/data science |
| ML Models | Scikit-learn, XGBoost, LightGBM, CatBoost | State-of-the-art performance |
| Deep Learning | TensorFlow/Keras (MLP) | Neural network flexibility |
| XAI | SHAP, LIME, Eli5 | Model interpretability |
| Visualization | Plotly, Matplotlib, Seaborn | Interactive & static charts |
| Web Framework | Streamlit | Rapid prototyping, Python-native |
| Database | SQLite | Lightweight, zero-config |
| Report | ReportLab, WeasyPrint, Jinja2 | PDF generation |
| Auth | Streamlit-Authenticator | Simple auth integration |
| Deployment | Docker, GitHub Actions | Containerization & CI/CD |
| Testing | Pytest | Robust testing framework |
| Code Quality | Black, Flake8, Pylint | PEP8 compliance |

## Project Structure

```
sleep_mental_health_project/
├── config/             # Configuration files
├── data/               # Data storage
│   ├── raw/            # Raw input data
│   ├── processed/      # Cleaned/preprocessed data
│   └── external/       # External datasets
├── database/           # SQLite database files
├── deployment/         # Docker & K8s configs
├── docs/               # Documentation
├── logs/               # Application logs
├── models/             # Saved model files
├── notebooks/          # Jupyter notebooks
├── reports/            # Generated PDF reports
├── scripts/            # Utility scripts
├── src/                # Source code
│   ├── api/            # API endpoints
│   ├── data/           # Data loading/preprocessing
│   ├── explanation/    # SHAP & LIME implementations
│   ├── features/       # Feature engineering
│   ├── models/         # ML model training/evaluation
│   ├── recommendation/ # Recommendation engine
│   ├── report/         # PDF report generation
│   ├── utils/          # Utility functions
│   └── visualization/  # Charts & plots
├── streamlit_app/      # Streamlit application
│   ├── pages/          # Multi-page app pages
│   ├── components/     # Reusable UI components
│   ├── utils/          # Streamlit utilities
│   └── assets/         # CSS, images, icons
├── tests/              # Test suite
│   ├── unit/           # Unit tests
│   └── integration/    # Integration tests
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker image
├── docker-compose.yml  # Docker orchestration
├── .github/            # GitHub workflows
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

## Datasets

### Primary Datasets
1. **Sleep Health and Lifestyle Dataset** (Kaggle)
   - 400+ records with sleep quality, lifestyle factors
   - Features: Sleep Duration, Quality, Physical Activity, Stress, BMI, etc.
   - Target: Sleep Disorder (Insomnia, Sleep Apnea, None)

2. **Student Mental Health Dataset**
   - Depression, anxiety, panic attack indicators
   - Features: Demographics, academic pressure, mental health scores

3. **Heart Rate Variability & Sleep Dataset**
   - Physiological signals during sleep stages

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/sleep-mental-health-xai.git
cd sleep-mental-health-xai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run streamlit_app/app.py
```

## Usage

1. **Data Collection**: Place your CSV data files in `data/raw/`
2. **Preprocessing**: Run `python scripts/preprocess_data.py`
3. **Train Models**: Execute `python scripts/train_models.py`
4. **Launch Dashboard**: Start Streamlit with `streamlit run streamlit_app/app.py`
5. **Upload Data**: Use the web UI to upload new patient data
6. **Get Predictions**: View sleep disorder predictions with explanations
7. **Recommendations**: Receive personalized lifestyle recommendations
8. **Download Reports**: Generate and download PDF reports

## Model Performance Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC Score
- Confusion Matrix
- Cross-validation scores
- Feature importance (SHAP values)

## Results
- Best model: [Auto-detected based on performance]
- Cross-validation accuracy: ~85-95%
- Explainability: SHAP summary plots, force plots, LIME explanations

## License
MIT License

## Contact
For questions or collaboration, please open an issue on GitHub.
=======
# Sleep-mental-disorder
>>>>>>> 163e28f329d574c35956b2cf036f7062dded0000
