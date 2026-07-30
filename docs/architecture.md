# Architecture Document

## System Architecture Overview

```mermaid
graph TB
    subgraph "Data Layer"
        A1[Raw CSV Data] --> A2[Data Validator]
        A2 --> A3[Data Cleaner]
        A3 --> A4[Feature Engineer]
        A4 --> A5[Multi-Modal Integrator]
    end

    subgraph "ML Layer"
        B1[10 ML Models] --> B2[Hyperparameter Tuning]
        B2 --> B3[Cross Validation]
        B3 --> B4[Model Selector]
    end

    subgraph "XAI Layer"
        C1[SHAP Explainers] --> C3[Global Explanations]
        C2[LIME Explainers] --> C4[Local Explanations]
    end

    subgraph "Application Layer"
        D1[Risk Predictor] --> D2[Recommendation Engine]
        D2 --> D3[Report Generator]
        D3 --> D4[Streamlit Dashboard]
    end

    subgraph "Data Storage"
        E1[(SQLite DB)]
        E2[(Pickle Models)]
    end

    A5 --> B1
    B4 --> C1
    B4 --> C2
    B4 --> D1
    C3 --> D3
    C4 --> D3
    D1 --> E1
    D2 --> E1
    B4 --> E2
    D4 --> E1
    D4 --> E2
```

## Component Description

### Data Layer
- **Data Loader**: Reads CSV files, validates schema, detects data types
- **Data Cleaner**: Handles missing values, outliers, duplicates, inconsistencies
- **Feature Engineer**: Creates derived features, encodes categorical variables, scales numeric features
- **Multi-Modal Integrator**: Fuses data from multiple sources (demographics, vitals, lifestyle, psychology)

### ML Layer
- **Model Trainer**: Trains 10 different ML models with configurable parameters
- **Hyperparameter Tuner**: GridSearchCV and RandomizedSearchCV for optimal parameters
- **Cross Validator**: K-Fold cross-validation to ensure robust performance
- **Model Selector**: Automatically selects best model based on weighted performance metrics

### XAI Layer
- **SHAP Explainer**: Global feature importance, summary plots, dependence plots, force plots
- **LIME Explainer**: Local explanations for individual predictions

### Application Layer
- **Risk Predictor**: Computes mental health risk scores based on predictions and features
- **Recommendation Engine**: Generates personalized health recommendations
- **Report Generator**: Creates downloadable PDF reports with all findings
- **Streamlit Dashboard**: Professional multi-page web interface

## Data Flow

1. User uploads CSV or enters data manually
2. Data is validated and cleaned
3. Features are engineered and transformed
4. Multi-modal data is integrated
5. ML model predicts sleep disorder
6. SHAP & LIME generate explanations
7. Mental health risk score is calculated
8. Personalized recommendations are generated
9. Report is generated (optional)
10. All results are displayed in Streamlit dashboard

## Technology Choices

| Component | Choice | Alternatives | Reason |
|-----------|--------|-------------|--------|
| ML Models | Scikit-learn + XGBoost + LightGBM + CatBoost | TensorFlow, PyTorch | Tabular data performance, interpretability |
| XAI | SHAP + LIME | Eli5, InterpretML | Industry standard, comprehensive explanations |
| Web App | Streamlit | Flask, Django, Gradio | Rapid development, built-in ML components |
| Database | SQLite | PostgreSQL, MySQL | Zero configuration, sufficient for single-user |
| Visualization | Plotly + Matplotlib | Bokeh, Altair | Interactive + static, comprehensive |
| Containerization | Docker | None | Reproducible deployments |
| CI/CD | GitHub Actions | Jenkins, GitLab CI | Free for public repos, well-integrated |
