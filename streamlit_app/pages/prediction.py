"""Prediction page for sleep disorder prediction and risk assessment."""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from streamlit_app.utils.helpers import load_model, preprocess_input_data


def show():
    st.markdown("<h1 class='main-header'>🎯 Prediction</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Predict sleep disorders and assess mental health risk</p>",
                unsafe_allow_html=True)

    if not st.session_state.model_loaded:
        with st.spinner("Loading trained model..."):
            if not load_model():
                st.warning("No trained model found. Please train a model first.")
                if st.button("Train Model Now"):
                    _train_model_now()
                return

    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])

    with tab1:
        st.markdown("### Enter Patient Details")

        col1, col2 = st.columns(2)
        with col1:
            patient_name = st.text_input("Patient Name", "John Doe")
            age = st.number_input("Age", 18, 100, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            occupation = st.selectbox("Occupation", [
                "Doctor", "Engineer", "Nurse", "Teacher",
                "Sales Representative", "Software Engineer",
                "Accountant", "Scientist", "Lawyer", "Manager",
                "Student", "Unemployed", "Retired"
            ])
            sleep_duration = st.slider("Sleep Duration (hours)", 3.0, 10.0, 6.5, 0.1)
            quality_of_sleep = st.slider("Quality of Sleep (1-10)", 1, 10, 6)

        with col2:
            physical_activity = st.slider("Physical Activity (min/day)", 0, 180, 40)
            stress_level = st.slider("Stress Level (1-10)", 1, 10, 6)
            bmi_category = st.selectbox(
                "BMI Category",
                ["Normal", "Overweight", "Obese", "Underweight"]
            )
            heart_rate = st.number_input("Heart Rate (bpm)", 40, 120, 72)
            daily_steps = st.number_input("Daily Steps", 1000, 30000, 7000)

        if st.button("🔮 Predict", type="primary", use_container_width=True):
            input_data = {
                "Patient Name": patient_name,
                "Age": age,
                "Gender": gender,
                "Occupation": occupation,
                "Sleep Duration": sleep_duration,
                "Quality of Sleep": quality_of_sleep,
                "Physical Activity Level": physical_activity,
                "Stress Level": stress_level,
                "BMI Category": bmi_category,
                "Heart Rate": heart_rate,
                "Daily Steps": daily_steps
            }

            _run_prediction(input_data)

    with tab2:
        st.markdown("### Batch Prediction from CSV")
        st.markdown("Upload a CSV file with multiple patient records for batch prediction.")

        uploaded_file = st.file_uploader(
            "Choose a CSV file for batch prediction",
            type=["csv"],
            key="batch_upload"
        )

        if uploaded_file:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(batch_df)} records from {uploaded_file.name}")
                st.dataframe(batch_df.head(), use_container_width=True)

                if st.button("🚀 Run Batch Prediction", type="primary",
                             use_container_width=True):
                    _run_batch_prediction(batch_df)

            except Exception as e:
                st.error(f"Error reading file: {e}")


def _train_model_now():
    """Train a model immediately."""
    try:
        if not st.session_state.data_loaded:
            from src.data.collector import create_sample_dataset
            df = create_sample_dataset(500, save=True)
            st.session_state.data = df
            st.session_state.data_loaded = True
            st.info("Generated sample dataset for training")

        from src.data.preprocessing import DataPreprocessor
        from sklearn.model_selection import train_test_split

        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(
            st.session_state.data, fit=True
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        from src.models.trainer import ModelTrainer
        trainer = ModelTrainer()

        with st.spinner("Training models... This may take a few minutes."):
            trainer.train_all_models(
                X_train, y_train, X_test, y_test, tune=False
            )

            best_name, best_result = trainer.select_best_model()
            trainer.save_best_model()

        st.session_state.model = best_result.model
        st.session_state.model_name = best_name
        st.session_state.feature_names = X.columns.tolist()
        st.session_state.class_names = sorted(y.unique())
        st.session_state.model_loaded = True
        st.session_state.preprocessor = preprocessor

        st.success(f"Model trained! Best model: {best_name} "
                    f"(F1: {best_result.metrics.f1_score:.3f})")
        st.rerun()

    except Exception as e:
        st.error(f"Training failed: {e}")
        import traceback
        st.code(traceback.format_exc())


def _run_prediction(input_data: dict):
    """Run prediction for a single patient."""
    try:
        df = pd.DataFrame([input_data])
        if "Sleep Disorder" not in df.columns:
            df["Sleep Disorder"] = "None"

        from src.data.preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        X, _ = preprocessor.preprocess(df, fit=False)

        if st.session_state.feature_names:
            for feat in st.session_state.feature_names:
                if feat not in X.columns:
                    X[feat] = 0
            X = X[[f for f in st.session_state.feature_names if f in X.columns]]

        st.session_state.preprocessor = preprocessor

        model = st.session_state.model
        class_names = st.session_state.class_names

        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]

        if isinstance(prediction, (np.integer, int)):
            predicted_class = class_names[prediction] if prediction < len(class_names) else str(prediction)
        else:
            predicted_class = str(prediction)

        confidence = float(np.max(probabilities))

        from src.recommendation.engine import MentalHealthRiskPredictor
        predictor = MentalHealthRiskPredictor(
            model, st.session_state.feature_names, class_names
        )
        risk_assessment = predictor.assess(X)

        st.markdown("---")
        st.markdown("## 📋 Prediction Results")

        result_col1, result_col2, result_col3 = st.columns(3)
        with result_col1:
            disorder_color = {"None": "#2ECC71", "Insomnia": "#F39C12",
                             "Sleep Apnea": "#E74C3C"}.get(predicted_class, "#3498DB")
            st.markdown(
                f"<div class='card' style='text-align:center;'>"
                f"<h3>Predicted Disorder</h3>"
                f"<h2 style='color:{disorder_color};'>{predicted_class}</h2>"
                f"<p>Confidence: {confidence:.1%}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

        with result_col2:
            risk_score = risk_assessment["overall_risk_score"]
            risk_level = risk_assessment["risk_level"]
            risk_color = risk_assessment["risk_color"]
            st.markdown(
                f"<div class='card' style='text-align:center;'>"
                f"<h3>Mental Health Risk</h3>"
                f"<h2 style='color:{risk_color};'>{risk_score}/10</h2>"
                f"<p>Level: {risk_level}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

        with result_col3:
            st.markdown(
                f"<div class='card' style='text-align:center;'>"
                f"<h3>Probabilities</h3>",
                unsafe_allow_html=True
            )
            for cls, prob in zip(class_names, probabilities):
                st.markdown(
                    f"<p><b>{cls}:</b> {prob:.1%}</p>",
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Contributing Factors")
        factors_df = pd.DataFrame(risk_assessment["contributing_factors"])
        if not factors_df.empty:
            st.dataframe(factors_df, use_container_width=True, hide_index=True)

        st.markdown("### Personalized Recommendations")
        for i, rec in enumerate(risk_assessment["recommendations"][:8], 1):
            st.markdown(
                f"<div class='recommendation-box'>{i}. {rec}</div>",
                unsafe_allow_html=True
            )

        st.session_state.predictions.append({
            "patient": input_data.get("Patient Name", "Unknown"),
            "disorder": predicted_class,
            "confidence": confidence,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "timestamp": pd.Timestamp.now()
        })

        if st.session_state.user_id:
            try:
                from src.database.db_manager import DatabaseManager
                db = DatabaseManager()
                db.save_prediction(
                    user_id=st.session_state.user_id,
                    features=input_data,
                    prediction=predicted_class,
                    confidence=confidence,
                    risk_score=risk_score,
                    risk_level=risk_level,
                    probabilities={
                        str(cls): float(prob)
                        for cls, prob in zip(class_names, probabilities)
                    },
                    model_used=st.session_state.model_name or "Unknown",
                    recommendations=risk_assessment["recommendations"][:8]
                )
            except Exception as e:
                pass

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        import traceback
        st.code(traceback.format_exc())


def _run_batch_prediction(batch_df: pd.DataFrame):
    """Run prediction for a batch of patients."""
    try:
        if "Sleep Disorder" not in batch_df.columns:
            batch_df["Sleep Disorder"] = "None"

        from src.data.preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        X, _ = preprocessor.preprocess(batch_df, fit=False)

        if st.session_state.feature_names:
            for feat in st.session_state.feature_names:
                if feat not in X.columns:
                    X[feat] = 0
            X = X[[f for f in st.session_state.feature_names if f in X.columns]]

        model = st.session_state.model
        class_names = st.session_state.class_names

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        results = []
        for i in range(len(X)):
            pred = predictions[i]
            if isinstance(pred, (np.integer, int)):
                pred_class = class_names[pred] if pred < len(class_names) else str(pred)
            else:
                pred_class = str(pred)

            results.append({
                "Record": i + 1,
                "Predicted Disorder": pred_class,
                "Confidence": float(np.max(probabilities[i])),
                **{
                    f"Prob_{cls}": float(probabilities[i][j])
                    for j, cls in enumerate(class_names)
                }
            })

        results_df = pd.DataFrame(results)
        st.success(f"Batch prediction complete for {len(results_df)} records")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        csv_data = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv_data,
            file_name="batch_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Batch prediction failed: {e}")
        import traceback
        st.code(traceback.format_exc())
