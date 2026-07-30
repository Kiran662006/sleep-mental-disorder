"""Recommendations page for personalized health recommendations."""

import streamlit as st
import pandas as pd
from streamlit_app.utils.helpers import load_model, format_risk_level


def show():
    st.markdown("<h1 class='main-header'>💡 Personalized Recommendations</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Tailored health interventions based on patient profile</p>",
                unsafe_allow_html=True)

    if not st.session_state.model_loaded:
        load_model()

    if not st.session_state.data_loaded or st.session_state.data is None:
        st.info("No patient data available. Please upload data or make a prediction first.")
        return

    df = st.session_state.data
    patient_idx = st.selectbox(
        "Select Patient",
        range(len(df)),
        format_func=lambda i: f"Patient {i+1} - {df.iloc[i].get('Gender', 'Unknown')}, "
                              f"Age {df.iloc[i].get('Age', '?')}"
    )

    if st.button("🔄 Generate Recommendations", type="primary",
                 use_container_width=True):
        with st.spinner("Analyzing patient data and generating recommendations..."):
            try:
                row = df.iloc[patient_idx].to_dict()

                if st.session_state.model_loaded:
                    from src.recommendation.engine import MentalHealthRiskPredictor
                    from src.data.preprocessing import DataPreprocessor

                    preprocessor = DataPreprocessor()
                    input_df = pd.DataFrame([row])
                    if "Sleep Disorder" not in input_df.columns:
                        input_df["Sleep Disorder"] = "None"

                    X_proc, _ = preprocessor.preprocess(input_df, fit=False)

                    if st.session_state.feature_names:
                        for feat in st.session_state.feature_names:
                            if feat not in X_proc.columns:
                                X_proc[feat] = 0
                        X_proc = X_proc[[f for f in st.session_state.feature_names
                                        if f in X_proc.columns]]

                    predictor = MentalHealthRiskPredictor(
                        st.session_state.model,
                        st.session_state.feature_names,
                        st.session_state.class_names
                    )

                    risk_assessment = predictor.assess(X_proc)
                else:
                    from src.recommendation.engine import MentalHealthRiskPredictor
                    risk_assessment = {
                        "sleep_disorder_prediction": "Unknown",
                        "confidence": 0,
                        "probabilities": {},
                        "overall_risk_score": 5.0,
                        "risk_level": "Moderate",
                        "risk_color": "#E67E22",
                        "contributing_factors": [],
                        "recommendations": [
                            "Maintain a regular sleep schedule",
                            "Exercise for at least 30 minutes daily",
                            "Practice stress management techniques"
                        ]
                    }

                st.markdown("---")

                col1, col2 = st.columns([1, 1])
                with col1:
                    risk_score = risk_assessment["overall_risk_score"]
                    level, color, emoji = format_risk_level(risk_score)
                    st.markdown(
                        f"<div style='text-align:center; padding:20px;'>"
                        f"<h2>Risk Score</h2>"
                        f"<h1 style='color:{color};'>{emoji} {risk_score}/10</h1>"
                        f"<h3 style='color:{color};'>{risk_assessment['risk_level']}</h3>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                with col2:
                    st.markdown(
                        f"<div style='text-align:center; padding:20px;'>"
                        f"<h2>Predicted Disorder</h2>"
                        f"<h1>{risk_assessment.get('sleep_disorder_prediction', 'Unknown')}</h1>"
                        f"<p>Confidence: {risk_assessment.get('confidence', 0):.1%}</p>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                st.markdown("---")
                st.markdown("## 📋 Personalized Recommendations")

                categories = {
                    "sleep": "Sleep Health",
                    "stress": "Stress Management",
                    "activity": "Physical Activity",
                    "diet": "Diet & Nutrition",
                    "medical": "Medical Follow-up"
                }

                for i, rec in enumerate(risk_assessment.get("recommendations", []), 1):
                    st.markdown(
                        f"<div class='recommendation-box' style='border-left-color:"
                        f"{['#2ECC71', '#3498DB', '#E67E22', '#9B59B6', '#E74C3C', '#1ABC9C', "
                        f"'#F39C12', '#2980B9'][i % 8]};'>"
                        f"<strong>{i}.</strong> {rec}</div>",
                        unsafe_allow_html=True
                    )

                st.markdown("---")
                st.markdown("## 📊 Contributing Factors")

                factors = risk_assessment.get("contributing_factors", [])
                if factors:
                    factors_df = pd.DataFrame(factors)
                    st.dataframe(factors_df, use_container_width=True, hide_index=True)

                st.markdown("---")
                st.markdown("## 📥 Generate Report")
                if st.button("📄 Generate PDF Report", use_container_width=True):
                    try:
                        from src.report.generator import ReportGenerator
                        generator = ReportGenerator()
                        html = generator.generate_html_report(
                            patient_info=row,
                            prediction_result=risk_assessment,
                            recommendations=risk_assessment.get("recommendations", [])
                        )
                        path = generator.save_html_report(html)
                        st.success(f"Report saved: {path}")

                        with open(path, "r", encoding="utf-8") as f:
                            st.download_button(
                                label="📥 Download Report (HTML)",
                                data=f.read(),
                                file_name=path.name,
                                mime="text/html",
                                use_container_width=True
                            )
                    except Exception as e:
                        st.error(f"Report generation failed: {e}")

            except Exception as e:
                st.error(f"Recommendation generation failed: {e}")
                import traceback
                st.code(traceback.format_exc())
