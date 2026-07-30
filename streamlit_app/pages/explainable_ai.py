"""Explainable AI page - SHAP and LIME explanations."""

import streamlit as st
import pandas as pd
import numpy as np
from streamlit_app.utils.helpers import load_model


def show():
    st.markdown("<h1 class='main-header'>🤖 Explainable AI</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Understand model predictions with SHAP & LIME</p>",
                unsafe_allow_html=True)

    if not st.session_state.model_loaded:
        if not load_model():
            st.warning("No trained model available.")
            if st.button("Train Model First"):
                from streamlit_app.pages.prediction import _train_model_now
                _train_model_now()
            return

    if not st.session_state.data_loaded or st.session_state.data is None:
        st.warning("Please upload or generate data first.")
        return

    tab1, tab2, tab3 = st.tabs(["SHAP Global", "SHAP Local", "LIME Local"])

    with tab1:
        st.markdown("### Global Feature Importance (SHAP)")
        st.markdown("""
        SHAP (SHapley Additive exPlanations) shows how each feature
        contributes to predictions globally across all patients.
        """)

        if st.button("📊 Compute SHAP Global Explanations",
                     use_container_width=True):
            with st.spinner("Computing SHAP values... This may take a moment."):
                try:
                    df = st.session_state.data
                    if "Sleep Disorder" not in df.columns:
                        df["Sleep Disorder"] = "None"

                    from src.data.preprocessing import DataPreprocessor
                    preprocessor = DataPreprocessor()
                    X, _ = preprocessor.preprocess(df, fit=False)

                    if st.session_state.feature_names:
                        for feat in st.session_state.feature_names:
                            if feat not in X.columns:
                                X[feat] = 0
                        X = X[[f for f in st.session_state.feature_names
                              if f in X.columns]]

                    from src.explanation.shap_explainer import SHAPExplainer
                    explainer = SHAPExplainer(
                        st.session_state.model, X,
                        feature_names=st.session_state.feature_names,
                        model_type="tree"
                    )
                    explainer.compute_shap_values(X.sample(
                        min(100, len(X)), random_state=42
                    ))

                    st.session_state.shap_explanations = explainer

                    importance_df = explainer.get_global_feature_importance()
                    st.markdown("#### Feature Importance (Mean |SHAP Value|)")
                    st.dataframe(
                        importance_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("#### SHAP Summary Plot")
                    fig = explainer.plot_summary(max_display=15)
                    from pathlib import Path
                    img_path = Path("reports/figures/summary_plot.png")
                    if img_path.exists():
                        st.image(str(img_path), use_container_width=True)

                    st.markdown("#### SHAP Bar Chart")
                    fig2 = explainer.plot_feature_importance(max_display=15)
                    img_path2 = Path("reports/figures/feature_importance.png")
                    if img_path2.exists():
                        st.image(str(img_path2), use_container_width=True)

                    st.success("SHAP analysis complete!")

                except Exception as e:
                    st.error(f"SHAP computation failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    with tab2:
        st.markdown("### Local Explanation (SHAP)")
        st.markdown("Explain a specific patient's prediction.")

        if st.session_state.shap_explanations:
            shap_explainer = st.session_state.shap_explanations

            if st.session_state.data is not None:
                df = st.session_state.data
                patient_idx = st.number_input(
                    "Select patient index",
                    0, len(df) - 1, 0
                )

                if st.button("🔍 Explain This Patient", use_container_width=True):
                    try:
                        from src.data.preprocessing import DataPreprocessor
                        preprocessor = DataPreprocessor()
                        X, _ = preprocessor.preprocess(df, fit=False)

                        if st.session_state.feature_names:
                            for feat in st.session_state.feature_names:
                                if feat not in X.columns:
                                    X[feat] = 0
                            X_instance = X[[f for f in st.session_state.feature_names
                                          if f in X.columns]].iloc[[patient_idx]]
                        else:
                            X_instance = X.iloc[[patient_idx]]

                        explanation = shap_explainer.explain_instance(
                            X_instance
                        )

                        st.markdown("#### Prediction Details")
                        st.json({
                            "prediction": explanation.get("prediction", "Unknown"),
                            "confidence": explanation.get("probability", []),
                            "base_value": explanation.get("base_value", 0)
                        })

                        st.markdown("#### Feature Contributions")
                        contributions = explanation.get("feature_contributions", [])
                        if contributions:
                            contrib_df = pd.DataFrame(contributions)
                            contrib_df["abs_contribution"] = contrib_df["shap_value"].abs()
                            contrib_df = contrib_df.sort_values(
                                "abs_contribution", ascending=False
                            )
                            st.dataframe(
                                contrib_df[["feature", "value", "shap_value"]],
                                use_container_width=True, hide_index=True
                            )

                            st.markdown("#### Waterfall View")
                            fig_data = go.Figure(go.Waterfall(
                                name="SHAP Values",
                                orientation="h",
                                measure=["relative"] * len(contrib_df) + ["total"],
                                y=contrib_df["feature"].tolist() + ["Prediction"],
                                x=contrib_df["shap_value"].tolist() + [explanation.get("base_value", 0)],
                                connector={"line": {"color": "rgb(63, 63, 63)"}}
                            ))
                            fig_data.update_layout(
                                title="SHAP Waterfall Plot",
                                height=400 + 20 * len(contrib_df)
                            )
                            st.plotly_chart(fig_data, use_container_width=True)
                        else:
                            st.info("No feature contributions available")

                    except Exception as e:
                        st.error(f"Local explanation failed: {e}")
            else:
                st.info("No data available")
        else:
            st.info("Please compute SHAP global explanations first (Tab 1)")

    with tab3:
        st.markdown("### Local Explanation (LIME)")
        st.markdown("""
        LIME (Local Interpretable Model-agnostic Explanations) provides
        local explanations for individual predictions.
        """)

        if st.session_state.data is not None:
            df = st.session_state.data
            patient_idx = st.number_input(
                "Select patient for LIME explanation",
                0, len(df) - 1, 0, key="lime_idx"
            )

            if st.button("🔍 Generate LIME Explanation",
                         use_container_width=True):
                with st.spinner("Generating LIME explanation..."):
                    try:
                        from src.data.preprocessing import DataPreprocessor
                        preprocessor = DataPreprocessor()
                        X, y = preprocessor.preprocess(df, fit=False)

                        if st.session_state.feature_names:
                            for feat in st.session_state.feature_names:
                                if feat not in X.columns:
                                    X[feat] = 0
                            X_proc = X[[f for f in st.session_state.feature_names
                                      if f in X.columns]]
                        else:
                            X_proc = X

                        from src.explanation.lime_explainer import LIMEExplainer
                        lime_explainer = LIMEExplainer(
                            st.session_state.model,
                            X_proc,
                            feature_names=X_proc.columns.tolist(),
                            class_names=st.session_state.class_names
                        )

                        instance = X_proc.iloc[[patient_idx]]
                        explanation = lime_explainer.explain_instance(
                            instance, num_features=10
                        )

                        st.session_state.lime_explanations = explanation

                        st.markdown("#### Prediction")
                        st.info(f"Predicted: {explanation.get('prediction', 'Unknown')}")

                        st.markdown("#### Feature Weights")
                        weights = explanation.get("feature_weights", [])
                        if weights:
                            weights_df = pd.DataFrame(weights)
                            st.dataframe(
                                weights_df,
                                use_container_width=True,
                                hide_index=True
                            )

                            st.markdown("#### Feature Weight Bar Chart")
                            import plotly.express as px
                            fig = px.bar(
                                weights_df,
                                x="weight", y="feature",
                                orientation="h",
                                color="weight",
                                color_continuous_scale="RdBu",
                                title="LIME Feature Contributions"
                            )
                            fig.update_layout(height=400)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No feature weights available")

                    except Exception as e:
                        st.error(f"LIME explanation failed: {e}")
                        import traceback
                        st.code(traceback.format_exc())
        else:
            st.info("No data available for LIME explanations")


import plotly.graph_objects as go
