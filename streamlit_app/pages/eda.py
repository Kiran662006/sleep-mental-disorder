"""EDA (Exploratory Data Analysis) page."""

import streamlit as st
import pandas as pd
import numpy as np
from streamlit_app.utils.helpers import load_model


def show():
    st.markdown("<h1 class='main-header'>📊 Exploratory Data Analysis</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Visualize and understand your health data</p>",
                unsafe_allow_html=True)

    if not st.session_state.data_loaded or st.session_state.data is None:
        st.warning("⚠️ No data loaded. Please upload data first.")
        if st.button("Go to Data Upload"):
            st.switch_page("streamlit_app/app.py")
        return

    df = st.session_state.data
    target_col = "Sleep Disorder" if "Sleep Disorder" in df.columns else None

    viz = __import__("src.visualization.plots", fromlist=["DataVisualizer"])
    DataVisualizer = viz.DataVisualizer
    visualizer = DataVisualizer()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "Distributions", "Correlations", "Target Analysis", "Summary"]
    )

    with tab1:
        st.markdown("### Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", df.shape[0])
        col2.metric("Total Features", df.shape[1])
        col3.metric("Numeric Features",
                    len(df.select_dtypes(include=[np.number]).columns))
        col4.metric("Categorical Features",
                    len(df.select_dtypes(include=["object", "category"]).columns))

        st.markdown("#### First 10 Records")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("#### Data Types")
        dtypes_df = pd.DataFrame({
            "Column": df.dtypes.index,
            "Type": df.dtypes.values,
            "Non-Null Count": df.count().values,
            "Null Count": df.isnull().sum().values,
            "Null %": (df.isnull().sum() / len(df) * 100).round(2).values
        })
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Feature Distributions")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_features = st.multiselect(
            "Select features to visualize",
            numeric_cols,
            default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols
        )

        if selected_features:
            fig = visualizer.plot_feature_distributions(
                df, selected_features[:6], target_col
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select features to display distributions")

        st.markdown("#### Box Plots by Target")
        if target_col and numeric_cols:
            fig = visualizer.plot_box_plots(
                df, target_col, numeric_cols[:6]
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Correlation Analysis")
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] >= 2:
            fig = visualizer.plot_correlation_matrix(numeric_df)
            st.plotly_chart(fig, use_container_width=True)

            corr = numeric_df.corr()
            st.markdown("#### Top 10 Correlations")
            corr_pairs = corr.unstack().sort_values(ascending=False)
            corr_pairs = corr_pairs[corr_pairs < 1].drop_duplicates().head(10)
            corr_df = pd.DataFrame({
                "Feature Pair": [f"{p[0]} - {p[1]}" for p in corr_pairs.index],
                "Correlation": corr_pairs.values
            })
            st.dataframe(corr_df, use_container_width=True, hide_index=True)
        else:
            st.info("Not enough numeric columns for correlation analysis")

    with tab4:
        st.markdown("### Target Variable Analysis")
        if target_col:
            fig = visualizer.plot_target_distribution(df, target_col)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Target vs Features")
            target_feat = st.selectbox(
                "Select feature to compare with target",
                numeric_cols if numeric_cols else ["None"]
            )

            if target_feat != "None":
                stats = df.groupby(target_col)[target_feat].describe()
                st.dataframe(stats, use_container_width=True)
        else:
            st.info("No target column (Sleep Disorder) found in data")

    with tab5:
        st.markdown("### Data Summary Report")
        report = visualizer.generate_eda_report(df, target_col or "Sleep Disorder")

        st.markdown("#### Numeric Summary")
        if "numeric_summary" in report and report["numeric_summary"]:
            summary_df = pd.DataFrame(report["numeric_summary"])
            st.dataframe(summary_df.round(2), use_container_width=True)

        st.markdown("#### Missing Values")
        missing_df = pd.DataFrame({
            "Column": list(report.get("missing_values", {}).keys()),
            "Missing Count": list(report.get("missing_values", {}).values()),
            "Missing %": list(report.get("missing_percentages", {}).values())
        })
        missing_df = missing_df[missing_df["Missing Count"] > 0]
        if len(missing_df) > 0:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values found in the dataset")
