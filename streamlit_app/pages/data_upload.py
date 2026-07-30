"""Data Upload page."""

import streamlit as st
import pandas as pd
from streamlit_app.utils.helpers import validate_uploaded_data, generate_sample_data_csv


def show():
    st.markdown("<h1 class='main-header'>📤 Data Upload</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Upload patient health data for analysis</p>",
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Upload CSV", "Use Sample Data"])

    with tab1:
        st.markdown("### Upload CSV File")
        st.markdown("""
        Upload a CSV file with patient health data.
        Required columns: Gender, Age, Sleep Duration, Quality of Sleep,
        Physical Activity Level, Stress Level, BMI Category, Heart Rate, Daily Steps
        """)

        col1, col2 = st.columns([2, 1])
        with col1:
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                help="Upload a CSV file with patient health data"
            )

        with col2:
            sample_df = generate_sample_data_csv()
            csv_data = sample_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Sample CSV",
                data=csv_data,
                file_name="sample_sleep_data.csv",
                mime="text/csv",
                use_container_width=True
            )

        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"File loaded: {uploaded_file.name}")

                is_valid, message = validate_uploaded_data(df)
                if is_valid:
                    st.session_state.data = df
                    st.session_state.data_loaded = True

                    st.markdown("### Data Preview")
                    st.dataframe(df.head(10), use_container_width=True)

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Rows", df.shape[0])
                    col2.metric("Columns", df.shape[1])
                    col3.metric("Missing Values", df.isnull().sum().sum())
                    col4.metric("Duplicates", df.duplicated().sum())

                    if "Sleep Disorder" in df.columns:
                        st.markdown("### Target Distribution")
                        dist = df["Sleep Disorder"].value_counts()
                        st.bar_chart(dist)
                else:
                    st.error(message)

            except Exception as e:
                st.error(f"Error reading file: {e}")

    with tab2:
        st.markdown("### Use Generated Sample Data")
        st.markdown("""
        Use automatically generated synthetic data that mimics real
        sleep health patterns. This is useful for testing the system.
        """)

        n_samples = st.slider("Number of samples", 50, 1000, 200, 50)

        if st.button("🔄 Generate Sample Data", use_container_width=True):
            from src.data.collector import create_sample_dataset
            with st.spinner("Generating synthetic dataset..."):
                df = create_sample_dataset(n_samples, save=False)
                st.session_state.data = df
                st.session_state.data_loaded = True

            st.success(f"Generated {n_samples} synthetic patient records")

            st.markdown("### Data Preview")
            st.dataframe(df.head(10), use_container_width=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Records", df.shape[0])
            col2.metric("Features", df.shape[1])
            col3.metric("Target Classes",
                        df["Sleep Disorder"].nunique())

            st.markdown("### Target Distribution")
            dist = df["Sleep Disorder"].value_counts()
            st.bar_chart(dist)

    if st.session_state.data_loaded and st.session_state.data is not None:
        st.markdown("---")
        st.markdown("### ✅ Data Ready for Analysis")
        st.markdown("Navigate to **EDA** for exploratory analysis or "
                    "**Prediction** for model inference.")
