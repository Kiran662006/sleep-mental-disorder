"""Reports page for browsing and downloading assessment reports."""

import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
from streamlit_app.utils.helpers import load_model


def show():
    st.markdown("<h1 class='main-header'>📄 Reports</h1>",
                unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>View and download prediction reports</p>",
                unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Prediction History", "Saved Reports"])

    with tab1:
        st.markdown("### Recent Predictions")
        if st.session_state.predictions:
            history_df = pd.DataFrame(st.session_state.predictions)
            st.dataframe(history_df, use_container_width=True, hide_index=True)
        else:
            st.info("No predictions made yet in this session.")

        if st.session_state.user_id:
            try:
                from src.database.db_manager import DatabaseManager
                db = DatabaseManager()
                history = db.get_prediction_history(
                    st.session_state.user_id, limit=20
                )
                if not history.empty:
                    st.markdown("### Database History")
                    display_cols = ["created_at", "predicted_disorder",
                                    "risk_score", "risk_level"]
                    existing = [c for c in display_cols if c in history.columns]
                    st.dataframe(
                        history[existing],
                        use_container_width=True,
                        hide_index=True
                    )
            except Exception:
                pass

    with tab2:
        st.markdown("### Generated Report Files")
        reports_dir = Path("reports")
        if reports_dir.exists():
            report_files = list(reports_dir.glob("*.html")) + \
                          list(reports_dir.glob("*.pdf"))
            if report_files:
                for rf in sorted(report_files, key=lambda x: x.stat().st_mtime,
                                 reverse=True)[:20]:
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.markdown(f"📄 {rf.name}")
                    with col2:
                        size_kb = rf.stat().st_size / 1024
                        st.markdown(f"*{size_kb:.1f} KB*")
                    with col3:
                        with open(rf, "r", encoding="utf-8") as f:
                            content = f.read()
                        st.download_button(
                            label="Download",
                            data=content,
                            file_name=rf.name,
                            mime="text/html",
                            key=f"download_{rf.name}"
                        )
            else:
                st.info("No saved reports found. Generate a report from the Recommendations page.")
        else:
            st.info("Reports directory not found.")

    st.markdown("---")
    st.markdown("### 🧹 Clear Session Data")
    if st.button("Clear Current Session Predictions", use_container_width=True):
        st.session_state.predictions = []
        st.success("Session predictions cleared!")
        st.rerun()
