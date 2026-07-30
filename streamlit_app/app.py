"""Main Streamlit application - entry point for the Sleep & Mental Health Dashboard."""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="Sleep & Mental Health Predictor",
    page_icon="🛌",
    layout="wide",
    initial_sidebar_state="expanded"
)

from streamlit_app.utils.helpers import (
    initialize_session_state, load_css, hash_password
)
from src.database.db_manager import DatabaseManager
from src.utils.logger import setup_logger

logger = setup_logger(__name__)
initialize_session_state()

db = DatabaseManager()


def login_page():
    """Render the login page."""
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            "<h1 style='text-align:center;'>🛌 Sleep & Mental Health</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<h3 style='text-align:center;color:#7F8C8D;'>"
            "Explainable AI-Based Prediction System</h3>",
            unsafe_allow_html=True
        )
        st.markdown("---")

        tab1, tab2 = st.tabs(["Login", "Register"])

        with tab1:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)

                if submitted:
                    if username and password:
                        pw_hash = hash_password(password)
                        user = db.authenticate_user(username, pw_hash)
                        if user:
                            st.session_state.authenticated = True
                            st.session_state.username = user["username"]
                            st.session_state.user_id = user["id"]
                            st.session_state.user_role = user.get("role", "patient")
                            st.session_state.full_name = user.get("full_name", username)
                            st.success(f"Welcome, {user.get('full_name', username)}!")
                            st.rerun()
                        else:
                            st.error("Invalid username or password")
                    else:
                        st.warning("Please enter username and password")

        with tab2:
            with st.form("register_form"):
                new_username = st.text_input("Username")
                new_email = st.text_input("Email")
                new_full_name = st.text_input("Full Name")
                new_password = st.text_input("Password", type="password")
                new_password2 = st.text_input("Confirm Password", type="password")
                new_role = st.selectbox("Role", ["patient", "doctor"])

                submitted2 = st.form_submit_button("Register", use_container_width=True)

                if submitted2:
                    if not all([new_username, new_email, new_password, new_password2]):
                        st.warning("Please fill all fields")
                    elif new_password != new_password2:
                        st.error("Passwords do not match")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters")
                    else:
                        existing = db.get_user_by_username(new_username)
                        if existing:
                            st.error("Username already exists")
                        else:
                            try:
                                pw_hash = hash_password(new_password)
                                db.register_user(
                                    new_username, new_email, pw_hash,
                                    new_full_name, new_role
                                )
                                st.success("Registration successful! Please login.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Registration failed: {e}")

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center;color:#95A5A6;'>"
        "Predict sleep disorders and assess mental health risk "
        "using explainable AI</p>",
        unsafe_allow_html=True
    )


def main_app():
    """Render the main application interface."""
    with st.sidebar:
        st.markdown(
            f"<h3 style='text-align:center;'>🛌 Sleep Health</h3>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<p style='text-align:center;color:#7F8C8D;'>"
            f"Welcome, {st.session_state.full_name}</p>",
            unsafe_allow_html=True
        )

        selected = option_menu(
            menu_title=None,
            options=["Home", "Data Upload", "EDA", "Prediction",
                     "Explainable AI", "Recommendations", "Reports", "About"],
            icons=["house", "upload", "bar-chart", "activity",
                   "robot", "heart", "file-text", "info-circle"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important"},
                "icon": {"color": "#3498DB", "font-size": "16px"},
                "nav-link": {"font-size": "14px", "text-align": "left",
                             "margin": "0px"},
                "nav-link-selected": {"background-color": "#3498DB"},
            }
        )

        st.markdown("---")
        st.markdown(
            f"<p style='font-size:12px;color:#95A5A6;text-align:center;'>"
            f"Logged in as: {st.session_state.user_role}</p>",
            unsafe_allow_html=True
        )

        if st.button("🔓 Logout", use_container_width=True):
            for key in ["authenticated", "username", "user_id", "user_role",
                        "model_loaded", "model", "data_loaded", "data"]:
                if key in st.session_state:
                    if key in ["authenticated", "model_loaded", "data_loaded"]:
                        st.session_state[key] = False
                    else:
                        st.session_state[key] = None
            st.rerun()

    if selected == "Home":
        from streamlit_app.pages import home
        home.show()
    elif selected == "Data Upload":
        from streamlit_app.pages import data_upload
        data_upload.show()
    elif selected == "EDA":
        from streamlit_app.pages import eda
        eda.show()
    elif selected == "Prediction":
        from streamlit_app.pages import prediction
        prediction.show()
    elif selected == "Explainable AI":
        from streamlit_app.pages import explainable_ai
        explainable_ai.show()
    elif selected == "Recommendations":
        from streamlit_app.pages import recommendations
        recommendations.show()
    elif selected == "Reports":
        from streamlit_app.pages import reports
        reports.show()
    elif selected == "About":
        from streamlit_app.pages import about
        about.show()


def main():
    st.markdown(load_css(), unsafe_allow_html=True)

    if not st.session_state.authenticated:
        login_page()
    else:
        main_app()


if __name__ == "__main__":
    main()
