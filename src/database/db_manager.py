"""SQLite database management module for user data and prediction history."""

import os
import json
import logging
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager
from src.utils.logger import setup_logger
from config.config import DATABASE_PATH

logger = setup_logger(__name__)


class DatabaseManager:
    """SQLite database manager for user accounts and prediction history."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def get_conn(self):
        """Context manager for database connections."""
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_database(self):
        """Create tables if they don't exist."""
        with self.get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT DEFAULT 'patient',
                    full_name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER UNIQUE,
                    age INTEGER,
                    gender TEXT,
                    occupation TEXT,
                    bmi REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    patient_name TEXT,
                    age INTEGER,
                    gender TEXT,
                    sleep_duration REAL,
                    quality_of_sleep INTEGER,
                    physical_activity_level INTEGER,
                    stress_level INTEGER,
                    bmi_category TEXT,
                    heart_rate INTEGER,
                    daily_steps INTEGER,
                    predicted_disorder TEXT,
                    prediction_confidence REAL,
                    risk_score REAL,
                    risk_level TEXT,
                    features_json TEXT,
                    probabilities_json TEXT,
                    model_used TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER,
                    recommendation_text TEXT,
                    category TEXT,
                    priority INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER,
                    was_accurate INTEGER,
                    feedback_text TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                );

                CREATE TABLE IF NOT EXISTS model_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    model_version TEXT,
                    accuracy REAL,
                    f1_score REAL,
                    roc_auc REAL,
                    parameters_json TEXT,
                    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            logger.info(f"Database initialized at {self.db_path}")

    def register_user(self, username: str, email: str,
                      password_hash: str, full_name: str = "",
                      role: str = "patient") -> int:
        """Register a new user.

        Args:
            username: Unique username
            email: User email
            password_hash: Hashed password
            full_name: User's full name
            role: User role ('patient' or 'doctor')

        Returns:
            User ID
        """
        with self.get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO users (username, email, password_hash,
                   full_name, role)
                   VALUES (?, ?, ?, ?, ?)""",
                (username, email, password_hash, full_name, role)
            )
            user_id = cursor.lastrowid
            logger.info(f"User registered: {username} (ID: {user_id})")
            return user_id

    def authenticate_user(self, username: str,
                          password_hash: str) -> Optional[Dict]:
        """Authenticate a user.

        Args:
            username: Username
            password_hash: Hashed password

        Returns:
            User dict if authenticated, None otherwise
        """
        with self.get_conn() as conn:
            row = conn.execute(
                """SELECT * FROM users WHERE username = ?
                   AND password_hash = ?""",
                (username, password_hash)
            ).fetchone()

            if row:
                conn.execute(
                    "UPDATE users SET last_login = ? WHERE id = ?",
                    (datetime.now(), row["id"])
                )
                user_dict = dict(row)
                if "password_hash" in user_dict:
                    del user_dict["password_hash"]
                logger.info(f"User authenticated: {username}")
                return user_dict
            logger.warning(f"Failed authentication for: {username}")
            return None

    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """Get user by username."""
        with self.get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
            return dict(row) if row else None

    def save_prediction(self, user_id: int, features: Dict[str, Any],
                        prediction: str, confidence: float,
                        risk_score: float, risk_level: str,
                        probabilities: Dict[str, float],
                        model_used: str,
                        recommendations: List[str]) -> int:
        """Save a prediction record.

        Args:
            user_id: User ID
            features: Input features dictionary
            prediction: Predicted class
            confidence: Prediction confidence
            risk_score: Mental health risk score
            risk_level: Risk level string
            probabilities: Class probabilities
            model_used: Model name used
            recommendations: List of recommendations

        Returns:
            Prediction ID
        """
        with self.get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO predictions
                   (user_id, patient_name, age, gender, sleep_duration,
                    quality_of_sleep, physical_activity_level, stress_level,
                    bmi_category, heart_rate, daily_steps,
                    predicted_disorder, prediction_confidence, risk_score,
                    risk_level, features_json, probabilities_json, model_used)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id,
                    features.get("Patient Name", "Unknown"),
                    features.get("Age", 0),
                    features.get("Gender", "Unknown"),
                    features.get("Sleep Duration", 0),
                    features.get("Quality of Sleep", 0),
                    features.get("Physical Activity Level", 0),
                    features.get("Stress Level", 0),
                    features.get("BMI Category", "Unknown"),
                    features.get("Heart Rate", 0),
                    features.get("Daily Steps", 0),
                    prediction, float(confidence),
                    float(risk_score), risk_level,
                    json.dumps(features),
                    json.dumps(probabilities),
                    model_used
                )
            )
            prediction_id = cursor.lastrowid

            for i, rec in enumerate(recommendations):
                conn.execute(
                    """INSERT INTO recommendations
                       (prediction_id, recommendation_text, category, priority)
                       VALUES (?, ?, ?, ?)""",
                    (prediction_id, rec, "general", len(recommendations) - i)
                )

            logger.info(f"Prediction saved (ID: {prediction_id}): {prediction}")
            return prediction_id

    def get_prediction_history(
        self, user_id: int, limit: int = 50
    ) -> pd.DataFrame:
        """Get prediction history for a user.

        Args:
            user_id: User ID
            limit: Maximum number of records

        Returns:
            DataFrame with prediction history
        """
        with self.get_conn() as conn:
            rows = conn.execute(
                """SELECT * FROM predictions
                   WHERE user_id = ?
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (user_id, limit)
            ).fetchall()

            if not rows:
                return pd.DataFrame()

            data = [dict(row) for row in rows]
            return pd.DataFrame(data)

    def get_all_predictions(self, limit: int = 100) -> pd.DataFrame:
        """Get all predictions (admin view).

        Args:
            limit: Maximum number of records

        Returns:
            DataFrame with all predictions
        """
        with self.get_conn() as conn:
            rows = conn.execute(
                """SELECT p.*, u.username
                   FROM predictions p
                   JOIN users u ON p.user_id = u.id
                   ORDER BY p.created_at DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()

            if not rows:
                return pd.DataFrame()

            return pd.DataFrame([dict(row) for row in rows])

    def save_model_metadata(self, model_name: str, accuracy: float,
                            f1_score: float, roc_auc: float,
                            parameters: Dict[str, Any],
                            version: str = "1.0"):
        """Save trained model metadata to database.

        Args:
            model_name: Model name
            accuracy: Model accuracy
            f1_score: F1 score
            roc_auc: ROC-AUC score
            parameters: Model parameters
            version: Model version
        """
        with self.get_conn() as conn:
            conn.execute(
                """INSERT INTO model_metadata
                   (model_name, model_version, accuracy, f1_score,
                    roc_auc, parameters_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (model_name, version, accuracy, f1_score, roc_auc,
                 json.dumps(parameters))
            )
            logger.info(f"Model metadata saved: {model_name} v{version}")

    def get_prediction_stats(self) -> Dict[str, Any]:
        """Get aggregated prediction statistics.

        Returns:
            Dictionary with statistics
        """
        with self.get_conn() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM predictions"
            ).fetchone()[0]

            disorder_counts = conn.execute(
                """SELECT predicted_disorder, COUNT(*) as count
                   FROM predictions GROUP BY predicted_disorder"""
            ).fetchall()

            avg_risk = conn.execute(
                "SELECT AVG(risk_score) FROM predictions"
            ).fetchone()[0]

            recent = conn.execute(
                """SELECT COUNT(*) FROM predictions
                   WHERE created_at >= datetime('now', '-7 days')"""
            ).fetchone()[0]

            return {
                "total_predictions": total,
                "disorder_distribution": {
                    row["predicted_disorder"]: row["count"]
                    for row in disorder_counts
                },
                "average_risk_score": round(avg_risk, 2) if avg_risk else 0,
                "predictions_last_7_days": recent,
                "unique_users": conn.execute(
                    "SELECT COUNT(DISTINCT user_id) FROM predictions"
                ).fetchone()[0]
            }

    def delete_prediction(self, prediction_id: int) -> bool:
        """Delete a prediction record."""
        with self.get_conn() as conn:
            conn.execute("DELETE FROM recommendations WHERE prediction_id = ?",
                        (prediction_id,))
            conn.execute("DELETE FROM feedback WHERE prediction_id = ?",
                        (prediction_id,))
            conn.execute("DELETE FROM predictions WHERE id = ?",
                        (prediction_id,))
            logger.info(f"Prediction deleted: {prediction_id}")
            return True


def initialize_database(db_path: Optional[Path] = None) -> DatabaseManager:
    """Initialize the database and return manager instance."""
    return DatabaseManager(db_path)


if __name__ == "__main__":
    import hashlib
    db = initialize_database()
    print(f"Database at: {db.db_path}")

    pw_hash = hashlib.sha256("test123".encode()).hexdigest()
    uid = db.register_user("testuser", "test@example.com", pw_hash,
                           "Test User", "doctor")
    print(f"Created user ID: {uid}")

    auth = db.authenticate_user("testuser", pw_hash)
    print(f"Auth: {auth['username'] if auth else 'Failed'}")

    features = {
        "Patient Name": "John Doe",
        "Age": 35, "Gender": "Male",
        "Sleep Duration": 6.5,
        "Quality of Sleep": 5,
        "Physical Activity Level": 40,
        "Stress Level": 7,
        "BMI Category": "Overweight",
        "Heart Rate": 75,
        "Daily Steps": 6000
    }
    pid = db.save_prediction(
        uid, features, "Insomnia", 0.85, 6.5, "High",
        {"None": 0.1, "Sleep Apnea": 0.05, "Insomnia": 0.85},
        "Random Forest",
        ["Improve sleep hygiene", "Reduce stress"]
    )
    print(f"Saved prediction ID: {pid}")

    stats = db.get_prediction_stats()
    print(f"Stats: {stats}")
