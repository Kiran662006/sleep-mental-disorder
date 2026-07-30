"""Mental health risk prediction and scoring module."""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, Any, List
from dataclasses import dataclass, field
from src.utils.logger import setup_logger
from config.config import RISK_WEIGHTS, RECOMMENDATION_THRESHOLDS

logger = setup_logger(__name__)


@dataclass
class MentalHealthRisk:
    """Risk assessment results container."""
    overall_risk_score: float
    risk_level: str
    sleep_disorder_risk: float
    stress_risk: float
    mental_health_risk: float
    physical_health_risk: float
    contributing_factors: List[Dict[str, Any]]
    recommendations: List[str]


class MentalHealthRiskPredictor:
    """Predicts mental health risk based on multi-modal health data."""

    RISK_LEVELS = [
        (0, 2, "Low"),
        (2, 4, "Mild"),
        (4, 6, "Moderate"),
        (6, 8, "High"),
        (8, 10, "Critical")
    ]

    def __init__(self, model: Any, feature_names: List[str],
                 class_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.sleep_disorder_map = {
            cls: idx for idx, cls in enumerate(class_names)
        }

    def predict_sleep_disorder(
        self, X: pd.DataFrame
    ) -> Tuple[str, float, np.ndarray]:
        """Predict sleep disorder and probabilities.

        Args:
            X: Feature DataFrame

        Returns:
            Tuple of (predicted_class, confidence, probabilities)
        """
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        confidence = float(np.max(probabilities))

        predicted_class = prediction
        if isinstance(prediction, (np.integer, int)):
            if prediction < len(self.class_names):
                predicted_class = self.class_names[prediction]

        logger.info(f"Predicted: {predicted_class} "
                     f"(confidence: {confidence:.4f})")
        return predicted_class, confidence, probabilities

    def calculate_risk_score(
        self, features: Dict[str, float],
        sleep_disorder: str = "None"
    ) -> float:
        """Calculate overall mental health risk score (0-10).

        Args:
            features: Dictionary of patient features
            sleep_disorder: Predicted sleep disorder

        Returns:
            Risk score between 0 and 10
        """
        score = 0.0

        sleep_disorder_risk = {
            "None": 0,
            "Insomnia": 7,
            "Sleep Apnea": 8
        }.get(sleep_disorder, 0)
        score += sleep_disorder_risk * RISK_WEIGHTS["sleep_disorder"]

        stress_level = features.get("Stress Level", 5)
        stress_risk = (stress_level / 10) * 10
        score += stress_risk * RISK_WEIGHTS["stress_level"]

        depression = features.get("Depression Score", 0)
        anxiety = features.get("Anxiety Score", 0)
        panic = features.get("Panic Attack Score", 0)
        mental_health_score = (depression + anxiety + panic) / 30 * 10
        score += mental_health_score * RISK_WEIGHTS["mental_health_score"]

        physical_activity = features.get("Physical Activity Level", 30)
        activity_risk = max(0, (60 - physical_activity) / 60 * 10)
        score += activity_risk * RISK_WEIGHTS["physical_activity"]

        bmi = features.get("BMI", 25)
        bmi_risk = max(0, (bmi - 25) / 20 * 10)
        score += bmi_risk * RISK_WEIGHTS["bmi"]

        return round(min(score, 10), 2)

    def get_risk_level(self, score: float) -> Tuple[str, str]:
        """Get risk level and associated color.

        Args:
            score: Risk score (0-10)

        Returns:
            Tuple of (level_name, color_hex)
        """
        for lower, upper, level in self.RISK_LEVELS:
            if lower <= score < upper:
                colors = {"Low": "#2ECC71", "Mild": "#F1C40F",
                          "Moderate": "#E67E22", "High": "#E74C3C",
                          "Critical": "#8E44AD"}
                return level, colors.get(level, "#95A5A6")

        return "Critical", "#8E44AD"

    def get_contributing_factors(
        self, features: Dict[str, float],
        sleep_disorder: str,
        probabilities: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Identify factors contributing to mental health risk.

        Args:
            features: Patient features
            sleep_disorder: Predicted disorder
            probabilities: Class probabilities

        Returns:
            List of contributing factors with impact levels
        """
        factors = []

        if sleep_disorder != "None":
            factors.append({
                "factor": f"Sleep Disorder: {sleep_disorder}",
                "value": sleep_disorder,
                "impact": "High",
                "score_contribution": round(
                    RISK_WEIGHTS["sleep_disorder"] * 10, 2
                )
            })

        stress = features.get("Stress Level", 5)
        if stress >= 7:
            factors.append({
                "factor": "High Stress Level",
                "value": stress,
                "impact": "High",
                "score_contribution": round(stress / 10 * RISK_WEIGHTS["stress_level"] * 10, 2)
            })
        elif stress >= 5:
            factors.append({
                "factor": "Moderate Stress Level",
                "value": stress,
                "impact": "Medium",
                "score_contribution": round(stress / 10 * RISK_WEIGHTS["stress_level"] * 10, 2)
            })

        activity = features.get("Physical Activity Level", 30)
        if activity < 30:
            factors.append({
                "factor": "Low Physical Activity",
                "value": activity,
                "impact": "High",
                "score_contribution": round(
                    (60 - activity) / 60 * RISK_WEIGHTS["physical_activity"] * 10, 2
                )
            })

        sleep_duration = features.get("Sleep Duration", 7)
        if sleep_duration < 6:
            factors.append({
                "factor": "Insufficient Sleep Duration",
                "value": sleep_duration,
                "impact": "High",
                "score_contribution": 0.5
            })
        elif sleep_duration < 7:
            factors.append({
                "factor": "Suboptimal Sleep Duration",
                "value": sleep_duration,
                "impact": "Medium",
                "score_contribution": 0.25
            })

        bmi = features.get("BMI", 25)
        if bmi >= 30:
            factors.append({
                "factor": "Obese BMI",
                "value": round(bmi, 1),
                "impact": "High",
                "score_contribution": round(bmi / 40 * RISK_WEIGHTS["bmi"] * 10, 2)
            })
        elif bmi >= 25:
            factors.append({
                "factor": "Overweight BMI",
                "value": round(bmi, 1),
                "impact": "Medium",
                "score_contribution": round(bmi / 40 * RISK_WEIGHTS["bmi"] * 10, 2)
            })

        quality = features.get("Quality of Sleep", 7)
        if quality <= 4:
            factors.append({
                "factor": "Poor Sleep Quality",
                "value": quality,
                "impact": "High",
                "score_contribution": 0.5
            })
        elif quality <= 6:
            factors.append({
                "factor": "Below Average Sleep Quality",
                "value": quality,
                "impact": "Medium",
                "score_contribution": 0.25
            })

        heart_rate = features.get("Heart Rate", 70)
        if heart_rate > 80:
            factors.append({
                "factor": "Elevated Heart Rate",
                "value": heart_rate,
                "impact": "Medium",
                "score_contribution": 0.25
            })

        return sorted(factors, key=lambda x: x["score_contribution"],
                      reverse=True)

    def get_recommendations(
        self, features: Dict[str, float],
        sleep_disorder: str,
        risk_score: float
    ) -> List[str]:
        """Generate personalized health recommendations.

        Args:
            features: Patient features
            sleep_disorder: Predicted disorder
            risk_score: Overall risk score

        Returns:
            List of recommendation strings
        """
        recommendations = []

        if sleep_disorder == "Insomnia":
            recommendations.extend([
                "Practice good sleep hygiene: consistent bedtime, dark/cool room",
                "Avoid caffeine and electronics 2 hours before bed",
                "Try relaxation techniques: meditation, deep breathing",
                "Consider Cognitive Behavioral Therapy for Insomnia (CBT-I)",
                "Maintain a sleep diary to identify patterns"
            ])
        elif sleep_disorder == "Sleep Apnea":
            recommendations.extend([
                "Consult a sleep specialist for a formal sleep study",
                "Consider CPAP therapy if diagnosed with sleep apnea",
                "Sleep on your side instead of your back",
                "Maintain healthy weight to reduce apnea severity",
                "Avoid alcohol before bedtime as it worsens apnea"
            ])
        else:
            recommendations.extend([
                "Maintain your current healthy sleep patterns",
                "Aim for 7-9 hours of quality sleep per night",
                "Continue monitoring your sleep quality regularly"
            ])

        stress = features.get("Stress Level", 5)
        if stress >= 7:
            recommendations.extend([
                "Practice daily stress management: meditation, yoga, or journaling",
                "Consider speaking with a mental health professional",
                "Take regular breaks during work hours",
                "Set boundaries between work and personal time"
            ])
        elif stress >= 5:
            recommendations.extend([
                "Incorporate stress-reducing activities into your routine",
                "Try mindfulness practices for 10 minutes daily",
                "Ensure adequate leisure time and hobbies"
            ])

        activity = features.get("Physical Activity Level", 30)
        if activity < 30:
            recommendations.extend([
                "Start with 15-minute daily walks and gradually increase",
                "Aim for at least 150 minutes of moderate activity per week",
                "Try low-impact exercises: swimming, cycling, or yoga",
                "Use a step counter to track daily activity"
            ])
        elif activity < 60:
            recommendations.extend([
                "Your activity level is good. Aim to increase slightly",
                "Consider adding strength training 2 days per week",
                "Try varying your exercise routine for better engagement"
            ])

        sleep_duration = features.get("Sleep Duration", 7)
        if sleep_duration < 6:
            recommendations.extend([
                "Gradually increase sleep by 15-30 minutes per night",
                "Create a relaxing bedtime routine",
                "Avoid large meals and exercise close to bedtime"
            ])

        bmi = features.get("BMI", 25)
        if bmi >= 30:
            recommendations.extend([
                "Consult with a nutritionist for a personalized diet plan",
                "Focus on whole foods: fruits, vegetables, lean proteins",
                "Track your daily calorie intake for awareness",
                "Consider joining a weight management program"
            ])
        elif bmi >= 25:
            recommendations.extend([
                "Monitor your diet and maintain physical activity",
                "Focus on portion control and balanced nutrition",
                "Stay hydrated and limit sugary beverages"
            ])

        if risk_score >= 6:
            recommendations.extend([
                "URGENT: Please consult with a healthcare provider soon",
                "Your risk score indicates need for professional evaluation",
                "Do not ignore these indicators - early intervention helps"
            ])

        return recommendations

    def assess(
        self, X: pd.DataFrame
    ) -> Dict[str, Any]:
        """Complete mental health risk assessment.

        Args:
            X: Feature DataFrame for a single patient

        Returns:
            Complete risk assessment dictionary
        """
        sleep_disorder, confidence, probabilities = self.predict_sleep_disorder(X)

        features = {}
        for col in X.columns:
            features[col] = float(X[col].iloc[0])

        risk_score = self.calculate_risk_score(features, sleep_disorder)
        risk_level, risk_color = self.get_risk_level(risk_score)
        contributing_factors = self.get_contributing_factors(
            features, sleep_disorder, probabilities
        )
        recommendations = self.get_recommendations(
            features, sleep_disorder, risk_score
        )

        return {
            "sleep_disorder_prediction": sleep_disorder,
            "confidence": confidence,
            "probabilities": {
                str(cls): float(prob)
                for cls, prob in zip(self.class_names, probabilities)
            },
            "overall_risk_score": risk_score,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "contributing_factors": contributing_factors,
            "recommendations": recommendations
        }


def assess_mental_health_risk(
    model: Any, X: pd.DataFrame,
    feature_names: List[str],
    class_names: List[str]
) -> Dict[str, Any]:
    """Convenience function for mental health risk assessment.

    Args:
        model: Trained model
        X: Patient features
        feature_names: Feature names used by model
        class_names: Target class names

    Returns:
        Complete risk assessment
    """
    predictor = MentalHealthRiskPredictor(model, feature_names, class_names)
    return predictor.assess(X)


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    from src.data.preprocessing import DataPreprocessor
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier

    df = create_sample_dataset(300, save=False)
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess(df, fit=True)
    y_encoded, le = preprocessor.encode_target(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    assessment = assess_mental_health_risk(
        model, X_test.iloc[[0]],
        X.columns.tolist(),
        ["None", "Sleep Apnea", "Insomnia"]
    )
    print(f"Prediction: {assessment['sleep_disorder_prediction']}")
    print(f"Risk Score: {assessment['overall_risk_score']}")
    print(f"Risk Level: {assessment['risk_level']}")
    print(f"Top recommendation: {assessment['recommendations'][0]}")
