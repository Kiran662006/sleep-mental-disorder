"""PDF report generation module for exporting predictions and analyses."""

import io
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ReportGenerator:
    """Generates formatted PDF reports for patient assessments."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html_report(
        self,
        patient_info: Dict[str, Any],
        prediction_result: Dict[str, Any],
        recommendations: List[str],
        shap_explanations: Optional[Dict] = None,
        include_details: bool = True
    ) -> str:
        """Generate an HTML report string.

        Args:
            patient_info: Patient demographic and health info
            prediction_result: Model prediction results
            recommendations: List of recommendations
            shap_explanations: SHAP explanation data (optional)
            include_details: Whether to include detailed analysis

        Returns:
            HTML string of the report
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        risk_level = prediction_result.get("risk_level", "Unknown")
        risk_color = prediction_result.get("risk_color", "#95A5A6")
        risk_score = prediction_result.get("overall_risk_score", 0)
        disorder = prediction_result.get("sleep_disorder_prediction", "Unknown")
        confidence = prediction_result.get("confidence", 0)

        factors_html = ""
        for factor in prediction_result.get("contributing_factors", []):
            impact_color = {"High": "#E74C3C", "Medium": "#F39C12",
                           "Low": "#2ECC71"}.get(factor.get("impact", "Low"), "#95A5A6")
            factors_html += f"""
            <tr>
                <td>{factor.get('factor', '')}</td>
                <td>{factor.get('value', '')}</td>
                <td><span style="color:{impact_color};">●</span> {factor.get('impact', '')}</td>
                <td>{factor.get('score_contribution', 0)}</td>
            </tr>"""

        recs_html = ""
        for i, rec in enumerate(recommendations[:8], 1):
            recs_html += f"<li>{rec}</li>"

        probabilities_html = ""
        if "probabilities" in prediction_result:
            for cls, prob in prediction_result["probabilities"].items():
                bar_width = prob * 100
                probabilities_html += f"""
                <div style="margin: 5px 0;">
                    <span style="font-size: 13px;">{cls}: {prob:.1%}</span>
                    <div style="background:#ecf0f1; border-radius: 5px; height: 20px; width: 100%;">
                        <div style="background: #3498DB; width: {bar_width}%; height: 20px;
                             border-radius: 5px; text-align: center; color: white;
                             font-size: 11px; line-height: 20px;">
                            {prob:.1%}
                        </div>
                    </div>
                </div>"""

        shap_html = ""
        if shap_explanations and include_details:
            importance = shap_explanations.get("global_importance", pd.DataFrame())
            if not importance.empty:
                shap_html = "<h3>Feature Importance (SHAP)</h3><table border='1' style='border-collapse:collapse; width:100%;'>"
                shap_html += "<tr><th>Feature</th><th>Mean |SHAP Value|</th></tr>"
                for _, row in importance.head(10).iterrows():
                    shap_html += f"<tr><td>{row['Feature']}</td><td>{row['Mean |SHAP Value|']:.4f}</td></tr>"
                shap_html += "</table>"

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Sleep & Mental Health Assessment Report</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; color: #2C3E50; }}
                .header {{ text-align: center; border-bottom: 3px solid #3498DB; padding-bottom: 20px; margin-bottom: 30px; }}
                .header h1 {{ color: #2C3E50; margin-bottom: 5px; }}
                .header p {{ color: #7F8C8D; }}
                .risk-badge {{ display: inline-block; padding: 8px 20px; border-radius: 20px;
                              color: white; font-weight: bold; font-size: 16px; }}
                .section {{ margin: 25px 0; padding: 20px; background: #F8F9FA; border-radius: 10px; }}
                .section h2 {{ color: #2C3E50; border-bottom: 2px solid #3498DB; padding-bottom: 10px; }}
                table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
                th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background: #3498DB; color: white; }}
                tr:hover {{ background: #f1f1f1; }}
                .recommendations {{ list-style-type: none; padding: 0; }}
                .recommendations li {{ padding: 8px; margin: 5px 0; background: #fff;
                                      border-left: 4px solid #2ECC71; border-radius: 4px; }}
                .footer {{ text-align: center; margin-top: 40px; padding-top: 20px;
                           border-top: 1px solid #ddd; color: #95A5A6; font-size: 12px; }}
                @media print {{ .no-print {{ display: none; }} }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🛌 Sleep & Mental Health Assessment Report</h1>
                <p>Generated: {now}</p>
                <p>Confidential Patient Report</p>
            </div>

            <div style="text-align:center; margin: 20px 0;">
                <span class="risk-badge" style="background:{risk_color};">
                    Risk Score: {risk_score}/10 - {risk_level}
                </span>
            </div>

            <div class="section">
                <h2>📋 Patient Information</h2>
                <table>
                    <tr><td><b>Name:</b></td><td>{patient_info.get('Patient Name', 'N/A')}</td></tr>
                    <tr><td><b>Age:</b></td><td>{patient_info.get('Age', 'N/A')}</td></tr>
                    <tr><td><b>Gender:</b></td><td>{patient_info.get('Gender', 'N/A')}</td></tr>
                    <tr><td><b>Occupation:</b></td><td>{patient_info.get('Occupation', 'N/A')}</td></tr>
                    <tr><td><b>BMI Category:</b></td><td>{patient_info.get('BMI Category', 'N/A')}</td></tr>
                </table>
            </div>

            <div class="section">
                <h2>🎯 Prediction Results</h2>
                <table>
                    <tr><td><b>Predicted Sleep Disorder:</b></td>
                        <td><span style="font-weight:bold; font-size:18px;">{disorder}</span></td></tr>
                    <tr><td><b>Confidence:</b></td><td>{confidence:.1%}</td></tr>
                    <tr><td><b>Risk Score:</b></td><td>{risk_score}/10</td></tr>
                    <tr><td><b>Risk Level:</b></td><td>{risk_level}</td></tr>
                </table>
                <h3>Class Probabilities</h3>
                {probabilities_html}
            </div>

            <div class="section">
                <h2>🔍 Key Health Metrics</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th><th>Status</th></tr>
                    <tr><td>Sleep Duration</td><td>{patient_info.get('Sleep Duration', 'N/A')} hrs</td>
                        <td>{'⚠️ Below Optimal' if (patient_info.get('Sleep Duration', 7) or 7) < 6 else '✅ Normal'}</td></tr>
                    <tr><td>Sleep Quality</td><td>{patient_info.get('Quality of Sleep', 'N/A')}/10</td>
                        <td>{'⚠️ Poor' if (patient_info.get('Quality of Sleep', 7) or 7) <= 5 else '✅ Good'}</td></tr>
                    <tr><td>Stress Level</td><td>{patient_info.get('Stress Level', 'N/A')}/10</td>
                        <td>{'⚠️ High' if (patient_info.get('Stress Level', 5) or 5) >= 7 else '✅ Normal'}</td></tr>
                    <tr><td>Physical Activity</td><td>{patient_info.get('Physical Activity Level', 'N/A')} min/day</td>
                        <td>{'⚠️ Low' if (patient_info.get('Physical Activity Level', 30) or 30) < 30 else '✅ Adequate'}</td></tr>
                    <tr><td>Heart Rate</td><td>{patient_info.get('Heart Rate', 'N/A')} bpm</td>
                        <td>{'⚠️ Elevated' if (patient_info.get('Heart Rate', 70) or 70) > 80 else '✅ Normal'}</td></tr>
                </table>
            </div>

            <div class="section">
                <h2>📊 Contributing Factors</h2>
                <table>
                    <tr><th>Factor</th><th>Value</th><th>Impact</th><th>Score Contribution</th></tr>
                    {factors_html}
                </table>
            </div>

            <div class="section">
                <h2>💡 Personalized Recommendations</h2>
                <ol class="recommendations">
                    {recs_html}
                </ol>
            </div>

            {shap_html}

            <div class="footer">
                <p>This report is generated by Explainable AI-Based Sleep & Mental Health Prediction System</p>
                <p>Report ID: {now.replace(" ", "_").replace(":", "-")} | Not a substitute for professional medical advice</p>
            </div>
        </body>
        </html>
        """

        return html

    def save_html_report(
        self, html_content: str,
        filename: Optional[str] = None
    ) -> Path:
        """Save HTML report to file.

        Args:
            html_content: HTML string
            filename: Output filename

        Returns:
            Path to saved report
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"assessment_report_{timestamp}.html"

        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"Report saved: {filepath}")
        return filepath

    def generate_patient_summary(
        self, prediction_result: Dict[str, Any]
    ) -> str:
        """Generate a plain-text summary for quick viewing.

        Args:
            prediction_result: Complete prediction results

        Returns:
            Formatted text summary
        """
        lines = [
            "=" * 60,
            "SLEEP & MENTAL HEALTH ASSESSMENT SUMMARY",
            "=" * 60,
            f"Predicted Sleep Disorder: {prediction_result.get('sleep_disorder_prediction', 'N/A')}",
            f"Confidence: {prediction_result.get('confidence', 0):.1%}",
            f"Risk Score: {prediction_result.get('overall_risk_score', 0)}/10",
            f"Risk Level: {prediction_result.get('risk_level', 'N/A')}",
            "-" * 60,
            "Contributing Factors:"
        ]

        for factor in prediction_result.get("contributing_factors", [])[:5]:
            lines.append(
                f"  - {factor.get('factor', '')} "
                f"[Impact: {factor.get('impact', '')}]"
            )

        lines.append("-" * 60)
        lines.append("Top Recommendations:")

        for rec in prediction_result.get("recommendations", [])[:5]:
            lines.append(f"  {rec}")

        lines.append("=" * 60)
        return "\n".join(lines)


def generate_and_save_report(
    patient_info: Dict[str, Any],
    prediction_result: Dict[str, Any],
    recommendations: List[str],
    output_dir: Optional[Path] = None
) -> Path:
    """Convenience function to generate and save a report.

    Args:
        patient_info: Patient information dictionary
        prediction_result: Prediction results
        recommendations: List of recommendations
        output_dir: Output directory

    Returns:
        Path to saved report
    """
    generator = ReportGenerator(output_dir)
    html = generator.generate_html_report(
        patient_info, prediction_result, recommendations
    )
    return generator.save_html_report(html)


if __name__ == "__main__":
    sample_prediction = {
        "sleep_disorder_prediction": "Insomnia",
        "confidence": 0.87,
        "probabilities": {"None": 0.08, "Sleep Apnea": 0.05, "Insomnia": 0.87},
        "overall_risk_score": 6.5,
        "risk_level": "High",
        "risk_color": "#E74C3C",
        "contributing_factors": [
            {"factor": "High Stress Level", "value": 8, "impact": "High",
             "score_contribution": 1.5},
            {"factor": "Insufficient Sleep Duration", "value": 5.5,
             "impact": "High", "score_contribution": 1.2}
        ],
        "recommendations": [
            "Practice good sleep hygiene",
            "Reduce stress with meditation",
            "Consult a sleep specialist"
        ]
    }

    patient_info = {
        "Patient Name": "John Doe",
        "Age": 35, "Gender": "Male",
        "Occupation": "Engineer",
        "BMI Category": "Overweight",
        "Sleep Duration": 5.5,
        "Quality of Sleep": 4,
        "Stress Level": 8,
        "Physical Activity Level": 20,
        "Heart Rate": 82
    }

    path = generate_and_save_report(
        patient_info, sample_prediction,
        sample_prediction["recommendations"]
    )
    print(f"Report saved: {path}")
