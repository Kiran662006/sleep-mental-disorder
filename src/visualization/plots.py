"""Comprehensive visualization module for EDA and model analysis."""

import io
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["figure.dpi"] = 100
sns.set_style("whitegrid")


class DataVisualizer:
    """Professional data visualization and EDA module."""

    COLOR_PALETTE = px.colors.qualitative.Set2
    TARGET_COLORS = {"None": "#2ECC71", "Sleep Apnea": "#E74C3C",
                     "Insomnia": "#F39C12"}

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("reports/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save_plotly(
        self, fig: go.Figure, name: str, format: str = "html"
    ) -> str:
        """Save plotly figure and return path."""
        if format == "html":
            path = self.output_dir / f"{name}.html"
            fig.write_html(str(path))
        else:
            path = self.output_dir / f"{name}.png"
            fig.write_image(str(path))
        return str(path)

    def _save_matplotlib(self, name: str, dpi: int = 100) -> str:
        """Save matplotlib figure and return path."""
        path = self.output_dir / f"{name}.png"
        plt.savefig(str(path), dpi=dpi, bbox_inches="tight")
        plt.close()
        return str(path)

    def plot_target_distribution(
        self, df: pd.DataFrame, target_col: str = "Sleep Disorder"
    ) -> go.Figure:
        """Plot target variable distribution."""
        counts = df[target_col].value_counts()
        percentages = df[target_col].value_counts(normalize=True) * 100

        colors = [self.TARGET_COLORS.get(c, "#3498DB") for c in counts.index]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Distribution", "Percentage"],
            specs=[[{"type": "bar"}, {"type": "pie"}]]
        )

        fig.add_trace(
            go.Bar(x=counts.index, y=counts.values,
                   marker_color=colors,
                   text=counts.values, textposition="auto"),
            row=1, col=1
        )

        fig.add_trace(
            go.Pie(labels=percentages.index, values=percentages.values,
                   marker_colors=colors, hole=0.4,
                   textinfo="label+percent"),
            row=1, col=2
        )

        fig.update_layout(
            title_text=f"Target Variable Distribution: {target_col}",
            showlegend=False, height=400,
            template="plotly_white"
        )

        logger.info(f"Target distribution plotted: {dict(counts)}")
        self._save_plotly(fig, "target_distribution")
        return fig

    def plot_correlation_matrix(
        self, df: pd.DataFrame, title: str = "Feature Correlation Matrix"
    ) -> go.Figure:
        """Plot correlation heatmap of numerical features."""
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            logger.warning("Not enough numeric columns for correlation matrix")
            return go.Figure()

        corr = numeric_df.corr()

        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu_r",
            zmin=-1, zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 9},
            hoverongaps=False
        ))

        fig.update_layout(
            title=title, height=700, width=800,
            template="plotly_white",
            xaxis_tickangle=45
        )

        self._save_plotly(fig, "correlation_matrix")
        return fig

    def plot_feature_distributions(
        self, df: pd.DataFrame, features: Optional[List[str]] = None,
        target_col: Optional[str] = None
    ) -> go.Figure:
        """Plot distribution of features with optional target grouping."""
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns[:6].tolist()

        n_cols = 3
        n_rows = (len(features) + n_cols - 1) // n_cols

        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=features,
            specs=[[{"type": "histogram"}] * n_cols] * n_rows
        )

        for idx, feature in enumerate(features):
            row = idx // n_cols + 1
            col = idx % n_cols + 1

            if target_col and target_col in df.columns:
                for target_val in df[target_col].unique():
                    subset = df[df[target_col] == target_val]
                    color = self.TARGET_COLORS.get(target_val, "#3498DB")
                    fig.add_trace(
                        go.Histogram(
                            x=subset[feature],
                            name=str(target_val),
                            marker_color=color,
                            opacity=0.7,
                            legendgroup=str(target_val)
                        ),
                        row=row, col=col
                    )
            else:
                fig.add_trace(
                    go.Histogram(x=df[feature], marker_color="#3498DB"),
                    row=row, col=col
                )

        fig.update_layout(
            title="Feature Distributions",
            height=250 * n_rows, showlegend=True,
            template="plotly_white",
            barmode="overlay"
        )

        self._save_plotly(fig, "feature_distributions")
        return fig

    def plot_box_plots(
        self, df: pd.DataFrame, target_col: str = "Sleep Disorder",
        features: Optional[List[str]] = None
    ) -> go.Figure:
        """Create box plots comparing features across target classes."""
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns[:6].tolist()

        n_cols = 3
        n_rows = (len(features) + n_cols - 1) // n_cols

        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=features,
            specs=[[{"type": "box"}] * n_cols] * n_rows
        )

        for idx, feature in enumerate(features):
            row = idx // n_cols + 1
            col = idx % n_cols + 1

            for target_val in df[target_col].unique():
                subset = df[df[target_col] == target_val]
                color = self.TARGET_COLORS.get(target_val, "#3498DB")
                fig.add_trace(
                    go.Box(
                        y=subset[feature],
                        name=str(target_val),
                        marker_color=color,
                        legendgroup=str(target_val),
                        showlegend=(idx == 0)
                    ),
                    row=row, col=col
                )

        fig.update_layout(
            title=f"Feature Analysis by {target_col}",
            height=250 * n_rows,
            template="plotly_white"
        )

        self._save_plotly(fig, "box_plots_by_target")
        return fig

    def plot_pairplot(
        self, df: pd.DataFrame, target_col: str = "Sleep Disorder",
        max_features: int = 5
    ) -> go.Figure:
        """Create a pairplot-style matrix of scatter plots."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:max_features].tolist()

        n = len(numeric_cols)
        fig = make_subplots(
            rows=n, cols=n,
            subplot_titles=[f"{col}" for col in numeric_cols],
            horizontal_spacing=0.05, vertical_spacing=0.05
        )

        for i in range(n):
            for j in range(n):
                if i == j:
                    for target_val in df[target_col].unique():
                        subset = df[df[target_col] == target_val]
                        fig.add_trace(
                            go.Histogram(
                                x=subset[numeric_cols[i]],
                                name=str(target_val),
                                marker_color=self.TARGET_COLORS.get(target_val, "#3498DB"),
                                opacity=0.6,
                                showlegend=(i == 0 and j == 0)
                            ),
                            row=i + 1, col=j + 1
                        )
                else:
                    for target_val in df[target_col].unique():
                        subset = df[df[target_col] == target_val]
                        fig.add_trace(
                            go.Scatter(
                                x=subset[numeric_cols[j]],
                                y=subset[numeric_cols[i]],
                                mode="markers",
                                marker=dict(
                                    color=self.TARGET_COLORS.get(target_val, "#3498DB"),
                                    size=5, opacity=0.6
                                ),
                                name=str(target_val),
                                showlegend=False
                            ),
                            row=i + 1, col=j + 1
                        )

        fig.update_layout(
            title="Feature Pairplot",
            height=250 * n, width=250 * n,
            template="plotly_white",
            showlegend=True
        )

        self._save_plotly(fig, "pairplot")
        return fig

    def plot_roc_curves(
        self, models_results: Dict[str, Dict],
        figsize: Tuple = (10, 8)
    ) -> go.Figure:
        """Plot ROC curves for multiple models."""
        fig = go.Figure()

        colors = px.colors.qualitative.Plotly
        for idx, (model_name, results) in enumerate(models_results.items()):
            if "fpr" in results and "tpr" in results:
                fig.add_trace(go.Scatter(
                    x=results["fpr"], y=results["tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC={results.get('roc_auc', 0):.3f})",
                    line=dict(color=colors[idx % len(colors)], width=2)
                ))

        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(color="gray", dash="dash", width=1)
        ))

        fig.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_white",
            height=600, width=800,
            legend=dict(x=0.6, y=0.1)
        )

        self._save_plotly(fig, "roc_curves")
        return fig

    def plot_confusion_matrix(
        self, cm: np.ndarray, class_names: List[str],
        model_name: str = "Model"
    ) -> go.Figure:
        """Plot confusion matrix heatmap."""
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "black"},
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
        ))

        fig.update_layout(
            title=f"Confusion Matrix - {model_name}",
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            height=500, width=500,
            template="plotly_white"
        )

        self._save_plotly(fig, f"confusion_matrix_{model_name.lower().replace(' ', '_')}")
        return fig

    def plot_model_comparison(
        self, results_df: pd.DataFrame,
        metrics: Optional[List[str]] = None
    ) -> go.Figure:
        """Compare model performance metrics in a bar chart."""
        if metrics is None:
            metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

        fig = go.Figure()

        colors = px.colors.qualitative.Set2
        for i, metric in enumerate(metrics):
            if metric in results_df.columns:
                fig.add_trace(go.Bar(
                    name=metric,
                    x=results_df["Model"],
                    y=results_df[metric],
                    marker_color=colors[i % len(colors)],
                    text=results_df[metric].round(3),
                    textposition="auto"
                ))

        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Model",
            yaxis_title="Score",
            barmode="group",
            template="plotly_white",
            height=500,
            yaxis_range=[0, 1]
        )

        self._save_plotly(fig, "model_comparison")
        return fig

    def plot_feature_importance(
        self, feature_names: List[str], importance_values: np.ndarray,
        title: str = "Feature Importance",
        top_n: int = 15
    ) -> go.Figure:
        """Plot feature importance as horizontal bar chart."""
        indices = np.argsort(importance_values)[-top_n:]

        fig = go.Figure(go.Bar(
            x=importance_values[indices],
            y=[feature_names[i] for i in indices],
            orientation="h",
            marker=dict(
                color=importance_values[indices],
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Importance")
            )
        ))

        fig.update_layout(
            title=title,
            xaxis_title="Importance",
            yaxis_title="Feature",
            template="plotly_white",
            height=400 + top_n * 10,
            margin=dict(l=200)
        )

        self._save_plotly(fig, "feature_importance")
        return fig

    def plot_shap_summary(
        self, shap_values: np.ndarray, feature_names: List[str],
        max_display: int = 15
    ) -> go.Figure:
        """Create a SHAP summary plot using Plotly."""
        vals = np.abs(shap_values).mean(0)
        feature_importance = pd.DataFrame(
            list(zip(feature_names, vals)),
            columns=["feature", "importance"]
        ).sort_values("importance", ascending=False)

        top_features = feature_importance.head(max_display)

        fig = go.Figure(go.Bar(
            x=top_features["importance"],
            y=top_features["feature"],
            orientation="h",
            marker_color=top_features["importance"],
            marker_colorscale="Viridis",
            text=top_features["importance"].round(4),
            textposition="outside"
        ))

        fig.update_layout(
            title="SHAP Feature Importance (Mean |SHAP Value|)",
            xaxis_title="Mean |SHAP Value|",
            yaxis_title="Feature",
            template="plotly_white",
            height=400 + max_display * 10,
            margin=dict(l=200)
        )

        self._save_plotly(fig, "shap_summary")
        return fig

    def generate_eda_report(
        self, df: pd.DataFrame,
        target_col: str = "Sleep Disorder"
    ) -> Dict[str, Any]:
        """Generate a comprehensive EDA report."""
        logger.info("Generating comprehensive EDA report")

        report = {
            "shape": df.shape,
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentages": (df.isnull().sum() / len(df) * 100).to_dict(),
            "numeric_summary": df.describe().to_dict(),
            "categorical_summary": {},
            "target_distribution": {},
            "correlations": {}
        }

        for col in df.select_dtypes(include=["object", "category"]).columns:
            report["categorical_summary"][col] = df[col].value_counts().to_dict()

        if target_col in df.columns:
            report["target_distribution"] = df[target_col].value_counts().to_dict()
            report["target_percentages"] = (
                df[target_col].value_counts(normalize=True) * 100
            ).to_dict()

        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] > 1:
            corr = numeric_df.corr()
            report["correlations"] = corr.to_dict()

        logger.info(f"EDA report generated: {df.shape[0]} rows, "
                     f"{df.shape[1]} columns")
        return report

    def create_dashboard_figures(
        self, df: pd.DataFrame,
        target_col: str = "Sleep Disorder"
    ) -> Dict[str, go.Figure]:
        """Create all key figures for the Streamlit dashboard."""
        figures = {}
        figures["target_dist"] = self.plot_target_distribution(df, target_col)
        figures["correlation"] = self.plot_correlation_matrix(df)

        numeric_cols = df.select_dtypes(include=[np.number]).columns[:4].tolist()
        if len(numeric_cols) > 0:
            figures["distributions"] = self.plot_feature_distributions(
                df, numeric_cols, target_col
            )
            figures["boxplots"] = self.plot_box_plots(
                df, target_col, numeric_cols
            )

        return figures


def create_eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a summary DataFrame with data quality info."""
    summary = pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.values,
        "Non-Null Count": df.count().values,
        "Null Count": df.isnull().sum().values,
        "Null %": (df.isnull().sum() / len(df) * 100).round(2).values,
        "Unique Values": [df[c].nunique() for c in df.columns],
        "Sample Values": [df[c].dropna().unique()[:3].tolist() for c in df.columns]
    })
    return summary


if __name__ == "__main__":
    from src.data.collector import create_sample_dataset
    df = create_sample_dataset(200, save=False)
    viz = DataVisualizer()
    figs = viz.create_dashboard_figures(df)
    report = viz.generate_eda_report(df)
    print(f"Generated {len(figs)} figures")
    print(f"EDA report columns: {list(report.keys())}")
