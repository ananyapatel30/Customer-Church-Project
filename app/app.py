"""ChurnIQ — Customer Churn Prediction Platform entry point."""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import (  # noqa: E402
    BASELINE_MODEL,
    COLORS,
    DATASET_SUMMARY,
    PLOTLY_CONFIG,
    APP_ICON,
    APP_TITLE,
)
from pages.prediction import render as prediction_page
from components.sidebar import (
    apply_plotly_theme,
    inject_theme,
    render_content_card,
    render_hero_banner,
    render_insight_card,
    render_insight_list,
    render_metric_card,
    render_page_header,
    render_sidebar_branding,
)

def _configure_page() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} | Customer Churn Analytics",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _render_dashboard() -> None:
    render_page_header(
        "Dashboard",
        "Real-time overview of subscriber retention and churn across your telecom portfolio.",
    )

    render_hero_banner(
        "Welcome to ChurnIQ",
        "Monitor churn risk, score individual customers, and drive retention decisions "
        "with a unified analytics workspace built for telecom operators.",
    )

    st.markdown('<p class="section-title">Key Metrics</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        render_metric_card(
            label="Total Subscribers",
            value=f"{DATASET_SUMMARY['total_customers']:,}",
            delta="Telco customer base",
            delta_type="neutral",
            accent="accent",
        )
    with col2:
        render_metric_card(
            label="Churn Rate",
            value=f"{DATASET_SUMMARY['churn_rate_pct']:.1f}%",
            delta="Above industry benchmark",
            delta_type="negative",
            accent="danger",
        )
    with col3:
        render_metric_card(
            label="Retained",
            value=f"{DATASET_SUMMARY['retained_customers']:,}",
            delta=f"{100 - DATASET_SUMMARY['churn_rate_pct']:.1f}% of base",
            delta_type="positive",
            accent="success",
        )
    with col4:
        render_metric_card(
            label="Churned",
            value=f"{DATASET_SUMMARY['churned_customers']:,}",
            delta="Requires intervention",
            delta_type="negative",
            accent="warning",
        )

    st.markdown('<p class="section-title">Portfolio Composition</p>', unsafe_allow_html=True)

    chart_col, summary_col = st.columns([3, 2], gap="large")

    with chart_col:
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[
                        DATASET_SUMMARY["retained_customers"],
                        DATASET_SUMMARY["churned_customers"],
                    ],
                    hole=0.55,
                    marker={
                        "colors": [COLORS["success"], COLORS["danger"]],
                        "line": {"color": COLORS["card"], "width": 2},
                    },
                    textinfo="label+percent",
                    textfont={"size": 13, "color": COLORS["text_primary"]},
                    hovertemplate="<b>%{label}</b><br>%{value:,} customers<br>%{percent}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            title={"text": "Subscriber Retention Split", "x": 0.0, "xanchor": "left"},
            showlegend=True,
            legend={"orientation": "h", "yanchor": "bottom", "y": -0.12, "xanchor": "center", "x": 0.5},
            height=380,
        )
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with summary_col:
        render_content_card(
            title="Executive Summary",
            body=(
                f"The portfolio contains {DATASET_SUMMARY['total_customers']:,} subscribers with "
                f"a {DATASET_SUMMARY['churn_rate_pct']:.1f}% churn rate. "
                f"{DATASET_SUMMARY['churned_customers']:,} customers have already left, "
                "representing significant revenue at risk without proactive retention."
            ),
        )
        render_insight_list(
            [
                "Month-to-month contracts drive the highest churn volume.",
                "Low-tenure subscribers are disproportionately likely to leave.",
                "Higher monthly charges correlate with elevated churn risk.",
            ]
        )


def _render_prediction() -> None:
    prediction_page()

def _render_business_insights() -> None:
    render_page_header(
        "Business Insights",
        "Data-driven retention insights derived from historical subscriber behavior.",
    )

    render_hero_banner(
        "Retention Intelligence",
        "Understand the behavioral patterns that drive churn so your team can "
        "prioritize outreach, pricing changes, and contract incentives.",
    )

    st.markdown('<p class="section-title">Key Findings</p>', unsafe_allow_html=True)

    insight_cols = st.columns(3, gap="medium")

    findings = [
        (
            "Contract Type",
            "Month-to-month contracts exhibit the highest churn rate. "
            "One-year contracts churn significantly less, and two-year contracts "
            "show the strongest retention — contract length is a leading predictor.",
            "warning",
        ),
        (
            "Customer Tenure",
            "Subscribers with lower tenure are far more likely to churn. "
            "Customers who remain beyond the early lifecycle window "
            "demonstrate materially lower exit rates.",
            "accent",
        ),
        (
            "Monthly Charges",
            "Higher monthly charges correlate with increased churn tendency. "
            "The median charge for churned customers exceeds retained subscribers, "
            "suggesting price sensitivity as a retention lever.",
            "danger",
        ),
    ]

    for col, (title, body, accent) in zip(insight_cols, findings):
        with col:
            render_insight_card(title, body, accent=accent)

    st.markdown('<p class="section-title">Churn by Contract Type</p>', unsafe_allow_html=True)

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Month-to-Month", "One Year", "Two Year"],
                y=[42, 11, 3],
                marker={
                    "color": [COLORS["danger"], COLORS["warning"], COLORS["success"]],
                    "line": {"width": 0},
                },
                text=["High", "Moderate", "Low"],
                textposition="outside",
                textfont={"color": COLORS["text_secondary"]},
                hovertemplate="<b>%{x}</b><br>Relative churn risk: %{text}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title={"text": "Relative Churn Risk by Contract Duration", "x": 0.0, "xanchor": "left"},
        xaxis_title="Contract Type",
        yaxis_title="Relative Risk Index",
        height=360,
        yaxis={"range": [0, 50]},
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def _render_model_performance() -> None:
    render_page_header(
        "Model Performance",
        "Evaluation metrics and comparison for churn classification models.",
    )

    render_hero_banner(
        "Model Evaluation Center",
        "Track classifier accuracy, recall, and precision to ensure predictions "
        "remain reliable for retention workflows and customer outreach.",
    )

    st.markdown('<p class="section-title">Baseline Model Metrics</p>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_metric_card(
            label="Model",
            value=BASELINE_MODEL["name"],
            accent="accent",
        )
    with m2:
        render_metric_card(
            label="Accuracy",
            value=f"{BASELINE_MODEL['accuracy_pct']:.2f}%",
            delta="Overall classification",
            delta_type="positive",
            accent="success",
        )
    with m3:
        render_metric_card(
            label="Churn Recall",
            value=f"{BASELINE_MODEL['churn_recall_pct']:.0f}%",
            delta="Churn class detection",
            delta_type="neutral",
            accent="warning",
        )
    with m4:
        render_metric_card(
            label="Dataset Split",
            value="80 / 20",
            delta="Train / test",
            delta_type="neutral",
        )

    st.markdown('<p class="section-title">Model Comparison</p>', unsafe_allow_html=True)

    comparison_col, notes_col = st.columns([3, 2], gap="large")

    with comparison_col:
        models = ["Logistic Regression", "Random Forest", "XGBoost"]
        accuracy = [78.7, 76.5, 77.2]
        recall = [52.0, 44.0, 48.0]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Accuracy (%)",
                x=models,
                y=accuracy,
                marker_color=COLORS["accent"],
                text=[f"{v}%" for v in accuracy],
                textposition="outside",
                textfont={"color": COLORS["text_secondary"]},
            )
        )
        fig.add_trace(
            go.Bar(
                name="Churn Recall (%)",
                x=models,
                y=recall,
                marker_color=COLORS["accent_light"],
                text=[f"{v}%" for v in recall],
                textposition="outside",
                textfont={"color": COLORS["text_secondary"]},
            )
        )
        fig.update_layout(
            title={"text": "Accuracy vs. Churn Recall by Model", "x": 0.0, "xanchor": "left"},
            barmode="group",
            height=400,
            yaxis={"range": [0, 95], "title": "Score (%)"},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        )
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    with notes_col:
        render_content_card(
            title="Model Selection Rationale",
            body=(
                "Logistic Regression was selected as the production baseline because it "
                "delivers the best balance of overall accuracy and churn recall on the "
                "current Telco dataset, while remaining interpretable for business stakeholders."
            ),
        )
        render_insight_list(
            [
                "Random Forest and XGBoost were evaluated as alternative classifiers.",
                "Churn recall remains the primary optimization target for retention use cases.",
                "SMOTE resampling was tested to address class imbalance in training data.",
            ]
        )


def main() -> None:
    _configure_page()
    inject_theme()
    render_sidebar_branding()

    pages = [
        st.Page(_render_dashboard, title="Dashboard", icon="📊", default=True),
        st.Page(_render_prediction, title="Customer Prediction", icon="🎯"),
        st.Page(_render_business_insights, title="Business Insights", icon="💡"),
        st.Page(_render_model_performance, title="Model Performance", icon="📈"),
    ]

    navigation = st.navigation(pages, position="sidebar")
    navigation.run()


if __name__ == "__main__":
    main()
