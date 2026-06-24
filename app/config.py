"""Application configuration for the Customer Churn Prediction platform."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
THEME_CSS_PATH = APP_ROOT / "styles" / "theme.css"

# ---------------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------------

APP_TITLE = "ChurnIQ"
APP_TAGLINE = "Telecom Customer Intelligence Platform"
APP_DESCRIPTION = (
    "Predict customer churn, monitor retention KPIs, and uncover actionable "
    "insights across your subscriber base."
)
APP_VERSION = "1.0.0"
APP_ICON = "📡"

# ---------------------------------------------------------------------------
# Theme palette — dark SaaS / fintech analytics
# ---------------------------------------------------------------------------

COLORS = {
    "background": "#0E1117",
    "background_secondary": "#161B22",
    "card": "#1E2130",
    "card_border": "#2D3348",
    "card_hover": "#252A3A",
    "accent": "#6366F1",
    "accent_light": "#818CF8",
    "accent_muted": "rgba(99, 102, 241, 0.15)",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "success": "#22C55E",
    "success_muted": "rgba(34, 197, 94, 0.15)",
    "warning": "#F59E0B",
    "warning_muted": "rgba(245, 158, 11, 0.15)",
    "danger": "#EF4444",
    "danger_muted": "rgba(239, 68, 68, 0.15)",
    "sidebar": "#0B0D12",
    "sidebar_border": "#1E2130",
}

# ---------------------------------------------------------------------------
# Plotly dark theme (matches app palette)
# ---------------------------------------------------------------------------

PLOTLY_LAYOUT = {
    "paper_bgcolor": COLORS["background"],
    "plot_bgcolor": COLORS["card"],
    "font": {
        "family": "Inter, system-ui, -apple-system, sans-serif",
        "color": COLORS["text_primary"],
        "size": 13,
    },
    "colorway": [
        COLORS["accent"],
        COLORS["accent_light"],
        COLORS["success"],
        COLORS["warning"],
        COLORS["danger"],
        "#A78BFA",
        "#38BDF8",
    ],
    "margin": {"l": 48, "r": 24, "t": 48, "b": 48},
    "xaxis": {
        "gridcolor": COLORS["card_border"],
        "linecolor": COLORS["card_border"],
        "tickcolor": COLORS["text_muted"],
        "title_font_color": COLORS["text_secondary"],
    },
    "yaxis": {
        "gridcolor": COLORS["card_border"],
        "linecolor": COLORS["card_border"],
        "tickcolor": COLORS["text_muted"],
        "title_font_color": COLORS["text_secondary"],
    },
    "legend": {
        "bgcolor": "rgba(0,0,0,0)",
        "bordercolor": COLORS["card_border"],
        "font_color": COLORS["text_secondary"],
    },
    "title": {
        "font_color": COLORS["text_primary"],
        "font_size": 16,
    },
}

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
}

# ---------------------------------------------------------------------------
# Dataset summary (Telco churn baseline metrics)
# ---------------------------------------------------------------------------

DATASET_SUMMARY = {
    "total_customers": 7043,
    "retained_customers": 5174,
    "churned_customers": 1869,
    "churn_rate_pct": 26.5,
}

# ---------------------------------------------------------------------------
# Baseline model metrics (Logistic Regression)
# ---------------------------------------------------------------------------

BASELINE_MODEL = {
    "name": "Logistic Regression",
    "accuracy_pct": 78.75,
    "churn_recall_pct": 52.0,
}
