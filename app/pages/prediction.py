"""
ChurnIQ — Customer Prediction Page
====================================
Premium, dark-themed SaaS prediction module for the ChurnIQ platform.

Lives at:
    app/pages/prediction.py
and is wired into the existing ChurnIQ dashboard/navigation. Import `render()`
from your router and call it directly.

Expected artifacts (relative to this file, or pass custom paths):
    models/churn_model.pkl
    models/feature_columns.json
    models/model_metrics.json   (optional — used only for the report footer)

Design notes
------------
This pass is a UI-ONLY redesign. The model loading, feature encoding, risk
calculation, and recommendation engine are byte-for-byte the same logic as
before — only the visual layer changed:
- The long single-column form is now three distinct glass cards (Customer
  Profile, Service Configuration, Billing Information), still submitted as
  one form so `build_raw_feature_dict()` receives the exact same field names.
- Results render as an executive dashboard: a radial risk-score ring (replaces
  the old Plotly gauge — pure presentation, no scoring logic involved), a KPI
  tile row, driver/recommendation panels, and a gradient-bordered executive
  summary panel.
- Inter + JetBrains Mono are loaded for a data-platform feel (Stripe/Datadog/
  Power BI register): Inter for UI text, JetBrains Mono for every numeric
  metric, so figures read like instrument readings rather than prose.

Encoding pattern (unchanged)
-----------------------------
The model is trained on a one-hot / dummy-encoded feature matrix matching the
standard Telco Customer Churn schema. This page builds a raw feature dict from
the form, one-hot encodes it the same way, then reindexes against the saved
`feature_columns.json` list — filling any column the model expects but the
encoding didn't produce with 0. If your training-time encoding used a
different category-naming convention, see the `ENCODING ADAPTER` section.
"""

import json
import joblib 
from pathlib import Path

import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────
# PATHS — adjust if your repo layout differs
# ──────────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "churn_model.pkl"
FEATURE_COLUMNS_PATH = ROOT_DIR / "models" / "feature_columns.json"
METRICS_PATH = ROOT_DIR / "models" / "model_metrics.json"


# ──────────────────────────────────────────────────────────────────────────
# THEME TOKENS
# ──────────────────────────────────────────────────────────────────────────
COLORS = {
    "bg": "#0B0E14",
    "surface": "#11151F",
    "surface_alt": "#161B27",
    "border": "rgba(255,255,255,0.08)",
    "border_strong": "rgba(255,255,255,0.14)",
    "text": "#E7EAF0",
    "text_dim": "#8B93A7",
    "accent": "#6C5CE7",
    "accent_2": "#00D4B5",
    "danger": "#FF5470",
    "warning": "#FFB020",
    "success": "#00D4B5",
}


def inject_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 12% -8%, rgba(108,92,231,0.20), transparent 42%),
                radial-gradient(circle at 88% 8%, rgba(0,212,181,0.10), transparent 38%),
                radial-gradient(circle at 50% 115%, rgba(108,92,231,0.10), transparent 40%),
                {COLORS['bg']};
        }}

        .ciq-mono {{
            font-family: 'JetBrains Mono', 'SFMono-Regular', monospace;
        }}

        /* ── Top utility bar ─────────────────────────────────────── */
        .ciq-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 14px;
            margin-bottom: 6px;
        }}
        .ciq-breadcrumb {{
            font-size: 12.5px;
            font-weight: 600;
            color: {COLORS['text_dim']};
            letter-spacing: 0.02em;
        }}
        .ciq-breadcrumb b {{ color: {COLORS['text']}; font-weight: 700; }}
        .ciq-breadcrumb .sep {{ margin: 0 6px; opacity: 0.4; }}

        .ciq-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 14px;
            border-radius: 100px;
            font-size: 12px;
            font-weight: 600;
            color: {COLORS['text_dim']};
            background: rgba(255,255,255,0.03);
            border: 1px solid {COLORS['border']};
        }}
        .ciq-status-pill .ciq-pulse-dot {{
            width: 7px; height: 7px; border-radius: 50%;
            background: {COLORS['success']};
            box-shadow: 0 0 0 0 rgba(0,212,181,0.6);
            animation: ciqPulse 2s infinite;
        }}
        @keyframes ciqPulse {{
            0%   {{ box-shadow: 0 0 0 0 rgba(0,212,181,0.55); }}
            70%  {{ box-shadow: 0 0 0 7px rgba(0,212,181,0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(0,212,181,0); }}
        }}

        /* ── Page header ─────────────────────────────────────────── */
        .ciq-page-title {{
            font-size: 30px;
            font-weight: 800;
            letter-spacing: -0.01em;
            margin-bottom: 2px;
            background: linear-gradient(100deg, {COLORS['text']} 35%, {COLORS['accent_2']} 95%);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            display: inline-block;
        }}
        .ciq-page-subtitle {{
            font-size: 14.5px;
            color: {COLORS['text_dim']};
            margin-bottom: 26px;
        }}

        /* ── Glass cards (shared) ─────────────────────────────────── */
        .ciq-card, .ciq-card-tight {{
            position: relative;
            background: linear-gradient(155deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
            border: 1px solid {COLORS['border']};
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            box-shadow: 0 8px 32px rgba(0,0,0,0.35);
            transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
        }}
        .ciq-card {{
            border-radius: 18px;
            padding: 26px 28px;
            margin-bottom: 22px;
        }}
        .ciq-card-tight {{
            border-radius: 16px;
            padding: 20px 22px;
        }}
        .ciq-card:hover, .ciq-card-tight:hover {{
            border-color: {COLORS['border_strong']};
            box-shadow: 0 10px 38px rgba(0,0,0,0.45);
        }}

        .ciq-card-header {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 20px;
        }}
        .ciq-card-icon {{
            width: 36px; height: 36px; min-width: 36px;
            border-radius: 10px;
            display: flex; align-items: center; justify-content: center;
            font-size: 16px;
            background: linear-gradient(135deg, rgba(108,92,231,0.22), rgba(0,212,181,0.14));
            border: 1px solid rgba(255,255,255,0.08);
        }}
        .ciq-card-header-text {{ line-height: 1.25; }}
        .ciq-card-title {{
            font-size: 15px;
            font-weight: 700;
            color: {COLORS['text']};
        }}
        .ciq-card-caption {{
            font-size: 12px;
            color: {COLORS['text_dim']};
        }}

        .ciq-section-title {{
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {COLORS['text_dim']};
            margin-bottom: 18px;
        }}

        /* ── Risk / badges ────────────────────────────────────────── */
        .ciq-badge {{
            display: inline-flex; align-items: center; gap: 8px;
            padding: 7px 16px; border-radius: 100px;
            font-size: 13.5px; font-weight: 700; letter-spacing: 0.02em;
        }}
        .ciq-badge-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
        .badge-low {{ background: rgba(0,212,181,0.12); color: {COLORS['success']}; border: 1px solid rgba(0,212,181,0.3); }}
        .badge-medium {{ background: rgba(255,176,32,0.12); color: {COLORS['warning']}; border: 1px solid rgba(255,176,32,0.3); }}
        .badge-high {{ background: rgba(255,84,112,0.12); color: {COLORS['danger']}; border: 1px solid rgba(255,84,112,0.3); }}

        /* ── Risk score ring ──────────────────────────────────────── */
        .ciq-ring-row {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 26px;
            flex-wrap: wrap;
            padding: 6px 0 4px 0;
        }}
        .ciq-ring-wrap {{ position: relative; display: inline-flex; }}
        .ciq-ring-center {{
            position: absolute; inset: 0;
            display: flex; flex-direction: column;
            align-items: center; justify-content: center;
        }}
        .ciq-ring-value {{
            font-size: 38px; font-weight: 700; line-height: 1;
            letter-spacing: -0.02em;
        }}
        .ciq-ring-pct {{ font-size: 18px; font-weight: 600; opacity: 0.7; }}
        .ciq-ring-tag {{
            font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; color: {COLORS['text_dim']}; margin-top: 4px;
        }}

        /* ── KPI tiles ────────────────────────────────────────────── */
        .ciq-kpi-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 14px;
        }}
        .ciq-kpi-tile {{
            position: relative;
            background: linear-gradient(155deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 16px 16px 14px 16px;
            overflow: hidden;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        .ciq-kpi-tile::before {{
            content: "";
            position: absolute; top: 0; left: 0; right: 0; height: 2px;
            background: linear-gradient(90deg, {COLORS['accent']}, {COLORS['accent_2']});
            opacity: 0.7;
        }}
        .ciq-kpi-tile:hover {{
            transform: translateY(-3px);
            border-color: {COLORS['border_strong']};
            box-shadow: 0 10px 26px rgba(108,92,231,0.18);
        }}
        .ciq-kpi-top {{
            display: flex; align-items: center; gap: 8px; margin-bottom: 10px;
        }}
        .ciq-kpi-icon {{ font-size: 13px; opacity: 0.85; }}
        .ciq-kpi-label {{
            font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; color: {COLORS['text_dim']};
        }}
        .ciq-kpi-value {{
            font-size: 21px; font-weight: 700; color: {COLORS['text']};
            letter-spacing: -0.01em;
        }}

        /* ── Driver / recommendation rows ─────────────────────────── */
        .ciq-driver-row, .ciq-rec-row {{
            display: flex; align-items: flex-start; gap: 12px;
            padding: 12px 10px;
            border-radius: 10px;
            margin-bottom: 4px;
            transition: background 0.15s ease, transform 0.15s ease;
        }}
        .ciq-driver-row:hover, .ciq-rec-row:hover {{
            background: rgba(255,255,255,0.035);
            transform: translateX(2px);
        }}

        .ciq-driver-icon {{
            width: 30px; height: 30px; min-width: 30px;
            border-radius: 9px;
            display: flex; align-items: center; justify-content: center;
            font-size: 14px;
            background: rgba(255,84,112,0.12);
        }}
        .ciq-driver-text {{ font-size: 14px; color: {COLORS['text']}; font-weight: 600; }}
        .ciq-driver-sub {{ font-size: 12px; color: {COLORS['text_dim']}; margin-top: 1px; }}

        .ciq-rec-num {{
            min-width: 26px; height: 26px; border-radius: 8px;
            background: linear-gradient(135deg, {COLORS['accent']}, #8E7CFF);
            display: flex; align-items: center; justify-content: center;
            font-size: 12px; font-weight: 800; color: white; margin-top: 1px;
        }}

        .ciq-divider {{ height: 1px; background: {COLORS['border']}; margin: 20px 0; }}

        .ciq-pill-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 6px; }}
        .ciq-pill {{
            font-size: 12px; font-weight: 600; padding: 5px 12px; border-radius: 8px;
            background: rgba(108,92,231,0.12); color: #B8AEFE;
            border: 1px solid rgba(108,92,231,0.25);
        }}

        /* ── Executive summary panel ──────────────────────────────── */
        .ciq-exec-panel {{
            position: relative;
            border-radius: 18px;
            padding: 26px 28px 26px 30px;
            background: linear-gradient(155deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
            border: 1px solid {COLORS['border']};
            backdrop-filter: blur(20px);
            box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        }}
        .ciq-exec-panel::before {{
            content: "";
            position: absolute; top: 16px; bottom: 16px; left: 0;
            width: 4px; border-radius: 4px;
            background: linear-gradient(180deg, {COLORS['accent']}, {COLORS['accent_2']});
        }}

        /* ── Empty state ──────────────────────────────────────────── */
        .ciq-empty {{
            text-align: center;
            padding: 70px 30px;
        }}
        .ciq-empty-icon {{
            width: 64px; height: 64px; border-radius: 16px;
            display: flex; align-items: center; justify-content: center;
            font-size: 26px; margin: 0 auto 18px auto;
            background: linear-gradient(135deg, rgba(108,92,231,0.18), rgba(0,212,181,0.12));
            border: 1px solid {COLORS['border']};
        }}

        /* ── Streamlit element overrides ──────────────────────────── */
        section[data-testid="stSidebar"] {{
            background: {COLORS['surface']};
            border-right: 1px solid {COLORS['border']};
        }}
        div[data-testid="stForm"] {{ border: none; padding: 0; }}

        .stButton > button {{
            background: linear-gradient(135deg, {COLORS['accent']} 0%, #8E7CFF 100%);
            color: white; border: none; border-radius: 12px;
            padding: 13px 0; font-weight: 700; font-size: 15px; letter-spacing: 0.01em;
            box-shadow: 0 6px 20px rgba(108,92,231,0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            width: 100%;
        }}
        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 10px 28px rgba(108,92,231,0.5);
        }}

        .ciq-report-header {{
            display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────
# ARTIFACT LOADING (cached) — UNCHANGED
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)

def load_model(model_path: Path):
    if not model_path.exists():
        return None

    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_feature_columns(path: Path):
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metrics(path: Path):
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────
# ENCODING ADAPTER — UNCHANGED
# This is the one function to edit if your training-time encoding scheme
# used different category string casing/naming than pandas get_dummies.
# ──────────────────────────────────────────────────────────────────────────
def build_raw_feature_dict(form: dict) -> dict:
    """Map form inputs -> raw (pre-dummy) feature dict matching the Telco
    Customer Churn schema. Every field here comes directly from the form —
    the only schema-implied value is MultipleLines, which the source dataset
    itself derives from PhoneService (a customer with no phone line can't
    have "multiple lines")."""
    return {
        "gender": form["gender"],
        "SeniorCitizen": 1 if form["senior_citizen"] == "Yes" else 0,
        "Partner": form["partner"],
        "Dependents": form["dependents"],
        "tenure": form["tenure"],
        "PhoneService": form["phone_service"],
        "MultipleLines": "No phone service" if form["phone_service"] == "No" else "No",
        "InternetService": form["internet_service"],
        "OnlineSecurity": form["online_security"],
        "OnlineBackup": form["online_backup"],
        "DeviceProtection": form["device_protection"],
        "TechSupport": form["tech_support"],
        "StreamingTV": form["streaming_tv"],
        "StreamingMovies": form["streaming_movies"],
        "Contract": form["contract"],
        "PaperlessBilling": form["paperless_billing"],
        "PaymentMethod": form["payment_method"],
        "MonthlyCharges": form["monthly_charges"],
        "TotalCharges": form["total_charges"],
    }


def encode_to_training_schema(raw: dict, feature_columns: list) -> pd.DataFrame:
    """One-hot encode raw dict the pandas-default way, then align to the
    exact training-time column list, zero-filling anything missing."""
    df_raw = pd.DataFrame([raw])
    # NOTE: do not filter on `dtype == object` — modern pandas can infer a
    # single-row string column as `str`/StringDtype rather than `object`,
    # which would silently skip encoding entirely. Checking the actual
    # Python type of the value is robust regardless of pandas' dtype inference.
    categorical_cols = [
        c for c in df_raw.columns
        if isinstance(raw[c], str)
    ]
    df_encoded = pd.get_dummies(df_raw, columns=categorical_cols)

    # Align to the saved training schema exactly.
    df_aligned = df_encoded.reindex(columns=feature_columns, fill_value=0)
    return df_aligned


def run_prediction(model, X: pd.DataFrame) -> float:
    """Score the real trained model. No dummy/fallback probability is ever
    produced — if the model can't return a probability, we raise so the
    caller can surface a clear error instead of faking a number."""
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "Loaded model does not implement predict_proba(). "
            "ChurnIQ requires a probability-capable classifier "
            "(e.g. LogisticRegression, RandomForest, XGBoost with predict_proba)."
        )
    proba = model.predict_proba(X)
    # Class "1" (churn) is assumed to be the positive class / last column,
    # matching standard scikit-learn binary classifier output.
    return float(proba[0][1])


# ──────────────────────────────────────────────────────────────────────────
# RISK LOGIC — UNCHANGED
# ──────────────────────────────────────────────────────────────────────────
def get_risk_level(prob: float) -> tuple:
    """Returns (label, badge_css_class, hex_color)."""
    if prob >= 0.66:
        return "High Risk", "badge-high", COLORS["danger"]
    elif prob >= 0.33:
        return "Medium Risk", "badge-medium", COLORS["warning"]
    else:
        return "Low Risk", "badge-low", COLORS["success"]


def get_risk_drivers(form: dict, prob: float) -> list:
    """Rule-based driver explanation. Mirrors known Telco churn signal
    directions (short tenure, high monthly charges, month-to-month contract,
    low add-on attachment, fiber service, electronic check payment)."""
    drivers = []

    if form["tenure"] <= 12:
        drivers.append(("Low tenure", f"Customer is in their first year ({form['tenure']} months)"))
    elif form["tenure"] <= 24:
        drivers.append(("Short-to-medium tenure", f"Only {form['tenure']} months on the account"))

    if form["monthly_charges"] >= 80:
        drivers.append(("High monthly charges", f"${form['monthly_charges']:.0f}/mo is in the upper pricing band"))

    if form["contract"] == "Month-to-month":
        drivers.append(("Month-to-month contract", "No lock-in — easiest contract type to leave"))

    if form["internet_service"] == "Fiber optic":
        drivers.append(("Fiber optic service", "Historically the highest-churn internet service tier"))

    addon_fields = ["online_security", "online_backup", "device_protection", "tech_support"]
    addons_missing = sum(1 for f in addon_fields if form[f] == "No")
    if addons_missing >= 3:
        drivers.append(("Low service attachment", f"{addons_missing} of 4 protection/support add-ons are not active"))
    elif form["tech_support"] == "No":
        drivers.append(("No tech support plan", "Unresolved issues are a common churn trigger"))

    if form["payment_method"] == "Electronic check":
        drivers.append(("Electronic check payment", "Historically the highest-churn payment method"))

    if form["paperless_billing"] == "Yes" and form["contract"] == "Month-to-month":
        drivers.append(("Paperless + month-to-month", "Lower friction to cancel digitally"))

    if form["partner"] == "No" and form["dependents"] == "No":
        drivers.append(("No household ties", "Single accounts with no partner/dependents churn more often"))

    if not drivers:
        drivers.append(("Stable profile", "No major risk signals detected in current inputs"))

    return drivers[:5]


def get_recommendations(form: dict, risk_label: str) -> list:
    recs = []

    if form["contract"] == "Month-to-month":
        recs.append("Offer a 1-year or 2-year contract upgrade with a locked-in discounted rate.")

    addon_fields = ["online_security", "online_backup", "device_protection", "tech_support"]
    addons_missing = sum(1 for f in addon_fields if form[f] == "No")
    if addons_missing >= 2:
        recs.append("Bundle a free 3-month trial of Online Security, Backup, Device Protection or Tech Support to raise product attachment.")

    if form["monthly_charges"] >= 80:
        recs.append("Provide a loyalty discount or right-sized plan review to reduce bill-shock risk.")

    if form["payment_method"] == "Electronic check":
        recs.append("Incentivize migration to autopay (card/bank transfer) with a one-time billing credit.")

    if form["tenure"] <= 12:
        recs.append("Enroll in an early-tenure success program with proactive check-ins at 30/60/90 days.")

    if form["internet_service"] == "Fiber optic" and form["tech_support"] == "No":
        recs.append("Run a proactive connection-quality check and offer a Tech Support add-on.")

    if risk_label == "High Risk" and len(recs) < 4:
        recs.append("Escalate to the retention desk for a personalized save offer within 48 hours.")

    if not recs:
        recs.append("Maintain standard engagement cadence — no urgent retention action required.")

    return recs[:5]


# ──────────────────────────────────────────────────────────────────────────
# RISK SCORE RING (presentation only — replaces the previous Plotly gauge)
# ──────────────────────────────────────────────────────────────────────────
def render_risk_ring(prob: float, color: str, risk_label: str) -> str:
    radius, stroke = 78, 14
    size = int(radius * 2 + stroke * 2)
    center = size / 2
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1 - max(0.0, min(1.0, prob)))

    return f"""
    <div class="ciq-ring-wrap">
        <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">
            <defs>
                <linearGradient id="ciqRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="{color}" stop-opacity="0.5"/>
                    <stop offset="100%" stop-color="{color}" stop-opacity="1"/>
                </linearGradient>
            </defs>
            <circle cx="{center}" cy="{center}" r="{radius}" fill="none"
                stroke="rgba(255,255,255,0.07)" stroke-width="{stroke}"/>
            <circle cx="{center}" cy="{center}" r="{radius}" fill="none"
                stroke="url(#ciqRingGrad)" stroke-width="{stroke}" stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"
                transform="rotate(-90 {center} {center})"
                style="filter: drop-shadow(0 0 10px {color}77); transition: stroke-dashoffset 0.9s cubic-bezier(.4,0,.2,1);"/>
        </svg>
        <div class="ciq-ring-center">
            <div class="ciq-ring-value ciq-mono" style="color:{color};">{prob*100:.0f}<span class="ciq-ring-pct">%</span></div>
            <div class="ciq-ring-tag">{risk_label}</div>
        </div>
    </div>
    """


# ──────────────────────────────────────────────────────────────────────────
# SMALL UI HELPERS
# ──────────────────────────────────────────────────────────────────────────
def card_header(icon: str, title: str, caption: str = ""):
    cap_html = f'<div class="ciq-card-caption">{caption}</div>' if caption else ""
    st.markdown(
        f"""
        <div class="ciq-card-header">
            <div class="ciq-card-icon">{icon}</div>
            <div class="ciq-card-header-text">
                <div class="ciq-card-title">{title}</div>
                {cap_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_tile(icon: str, label: str, value: str):
    st.markdown(
        f"""
        <div class="ciq-kpi-tile">
            <div class="ciq-kpi-top">
                <span class="ciq-kpi-icon">{icon}</span>
                <span class="ciq-kpi-label">{label}</span>
            </div>
            <div class="ciq-kpi-value ciq-mono">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────
# MAIN RENDER
# ──────────────────────────────────────────────────────────────────────────
def render():
    st.set_page_config(page_title="ChurnIQ — Customer Prediction", page_icon="🔮", layout="wide")
    inject_css()

    model = load_model(MODEL_PATH)
    feature_columns = load_feature_columns(FEATURE_COLUMNS_PATH)
    metrics = load_metrics(METRICS_PATH)

    model_name = type(model).__name__ if model is not None else "Not loaded"
    status_color = COLORS["success"] if model is not None else COLORS["danger"]

    st.markdown(
        f"""
        <div class="ciq-topbar">
            <div class="ciq-breadcrumb"><b>ChurnIQ</b><span class="sep">/</span>Predictions</div>
            <div class="ciq-status-pill">
                <span class="ciq-pulse-dot" style="background:{status_color};"></span>
                Model {"Active" if model is not None else "Offline"} · {model_name}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="ciq-page-title">🔮 Customer Churn Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ciq-page-subtitle">Score any customer in real time and surface the exact retention play to run.</div>',
        unsafe_allow_html=True,
    )

    if model is None or feature_columns is None:
        st.markdown(
            f"""
            <div class="ciq-card" style="border-color: rgba(255,84,112,0.35);">
                <div style="color:{COLORS['danger']}; font-weight:700; margin-bottom:6px;">⚠️ Model artifacts not found</div>
                <div style="color:{COLORS['text_dim']}; font-size:13.5px;">
                    Expected files at:<br>
                    <code>{MODEL_PATH}</code><br>
                    <code>{FEATURE_COLUMNS_PATH}</code><br><br>
                    Place your trained <code>churn_model.pkl</code> and <code>feature_columns.json</code>
                    in the <code>models/</code> directory next to this page, then refresh.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    left_col, right_col = st.columns([1, 1.4], gap="large")

    # ── LEFT: INPUT FORM — three glass cards ─────────────────────────
    with left_col:
        with st.form("customer_prediction_form"):

            # Card 1 — Customer Profile
            st.markdown('<div class="ciq-card">', unsafe_allow_html=True)
            card_header("👤", "Customer Profile", "Demographics and account composition")
            c1, c2 = st.columns(2)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
            with c2:
                senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            c3, c4 = st.columns(2)
            with c3:
                partner = st.selectbox("Partner", ["Yes", "No"])
            with c4:
                dependents = st.selectbox("Dependents", ["Yes", "No"])
            #st.markdown("</div>", unsafe_allow_html=True)

            # Card 2 — Service Configuration
            st.markdown('<div class="ciq-card">', unsafe_allow_html=True)
            card_header("🛰️", "Service Configuration", "Connectivity and add-on subscriptions")
            c5, c6 = st.columns(2)
            with c5:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            with c6:
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            c7, c8 = st.columns(2)
            with c7:
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            with c8:
                online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            c9, c10 = st.columns(2)
            with c9:
                device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            with c10:
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            c11, c12 = st.columns(2)
            with c11:
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            with c12:
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            #st.markdown("</div>", unsafe_allow_html=True)

            # Card 3 — Billing Information
            st.markdown('<div class="ciq-card">', unsafe_allow_html=True)
            card_header("💳", "Billing Information", "Contract terms, charges, and payment method")
            c13, c14 = st.columns(2)
            with c13:
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
            with c14:
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            c15, c16 = st.columns(2)
            with c15:
                monthly_charges = st.number_input(
                    "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0
                )
            with c16:
                total_charges = st.number_input(
                    "Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0,
                    help="Typically ≈ Tenure × Monthly Charges, but feel free to enter the exact billed total.",
                )
            c17, c18 = st.columns(2)
            with c17:
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            with c18:
                payment_method = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                )
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("⚡ Run Churn Analysis")
            #st.markdown("</div>", unsafe_allow_html=True)

    form_data = {
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "contract": contract,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "phone_service": phone_service,
        "internet_service": internet_service,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection": device_protection,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
    }

    # ── RIGHT: EXECUTIVE DASHBOARD ────────────────────────────────────
    with right_col:
        if not submitted and "ciq_last_result" not in st.session_state:
            st.markdown(
                f"""
                <div class="ciq-card ciq-empty">
                    <div class="ciq-empty-icon">📊</div>
                    <div style="color:{COLORS['text']}; font-weight:700; font-size:16px; margin-bottom:6px;">
                        No analysis yet
                    </div>
                    <div style="color:{COLORS['text_dim']}; font-size:13.5px; max-width:360px; margin:0 auto;">
                        Complete the customer profile and click <b>Run Churn Analysis</b> to generate
                        a churn risk score, KPI breakdown, drivers, and retention plan.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if submitted:
            try:
                raw = build_raw_feature_dict(form_data)
                X = encode_to_training_schema(raw, feature_columns)
                prob = run_prediction(model, X)
                st.session_state["ciq_last_result"] = {"prob": prob, "form": form_data}
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.caption(
                    "This usually means the raw feature dict in `build_raw_feature_dict()` "
                    "doesn't match the column-naming convention used when `feature_columns.json` "
                    "was generated. Check the ENCODING ADAPTER section at the top of this file."
                )

        if "ciq_last_result" in st.session_state:
            result = st.session_state["ciq_last_result"]
            prob = result["prob"]
            fdata = result["form"]
            risk_label, badge_class, risk_color = get_risk_level(prob)

            # Results header
            st.markdown(
                f"""
                <div class="ciq-report-header">
                    <div class="ciq-section-title" style="margin-bottom:0;">PREDICTION RESULTS</div>
                    <div class="ciq-badge {badge_class}">
                        <span class="ciq-badge-dot" style="background:{risk_color};"></span>{risk_label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Hero row — risk ring + KPI tiles
            ring_col, kpi_col = st.columns([1, 1.3], gap="medium")
            with ring_col:
                st.markdown('<div class="ciq-card-tight" style="height:100%;">', unsafe_allow_html=True)
                card_header("🎯", "Risk Score", "Predicted churn probability")
                st.markdown(f'<div class="ciq-ring-row">{render_risk_ring(prob, risk_color, risk_label)}</div>', unsafe_allow_html=True)
                #st.markdown("</div>", unsafe_allow_html=True)

            with kpi_col:
                st.markdown('<div class="ciq-card-tight" style="height:100%;">', unsafe_allow_html=True)
                card_header("📈", "Account Snapshot", "Key attributes driving this score")
                st.markdown('<div class="ciq-kpi-grid">', unsafe_allow_html=True)
                kpi_tile("📅", "Tenure", f"{fdata['tenure']} mo")
                kpi_tile("💵", "Monthly Spend", f"${fdata['monthly_charges']:.0f}")
                kpi_tile("🧾", "Total Charges", f"${fdata['total_charges']:.0f}")
                kpi_tile("📄", "Contract", fdata["contract"])
               # st.markdown("</div>", unsafe_allow_html=True)
                #st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

            # Drivers + Recommendations
            d_col, r_col = st.columns(2)
            with d_col:
                st.markdown('<div class="ciq-card-tight" style="height:100%;">', unsafe_allow_html=True)
                card_header("🛡️", "Key Risk Drivers")
                drivers = get_risk_drivers(fdata, prob)
                for title, sub in drivers:
                    st.markdown(
                        f"""
                        <div class="ciq-driver-row">
                            <div class="ciq-driver-icon">⚠️</div>
                            <div>
                                <div class="ciq-driver-text">{title}</div>
                                <div class="ciq-driver-sub">{sub}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                #st.markdown("</div>", unsafe_allow_html=True)

            with r_col:
                st.markdown('<div class="ciq-card-tight" style="height:100%;">', unsafe_allow_html=True)
                card_header("✅", "Retention Recommendations")
                recs = get_recommendations(fdata, risk_label)
                for i, rec in enumerate(recs, start=1):
                    st.markdown(
                        f"""
                        <div class="ciq-rec-row">
                            <div class="ciq-rec-num">{i}</div>
                            <div class="ciq-driver-text">{rec}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                #st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

            # ── EXECUTIVE SUMMARY PANEL ──────────────────────────────
            st.markdown('<div class="ciq-exec-panel">', unsafe_allow_html=True)
            card_header("🧭", "Executive Summary")

            top_driver = drivers[0][0] if drivers else "N/A"
            top_rec = recs[0] if recs else "N/A"

            st.markdown(
                f"""
                <div style="color:{COLORS['text_dim']}; font-size:13.5px; line-height:1.75;">
                    This customer carries a <b class="ciq-mono" style="color:{risk_color};">{prob*100:.0f}% churn probability</b>,
                    placing them in the <b style="color:{risk_color};">{risk_label}</b> tier.
                    The leading risk signal is <b style="color:{COLORS['text']};">{top_driver.lower()}</b>.
                    Recommended immediate action: <b style="color:{COLORS['text']};">{top_rec}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if metrics:
                st.markdown('<div class="ciq-divider"></div>', unsafe_allow_html=True)
                model_acc = metrics.get("accuracy", metrics.get("Accuracy"))
                model_recall = metrics.get("churn_recall", metrics.get("recall", metrics.get("Recall")))
                pills = []
                if model_acc is not None:
                    acc_pct = model_acc * 100 if model_acc <= 1 else model_acc
                    pills.append(f'<span class="ciq-pill">Model Accuracy: {acc_pct:.1f}%</span>')
                if model_recall is not None:
                    rec_pct = model_recall * 100 if model_recall <= 1 else model_recall
                    pills.append(f'<span class="ciq-pill">Churn Recall: {rec_pct:.1f}%</span>')
                pills.append(f'<span class="ciq-pill">Model: {model_name}</span>')
                st.markdown(f'<div class="ciq-pill-row">{"".join(pills)}</div>', unsafe_allow_html=True)

            #st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    render()