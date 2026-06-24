"""Sidebar branding and shared UI helpers for the ChurnIQ platform."""

from html import escape
from pathlib import Path

import streamlit as st

from config import (
    APP_DESCRIPTION,
    APP_ICON,
    APP_TAGLINE,
    APP_TITLE,
    APP_VERSION,
    THEME_CSS_PATH,
)


def _render_html(html: str) -> None:
    """
    Render HTML through Streamlit markdown.

    HTML must not be indented — leading whitespace causes Markdown to treat
    the block as a code fence and display raw tags on the page.
    """
    st.markdown(html.strip(), unsafe_allow_html=True)


def inject_theme() -> None:
    """Load and inject the application CSS theme."""
    css_path = Path(THEME_CSS_PATH)
    if css_path.is_file():
        _render_html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")


def render_sidebar_branding() -> None:
    """Render branded header inside the Streamlit sidebar."""
    with st.sidebar:
        _render_html(
            f'<div class="sidebar-brand">'
            f'<div class="sidebar-brand-icon">{APP_ICON}</div>'
            f'<p class="sidebar-brand-name">{escape(APP_TITLE)}</p>'
            f'<p class="sidebar-brand-tagline">{escape(APP_TAGLINE)}</p>'
            f'<div class="sidebar-status">'
            f'<span class="sidebar-status-dot"></span>'
            f"<span>Platform Online · v{escape(APP_VERSION)}</span>"
            f"</div>"
            f"</div>"
        )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page title and subtitle."""
    _render_html(f'<p class="page-title">{escape(title)}</p>')
    _render_html(f'<p class="page-subtitle">{escape(subtitle)}</p>')


def render_hero_banner(title: str, text: str | None = None) -> None:
    """Render a hero banner at the top of a page."""
    body = text or APP_DESCRIPTION
    _render_html(
        f'<div class="hero-banner">'
        f'<p class="hero-banner-title">{escape(title)}</p>'
        f'<p class="hero-banner-text">{escape(body)}</p>'
        f"</div>"
    )


def render_metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_type: str = "neutral",
    accent: str = "default",
) -> None:
    """
    Render a styled KPI metric card.

    accent options: default, accent, success, warning, danger
    delta_type options: positive, negative, neutral
    """
    accent_class = f" metric-card-{accent}" if accent != "default" else ""
    delta_html = ""
    if delta:
        delta_html = f'<p class="metric-card-delta {delta_type}">{escape(delta)}</p>'

    _render_html(
        f'<div class="metric-card{accent_class}">'
        f'<p class="metric-card-label">{escape(label)}</p>'
        f'<p class="metric-card-value">{escape(value)}</p>'
        f"{delta_html}"
        f"</div>"
    )


def render_content_card(title: str, body: str) -> None:
    """Render a generic content card."""
    _render_html(
        f'<div class="content-card">'
        f'<p class="content-card-title">{escape(title)}</p>'
        f'<p class="content-card-body">{escape(body)}</p>'
        f"</div>"
    )


def render_insight_card(title: str, body: str, accent: str = "accent") -> None:
    """Render a single business insight card with accent styling."""
    _render_html(
        f'<div class="metric-card metric-card-{accent}">'
        f'<p class="content-card-title">{escape(title)}</p>'
        f'<p class="content-card-body">{escape(body)}</p>'
        f"</div>"
    )


def render_insight_list(items: list[str]) -> None:
    """Render a list of business insights inside a content card."""
    rows = "".join(
        f'<div class="insight-item">'
        f'<span class="insight-bullet"></span>'
        f'<p class="insight-text">{escape(item)}</p>'
        f"</div>"
        for item in items
    )
    _render_html(f'<div class="content-card">{rows}</div>')


def apply_plotly_theme(fig):
    """Apply the ChurnIQ dark theme to a Plotly figure."""
    from config import PLOTLY_LAYOUT

    fig.update_layout(**PLOTLY_LAYOUT)
    return fig
def render_insight_card(title: str, body: str, accent: str = "accent") -> None:
    """Render a single business insight card."""
    st.markdown(
        f"""
        <div style="
            background:#1E2130;
            padding:1rem;
            border-radius:12px;
            margin-bottom:1rem;
            border-left:4px solid #6366F1;
        ">
            <h4>{title}</h4>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )