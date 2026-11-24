"""Chart colors and shared Plotly styling.

Colors follow a validated, colorblind-checked palette with separate light and
dark steps. Categorical slots are used in fixed order, never cycled.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

LIGHT = {
    "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb", "neutral": "#f0efec",
    "seq": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    "red_arm": ["#f6c9c8", "#ec8d8c", "#e34948", "#b83232"],
    "blue_arm": ["#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab"],
    "gate_dot": "#52514e", "road": "#898781",
}
DARK = {
    "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
    "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
    "grid": "#2c2c2a", "axis": "#383835", "surface": "#1a1a19", "neutral": "#383835",
    "seq": ["#104281", "#184f95", "#1c5cab", "#256abf", "#3987e5", "#6da7ec", "#b7d3f6"],
    "red_arm": ["#5c2423", "#8f3534", "#c94a49", "#e66767"],
    "blue_arm": ["#123a6b", "#1c5cab", "#3987e5", "#86b6ef"],
    "gate_dot": "#c3c2b7", "road": "#898781",
}
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

CATEGORY_ORDER = ["regional", "narrowbody", "widebody"]


def is_dark() -> bool:
    try:
        theme = st.context.theme
        return getattr(theme, "type", None) == "dark"
    except Exception:
        return False


def pal() -> dict:
    return DARK if is_dark() else LIGHT


def series(i: int) -> str:
    return pal()["series"][i]


def category_colors() -> dict:
    s = pal()["series"]
    return {c: s[i] for i, c in enumerate(CATEGORY_ORDER)}


def diverging_scale(max_abs: float) -> list:
    """Red (short) -> gray (zero) -> blue (surplus), for a symmetric zmin/zmax."""
    p = pal()
    r, b = p["red_arm"], p["blue_arm"]
    stops = list(reversed(r)) + [p["neutral"]] + b
    n = len(stops) - 1
    return [[i / n, c] for i, c in enumerate(stops)]


def sequential_scale() -> list:
    p = pal()
    stops = [p["neutral"]] + p["seq"]
    n = len(stops) - 1
    return [[i / n, c] for i, c in enumerate(stops)]


def tidy(fig: go.Figure, height: int = 380, legend: bool = True, title: str | None = None) -> go.Figure:
    """Recessive grid and axes, thin marks, legend on top."""
    p = pal()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=(72 if legend else 44) if title else (36 if legend else 16), b=8),
        title=dict(text=title, font=dict(size=14), y=0.98, yanchor="top", yref="container") if title else None,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_size=12),
        barcornerradius=4,
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=p["grid"], linecolor=p["axis"], zeroline=False)
    fig.update_yaxes(gridcolor=p["grid"], linecolor=p["axis"], zeroline=False)
    return fig


def status_badge(ok: bool, good: str, bad: str) -> str:
    return f":green[✔ {good}]" if ok else f":red[⚠ {bad}]"
