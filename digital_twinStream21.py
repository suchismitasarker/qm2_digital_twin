#!/usr/bin/env python3
"""
Digital Twin — Quantum Materials Beamline (QM2)
Cornell High Energy Synchrotron Source (CHESS)

Interactive reciprocal-space plotter, virtual detector simulator,
and structure-factor calculator for the QM2 beamline at CHESS.

Run:  streamlit run hkl_plotter.py
"""

import os
import glob as _glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── Root data directory ───────────────────────────────────────────────────────
ROOT_DEFAULT = "/nfs/chess/id4baux/digital_twin"

# ── Page config (must be very first Streamlit call) ───────────────────────────
st.set_page_config(
    page_title="Digital Twin — QM2 Beamline · CHESS",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session-state defaults ────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

HC_KEV_AA = 12.39842  # hc in keV·Å


# ══════════════════════════════════════════════════════════════════════════════
#  THEME HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def theme():
    """Return a dict of colours for the current dark/light mode."""
    if st.session_state["dark_mode"]:
        return dict(
            # Plotly chart colours
            plot_bg    = "#1e293b",
            paper_bg   = "#0f172a",
            grid       = "#334155",
            font_color = "#e2e8f0",
            axis_line  = "#475569",
            marker_line= "rgba(255,255,255,0.15)",
            accent     = "#f87171",
            accent2    = "#fca5a5",
            # CSS palette
            bg_main    = "#0f172a",
            bg_card    = "#1e293b",
            bg_sidebar = "#1a2540",
            bg_input   = "#263352",
            text_h     = "#f1f5f9",
            text_body  = "#cbd5e1",
            text_muted = "#94a3b8",
            border     = "#334155",
            shadow     = "rgba(0,0,0,0.45)",
            btn_grad1  = "#dc2626",
            btn_grad2  = "#b91c1c",
            badge_bg   = "#450a0a",
            badge_text = "#f87171",
        )
    return dict(
        # Plotly chart colours
        plot_bg    = "#ffffff",
        paper_bg   = "#f8fafc",
        grid       = "#e5e7eb",
        font_color = "#1e293b",
        axis_line  = "#94a3b8",
        marker_line= "rgba(0,0,0,0.12)",
        accent     = "#dc2626",
        accent2    = "#b91c1c",
        # CSS palette
        bg_main    = "#f0f4f8",
        bg_card    = "#ffffff",
        bg_sidebar = "#ffffff",
        bg_input   = "#ffffff",
        text_h     = "#0f172a",
        text_body  = "#334155",
        text_muted = "#64748b",
        border     = "#dde3ed",
        shadow     = "rgba(15,23,42,0.08)",
        btn_grad1  = "#dc2626",
        btn_grad2  = "#b91c1c",
        badge_bg   = "#fef2f2",
        badge_text = "#dc2626",
    )


def inject_theme_css():
    t  = theme()
    dk = st.session_state["dark_mode"]
    st.markdown(f"""
<style>
/* ═══════════════════════════════════════════════════════════════
   HKL PLOTTER  ·  Professional UI  ({'dark' if dk else 'light'})
   ═══════════════════════════════════════════════════════════════ */

/* ── Google Font (Inter) ──────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Base reset ───────────────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; }}

/* ── Page / App shell ─────────────────────────────────────────── */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"] {{
    background-color: {t['bg_main']} !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
.stApp > header, [data-testid="stHeader"] {{
    background-color: {t['bg_main']} !important;
    border-bottom: 1px solid {t['border']} !important;
    backdrop-filter: blur(8px);
}}
section.main, .main, .main .block-container,
[data-testid="stMainBlockContainer"] {{
    background-color: {t['bg_main']} !important;
    padding-top: 1.2rem !important;
}}

/* ── Sidebar ──────────────────────────────────────────────────── */
section[data-testid="stSidebar"],
[data-testid="stSidebar"] {{
    background-color: {t['bg_sidebar']} !important;
    border-right: 1px solid {t['border']} !important;
    min-width: 340px !important;
    box-shadow: 2px 0 12px {t['shadow']} !important;
}}
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"] {{
    background-color: {t['bg_sidebar']} !important;
    padding: 0.6rem 0.75rem !important;
}}

/* ── Global text ──────────────────────────────────────────────── */
html, body {{
    color: {t['text_body']} !important;
}}
h1 {{ color: {t['text_h']} !important; font-size: 1.6rem !important;
      font-weight: 800 !important; letter-spacing: -0.03em !important; }}
h2 {{ color: {t['text_h']} !important; font-size: 1.25rem !important;
      font-weight: 700 !important; letter-spacing: -0.02em !important; }}
h3 {{ color: {t['text_h']} !important; font-size: 1rem !important;
      font-weight: 600 !important; }}
p, li {{ color: {t['text_body']} !important; font-size: 0.9rem !important; }}
label {{ color: {t['text_body']} !important; font-size: 0.85rem !important;
         font-weight: 500 !important; }}
strong {{ color: {t['text_h']} !important; }}
small, .stCaption, [data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span {{
    color: {t['text_muted']} !important;
    font-size: 0.78rem !important;
}}

/* ── Metrics ──────────────────────────────────────────────────── */
[data-testid="metric-container"] {{
    background: {t['bg_card']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 12px !important;
    padding: 0.9rem 1.1rem !important;
    box-shadow: 0 2px 8px {t['shadow']} !important;
}}
[data-testid="stMetricValue"] {{
    color: {t['accent']} !important;
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    font-family: 'Inter', monospace !important;
}}
[data-testid="stMetricLabel"] p {{
    color: {t['text_muted']} !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}}

/* ── Inputs ───────────────────────────────────────────────────── */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {{
    background-color: {t['bg_input']} !important;
    color: {t['text_body']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 7px !important;
    font-size: 0.88rem !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.45rem 0.7rem !important;
}}
.stTextInput input:focus,
.stNumberInput input:focus {{
    border-color: {t['accent']} !important;
    box-shadow: 0 0 0 3px {t['accent']}22 !important;
    outline: none !important;
}}
.stNumberInput input {{ font-variant-numeric: tabular-nums; }}

/* ── Disabled / locked inputs (e.g. b=a, c=a for cubic) ──────── */
.stTextInput input:disabled,
.stNumberInput input:disabled,
.stTextArea textarea:disabled {{
    color: {t['text_h']} !important;
    -webkit-text-fill-color: {t['text_h']} !important;
    opacity: 1 !important;
    background-color: {t['bg_main']} !important;
    border-color: {t['border']} !important;
    cursor: not-allowed !important;
}}

/* ── Select boxes ─────────────────────────────────────────────── */
.stSelectbox > div > div,
[data-baseweb="select"] > div {{
    background-color: {t['bg_input']} !important;
    border-color: {t['border']} !important;
    border-radius: 7px !important;
    color: {t['text_body']} !important;
}}
[data-baseweb="menu"] {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
    box-shadow: 0 8px 24px {t['shadow']} !important;
}}
[data-baseweb="menu"] li {{
    color: {t['text_body']} !important;
}}
[data-baseweb="menu"] li:hover {{
    background-color: {t['bg_main']} !important;
}}

/* ── Buttons ──────────────────────────────────────────────────── */
.stButton > button {{
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.18s ease !important;
    padding: 0.5rem 1.1rem !important;
}}
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {{
    background: linear-gradient(135deg, {t['btn_grad1']}, {t['btn_grad2']}) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 3px 10px {t['btn_grad1']}44 !important;
}}
.stButton > button[kind="primary"]:hover {{
    transform: translateY(-1px) !important;
    box-shadow: 0 5px 16px {t['btn_grad1']}66 !important;
}}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="baseButton-secondary"] {{
    background-color: {t['bg_card']} !important;
    color: {t['accent']} !important;
    border: 1.5px solid {t['accent']} !important;
}}
.stButton > button[kind="secondary"]:hover {{
    background-color: {t['accent']}11 !important;
}}
.stDownloadButton > button {{
    background-color: {t['bg_card']} !important;
    color: {t['accent']} !important;
    border: 1.5px solid {t['accent']} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}

/* ── Tabs ─────────────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"],
.stTabs [data-baseweb="tab-list"] {{
    background-color: {t['bg_card']} !important;
    border-bottom: 2px solid {t['border']} !important;
    gap: 2px !important;
    padding: 0 0.25rem !important;
    border-radius: 10px 10px 0 0 !important;
}}
[data-testid="stTabs"] [role="tab"],
.stTabs [data-baseweb="tab"] {{
    color: {t['text_muted']} !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 1rem !important;
    border-radius: 8px 8px 0 0 !important;
    transition: all 0.15s !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] {{
    color: {t['accent']} !important;
    font-weight: 700 !important;
    background-color: {t['bg_main']} !important;
    border-bottom: 2px solid {t['accent']} !important;
}}
[data-testid="stTabs"] [role="tab"]:hover {{
    color: {t['text_h']} !important;
    background-color: {t['bg_main']}99 !important;
}}

/* ── Plotly chart wrapper ─────────────────────────────────────── */
[data-testid="stPlotlyChart"],
[data-testid="element-container"] .js-plotly-plot {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 10px {t['shadow']} !important;
    overflow: hidden !important;
}}

/* ── Dataframe ────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}}

/* ── Expander ─────────────────────────────────────────────────── */
[data-testid="stExpander"] {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{
    color: {t['text_body']} !important;
    font-weight: 500 !important;
}}

/* ── Checkbox / Radio / Toggle ────────────────────────────────── */
.stCheckbox label p,
.stRadio label p,
.stToggle label p {{
    color: {t['text_body']} !important;
    font-size: 0.87rem !important;
}}
.stToggle [data-testid="stWidgetLabel"] p {{
    color: {t['text_body']} !important;
}}

/* ── Slider ───────────────────────────────────────────────────── */
.stSlider [data-testid="stMarkdownContainer"] p,
.stSlider label {{ color: {t['text_body']} !important; }}
.stSlider [data-baseweb="slider"] [role="slider"] {{
    background-color: {t['accent']} !important;
    border-color: {t['accent']} !important;
}}

/* ── Divider ──────────────────────────────────────────────────── */
hr {{ border-color: {t['border']} !important; margin: 0.6rem 0 !important; }}

/* ── Alert / info boxes ───────────────────────────────────────── */
[data-testid="stAlert"] {{ border-radius: 8px !important; }}
[data-testid="stAlert"] p {{ color: inherit !important; }}

/* ── Success / warning text ───────────────────────────────────── */
.stSuccess, .stWarning, .stError, .stInfo {{
    border-radius: 8px !important;
}}

/* ── Sidebar subheaders (section cards) ───────────────────────── */
.stSidebar [data-testid="stMarkdownContainer"] h3 {{
    background: linear-gradient(90deg, {t['accent']}18, transparent) !important;
    border-left: 3px solid {t['accent']} !important;
    padding: 0.3rem 0.6rem !important;
    border-radius: 0 6px 6px 0 !important;
    margin: 0.5rem 0 0.3rem !important;
    font-size: 0.85rem !important;
    color: {t['text_h']} !important;
}}
/* subheader widget */
[data-testid="stSidebar"] h3 {{
    background: linear-gradient(90deg, {t['accent']}18, transparent) !important;
    border-left: 3px solid {t['accent']} !important;
    padding: 0.3rem 0.6rem !important;
    border-radius: 0 6px 6px 0 !important;
    font-size: 0.85rem !important;
    color: {t['text_h']} !important;
}}

/* ── Main content headings ────────────────────────────────────── */
.block-container h2 {{
    border-bottom: 2px solid {t['border']} !important;
    padding-bottom: 0.3rem !important;
    margin-bottom: 0.8rem !important;
}}
</style>
""", unsafe_allow_html=True)


def _plotly_template():
    return "plotly_dark" if st.session_state["dark_mode"] else "plotly_white"


def apply_layout(fig, title="", height=580, xaxis_title="", yaxis_title="",
                 equal_aspect=False):
    """Apply current theme to any 2-D Plotly figure."""
    t = theme()
    fig.update_layout(
        template=_plotly_template(),
        title=dict(text=title, font=dict(size=15, color=t["font_color"])),
        plot_bgcolor =t["plot_bg"],
        paper_bgcolor=t["paper_bg"],
        font=dict(color=t["font_color"]),
        xaxis=dict(
            title=xaxis_title, showgrid=True, gridcolor=t["grid"],
            linecolor=t["axis_line"], tickfont=dict(color=t["font_color"]),
            zeroline=False,
        ),
        yaxis=dict(
            title=yaxis_title, showgrid=True, gridcolor=t["grid"],
            linecolor=t["axis_line"], tickfont=dict(color=t["font_color"]),
            zeroline=False,
            **({"scaleanchor": "x", "scaleratio": 1} if equal_aspect else {}),
        ),
        height=height,
        margin=dict(l=60, r=30, t=60, b=60),
    )
    return fig


def apply_layout_3d(fig, title="", height=650):
    """Apply current theme to a 3-D Plotly figure."""
    t = theme()
    fig.update_layout(
        template=_plotly_template(),
        title=dict(text=title, font=dict(size=15, color=t["font_color"])),
        paper_bgcolor=t["paper_bg"],
        font=dict(color=t["font_color"]),
        scene=dict(
            xaxis=dict(title="Qx (Å⁻¹)", backgroundcolor=t["plot_bg"],
                       gridcolor=t["grid"], linecolor=t["axis_line"]),
            yaxis=dict(title="Qy (Å⁻¹)", backgroundcolor=t["plot_bg"],
                       gridcolor=t["grid"], linecolor=t["axis_line"]),
            zaxis=dict(title="Qz (Å⁻¹)", backgroundcolor=t["plot_bg"],
                       gridcolor=t["grid"], linecolor=t["axis_line"]),
            bgcolor=t["plot_bg"],
        ),
        height=height,
        margin=dict(l=0, r=0, t=60, b=0),
    )
    return fig


def apply_layout_polar(fig, title="", height=580):
    t = theme()
    fig.update_layout(
        template=_plotly_template(),
        title=dict(text=title, font=dict(size=15, color=t["font_color"])),
        paper_bgcolor=t["paper_bg"],
        font=dict(color=t["font_color"]),
        polar=dict(
            angularaxis=dict(gridcolor=t["grid"], linecolor=t["axis_line"],
                             tickfont=dict(color=t["font_color"]),
                             direction="counterclockwise", rotation=0,
                             tickmode="array",
                             tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                             ticktext=["0° [100]", "45° [110]", "90° [010]",
                                       "135°", "180°", "225°", "270°", "315°"]),
            radialaxis=dict(gridcolor=t["grid"], linecolor=t["axis_line"],
                            tickfont=dict(color=t["font_color"], size=11),
                            title="|Q⊥| (Å⁻¹)"),
            bgcolor=t["plot_bg"],
        ),
        height=height,
        margin=dict(l=60, r=60, t=80, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12,
                    xanchor="center", x=0.5,
                    font=dict(color=t["font_color"])),
    )
    return fig


# Inject CSS first (before any widgets render)
inject_theme_css()


# ══════════════════════════════════════════════════════════════════════════════
#  CRYSTALLOGRAPHY UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

CRYSTAL_SYSTEMS = {
    "Cubic":        dict(fix_b="a", fix_c="a", al=90., be=90., ga=90.,  fix_angles=True),
    "Tetragonal":   dict(fix_b="a",             al=90., be=90., ga=90.,  fix_angles=True),
    "Orthorhombic": dict(                        al=90., be=90., ga=90.,  fix_angles=True),
    "Hexagonal":    dict(fix_b="a",             al=90., be=90., ga=120., fix_angles=True),
    "Rhombohedral": dict(fix_b="a", fix_c="a",  be_eq="alpha", ga_eq="alpha", fix_angles=False),
    "Monoclinic":   dict(                        al=90., ga=90.,           fix_angles=False),
    "Triclinic":    dict(                                                   fix_angles=False),
}

BRAVAIS_LATTICES = {
    "P — Primitive":              "P",
    "I — Body-centred":           "I",
    "F — Face-centred":           "F",
    "C — Base-centred (C face)":  "C",
    "A — Base-centred (A face)":  "A",
    "B — Base-centred (B face)":  "B",
    "R — Rhombohedral (obverse)": "R",
}

ENERGY_PRESETS = {
    "Custom":              None,
    "QM2 @ 46 keV":       46.0,
    "QM2 @ 67 keV":       67.0,
    "Hard X-ray 20 keV":  20.0,
    "Cu Kα (8.04 keV)":    8.04,
    "Mo Kα (17.5 keV)":   17.48,
}

LATTICE_PRESETS = {
    "Custom":                                   dict(a=5.0,   b=5.0,   c=5.0,   al=90.,  be=90.,  ga=90.),
    "GdScO3 — orthorhombic":                   dict(a=5.45,  b=5.75,  c=7.93,  al=90.,  be=90.,  ga=90.),
    "SrTiO3 — cubic (3.905 Å)":               dict(a=3.905, b=3.905, c=3.905, al=90.,  be=90.,  ga=90.),
    "Si — cubic (5.431 Å)":                    dict(a=5.431, b=5.431, c=5.431, al=90.,  be=90.,  ga=90.),
    "Al₂O₃ — hexagonal":                       dict(a=4.758, b=4.758, c=12.991,al=90.,  be=90.,  ga=120.),
    "LaAlO3 — rhombohedral (α=60.1°)":         dict(a=5.357, b=5.357, c=5.357, al=60.1, be=60.1, ga=60.1),
    "BaTiO3 — tetragonal":                     dict(a=3.994, b=3.994, c=4.038, al=90.,  be=90.,  ga=90.),
}


# ── Detector presets (pixel_mm, shape_x cols, shape_y rows) ──────────────────
# Pixel size in mm; shape in pixels (fast axis × slow axis / cols × rows).
DETECTOR_PRESETS = {
    "Custom":                              dict(pixel_mm=0.075,    nx=2048, ny=2048),
    # ── Dectris Pilatus ───────────────────────────────────────────────────────
    "Pilatus 6M   (2463×2527 px, 172 µm)": dict(pixel_mm=0.172,   nx=2463, ny=2527),
    "Pilatus 2M   (1679×1475 px, 172 µm)": dict(pixel_mm=0.172,   nx=1679, ny=1475),
    "Pilatus 300k ( 619×487  px, 172 µm)": dict(pixel_mm=0.172,   nx=619,  ny=487),
    "Pilatus 100k ( 487×195  px, 172 µm)": dict(pixel_mm=0.172,   nx=487,  ny=195),
    # ── Dectris Eiger2 ───────────────────────────────────────────────────────
    "Eiger2 9M    (3110×3269 px,  75 µm)": dict(pixel_mm=0.075,   nx=3110, ny=3269),
    "Eiger2 4M    (2070×2167 px,  75 µm)": dict(pixel_mm=0.075,   nx=2070, ny=2167),
    "Eiger2 1M    (1030×1065 px,  75 µm)": dict(pixel_mm=0.075,   nx=1030, ny=1065),
    "Eiger2 500K  (1030×514  px,  75 µm)": dict(pixel_mm=0.075,   nx=1030, ny=514),
    # ── Rayonix ──────────────────────────────────────────────────────────────
    "Rayonix MX340-HS (7680×7680, 44 µm)": dict(pixel_mm=0.04395, nx=7680, ny=7680),
    "Rayonix MX225-HS (3840×3840, 39 µm)": dict(pixel_mm=0.07813, nx=3840, ny=3840),
    # ── MAR ──────────────────────────────────────────────────────────────────
    "MAR 345 (3450×3450 px, 100 µm)":      dict(pixel_mm=0.100,   nx=3450, ny=3450),
}


def energy_to_wavelength(energy_kev): return HC_KEV_AA / energy_kev


# ── Module-gap geometry ───────────────────────────────────────────────────────
# Standard Pilatus single module: 487 × 195 px; gaps: 7 px (H) and 17 px (V)
# Layout convention below uses (mod_nx, gap_x) for the detector x-direction and
# (mod_ny, gap_y) for the y-direction.
_PILATUS_GAP_INFO = {
    "pilatus 6m":   dict(mod_nx=487, mod_ny=195, gap_x=7,  gap_y=17),
    "pilatus 2m":   dict(mod_nx=195, mod_ny=487, gap_x=17, gap_y=7),
    "pilatus 300k": dict(mod_nx=487, mod_ny=195, gap_x=7,  gap_y=17),
    "pilatus 100k": dict(mod_nx=487, mod_ny=195, gap_x=7,  gap_y=17),  # 1×1
}


def _pilatus_gap_shapes(preset_name, nx, ny):
    """Return a list of Plotly shape dicts for Pilatus inter-module dead bands."""
    key = None
    name_lc = preset_name.lower()
    for k in _PILATUS_GAP_INFO:
        if k in name_lc:
            key = k
            break
    if key is None:
        return []
    g = _PILATUS_GAP_INFO[key]
    mod_nx, mod_ny = g["mod_nx"], g["mod_ny"]
    gap_x,  gap_y  = g["gap_x"],  g["gap_y"]
    shapes = []
    # Vertical bands (gaps between column-modules, i.e. along x)
    x = mod_nx
    while x < nx:
        shapes.append(dict(
            type="rect", layer="below",
            x0=x, x1=min(x + gap_x, nx), y0=0, y1=ny,
            fillcolor="rgba(140,140,140,0.35)",
            line=dict(width=0),
        ))
        x += mod_nx + gap_x
    # Horizontal bands (gaps between row-modules, i.e. along y)
    y = mod_ny
    while y < ny:
        shapes.append(dict(
            type="rect", layer="below",
            x0=0, x1=nx, y0=y, y1=min(y + gap_y, ny),
            fillcolor="rgba(140,140,140,0.35)",
            line=dict(width=0),
        ))
        y += mod_ny + gap_y
    return shapes


def build_B_matrix(a, b, c, al_r, be_r, ga_r):
    """Busing-Levy (1967) B matrix — Q = B @ [h,k,l], units Å⁻¹."""
    ca, cb, cg = np.cos(al_r), np.cos(be_r), np.cos(ga_r)
    sa, sb, sg = np.sin(al_r), np.sin(be_r), np.sin(ga_r)
    V = a*b*c * np.sqrt(max(0., 1 - ca**2 - cb**2 - cg**2 + 2*ca*cb*cg))
    if V < 1e-12:
        raise ValueError("Unit-cell volume ≈ 0 — check lattice parameters.")
    a_s = b*c*sa/V;  b_s = a*c*sb/V;  c_s = a*b*sg/V
    cos_ga_s = (ca*cb - cg)/(sa*sb)
    cos_be_s = (ca*cg - cb)/(sa*sg)
    cos_al_s = (cb*cg - ca)/(sb*sg)
    sin_ga_s = np.sqrt(max(0., 1 - cos_ga_s**2))
    sin_be_s = np.sqrt(max(0., 1 - cos_be_s**2))
    sin_al_s = np.sqrt(max(0., 1 - cos_al_s**2))
    return np.array([
        [a_s, b_s*cos_ga_s,  c_s*cos_be_s            ],
        [0.,  b_s*sin_ga_s, -c_s*sin_be_s*cos_al_s   ],
        [0.,  0.,            c_s*sin_be_s*sin_al_s    ],
    ])


def pixel_to_Q(px, py, cx, cy, pixel_mm, dist_mm, wavelength, B=None):
    """Reverse-project a detector pixel to a Q vector and fractional HKL.

    Flat-detector geometry (identical to forward projection):
      x_mm = (px - cx) * pixel_mm
      y_mm = (py - cy) * pixel_mm
      2θ   = arctan2(r, D)          (radians)
      φ    = arctan2(y, x)          (azimuthal, radians)
      Q    = (1/λ) * [sin2θ·cosφ, sin2θ·sinφ, cos2θ−1]   (Å⁻¹)
      HKL  = B⁻¹ · Q               (fractional, at UB = B)

    Parameters
    ----------
    px, py      : float  pixel coordinates (may be fractional)
    cx, cy      : float  beam-centre pixels
    pixel_mm    : float  pixel size in mm
    dist_mm     : float  sample-to-detector distance in mm
    wavelength  : float  X-ray wavelength in Å
    B           : (3,3) ndarray or None — Busing-Levy B matrix

    Returns
    -------
    Q      : (3,) ndarray  [Qx, Qy, Qz] in Å⁻¹
    hkl    : (3,) ndarray  fractional h, k, l  (zeros if B is None)
    two_theta_rad : float  scattering angle in radians
    phi_rad       : float  azimuthal angle in radians
    """
    x_mm = (px - cx) * pixel_mm
    y_mm = (py - cy) * pixel_mm
    r_mm = np.sqrt(x_mm**2 + y_mm**2)
    two_theta = np.arctan2(r_mm, dist_mm)        # radians
    phi       = np.arctan2(y_mm, x_mm)           # azimuthal radians
    Q = np.array([
        np.sin(two_theta) * np.cos(phi) / wavelength,
        np.sin(two_theta) * np.sin(phi) / wavelength,
        (np.cos(two_theta) - 1.0)       / wavelength,
    ])
    hkl = np.zeros(3)
    if B is not None:
        try:
            hkl = np.linalg.solve(B, Q)
        except Exception:
            pass
    return Q, hkl, two_theta, phi


# ── Convenience wrapper: angles in degrees ────────────────────────────────────
def busing_levy_B(a, b, c, alpha_deg, beta_deg, gamma_deg):
    """Wrapper around build_B_matrix that accepts angles in degrees."""
    return build_B_matrix(
        a, b, c,
        np.radians(alpha_deg),
        np.radians(beta_deg),
        np.radians(gamma_deg),
    )


# ── Validate B matrix against theoretical reciprocal lattice ─────────────────
def check_B_against_cell(a, b, c, alpha_deg, beta_deg, gamma_deg, tol=1e-4):
    """Compute reciprocal-lattice parameters from B and compare to theory.

    Returns
    -------
    ok      : bool — True if B reproduces theory within `tol`
    details : dict with keys 'from_B', 'theoretical', 'V'
    """
    al_r = np.radians(alpha_deg)
    be_r = np.radians(beta_deg)
    ga_r = np.radians(gamma_deg)
    ca, cb_, cg = np.cos(al_r), np.cos(be_r), np.cos(ga_r)
    sa, sb, sg  = np.sin(al_r), np.sin(be_r), np.sin(ga_r)

    V = a * b * c * np.sqrt(max(0., 1 - ca**2 - cb_**2 - cg**2 + 2*ca*cb_*cg))

    # Theoretical
    a_s_th = b * c * sa / V
    b_s_th = a * c * sb / V
    c_s_th = a * b * sg / V
    cos_al_s = (cb_ * cg - ca)  / (sb * sg)
    cos_be_s = (ca  * cg - cb_) / (sa * sg)
    cos_ga_s = (ca  * cb_ - cg) / (sa * sb)
    al_s_th = np.degrees(np.arccos(np.clip(cos_al_s, -1, 1)))
    be_s_th = np.degrees(np.arccos(np.clip(cos_be_s, -1, 1)))
    ga_s_th = np.degrees(np.arccos(np.clip(cos_ga_s, -1, 1)))

    # From B columns
    Bm = build_B_matrix(a, b, c, al_r, be_r, ga_r)
    a_s_B = float(np.linalg.norm(Bm[:, 0]))
    b_s_B = float(np.linalg.norm(Bm[:, 1]))
    c_s_B = float(np.linalg.norm(Bm[:, 2]))
    ca_hat = Bm[:, 0] / (a_s_B + 1e-30)
    cb_hat = Bm[:, 1] / (b_s_B + 1e-30)
    cc_hat = Bm[:, 2] / (c_s_B + 1e-30)
    al_s_B = float(np.degrees(np.arccos(np.clip(np.dot(cb_hat, cc_hat), -1, 1))))
    be_s_B = float(np.degrees(np.arccos(np.clip(np.dot(ca_hat, cc_hat), -1, 1))))
    ga_s_B = float(np.degrees(np.arccos(np.clip(np.dot(ca_hat, cb_hat), -1, 1))))

    ok = (
        abs(a_s_B - a_s_th) < tol and
        abs(b_s_B - b_s_th) < tol and
        abs(c_s_B - c_s_th) < tol
    )
    return ok, {
        "from_B": {
            "a_star": a_s_B, "b_star": b_s_B, "c_star": c_s_B,
            "alpha_star": al_s_B, "beta_star": be_s_B, "gamma_star": ga_s_B,
        },
        "theoretical": {
            "a_star": a_s_th, "b_star": b_s_th, "c_star": c_s_th,
            "alpha_star": al_s_th, "beta_star": be_s_th, "gamma_star": ga_s_th,
        },
        "V": float(V),
    }


# ── QM2-style two-reflection UB refinement (Busing & Levy 1967) ──────────────
def refine_UB_from_two_reflections(
    h1, k1, l1, Qx1, Qy1, Qz1,
    h2, k2, l2, Qx2, Qy2, Qz2,
    B,
):
    """Determine U (orientation matrix) from two observed lab-frame Q vectors.

    Uses the cross-product orthogonalisation method (Busing & Levy 1967):
      1. Build orthonormal frame T_c from B·hkl vectors (crystal frame)
      2. Build orthonormal frame T_l from observed Q vectors (lab frame)
      3. U = T_l @ T_c^T  →  UB = U @ B

    Parameters
    ----------
    h1,k1,l1  : Miller indices of reflection 1
    Qx1,Qy1,Qz1 : observed lab-frame Q of reflection 1 (Å⁻¹)
    h2,k2,l2  : Miller indices of reflection 2
    Qx2,Qy2,Qz2 : observed lab-frame Q of reflection 2 (Å⁻¹)
    B         : (3,3) Busing-Levy B matrix

    Returns
    -------
    UB   : (3,3) ndarray
    U    : (3,3) ndarray  — rotation matrix, det(U) = +1 for right-hand system
    B    : (3,3) ndarray  — unchanged input B
    info : dict  — residuals and orthogonality check
    """
    h1v = np.array([h1, k1, l1], dtype=float)
    h2v = np.array([h2, k2, l2], dtype=float)
    Q1  = np.array([Qx1, Qy1, Qz1], dtype=float)
    Q2  = np.array([Qx2, Qy2, Qz2], dtype=float)

    t1c = B @ h1v
    t2c = B @ h2v

    def _ortho_frame(v1, v2):
        e1 = v1 / np.linalg.norm(v1)
        perp = v2 - np.dot(v2, e1) * e1
        e2 = perp / np.linalg.norm(perp)
        e3 = np.cross(e1, e2)
        return np.column_stack([e1, e2, e3])

    T_c = _ortho_frame(t1c, t2c)
    T_l = _ortho_frame(Q1,  Q2)

    U  = T_l @ T_c.T
    UB = U @ B

    Q1_calc = UB @ h1v
    Q2_calc = UB @ h2v
    info = {
        "residual_1":    float(np.linalg.norm(Q1 - Q1_calc)),
        "residual_2":    float(np.linalg.norm(Q2 - Q2_calc)),
        "U_ortho_error": float(np.linalg.norm(U @ U.T - np.eye(3))),
        "det_U":         float(np.linalg.det(U)),
    }
    return UB, U, B, info


def unit_cell_volume(a, b, c, al_r, be_r, ga_r):
    ca, cb, cg = np.cos(al_r), np.cos(be_r), np.cos(ga_r)
    return a*b*c * np.sqrt(max(0., 1 - ca**2 - cb**2 - cg**2 + 2*ca*cb*cg))


def generate_hkl(hmax, kmax, lmax):
    hr = np.arange(-hmax, hmax+1)
    kr = np.arange(-kmax, kmax+1)
    lr = np.arange(-lmax, lmax+1)
    hh, kk, ll = np.meshgrid(hr, kr, lr, indexing="ij")
    hkl = np.stack([hh.ravel(), kk.ravel(), ll.ravel()], axis=1).astype(float)
    return hkl[np.any(hkl != 0, axis=1)]


def apply_absences(hkl, centering):
    h, k, l = hkl[:,0], hkl[:,1], hkl[:,2]
    if centering == "I":  return (h+k+l) % 2 == 0
    if centering == "F":
        he, ke, le = h%2==0, k%2==0, l%2==0
        return (he&ke&le) | (~he&~ke&~le)
    if centering == "C":  return (h+k) % 2 == 0
    if centering == "A":  return (k+l) % 2 == 0
    if centering == "B":  return (h+l) % 2 == 0
    if centering == "R":  return (-h+k+l) % 3 == 0
    return np.ones(len(hkl), dtype=bool)


def compute_reflections(B, hkl, wavelength, d_min, d_max, ewald_filter):
    Q = (B @ hkl.T).T
    absQ = np.linalg.norm(Q, axis=1)
    absQ_safe = np.where(absQ < 1e-9, np.nan, absQ)
    d = 1.0 / absQ_safe
    sin_t = np.clip(wavelength * absQ / 2.0, 0., 1.)
    two_th = np.degrees(2.0 * np.arcsin(sin_t))
    df = pd.DataFrame({
        "h": hkl[:,0].astype(int), "k": hkl[:,1].astype(int), "l": hkl[:,2].astype(int),
        "Qx (Å⁻¹)": Q[:,0], "Qy (Å⁻¹)": Q[:,1], "Qz (Å⁻¹)": Q[:,2],
        "|Q| (Å⁻¹)": absQ, "d (Å)": d, "2θ (°)": two_th,
    })
    df = df[df["d (Å)"].between(d_min, d_max, inclusive="both")]
    if ewald_filter:
        df = df[df["d (Å)"] >= wavelength / 2.0]
    return df.reset_index(drop=True)


def try_read_cif_lattice(cif_path):
    """Attempt to extract lattice parameters from a .cif using ASE.
    Returns dict with a,b,c,al,be,ga plus cs_name and bravais, or None."""
    try:
        from ase.io import read as ase_read
        atoms = ase_read(cif_path)
        p = atoms.cell.cellpar()          # [a, b, c, alpha, beta, gamma]
        a, b, c, al, be, ga = (float(x) for x in p)

        # ── detect crystal system from lattice parameters ─────────────────────
        def _near(x, y, tol=0.5):
            return abs(x - y) < tol
        def _ang90(x, tol=0.5):
            return _near(x, 90.0, tol)

        if _near(a, b) and _near(b, c) and _ang90(al) and _ang90(be) and _ang90(ga):
            cs = "Cubic"
        elif _near(a, b) and _ang90(al) and _ang90(be) and _near(ga, 120.0):
            cs = "Hexagonal"
        elif _near(a, b) and _near(b, c) and _near(al, be) and _near(be, ga) and not _ang90(al):
            cs = "Rhombohedral"
        elif _near(a, b) and _ang90(al) and _ang90(be) and _ang90(ga):
            cs = "Tetragonal"
        elif _ang90(al) and _ang90(be) and _ang90(ga):
            cs = "Orthorhombic"
        elif _ang90(al) and _ang90(ga):
            cs = "Monoclinic"
        else:
            cs = "Triclinic"

        # ── detect Bravais centering from space-group symbol in CIF ───────────
        bravais = "P"
        try:
            sg_info = atoms.info.get("spacegroup", None)
            if sg_info is not None:
                sg_str = str(sg_info).strip()
                first = sg_str[0].upper()
                if first in "PIFCABR":
                    bravais = first
        except Exception:
            pass

        return dict(a=a, b=b, c=c, al=al, be=be, ga=ga,
                    cs_name=cs, bravais=bravais)
    except Exception:
        return None


def try_read_cif_atoms(cif_path):
    """Read atomic fractional coordinates from a .cif using ASE.

    Returns a DataFrame with columns [label, element, u, v, w, occ, Uiso]
    suitable for loading into the Structure Factors atom editor, or None on
    failure.  Occupancies default to 1.0 and Uiso to 0.005 Å² unless the CIF
    contains explicit values (read via atoms.info when available).
    """
    try:
        from ase.io import read as ase_read
        atoms = ase_read(cif_path)
        scaled = atoms.get_scaled_positions()   # shape (N, 3), fractional
        syms   = atoms.get_chemical_symbols()

        # Try to pull occupancies / Uiso from atoms.info arrays (ASE ≥ 3.22
        # stores these when reading CIF with spacegroup info)
        _occ_arr  = atoms.info.get("occupancy",  None)
        _uiso_arr = atoms.info.get("U_iso_or_equiv", None)

        rows = []
        elem_count = {}
        for i, (sym, (u, v, w)) in enumerate(zip(syms, scaled)):
            elem_count[sym] = elem_count.get(sym, 0) + 1
            lbl = f"{sym}{elem_count[sym]}"

            occ  = 1.0
            uiso = 0.005
            if _occ_arr is not None:
                try:  occ  = float(_occ_arr[i])
                except Exception: pass
            if _uiso_arr is not None:
                try:  uiso = float(_uiso_arr[i])
                except Exception: pass

            rows.append({
                "label":   lbl,
                "element": sym,
                "u":  float(u) % 1.0,
                "v":  float(v) % 1.0,
                "w":  float(w) % 1.0,
                "occ":  occ,
                "Uiso": uiso,
            })
        if not rows:
            return None
        return pd.DataFrame(rows)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  STRUCTURE FACTOR HELPERS
# ══════════════════════════════════════════════════════════════════════════════

# Cromer-Mann (9-coeff) atomic form-factor data — International Tables vol. C, Table 6.1.1.4
# f(s) = Σ_{i=1..4} a_i·exp(-b_i·s²) + c   where  s = sinθ/λ = |Q|_cryst / 2
_CM_FF = {
    "H":  ([0.4899, 0.2620, 0.1968, 0.0499], [20.659,  7.740, 49.552,  2.202], 0.00130),
    "C":  ([2.3100, 1.0200, 1.5886, 0.8650], [20.844, 10.208,  0.569, 51.651], 0.21560),
    "N":  ([12.213, 3.1322, 2.0125, 1.1663], [ 0.006,  9.893, 28.997,  0.583],-11.529),
    "O":  ([3.0485, 2.2868, 1.5463, 0.8670], [13.277,  5.701,  0.324, 32.909], 0.25080),
    "Na": ([8.2186, 7.4398, 1.0519, 0.8659], [12.795,  0.779, 24.284, 98.560], 1.42280),
    "Mg": ([7.0600, 0.3776, 5.6890, 3.9676], [ 0.094, 21.350,  2.277, 18.700], 0.85700),
    "Al": ([6.4202, 1.9002, 1.5936, 1.9646], [ 3.039,  0.743, 31.547, 85.089], 1.11510),
    "Si": ([6.2915, 3.0353, 1.9891, 1.5410], [ 2.439, 32.334,  0.679, 81.694], 1.14070),
    "P":  ([6.4345, 4.1791, 1.7800, 1.4908], [ 1.907, 27.157,  0.527, 68.164], 1.11490),
    "S":  ([6.9053, 5.2034, 1.4379, 1.5863], [ 1.468, 22.215,  0.254, 56.172], 0.86690),
    "Ca": ([8.6266, 7.3873, 1.5899, 1.0211], [10.442,  0.660, 85.748,178.437], 1.37510),
    "Sc": ([9.1890, 7.3679, 1.6409, 1.4680], [ 9.021,  0.573,136.108, 51.353], 1.33290),
    "Ti": ([9.7595, 7.3558, 1.6991, 1.9021], [ 7.851,  0.500, 35.634,116.105], 1.28070),
    "V":  ([10.297, 7.3511, 2.0703, 2.0571], [ 6.866,  0.439, 26.894,102.478], 1.21990),
    "Cr": ([10.641, 7.3537, 3.3240, 1.4922], [ 6.104,  0.392, 20.263, 98.740], 1.18320),
    "Mn": ([11.282, 7.3573, 3.5549, 2.3500], [ 5.341,  0.343, 17.867, 83.754], 1.03690),
    "Fe": ([11.770, 7.3573, 3.5220, 2.3045], [ 4.761,  0.307, 15.354, 76.881], 1.03690),
    "Co": ([12.284, 7.3409, 4.0034, 2.3488], [ 4.279,  0.278, 13.536, 71.169], 1.01180),
    "Ni": ([12.838, 7.2920, 4.4438, 2.3800], [ 3.879,  0.257, 12.176, 66.342], 1.03410),
    "Cu": ([13.338, 7.1676, 5.6158, 1.6735], [ 3.583,  0.247, 11.397, 64.813], 1.19100),
    "Zn": ([14.074, 7.0318, 5.1652, 2.4100], [ 3.266,  0.233, 10.316, 58.710], 1.30410),
    "Ga": ([15.235, 6.7006, 4.3591, 2.9623], [ 3.067,  0.241, 10.781, 61.414], 1.71890),
    "Ge": ([16.082, 6.3747, 3.7068, 3.6830], [ 2.851,  0.252, 11.447, 54.762], 2.13130),
    "Sr": ([17.566, 9.8184, 5.4220, 2.6694], [ 1.556, 14.099,  0.166,132.376], 2.50640),
    "Y":  ([17.776, 10.295, 5.7259, 3.2658], [ 1.403, 12.801,  0.126,104.354], 1.91200),
    "Zr": ([17.877, 10.948, 5.4176, 3.6572], [ 1.276, 11.916,  0.118, 87.663], 2.06929),
    "Nb": ([17.614, 12.014, 4.0418, 3.5335], [ 1.189, 11.766,  0.205, 69.796], 3.75591),
    "Mo": ([3.7025, 17.236, 12.888, 3.7429], [ 0.277,  1.096, 11.004, 61.658], 4.38750),
    "Ba": ([20.336, 19.297, 10.888, 5.2067], [ 3.216,  0.276, 20.207,167.202], 3.21690),
    "La": ([20.578, 19.599, 11.373, 3.2872], [ 3.098,  0.239, 18.773,133.124], 2.14678),
    "Ce": ([21.167, 19.770, 11.851, 3.3305], [ 2.812,  0.227, 17.608,127.113], 1.86264),
    "Pr": ([22.044, 19.669, 12.385, 2.8240], [ 2.774,  0.222, 16.767,143.644], 2.05820),
    "Nd": ([22.685, 19.685, 12.774, 2.8514], [ 2.662,  0.211, 15.885,137.903], 1.98486),
    "Sm": ([24.004, 19.426, 13.440, 2.8960], [ 2.473,  0.196, 14.400,128.007], 2.20963),
    "Eu": ([24.627, 19.089, 13.760, 2.9227], [ 2.388,  0.194, 13.755,123.174], 2.57450),
    "Gd": ([25.071, 19.080, 13.852, 3.5455], [ 2.253,  0.182, 12.933,101.398], 2.41960),
    "Tb": ([25.898, 18.219, 14.317, 2.9535], [ 2.243,  0.196, 12.665,115.362], 3.58324),
    "Dy": ([26.507, 17.638, 14.560, 2.9658], [ 2.180,  0.202, 12.190,111.874], 4.29728),
    "Ho": ([26.905, 17.294, 14.558, 3.6384], [ 2.071,  0.198, 11.441, 92.657], 4.56796),
    "Er": ([27.656, 16.429, 14.978, 2.9823], [ 2.074,  0.224, 11.360,105.703], 5.92046),
    "Yb": ([28.948, 15.221, 15.100, 3.7160], [ 1.902,  9.985,  0.261, 84.330], 7.97628),
    "Lu": ([28.524, 15.889, 15.373, 2.9781], [ 1.803,  9.286,  0.212, 76.641], 7.84940),
    "Hf": ([29.144, 15.173, 14.759, 4.3001], [ 1.833,  9.600,  0.275, 72.029], 8.58154),
    "Ta": ([29.202, 15.229, 14.514, 4.7649], [ 1.773,  9.370,  0.296, 63.364], 9.24354),
    "W":  ([29.082, 15.430, 14.433, 5.1198], [ 1.720,  9.226,  0.322, 57.056], 9.88750),
    "Pb": ([31.062, 13.064, 18.442, 5.9696], [ 0.690,  2.358,  8.618, 47.258],13.4118),
    "Bi": ([33.369, 12.951, 16.588, 6.4692], [ 0.704,  2.924,  8.794, 48.009],13.5782),
}

# ── Neutron coherent scattering lengths b_coh (fm) ────────────────────────────
# Source: NIST neutron scattering lengths table (https://www.ncnr.nist.gov/resources/n-lengths/)
# Natural-isotope averages.  Elements with large imaginary parts are noted.
_NEUTRON_B = {
    "H":  -3.7390, "D":   6.671,  "C":   6.6460, "N":   9.3600,
    "O":   5.8030, "F":   5.6540, "Na":  3.6300, "Mg":  5.3750,
    "Al":  3.4490, "Si":  4.1491, "P":   5.1300, "S":   2.8470,
    "Ca":  4.7000, "Sc": 12.290,  "Ti": -3.4380, "V":  -0.3824,
    "Cr":  3.6350, "Mn": -3.7300, "Fe":  9.4500, "Co":  2.4900,
    "Ni": 10.3000, "Cu":  7.7180, "Zn":  5.6800, "Ga":  7.2880,
    "Ge":  8.1850, "Sr":  7.0200, "Y":   7.7500, "Zr":  7.1600,
    "Nb":  7.0540, "Mo":  6.7150, "Ba":  5.0700, "La":  8.2400,
    "Ce":  4.8400, "Pr":  4.5800, "Nd":  7.6900,
    "Sm":  0.8000,   # ⚠ large absorption σ_abs ≈ 5922 barn
    "Eu":  7.2200,
    "Gd":  6.5000,   # ⚠ very large absorption σ_abs ≈ 49700 barn; b_coh is complex
    "Tb":  7.3800, "Dy": 16.900,  "Ho":  8.0100, "Er":  7.7900,
    "Yb": 12.430,  "Lu":  7.2100, "Hf":  7.7700, "Ta":  6.9100,
    "W":   4.8600, "Pb":  9.4050, "Bi":  8.5320,
}


def atomic_form_factor(element: str, s: np.ndarray) -> np.ndarray:
    """Cromer-Mann f(s), s = sinθ/λ.  Falls back to Z if element unknown."""
    el = element.strip().capitalize()
    if el in _CM_FF:
        a, b, c = _CM_FF[el]
        return sum(a[i] * np.exp(-b[i] * s**2) for i in range(4)) + c
    # rough fallback: f ≈ Z·exp(-3s²)
    _z_approx = {"H":1,"He":2,"Li":3,"Be":4,"B":5,"F":9,"Cl":17,"Br":35,"I":53,
                 "K":19,"Rb":37,"Cs":55,"As":33,"Se":34,"In":49,"Sn":50,"Sb":51,
                 "Te":52,"Xe":54,"Ru":44,"Rh":45,"Pd":46,"Ag":47,"Cd":48}
    z = _z_approx.get(el, 10)
    return z * np.exp(-3 * s**2)


def compute_structure_factors(atoms_df: pd.DataFrame,
                               hkl_df: pd.DataFrame,
                               scattering_type: str = "xray") -> np.ndarray:
    """
    Compute complex structure factor F(hkl) for each reflection.

    X-ray (scattering_type='xray'):
        F(hkl) = Σ_j  occ_j · f_j(s) · exp(-B_j·s²) · exp(2πi(h·u_j+k·v_j+l·w_j))
        f_j(s) : Cromer-Mann form factors (IT vol. C Table 6.1.1.4)
        s = sinθ/λ = |Q|_cryst / 2   (no 2π, Busing-Levy convention)

    Neutron (scattering_type='neutron'):
        F(hkl) = Σ_j  occ_j · b_coh_j · exp(-B_j·s²) · exp(2πi(h·u_j+k·v_j+l·w_j))
        b_coh_j : NIST coherent scattering length (fm, Q-independent)

    Debye-Waller: B_j = 8π²·U_iso  (U_iso in Å²)
    """
    h  = hkl_df["h"].values.astype(float)
    k  = hkl_df["k"].values.astype(float)
    lv = hkl_df["l"].values.astype(float)
    absQ = hkl_df["|Q| (Å⁻¹)"].values          # crystallographic = 1/d
    s    = absQ / 2.0                            # sinθ/λ = 1/(2d)
    use_neutron = (scattering_type.lower() == "neutron")

    F = np.zeros(len(hkl_df), dtype=complex)
    for _, atom in atoms_df.iterrows():
        el   = str(atom.get("element", "O")).strip().capitalize()
        u_f  = float(atom.get("u", 0.0))
        v_f  = float(atom.get("v", 0.0))
        w_f  = float(atom.get("w", 0.0))
        occ  = float(atom.get("occ", 1.0))
        uiso = float(atom.get("Uiso", 0.005))
        B_dw = 8.0 * np.pi**2 * uiso            # Debye-Waller B-factor (Å²)
        if use_neutron:
            # b_coh in fm — Q-independent (use as array broadcast)
            fj = np.full(len(hkl_df),
                         _NEUTRON_B.get(el, 0.0), dtype=float)
        else:
            fj = atomic_form_factor(el, s)
        Tj   = np.exp(-B_dw * s**2)             # Debye-Waller factor
        phi  = 2.0 * np.pi * (h*u_f + k*v_f + lv*w_f)
        F   += occ * fj * Tj * np.exp(1j * phi)
    return F


def compute_powder_profile(tth_peaks: np.ndarray, intensities: np.ndarray,
                            fwhm_deg: float = 0.15,
                            n_points: int = 3000) -> tuple:
    """
    Convolve a set of delta-function (stick) intensities with a Gaussian to
    produce a continuous powder diffraction profile.  Equivalent to
    xtl.Plot.simulate_powder().

    Parameters
    ----------
    tth_peaks   : 1-D array of 2θ peak positions (degrees)
    intensities : 1-D array of peak intensities (same length as tth_peaks)
    fwhm_deg    : Full-width at half-maximum of the Gaussian peak shape (°)
    n_points    : Number of evenly-spaced points in the output profile

    Returns
    -------
    tth_axis : np.ndarray  —  continuous 2θ axis (degrees)
    profile  : np.ndarray  —  normalised intensity (0 … 100 %)
    """
    if len(tth_peaks) == 0:
        return np.array([0., 180.]), np.array([0., 0.])
    tth_min   = max(0.2,  tth_peaks.min() - 3.0 * fwhm_deg)
    tth_max   = min(179.8, tth_peaks.max() + 3.0 * fwhm_deg)
    tth_axis  = np.linspace(tth_min, tth_max, n_points)
    sigma     = fwhm_deg / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    profile   = np.zeros(n_points)
    for t0, I0 in zip(tth_peaks, intensities):
        profile += I0 * np.exp(-0.5 * ((tth_axis - t0) / sigma) ** 2)
    peak = profile.max()
    if peak > 0:
        profile = 100.0 * profile / peak
    return tth_axis, profile


def apply_symop_str(op_str: str, u: float, v: float, w: float):
    """Evaluate a symmetry operation like 'x+1/2,-y,z' at (u,v,w)."""
    try:
        parts = [p.strip() for p in op_str.split(",")]
        if len(parts) != 3:
            return None
        result = []
        for p in parts:
            val = eval(p, {"__builtins__": {}}, {"x": u, "y": v, "z": w})
            result.append(float(val) % 1.0)
        return tuple(result)
    except Exception:
        return None


def expand_by_symmetry(atoms_df: pd.DataFrame, symops_text: str,
                       tol: float = 1e-3) -> pd.DataFrame:
    """Generate all symmetry-equivalent atomic positions from the asymmetric unit."""
    ops  = [ln.strip() for ln in symops_text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    rows = []
    for _, atom in atoms_df.iterrows():
        u, v, w = float(atom["u"]), float(atom["v"]), float(atom["w"])
        seen: set = set()
        for op in ops:
            res = apply_symop_str(op, u, v, w)
            if res is None:
                continue
            key = tuple(round(x / tol) for x in res)
            if key not in seen:
                seen.add(key)
                rows.append({
                    "label":   str(atom.get("label", "?")),
                    "element": str(atom.get("element", "?")),
                    "u": res[0], "v": res[1], "w": res[2],
                    "occ":  float(atom.get("occ",  1.0)),
                    "Uiso": float(atom.get("Uiso", 0.005)),
                    "symop": op,
                })
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(columns=["label","element","u","v","w","occ","Uiso","symop"])


# ── Direct-lattice matrix (fractional → Cartesian Å) ─────────────────────────
def direct_lattice_matrix(a, b, c, alpha_deg, beta_deg, gamma_deg):
    """M such that M @ [u,v,w]ᵀ = [x,y,z]ᵀ in Å.
    Convention: a along x, b in xy-plane (same as standard crystallographic)."""
    al = np.radians(alpha_deg); be = np.radians(beta_deg); ga = np.radians(gamma_deg)
    ca, cb, cg, sg = np.cos(al), np.cos(be), np.cos(ga), np.sin(ga)
    V = a * b * c * np.sqrt(max(1.0 - ca**2 - cb**2 - cg**2 + 2*ca*cb*cg, 1e-30))
    return np.array([
        [a,     b * cg,   c * cb              ],
        [0.0,   b * sg,   c * (ca - cb*cg)/sg ],
        [0.0,   0.0,      V / (a * b * sg)    ],
    ])


# ── CPK-like element colours (hex) and van-der-Waals-ish radii (Å) ────────────
ELEMENT_COLORS = {
    "H":"#ffffff","Li":"#cc80ff","Be":"#c2ff00","B":"#ffb5b5","C":"#909090",
    "N":"#3050f8","O":"#ff0d0d","F":"#90e050","Na":"#ab5cf2","Mg":"#8aff00",
    "Al":"#bfa6a6","Si":"#f0c8a0","P":"#ff8000","S":"#ffff30","Cl":"#1ff01f",
    "K":"#8f40d4","Ca":"#3dff00","Sc":"#e6e6e6","Ti":"#bfc2c7","V":"#a6a6ab",
    "Cr":"#8a99c7","Mn":"#9c7ac7","Fe":"#e06633","Co":"#f090a0","Ni":"#50d050",
    "Cu":"#c88033","Zn":"#7d80b0","Ga":"#c28f8f","Ge":"#668f8f","Sr":"#00ff00",
    "Y":"#94ffff","Zr":"#94e0e0","Nb":"#73c2c9","Mo":"#54b5b5","Ba":"#00c900",
    "La":"#70d4ff","Ce":"#ffffc7","Pr":"#d9ffc7","Nd":"#c7ffc7","Sm":"#8fffc7",
    "Eu":"#61ffc7","Gd":"#45ffc7","Tb":"#30ffc7","Dy":"#1fffc7","Ho":"#00ff9c",
    "Er":"#00e675","Yb":"#00bf38","Lu":"#00ab24","Hf":"#4dc2ff","Ta":"#4da6ff",
    "W":"#2194d6","Pb":"#575961","Bi":"#9e4fb5",
}
_EL_DEFAULT_COLOR = "#ff69b4"   # hot-pink fallback for unknown elements

ELEMENT_RADII = {   # approximate covalent/ionic radii in Å (for bubble size)
    "H":0.31,"C":0.77,"N":0.75,"O":0.73,"Al":1.18,"Si":1.11,"P":1.06,"S":1.02,
    "Ca":1.74,"Sc":1.44,"Ti":1.36,"V":1.25,"Cr":1.27,"Mn":1.39,"Fe":1.25,
    "Co":1.26,"Ni":1.24,"Cu":1.28,"Zn":1.22,"Ga":1.22,"Ge":1.20,"Sr":1.91,
    "Y":1.62,"Zr":1.45,"Nb":1.34,"Mo":1.30,"Ba":1.98,"La":1.69,"Ce":1.65,
    "Nd":1.64,"Sm":1.62,"Eu":1.85,"Gd":1.61,"Tb":1.59,"Dy":1.59,"Ho":1.58,
    "Er":1.57,"Yb":1.70,"Lu":1.56,"Hf":1.44,"Ta":1.34,"W":1.30,"Pb":1.54,
    "Bi":1.52,"Na":1.54,"Mg":1.36,"K":1.96,"Li":1.28,
}
_EL_DEFAULT_RADIUS = 1.0


# ── Default atom basis (SrTiO3, Pm-3m — all atoms listed in full unit cell) ──
_DEFAULT_ATOMS = pd.DataFrame([
    {"label": "Sr1", "element": "Sr", "u": 0.0, "v": 0.0, "w": 0.0,
     "occ": 1.0, "Uiso": 0.005},
    {"label": "Ti1", "element": "Ti", "u": 0.5, "v": 0.5, "w": 0.5,
     "occ": 1.0, "Uiso": 0.005},
    {"label": "O1",  "element": "O",  "u": 0.5, "v": 0.5, "w": 0.0,
     "occ": 1.0, "Uiso": 0.008},
    {"label": "O2",  "element": "O",  "u": 0.5, "v": 0.0, "w": 0.5,
     "occ": 1.0, "Uiso": 0.008},
    {"label": "O3",  "element": "O",  "u": 0.0, "v": 0.5, "w": 0.5,
     "occ": 1.0, "Uiso": 0.008},
])

# ── Symmetry operation presets (most common space groups for oxide thin films) ─
_SYMOP_PRESETS = {
    "P1 (#1)  —  no symmetry": "x,y,z",
    "P-1 (#2)  —  inversion centre": (
        "x,y,z\n"
        "-x,-y,-z"
    ),
    "Pm-3m (#221)  —  cubic perovskite (SrTiO3, BaTiO3)": (
        "x,y,z\n-x,-y,z\n-x,y,-z\nx,-y,-z\n"
        "z,x,y\nz,-x,-y\n-z,-x,y\n-z,x,-y\n"
        "y,z,x\n-y,z,-x\ny,-z,-x\n-y,-z,x\n"
        "y,x,-z\n-y,-x,-z\ny,-x,z\n-y,x,z\n"
        "x,z,-y\n-x,z,y\n-x,-z,-y\nx,-z,y\n"
        "z,y,-x\nz,-y,x\n-z,y,x\n-z,-y,-x\n"
        "-x,-y,-z\nx,y,-z\nx,-y,z\n-x,y,z\n"
        "-z,-x,-y\n-z,x,y\nz,x,-y\nz,-x,y\n"
        "-y,-z,-x\ny,-z,x\n-y,z,x\ny,z,-x\n"
        "-y,-x,z\ny,x,z\n-y,x,-z\ny,-x,-z\n"
        "-x,-z,y\nx,-z,-y\nx,z,y\n-x,z,-y\n"
        "-z,-y,x\n-z,y,-x\nz,-y,-x\nz,y,x"
    ),
    "Pnma (#62)  —  orthorhombic (GdScO3, SrRuO3, NdNiO3)": (
        "x,y,z\n"
        "-x+1/2,-y,z+1/2\n"
        "-x,y+1/2,-z\n"
        "x+1/2,-y+1/2,-z+1/2\n"
        "-x,-y,-z\n"
        "x+1/2,y,-z+1/2\n"
        "x,-y+1/2,z\n"
        "-x+1/2,y+1/2,z+1/2"
    ),
    "I4/mmm (#139)  —  body-centred tetragonal (SrVO3 bulk, La2CuO4)": (
        "x,y,z\n-x,-y,z\n-y,x,z\ny,-x,z\n"
        "-x,y,-z\nx,-y,-z\ny,x,-z\n-y,-x,-z\n"
        "-x,-y,-z\nx,y,-z\ny,-x,-z\n-y,x,-z\n"
        "x,-y,z\n-x,y,z\n-y,-x,z\ny,x,z\n"
        "x+1/2,y+1/2,z+1/2\n-x+1/2,-y+1/2,z+1/2\n"
        "-y+1/2,x+1/2,z+1/2\ny+1/2,-x+1/2,z+1/2\n"
        "-x+1/2,y+1/2,-z+1/2\nx+1/2,-y+1/2,-z+1/2\n"
        "y+1/2,x+1/2,-z+1/2\n-y+1/2,-x+1/2,-z+1/2\n"
        "-x+1/2,-y+1/2,-z+1/2\nx+1/2,y+1/2,-z+1/2\n"
        "y+1/2,-x+1/2,-z+1/2\n-y+1/2,x+1/2,-z+1/2\n"
        "x+1/2,-y+1/2,z+1/2\n-x+1/2,y+1/2,z+1/2\n"
        "-y+1/2,-x+1/2,z+1/2\ny+1/2,x+1/2,z+1/2"
    ),
    "P4/mmm (#123)  —  simple tetragonal": (
        "x,y,z\n-x,-y,z\n-y,x,z\ny,-x,z\n"
        "-x,y,-z\nx,-y,-z\ny,x,-z\n-y,-x,-z\n"
        "-x,-y,-z\nx,y,-z\ny,-x,-z\n-y,x,-z\n"
        "x,-y,z\n-x,y,z\n-y,-x,z\ny,x,z"
    ),
    "R-3c (#167)  —  rhombohedral (LaAlO3, Al2O3) — hex axes": (
        "x,y,z\n-y,x-y,z\n-x+y,-x,z\n"
        "-y,-x,z+1/2\nx,x-y,z+1/2\n-x+y,y,z+1/2\n"
        "-x,-y,-z\ny,-x+y,-z\nx-y,x,-z\n"
        "y,x,-z+1/2\n-x,-x+y,-z+1/2\nx-y,-y,-z+1/2\n"
        # R-centering +2/3,+1/3,+1/3
        "x+2/3,y+1/3,z+1/3\n-y+2/3,x-y+1/3,z+1/3\n-x+y+2/3,-x+1/3,z+1/3\n"
        "-y+2/3,-x+1/3,z+5/6\nx+2/3,x-y+1/3,z+5/6\n-x+y+2/3,y+1/3,z+5/6\n"
        "-x+2/3,-y+1/3,-z+1/3\ny+2/3,-x+y+1/3,-z+1/3\nx-y+2/3,x+1/3,-z+1/3\n"
        "y+2/3,x+1/3,-z+5/6\n-x+2/3,-x+y+1/3,-z+5/6\nx-y+2/3,-y+1/3,-z+5/6\n"
        # R-centering +1/3,+2/3,+2/3
        "x+1/3,y+2/3,z+2/3\n-y+1/3,x-y+2/3,z+2/3\n-x+y+1/3,-x+2/3,z+2/3\n"
        "-y+1/3,-x+2/3,z+7/6\nx+1/3,x-y+2/3,z+7/6\n-x+y+1/3,y+2/3,z+7/6\n"
        "-x+1/3,-y+2/3,-z+2/3\ny+1/3,-x+y+2/3,-z+2/3\nx-y+1/3,x+2/3,-z+2/3\n"
        "y+1/3,x+2/3,-z+7/6\n-x+1/3,-x+y+2/3,-z+7/6\nx-y+1/3,-y+2/3,-z+7/6"
    ),
    "Fm-3m (#225)  —  FCC / rock salt (SrO, MgO, NiO)": (
        # Point-group ops (m-3m = 48)
        "x,y,z\n-x,-y,z\n-x,y,-z\nx,-y,-z\n"
        "z,x,y\nz,-x,-y\n-z,-x,y\n-z,x,-y\n"
        "y,z,x\n-y,z,-x\ny,-z,-x\n-y,-z,x\n"
        "y,x,-z\n-y,-x,-z\ny,-x,z\n-y,x,z\n"
        "x,z,-y\n-x,z,y\n-x,-z,-y\nx,-z,y\n"
        "z,y,-x\nz,-y,x\n-z,y,x\n-z,-y,-x\n"
        "-x,-y,-z\nx,y,-z\nx,-y,z\n-x,y,z\n"
        "-z,-x,-y\n-z,x,y\nz,x,-y\nz,-x,y\n"
        "-y,-z,-x\ny,-z,x\n-y,z,x\ny,z,-x\n"
        "-y,-x,z\ny,x,z\n-y,x,-z\ny,-x,-z\n"
        "-x,-z,y\nx,-z,-y\nx,z,y\n-x,z,-y\n"
        "-z,-y,x\n-z,y,-x\nz,-y,-x\nz,y,x\n"
        # F-centering: +0,+1/2,+1/2
        "x,y+1/2,z+1/2\n-x,-y+1/2,z+1/2\n-x,y+1/2,-z+1/2\nx,-y+1/2,-z+1/2\n"
        "z,x+1/2,y+1/2\nz,-x+1/2,-y+1/2\n-z,-x+1/2,y+1/2\n-z,x+1/2,-y+1/2\n"
        "y,z+1/2,x+1/2\n-y,z+1/2,-x+1/2\ny,-z+1/2,-x+1/2\n-y,-z+1/2,x+1/2\n"
        "y,x+1/2,-z+1/2\n-y,-x+1/2,-z+1/2\ny,-x+1/2,z+1/2\n-y,x+1/2,z+1/2\n"
        "x,z+1/2,-y+1/2\n-x,z+1/2,y+1/2\n-x,-z+1/2,-y+1/2\nx,-z+1/2,y+1/2\n"
        "z,y+1/2,-x+1/2\nz,-y+1/2,x+1/2\n-z,y+1/2,x+1/2\n-z,-y+1/2,-x+1/2\n"
        "-x,-y+1/2,-z+1/2\nx,y+1/2,-z+1/2\nx,-y+1/2,z+1/2\n-x,y+1/2,z+1/2\n"
        "-z,-x+1/2,-y+1/2\n-z,x+1/2,y+1/2\nz,x+1/2,-y+1/2\nz,-x+1/2,y+1/2\n"
        "-y,-z+1/2,-x+1/2\ny,-z+1/2,x+1/2\n-y,z+1/2,x+1/2\ny,z+1/2,-x+1/2\n"
        "-y,-x+1/2,z+1/2\ny,x+1/2,z+1/2\n-y,x+1/2,-z+1/2\ny,-x+1/2,-z+1/2\n"
        "-x,-z+1/2,y+1/2\nx,-z+1/2,-y+1/2\nx,z+1/2,y+1/2\n-x,z+1/2,-y+1/2\n"
        "-z,-y+1/2,x+1/2\n-z,y+1/2,-x+1/2\nz,-y+1/2,-x+1/2\nz,y+1/2,x+1/2\n"
        # F-centering: +1/2,+0,+1/2
        "x+1/2,y,z+1/2\n-x+1/2,-y,z+1/2\n-x+1/2,y,-z+1/2\nx+1/2,-y,-z+1/2\n"
        "z+1/2,x,y+1/2\nz+1/2,-x,-y+1/2\n-z+1/2,-x,y+1/2\n-z+1/2,x,-y+1/2\n"
        "y+1/2,z,x+1/2\n-y+1/2,z,-x+1/2\ny+1/2,-z,-x+1/2\n-y+1/2,-z,x+1/2\n"
        "y+1/2,x,-z+1/2\n-y+1/2,-x,-z+1/2\ny+1/2,-x,z+1/2\n-y+1/2,x,z+1/2\n"
        "x+1/2,z,-y+1/2\n-x+1/2,z,y+1/2\n-x+1/2,-z,-y+1/2\nx+1/2,-z,y+1/2\n"
        "z+1/2,y,-x+1/2\nz+1/2,-y,x+1/2\n-z+1/2,y,x+1/2\n-z+1/2,-y,-x+1/2\n"
        "-x+1/2,-y,-z+1/2\nx+1/2,y,-z+1/2\nx+1/2,-y,z+1/2\n-x+1/2,y,z+1/2\n"
        "-z+1/2,-x,-y+1/2\n-z+1/2,x,y+1/2\nz+1/2,x,-y+1/2\nz+1/2,-x,y+1/2\n"
        "-y+1/2,-z,-x+1/2\ny+1/2,-z,x+1/2\n-y+1/2,z,x+1/2\ny+1/2,z,-x+1/2\n"
        "-y+1/2,-x,z+1/2\ny+1/2,x,z+1/2\n-y+1/2,x,-z+1/2\ny+1/2,-x,-z+1/2\n"
        "-x+1/2,-z,y+1/2\nx+1/2,-z,-y+1/2\nx+1/2,z,y+1/2\n-x+1/2,z,-y+1/2\n"
        "-z+1/2,-y,x+1/2\n-z+1/2,y,-x+1/2\nz+1/2,-y,-x+1/2\nz+1/2,y,x+1/2\n"
        # F-centering: +1/2,+1/2,+0
        "x+1/2,y+1/2,z\n-x+1/2,-y+1/2,z\n-x+1/2,y+1/2,-z\nx+1/2,-y+1/2,-z\n"
        "z+1/2,x+1/2,y\nz+1/2,-x+1/2,-y\n-z+1/2,-x+1/2,y\n-z+1/2,x+1/2,-y\n"
        "y+1/2,z+1/2,x\n-y+1/2,z+1/2,-x\ny+1/2,-z+1/2,-x\n-y+1/2,-z+1/2,x\n"
        "y+1/2,x+1/2,-z\n-y+1/2,-x+1/2,-z\ny+1/2,-x+1/2,z\n-y+1/2,x+1/2,z\n"
        "x+1/2,z+1/2,-y\n-x+1/2,z+1/2,y\n-x+1/2,-z+1/2,-y\nx+1/2,-z+1/2,y\n"
        "z+1/2,y+1/2,-x\nz+1/2,-y+1/2,x\n-z+1/2,y+1/2,x\n-z+1/2,-y+1/2,-x\n"
        "-x+1/2,-y+1/2,-z\nx+1/2,y+1/2,-z\nx+1/2,-y+1/2,z\n-x+1/2,y+1/2,z\n"
        "-z+1/2,-x+1/2,-y\n-z+1/2,x+1/2,y\nz+1/2,x+1/2,-y\nz+1/2,-x+1/2,y\n"
        "-y+1/2,-z+1/2,-x\ny+1/2,-z+1/2,x\n-y+1/2,z+1/2,x\ny+1/2,z+1/2,-x\n"
        "-y+1/2,-x+1/2,z\ny+1/2,x+1/2,z\n-y+1/2,x+1/2,-z\ny+1/2,-x+1/2,-z\n"
        "-x+1/2,-z+1/2,y\nx+1/2,-z+1/2,-y\nx+1/2,z+1/2,y\n-x+1/2,z+1/2,-y\n"
        "-z+1/2,-y+1/2,x\n-z+1/2,y+1/2,-x\nz+1/2,-y+1/2,-x\nz+1/2,y+1/2,x"
    ),
    "Custom  —  type your own": "",
}


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # ── Branded header ────────────────────────────────────────────────────────
    _dk = st.session_state["dark_mode"]
    _hdr_bg  = "linear-gradient(135deg, #dc2626 0%, #b91c1c 100%)" if not _dk \
               else "linear-gradient(135deg, #b91c1c 0%, #991b1b 100%)"
    # ── CHESS logo (loaded from beamline filesystem at runtime) ───────────────
    _LOGO_PATH = "/nfs/chess/id4baux/digital_twin/chesslogo.png"
    if os.path.isfile(_LOGO_PATH):
        st.image(_LOGO_PATH, use_container_width=True)
    else:
        # Fallback text badge when logo file is not accessible
        st.markdown(
            "<div style='text-align:center; font-size:0.8rem; "
            "color:rgba(128,128,128,0.8); padding:0.2rem 0 0.4rem;'>"
            "CHESS · QM2</div>",
            unsafe_allow_html=True,
        )

    st.markdown(f"""
<div style="
    background: {_hdr_bg};
    border-radius: 12px;
    padding: 1rem 1.1rem 0.8rem;
    margin-bottom: 0.6rem;
    ">
  <div style="color:#ffffff; font-size:1.05rem; font-weight:800;
              letter-spacing:-0.02em; margin-bottom:0.15rem;">
    Digital Twin
  </div>
  <div style="color:rgba(255,255,255,0.85); font-size:0.78rem; font-weight:600;
              margin-bottom:0.1rem;">
    Quantum Materials Beamline
  </div>
  <div style="color:rgba(255,255,255,0.65); font-size:0.68rem; font-weight:400;
              letter-spacing:0.04em; text-transform:uppercase;">
    CHESS QM2 Beamline
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Theme toggle ──────────────────────────────────────────────────────────
    def _on_theme_change():
        st.session_state["dark_mode"] = st.session_state["_dark_toggle_key"]

    _tog_col1, _tog_col2 = st.columns([3, 2])
    with _tog_col1:
        st.caption("🎨  Appearance")
    with _tog_col2:
        st.toggle(
            "🌙 Dark",
            value=st.session_state["dark_mode"],
            key="_dark_toggle_key",
            on_change=_on_theme_change,
        )
    st.divider()

    # ── ROOT + CIF Browser ────────────────────────────────────────────────────
    st.subheader("🗂️ Data Root & CIF File")
    root_dir = st.text_input("ROOT path", value=ROOT_DEFAULT,
                             help="Base NFS directory to scan for .cif / .poni files")
    root_ok = os.path.isdir(root_dir)
    st.caption("✅ Root accessible" if root_ok else "⚠️ Directory not found")

    # Auto-discover .cif files under ROOT
    _cif_files = []
    if root_ok:
        _cif_files = sorted(_glob.glob(os.path.join(root_dir, "**", "*.cif"), recursive=True))

    cif_quick = None
    if _cif_files:
        cif_quick = st.selectbox(
            "📂 Browse .cif files in ROOT",
            options=["(type path below)"] + _cif_files,
            help=f"{len(_cif_files)} .cif files found under ROOT",
        )

    cif_path_input = st.text_input(
        "Crystal structure (.cif) — optional",
        value=(cif_quick if cif_quick and cif_quick != "(type path below)"
               else os.path.join(ROOT_DEFAULT, "digital_twin/bragg_position_config/GdScO3.cif")),
        help="If ASE is installed, lattice parameters will be auto-loaded from this file.",
    )
    cif_ok = os.path.isfile(cif_path_input)
    st.caption("✅ File found" if cif_ok else "⚠️ File not found")

    # Auto-load lattice params from CIF
    _auto_loaded = None
    if cif_ok:
        if st.button("⬆ Auto-load lattice from .cif", use_container_width=True):
            _auto_loaded = try_read_cif_lattice(cif_path_input)
            if _auto_loaded:
                st.session_state["cif_lattice"] = _auto_loaded
                # Also persist crystal system and Bravais so the selectboxes update
                if "cs_name" in _auto_loaded:
                    st.session_state["cif_cs_name"] = _auto_loaded["cs_name"]
                if "bravais" in _auto_loaded:
                    st.session_state["cif_bravais"] = _auto_loaded["bravais"]
                st.success(
                    f"Lattice loaded: a={_auto_loaded['a']:.4f} b={_auto_loaded['b']:.4f} "
                    f"c={_auto_loaded['c']:.4f} Å  |  "
                    f"α={_auto_loaded['al']:.2f} β={_auto_loaded['be']:.2f} "
                    f"γ={_auto_loaded['ga']:.2f}°  |  "
                    f"System: {_auto_loaded.get('cs_name','?')}  "
                    f"Centering: {_auto_loaded.get('bravais','P')}"
                )
            else:
                st.warning("Could not parse .cif (ASE not installed or parse error).")

    st.divider()

    # ── Crystal system ────────────────────────────────────────────────────────
    st.subheader("🔬 Crystal System")
    _cs_keys = list(CRYSTAL_SYSTEMS.keys())
    _cif_cs  = st.session_state.get("cif_cs_name", "Cubic")
    _cs_idx  = _cs_keys.index(_cif_cs) if _cif_cs in _cs_keys else 0
    cs_name = st.selectbox("Crystal system", _cs_keys, index=_cs_idx)

    _bravais_keys = list(BRAVAIS_LATTICES.keys())
    _bravais_vals = list(BRAVAIS_LATTICES.values())
    _cif_brav     = st.session_state.get("cif_bravais", "P")
    _brav_idx     = _bravais_vals.index(_cif_brav) if _cif_brav in _bravais_vals else 0
    bravais_choice = st.selectbox("Bravais centering", _bravais_keys, index=_brav_idx,
                                  help="Systematic absences from centering will be applied.")
    centering = BRAVAIS_LATTICES[bravais_choice]
    st.divider()

    # ── Lattice parameters ────────────────────────────────────────────────────
    st.subheader("📐 Lattice Parameters")

    preset = st.selectbox("Quick preset", list(LATTICE_PRESETS.keys()), index=0)
    # If CIF was auto-loaded, prefer those values; else use preset
    _cif_lp = st.session_state.get("cif_lattice", None)
    pv = _cif_lp if _cif_lp else LATTICE_PRESETS[preset]

    col_a, col_b = st.columns(2)
    with col_a:
        a = st.number_input("a (Å)", value=float(pv["a"]),
                            min_value=0.5, max_value=50., step=0.001, format="%.4f")
    with col_b:
        if cs_name in ("Cubic", "Rhombohedral", "Tetragonal", "Hexagonal"):
            b = a
            st.number_input("b (Å)", value=a, disabled=True, help="b = a by symmetry")
        else:
            b = st.number_input("b (Å)", value=float(pv["b"]),
                                min_value=0.5, max_value=50., step=0.001, format="%.4f")

    col_c, _ = st.columns(2)
    with col_c:
        if cs_name in ("Cubic", "Rhombohedral"):
            c = a
            st.number_input("c (Å)", value=a, disabled=True, help="c = a by symmetry")
        else:
            c = st.number_input("c (Å)", value=float(pv["c"]),
                                min_value=0.5, max_value=50., step=0.001, format="%.4f")

    st.markdown("**Angles (°)**")
    c1, c2, c3 = st.columns(3)
    with c1:
        if cs_name in ("Cubic","Tetragonal","Orthorhombic","Hexagonal","Monoclinic"):
            alpha = 90.0; st.number_input("α", value=90., disabled=True)
        else:
            alpha = st.number_input("α", value=float(pv["al"]),
                                    min_value=10., max_value=170., step=0.01, format="%.3f")
    with c2:
        if cs_name in ("Cubic","Tetragonal","Orthorhombic","Hexagonal"):
            beta = 90.0; st.number_input("β", value=90., disabled=True)
        elif cs_name == "Rhombohedral":
            beta = alpha; st.number_input("β", value=alpha, disabled=True, help="β = α")
        else:
            beta = st.number_input("β", value=float(pv["be"]),
                                   min_value=10., max_value=170., step=0.01, format="%.3f")
    with c3:
        if cs_name in ("Cubic","Tetragonal","Orthorhombic","Monoclinic"):
            gamma = 90.0; st.number_input("γ", value=90., disabled=True)
        elif cs_name == "Hexagonal":
            gamma = 120.0; st.number_input("γ", value=120., disabled=True)
        elif cs_name == "Rhombohedral":
            gamma = alpha; st.number_input("γ", value=alpha, disabled=True, help="γ = α")
        else:
            gamma = st.number_input("γ", value=float(pv["ga"]),
                                    min_value=10., max_value=170., step=0.01, format="%.3f")
    st.divider()

    # ── X-ray Energy ──────────────────────────────────────────────────────────
    st.subheader("⚡ X-ray Energy")
    en_preset = st.selectbox("Preset", list(ENERGY_PRESETS.keys()), index=1)
    if ENERGY_PRESETS[en_preset] is not None:
        energy_kev = float(ENERGY_PRESETS[en_preset])
        st.number_input("Energy (keV)", value=energy_kev, disabled=True)
    else:
        energy_kev = st.number_input("Energy (keV)", value=20.0, min_value=1., max_value=200., step=0.5)
    wavelength = energy_to_wavelength(energy_kev)
    st.caption(f"λ = {wavelength:.5f} Å  ·  λ/2 = {wavelength/2:.5f} Å")
    ewald_filter = st.checkbox("Ewald sphere filter", value=True,
                               help="Only show reflections with d ≥ λ/2")
    st.divider()

    # ── Detector geometry ─────────────────────────────────────────────────────
    st.subheader("📷 Detector Geometry")

    det_preset_name = st.selectbox(
        "Detector model",
        list(DETECTOR_PRESETS.keys()),
        index=1,          # default: Pilatus 6M
        help="Choose a preset to auto-fill pixel size and detector dimensions. "
             "All values remain editable.",
    )
    _dp = DETECTOR_PRESETS[det_preset_name]

    # Show physical size badge
    _phys_x = _dp["nx"] * _dp["pixel_mm"]
    _phys_y = _dp["ny"] * _dp["pixel_mm"]
    st.caption(
        f"📐 {_dp['nx']} × {_dp['ny']} pixels  ·  "
        f"{_phys_x:.1f} × {_phys_y:.1f} mm  ·  "
        f"pixel = {_dp['pixel_mm']*1000:.1f} µm"
    )

    # Editable pixel size (pre-filled from preset)
    det_pixel_mm = st.number_input(
        "Pixel size (mm)",
        value=float(_dp["pixel_mm"]),
        min_value=0.001, max_value=1.0, step=0.001, format="%.4f",
        help="Physical pixel size in mm. Auto-filled from the preset above.",
    )

    # Detector distance
    det_dist_mm = st.number_input(
        "Sample–detector distance (mm)",
        value=500.0,
        min_value=10.0, max_value=5000.0, step=10.0, format="%.1f",
        help="Distance from sample to detector face (mm).",
    )

    # Beam centre — default to detector centre; max driven by preset shape
    _nx, _ny = int(_dp["nx"]), int(_dp["ny"])
    st.markdown("**Beam centre (pixels)**")
    _bc1, _bc2 = st.columns(2)
    with _bc1:
        det_cx = st.number_input(
            "x  (col)", value=_nx // 2,
            min_value=0, max_value=max(_nx * 2, 4096), step=1,
            help=f"Horizontal beam-centre. Detector width = {_nx} px.",
        )
    with _bc2:
        det_cy = st.number_input(
            "y  (row)", value=_ny // 2,
            min_value=0, max_value=max(_ny * 2, 4096), step=1,
            help=f"Vertical beam-centre. Detector height = {_ny} px.",
        )

    # 2θ ring overlays
    st.markdown("**2θ ring overlays**")
    ring_str = st.text_input(
        "2θ values (°, comma-separated)",
        value="5, 10, 15, 20, 30",
        help="Draw Debye-Scherrer rings at these 2θ angles on the virtual detector.",
    )
    try:
        ring_angles = [float(v.strip()) for v in ring_str.split(",") if v.strip()]
    except ValueError:
        ring_angles = []

    # ── HKL label overlay ─────────────────────────────────────────────────────
    st.markdown("**HKL labels on detector**")
    _hc1, _hc2 = st.columns(2)
    with _hc1:
        show_hkl_labels = st.checkbox(
            "Show (hkl) labels", value=False,
            help="Print Miller indices next to each on-detector reflection.",
        )
    with _hc2:
        hkl_label_size = st.number_input(
            "Label size", value=8, min_value=5, max_value=18, step=1,
            disabled=not show_hkl_labels,
        )

    # ── Beamstop mask ─────────────────────────────────────────────────────────
    st.markdown("**Beamstop mask**")
    _bsc1, _bsc2 = st.columns(2)
    with _bsc1:
        show_beamstop = st.checkbox(
            "Show beamstop", value=True,
            help="Shade the circular beamstop shadow on the virtual detector.",
        )
    with _bsc2:
        beamstop_r_mm = st.number_input(
            "Radius (mm)", value=5.0,
            min_value=0.1, max_value=200., step=0.5, format="%.1f",
            help="Beamstop shadow radius in mm.",
            disabled=not show_beamstop,
        )

    # ── Module gaps ────────────────────────────────────────────────────────────
    _is_pilatus = det_preset_name.lower().startswith("pilatus")
    show_gaps = st.checkbox(
        "Show module gaps", value=_is_pilatus,
        help="Overlay Pilatus inter-module dead-pixel bands (grey shading).",
        disabled=not _is_pilatus,
    )

    # ── Azimuthal (χ) sector lines ────────────────────────────────────────────
    st.markdown("**Azimuthal (χ) sector lines**")
    _chic1, _chic2 = st.columns([3, 2])
    with _chic1:
        chi_str = st.text_input(
            "χ angles (°)",
            value="0, 45, 90, 135",
            help="Draw radial lines from beam centre at these azimuthal angles.",
        )
    with _chic2:
        show_chi = st.checkbox(
            "Show χ lines", value=False,
            key="show_chi_lines",
        )
    try:
        chi_angles = [float(v.strip()) for v in chi_str.split(",") if v.strip()]
    except ValueError:
        chi_angles = []

    st.divider()

    # ── Bragg Scan (QM2 Digital Twin / bragg_viewer) ──────────────────────────
    st.subheader("🔭 Bragg θ-scan")
    bragg_enabled = st.checkbox("Enable Bragg scan", value=False,
                                help="Run a θ-scan using the orgui pipeline (requires .poni + .cif)")

    if bragg_enabled:
        # Auto-discover .poni files
        _poni_files = []
        if root_ok:
            _poni_files = sorted(_glob.glob(os.path.join(root_dir, "**", "*.poni"), recursive=True))
        poni_quick = "(type path below)"
        if _poni_files:
            poni_quick = st.selectbox("📂 Browse .poni in ROOT",
                                      ["(type path below)"] + _poni_files,
                                      help=f"{len(_poni_files)} .poni files found")
        poni_path = st.text_input(
            "Detector calibration (.poni)",
            value=(poni_quick if poni_quick != "(type path below)"
                   else os.path.join(ROOT_DEFAULT, "digital_twin/bragg_position_config/caO2_46keV.poni")),
        )
        poni_ok = os.path.isfile(poni_path)
        st.caption("✅ Found" if poni_ok else "⚠️ Not found")

        _th_c1, _th_c2 = st.columns(2)
        with _th_c1:
            th_min = st.number_input("θ min (°)", value=-10.0, min_value=-90., max_value=-0.1, step=1., format="%.1f")
        with _th_c2:
            th_max = st.number_input("θ max (°)", value=10.0, min_value=0.1, max_value=90., step=1., format="%.1f")
        th_step = st.number_input("θ step (°)", value=1.0, min_value=0.05, max_value=10., step=0.05, format="%.2f")
        st.caption(f"≈ {int(abs(th_max - th_min)/th_step)+1} scan points")
    else:
        poni_path = ""; poni_ok = False
        th_min = -10.; th_max = 10.; th_step = 1.

    st.divider()

    # ── HKL range & d filter ──────────────────────────────────────────────────
    st.subheader("🔢 Miller Index Range")
    ch, ck, cl = st.columns(3)
    with ch: hmax = st.number_input("hmax", value=5, min_value=1, max_value=20, step=1)
    with ck: kmax = st.number_input("kmax", value=5, min_value=1, max_value=20, step=1)
    with cl: lmax = st.number_input("lmax", value=5, min_value=1, max_value=20, step=1)

    st.subheader("📏 d-spacing Filter")
    d_min_v = st.number_input("d min (Å)", value=0.5, min_value=0.1, max_value=50., step=0.1, format="%.2f")
    d_max_v = st.number_input("d max (Å)", value=20.0, min_value=0.5, max_value=200., step=0.5, format="%.1f")
    st.divider()

    # ── Plot options ──────────────────────────────────────────────────────────
    st.subheader("🎨 Plot Options")
    color_by  = st.selectbox("Colour by", ["|Q| (Å⁻¹)", "d (Å)", "2θ (°)", "h", "k", "l"])
    colorscale= st.selectbox("Colorscale", ["Viridis","Plasma","RdBu","Turbo","Spectral"], index=0)
    marker_3d = st.slider("Marker size (3D)", 2, 14, 5)
    marker_2d = st.slider("Marker size (2D)", 3, 20, 8)
    st.divider()

    compute_btn = st.button("▶  Compute Reflections", type="primary", use_container_width=True)
    if bragg_enabled:
        bragg_btn = st.button("🔭  Run θ-scan", type="secondary", use_container_width=True)
    else:
        bragg_btn = False


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PANEL HEADER
# ══════════════════════════════════════════════════════════════════════════════

t = theme()

# ── Hero banner ───────────────────────────────────────────────────────────────
_dk = st.session_state["dark_mode"]
_banner_bg  = "linear-gradient(135deg, #dc2626 0%, #b91c1c 100%)" if not _dk \
              else "linear-gradient(135deg, #b91c1c 0%, #991b1b 100%)"
_banner_sub = "rgba(255,255,255,0.80)"
st.markdown(f"""
<div style="
    background: {_banner_bg};
    border-radius: 14px;
    padding: 3rem 2rem 2rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    box-shadow: 0 4px 20px rgba(220,38,38,0.30);
    ">
  <div style="font-size: 2.8rem; line-height:1;">🔬</div>
  <div>
    <div style="color:#ffffff; font-size:1.5rem; font-weight:800;
                letter-spacing:-0.03em; line-height:1.15;">
      Digital Twin — Quantum Materials Beamline
    </div>
    <div style="color:{_banner_sub}; font-size:0.82rem; margin-top:0.3rem;
                font-weight:400; line-height:1.4;">
      Bragg reflections · B-matrix formalism (Busing-Levy 1967) ·
      Virtual detector · CHESS QM2 Beamline
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Live parameter summary cards ──────────────────────────────────────────────
_al_r, _be_r, _ga_r = np.radians(alpha), np.radians(beta), np.radians(gamma)
try:
    _V = unit_cell_volume(a, b, c, _al_r, _be_r, _ga_r)
    _V_str = f"{_V:.3f} Å³"
except Exception:
    _V_str = "—"

pc = st.columns(5)
pc[0].metric("a / b / c (Å)",    f"{a:.4f} / {b:.4f} / {c:.4f}")
pc[1].metric("α / β / γ (°)",    f"{alpha:.2f} / {beta:.2f} / {gamma:.2f}")
pc[2].metric("Energy / λ",        f"{energy_kev:.1f} keV / {wavelength:.4f} Å")
pc[3].metric("Unit-cell V",        _V_str)
pc[4].metric("Det. distance",      f"{det_dist_mm:.0f} mm")


# ══════════════════════════════════════════════════════════════════════════════
#  COMPUTATION — HKL
# ══════════════════════════════════════════════════════════════════════════════

if compute_btn:
    try:
        al_r = np.radians(alpha); be_r = np.radians(beta); ga_r = np.radians(gamma)
        B       = build_B_matrix(a, b, c, al_r, be_r, ga_r)
        hkl_all = generate_hkl(int(hmax), int(kmax), int(lmax))
        mask    = apply_absences(hkl_all, centering)
        df_hkl  = compute_reflections(B, hkl_all[mask], wavelength, d_min_v, d_max_v, ewald_filter)

        st.session_state["hkl_df"]     = df_hkl
        st.session_state["hkl_B"]      = B
        st.session_state["hkl_params"] = dict(
            a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma,
            energy_kev=energy_kev, wavelength=wavelength,
            centering=centering, cs_name=cs_name,
            det_dist_mm=det_dist_mm, det_pixel_mm=det_pixel_mm,
            det_cx=det_cx, det_cy=det_cy,
        )
        n_all = len(hkl_all); n_ok = int(mask.sum()); n_show = len(df_hkl)
        st.success(f"✅ {n_show:,} reflections shown  ({n_ok:,} after centering, {n_all:,} total).")
    except Exception as exc:
        import traceback
        st.error(f"**Error:** {exc}")
        with st.expander("Traceback"): st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
#  COMPUTATION — BRAGG θ-SCAN (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Running θ-scan (orgui)…")
def _run_bragg_scan(poni_path, cif_path, th_step_r, th_min_r, th_max_r):
    from orgui.datautils.xrayutils import ReciprocalNavigation as rn
    from orgui.datautils.xrayutils import HKLVlieg, DetectorCalibration, CTRcalc
    det  = DetectorCalibration.load(poni_path)
    xtal = CTRcalc.UnitCell.fromFile(cif_path)
    ub   = HKLVlieg.UBCalculator(xtal, det.energy)
    ub.defaultU_GID(); ub.getU()
    det.setAzimuthalReference(np.deg2rad(90))
    xtal.setEnergy(det.energy)
    hkl, xy, angles = rn.thscanBragg(xtal, ub, th_step_r, det, (th_min_r, th_max_r))
    hkl = np.ascontiguousarray(hkl); xy = np.ascontiguousarray(xy)
    UB  = ub.getUB()
    Q   = np.ascontiguousarray((UB @ hkl.T).T)
    return hkl, xy, angles, Q


if bragg_btn:
    errors = []
    if not poni_ok:     errors.append(f"**.poni** not found: `{poni_path}`")
    if not cif_ok:      errors.append(f"**.cif** not found: `{cif_path_input}`")
    if th_min >= th_max: errors.append("θ min must be < θ max.")
    if errors:
        for e in errors: st.error(e)
    else:
        try:
            with st.spinner("Running θ-scan…"):
                hkl_b, xy_b, ang_b, Q_b = _run_bragg_scan(
                    poni_path, cif_path_input,
                    np.deg2rad(th_step), np.deg2rad(th_min), np.deg2rad(th_max),
                )
            st.session_state["bragg"] = dict(hkl=hkl_b, xy=xy_b, Q=Q_b,
                                             poni=poni_path, cif=cif_path_input)
            st.success(f"✅ θ-scan complete — {len(Q_b):,} Bragg reflections.")
        except Exception as exc:
            import traceback
            err = str(exc)
            if "no known file extension" in err.lower() or "ase" in err.lower():
                st.error("**ASE not installed** — run `pip install ase` to read .cif files.")
            else:
                st.error(f"**Scan error:** {exc}")
            with st.expander("Traceback"): st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

if "hkl_df" in st.session_state and len(st.session_state["hkl_df"]) > 0:
    df   = st.session_state["hkl_df"]
    B    = st.session_state["hkl_B"]
    prm  = st.session_state["hkl_params"]
    cvals= df[color_by].values

    st.divider()
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Reflections",    f"{len(df):,}")
    m2.metric("|Q| max",        f"{df['|Q| (Å⁻¹)'].max():.4f} Å⁻¹")
    m3.metric("d min",          f"{df['d (Å)'].min():.4f} Å")
    m4.metric("d max",          f"{df['d (Å)'].max():.4f} Å")
    m5.metric("2θ max",         f"{df['2θ (°)'].max():.2f}°")
    st.divider()

    # Build tab list dynamically (add Bragg tab only if scan was done)
    _has_bragg = "bragg" in st.session_state
    _tab_labels = ["🌐 3D Reciprocal Space", "🗺️ Zone-Axis Planes",
                   "🖥️ Virtual Detector", "📈 Powder Profile",
                   "🔢 B Matrix", "🎯 UB Refinement", "🔮 U-Matrix",
                   "🔬 Diagnostics", "⚗️ Structure Factors", "📊 Data Table"]
    if _has_bragg:
        _tab_labels.insert(3, "🔭 Bragg Scan")

    _tabs = st.tabs(_tab_labels)
    _ti = {name: _tabs[i] for i, name in enumerate(_tab_labels)}

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: 3D RECIPROCAL SPACE
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🌐 3D Reciprocal Space"]:
        _has_ub_lab = "df_lab" in st.session_state
        _3d_opts = [
            "Q-space (Qx, Qy, Qz) — Å⁻¹",
            "HKL-space (h, k, l) — Miller indices",
        ]
        if _has_ub_lab:
            _3d_opts.append("UB-lab frame (Qx_lab, Qy_lab, Qz_lab) — Å⁻¹")

        _3d_coord = st.radio(
            "Coordinate system",
            _3d_opts,
            horizontal=True, key="3d_coord_sys",
        )
        _hkl_mode_3d = "HKL" in _3d_coord
        _lab_mode_3d = "UB-lab" in _3d_coord

        _cap = (
            "**Q-space**: B·hkl (crystal frame, Å⁻¹)  |  "
            "**HKL-space**: integer Miller indices"
        )
        if _has_ub_lab:
            _cap += "  |  **UB-lab**: UB·hkl after orientation refinement"
        st.caption(_cap)

        hover_text = [
            f"({int(row['h'])},{int(row['k'])},{int(row['l'])})<br>"
            f"|Q| = {row['|Q| (Å⁻¹)']:.4f} Å⁻¹<br>"
            f"d = {row['d (Å)']:.4f} Å<br>"
            f"2θ = {row['2θ (°)']:.3f}°"
            for _, row in df.iterrows()
        ]

        if _hkl_mode_3d:
            _x3, _y3, _z3 = df["h"], df["k"], df["l"]
            _ax3 = ("h", "k", "l")
        elif _lab_mode_3d and _has_ub_lab:
            _dfl3 = st.session_state["df_lab"]
            _x3 = _dfl3["Qx_lab (Å⁻¹)"]
            _y3 = _dfl3["Qy_lab (Å⁻¹)"]
            _z3 = _dfl3["Qz_lab (Å⁻¹)"]
            _ax3 = ("Qx_lab (Å⁻¹)", "Qy_lab (Å⁻¹)", "Qz_lab (Å⁻¹)")
        else:
            _x3, _y3, _z3 = df["Qx (Å⁻¹)"], df["Qy (Å⁻¹)"], df["Qz (Å⁻¹)"]
            _ax3 = ("Qx (Å⁻¹)", "Qy (Å⁻¹)", "Qz (Å⁻¹)")

        fig3d = go.Figure(data=[go.Scatter3d(
            x=_x3, y=_y3, z=_z3,
            mode="markers",
            marker=dict(size=marker_3d, color=cvals, colorscale=colorscale,
                        colorbar=dict(title=color_by, thickness=16, len=0.7),
                        opacity=0.85, line=dict(width=0)),
            text=hover_text, hovertemplate="%{text}<extra></extra>", name="hkl",
        )])

        if _hkl_mode_3d:
            # Unit vectors along h, k, l
            for _ux, _uy, _uz, _col, _lbl in [
                (1,0,0,"red","h"), (0,1,0,"limegreen","k"), (0,0,1,"dodgerblue","l")
            ]:
                _sc = float(max(df["h"].abs().max(), df["k"].abs().max(), df["l"].abs().max(), 1))
                fig3d.add_trace(go.Scatter3d(
                    x=[0, _ux*_sc], y=[0, _uy*_sc], z=[0, _uz*_sc],
                    mode="lines+text", line=dict(color=_col, width=5),
                    text=["", _lbl], textfont=dict(size=13, color=_col),
                    showlegend=True, name=_lbl,
                ))
        else:
            # Draw reciprocal lattice axes
            for vec, col, lbl in [(B[:,0],"red","a*"),(B[:,1],"limegreen","b*"),(B[:,2],"dodgerblue","c*")]:
                fig3d.add_trace(go.Scatter3d(
                    x=[0,vec[0]], y=[0,vec[1]], z=[0,vec[2]],
                    mode="lines+text", line=dict(color=col, width=5),
                    text=["", lbl], textfont=dict(size=13, color=col),
                    showlegend=True, name=lbl,
                ))

        _3d_title = (
            f"{'HKL' if _hkl_mode_3d else 'Reciprocal'} Space — "
            f"{prm['cs_name']} · {prm['centering']} "
            f"(a={prm['a']:.4f}, b={prm['b']:.4f}, c={prm['c']:.4f} Å)"
        )
        apply_layout_3d(fig3d, title=_3d_title)
        fig3d.update_layout(scene=dict(
            xaxis_title=_ax3[0], yaxis_title=_ax3[1], zaxis_title=_ax3[2],
        ))
        st.plotly_chart(fig3d, config={"responsive": True})
        if _hkl_mode_3d:
            st.caption("Red=h  Green=k  Blue=l  |  💡 Camera icon → download PNG")
        else:
            st.caption("Red=a*  Green=b*  Blue=c*  |  💡 Camera icon → download PNG")

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: ZONE-AXIS PLANES
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🗺️ Zone-Axis Planes"]:
        st.markdown("**Zone-axis slice of reciprocal space — each point labelled with (h,k,l).**")

        _za_top1, _za_top2, _za_top3 = st.columns([2, 2, 2])
        with _za_top1:
            zone_axis = st.radio("Zone axis", ["l = const  (hk-plane)",
                                               "h = const  (kl-plane)",
                                               "k = const  (hl-plane)"])
        with _za_top2:
            idx_val = st.number_input("Index value", value=0,
                                      min_value=-int(max(hmax,kmax,lmax)),
                                      max_value=int(max(hmax,kmax,lmax)), step=1)
        with _za_top3:
            _hkl_mode_2d = st.radio(
                "Axis units",
                ["Q-space (Å⁻¹)", "HKL (Miller indices)"],
                key="za_coord_sys",
            )
            _hkl_2d = "HKL" in _hkl_mode_2d

        # Plane selection + axis mapping
        if zone_axis.startswith("l"):
            plane_df = df[np.abs(df["l"] - idx_val) < 0.5]
            xq_q, yq_q = "Qx (Å⁻¹)", "Qy (Å⁻¹)"
            xq_h, yq_h = "h", "k"
            title_p = f"HK plane (l={idx_val}) — {len(plane_df)} reflections"
        elif zone_axis.startswith("h"):
            plane_df = df[np.abs(df["h"] - idx_val) < 0.5]
            xq_q, yq_q = "Qy (Å⁻¹)", "Qz (Å⁻¹)"
            xq_h, yq_h = "k", "l"
            title_p = f"KL plane (h={idx_val}) — {len(plane_df)} reflections"
        else:
            plane_df = df[np.abs(df["k"] - idx_val) < 0.5]
            xq_q, yq_q = "Qx (Å⁻¹)", "Qz (Å⁻¹)"
            xq_h, yq_h = "h", "l"
            title_p = f"HL plane (k={idx_val}) — {len(plane_df)} reflections"

        xq = xq_h if _hkl_2d else xq_q
        yq = yq_h if _hkl_2d else yq_q

        if len(plane_df) == 0:
            st.warning("No reflections in this plane — try adjusting the index or filters.")
        else:
            hover2 = [
                f"({int(r['h'])},{int(r['k'])},{int(r['l'])})<br>"
                f"|Q| = {r['|Q| (Å⁻¹)']:.4f} Å⁻¹<br>"
                f"d = {r['d (Å)']:.4f} Å<br>2θ = {r['2θ (°)']:.3f}°"
                for _, r in plane_df.iterrows()
            ]
            fig2d = go.Figure(data=[go.Scatter(
                x=plane_df[xq], y=plane_df[yq],
                mode="markers+text",
                marker=dict(size=marker_2d, color=plane_df[color_by],
                            colorscale=colorscale,
                            colorbar=dict(title=color_by, thickness=14),
                            opacity=0.85,
                            line=dict(width=0.5, color=t["marker_line"])),
                text=[f"({int(r['h'])},{int(r['k'])},{int(r['l'])})"
                      for _, r in plane_df.iterrows()],
                textposition="top center", textfont=dict(size=9, color=t["font_color"]),
                customdata=hover2, hovertemplate="%{customdata}<extra></extra>",
                name="reflection",
            )])
            fig2d.add_hline(y=0, line_dash="dash", line_color=t["axis_line"], line_width=1)
            fig2d.add_vline(x=0, line_dash="dash", line_color=t["axis_line"], line_width=1)
            _za_x_title = xq + (" (Miller)" if _hkl_2d else "")
            _za_y_title = yq + (" (Miller)" if _hkl_2d else "")
            apply_layout(fig2d, title=title_p, height=560,
                         xaxis_title=_za_x_title, yaxis_title=_za_y_title,
                         equal_aspect=True)
            st.plotly_chart(fig2d, config={"responsive": True})

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: VIRTUAL DETECTOR
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🖥️ Virtual Detector"]:
        # Retrieve detector shape from the preset stored in params, or fall back
        _det_nx = int(_dp["nx"])
        _det_ny = int(_dp["ny"])

        st.markdown(
            f"**{det_preset_name.split('(')[0].strip()}** — "
            f"D = **{det_dist_mm:.0f} mm** · "
            f"pixel = **{det_pixel_mm*1000:.1f} µm** · "
            f"size = **{_det_nx} × {_det_ny} px** · "
            f"beam-centre = **({det_cx}, {det_cy}) px**"
        )

        # ── Project each reflection onto the flat detector ─────────────────
        two_th_r = np.radians(df["2θ (°)"].values)
        Qx_v     = df["Qx (Å⁻¹)"].values
        Qy_v     = df["Qy (Å⁻¹)"].values
        phi_v    = np.arctan2(Qy_v, Qx_v)   # azimuthal angle from Q-space

        # Flat-detector approximation: radial offset = D·tan(2θ)
        r_mm  = det_dist_mm * np.tan(two_th_r)
        x_mm  = r_mm * np.cos(phi_v)
        y_mm  = r_mm * np.sin(phi_v)
        x_px  = det_cx + x_mm / det_pixel_mm
        y_px  = det_cy + y_mm / det_pixel_mm

        # Which reflections land on the detector face?
        on_det = ((x_px >= 0) & (x_px < _det_nx) &
                  (y_px >= 0) & (y_px < _det_ny))

        # Busing-Levy crystallographic convention: |Q| = 1/d  (no 2π).
        # Physics / pyFAI convention:             Q   = 4π·sin(θ)/λ = 2π/d = 2π·|Q|.
        absQ_v  = df["|Q| (Å⁻¹)"].values          # crystallographic |Q| = 1/d
        Qphys_v = 2 * np.pi * absQ_v               # physics Q = 2π/d

        hover_det = [
            f"({int(row['h'])},{int(row['k'])},{int(row['l'])})<br>"
            f"x = {x_px[i]:.1f} px  ·  y = {y_px[i]:.1f} px<br>"
            f"r = {r_mm[i]:.2f} mm<br>"
            f"2θ = {row['2θ (°)']:.3f}°  ·  d = {row['d (Å)']:.4f} Å<br>"
            f"|Q| = {absQ_v[i]:.4f} Å⁻¹ (= 1/d)  ·  Q = {Qphys_v[i]:.4f} Å⁻¹ (= 4π·sinθ/λ)"
            + ("" if on_det[i] else "<br>⚠️ outside detector")
            for i, (_, row) in enumerate(df.iterrows())
        ]

        # ── Build figure ───────────────────────────────────────────────────
        fig_det = go.Figure()

        # Detector boundary rectangle
        fig_det.add_shape(
            type="rect",
            x0=0, y0=0, x1=_det_nx, y1=_det_ny,
            line=dict(color=t["accent"], width=2, dash="dot"),
            fillcolor="rgba(0,0,0,0)",
            name="Detector boundary",
        )

        # ── Module gap shading (below everything) ─────────────────────────
        if show_gaps and _is_pilatus:
            for _gs in _pilatus_gap_shapes(det_preset_name, _det_nx, _det_ny):
                fig_det.add_shape(**_gs)

        # ── 2θ Debye-Scherrer rings with d-spacing labels ─────────────────
        _ring_colors = ["#f97316","#a855f7","#22c55e","#facc15","#f43f5e",
                        "#06b6d4","#ec4899","#84cc16","#8b5cf6","#14b8a6"]
        _phi_ring = np.linspace(0, 2*np.pi, 361)
        for _ri, _ang_deg in enumerate(ring_angles):
            if _ang_deg <= 0:
                continue
            _r_ring_mm = det_dist_mm * np.tan(np.radians(_ang_deg))
            _rx = det_cx + (_r_ring_mm * np.cos(_phi_ring)) / det_pixel_mm
            _ry = det_cy + (_r_ring_mm * np.sin(_phi_ring)) / det_pixel_mm
            _col = _ring_colors[_ri % len(_ring_colors)]
            # Compute d-spacing and |Q| for this ring.
            # Convention: |Q| = 1/d  (Busing-Levy crystallographic, no 2π factor)
            #   → matches the '|Q| (Å⁻¹)' column in the reflection dataframe.
            # Also show Q_phys = 4π·sin(θ)/λ = 2π·|Q|  (physics/pyFAI convention).
            _d_ring  = wavelength / (2 * np.sin(np.radians(_ang_deg / 2)))
            _Q_ring  = 1.0 / _d_ring                                   # crystallographic |Q| = 1/d
            _Qp_ring = 4 * np.pi * np.sin(np.radians(_ang_deg / 2)) / wavelength  # physics Q = 2π/d
            _ring_label = f"2θ={_ang_deg:.1f}° · d={_d_ring:.3f} Å · |Q|={_Q_ring:.3f} Å⁻¹"
            fig_det.add_trace(go.Scatter(
                x=_rx, y=_ry, mode="lines",
                line=dict(color=_col, width=1.2, dash="dash"),
                name=_ring_label,
                hovertemplate=(
                    f"2θ = {_ang_deg:.1f}°  ·  d = {_d_ring:.4f} Å<br>"
                    f"|Q| = {_Q_ring:.4f} Å⁻¹ (= 1/d)<br>"
                    f"Q   = {_Qp_ring:.4f} Å⁻¹ (= 4π·sinθ/λ)<br>"
                    f"r   = {_r_ring_mm:.1f} mm"
                    "<extra></extra>"
                ),
            ))
            # Annotate the ring at the 3 o'clock position (right side)
            _ann_x = det_cx + _r_ring_mm / det_pixel_mm
            _ann_y = det_cy
            # Only annotate if the annotation point is near the detector
            if -_det_nx * 0.3 < _ann_x < _det_nx * 1.3:
                fig_det.add_annotation(
                    x=_ann_x, y=_ann_y,
                    text=(f"<b>{_ang_deg:.1f}°</b><br>"
                          f"d = {_d_ring:.3f} Å<br>"
                          f"|Q| = {_Q_ring:.3f} Å⁻¹<br>"
                          f"Q = {_Qp_ring:.3f} Å⁻¹"),
                    showarrow=False,
                    font=dict(size=9, color=_col),
                    bgcolor="rgba(0,0,0,0.35)" if st.session_state["dark_mode"]
                            else "rgba(255,255,255,0.65)",
                    bordercolor=_col, borderwidth=1, borderpad=2,
                    xanchor="left",
                )

        # ── Azimuthal (χ) sector lines ────────────────────────────────────
        if show_chi:
            _chi_colors = ["#60a5fa","#34d399","#f472b6","#fbbf24",
                           "#a78bfa","#fb923c","#4ade80","#f87171"]
            _r_max_px = max(_det_nx, _det_ny) * 0.8
            for _ci, _chi_deg in enumerate(chi_angles):
                _chi_r = np.radians(_chi_deg)
                _cx2 = det_cx + _r_max_px * np.cos(_chi_r)
                _cy2 = det_cy + _r_max_px * np.sin(_chi_r)
                _ccol = _chi_colors[_ci % len(_chi_colors)]
                fig_det.add_trace(go.Scatter(
                    x=[det_cx, _cx2], y=[det_cy, _cy2],
                    mode="lines+text",
                    line=dict(color=_ccol, width=1.2, dash="dot"),
                    text=["", f"χ={_chi_deg:.0f}°"],
                    textfont=dict(size=9, color=_ccol),
                    textposition="top center",
                    name=f"χ={_chi_deg:.0f}°",
                    hovertemplate=f"χ = {_chi_deg:.1f}°<extra></extra>",
                    showlegend=True,
                ))

        # Reflections — outside detector shown as open circles
        for _mask, _symbol, _opacity, _label in [
            (on_det,  "circle",       0.90, "On detector"),
            (~on_det, "circle-open",  0.45, "Outside detector"),
        ]:
            if _mask.sum() == 0:
                continue
            fig_det.add_trace(go.Scatter(
                x=x_px[_mask], y=y_px[_mask], mode="markers",
                marker=dict(
                    size=marker_2d,
                    color=cvals[_mask],
                    colorscale=colorscale,
                    colorbar=dict(title=color_by, thickness=14),
                    opacity=_opacity,
                    symbol=_symbol,
                    line=dict(width=0.6, color=t["marker_line"]),
                ),
                text=[hover_det[i] for i in np.where(_mask)[0]],
                hovertemplate="%{text}<extra></extra>",
                name=_label,
            ))

        # ── HKL text labels on on-detector reflections ────────────────────
        if show_hkl_labels and on_det.sum() > 0:
            _lbl_df = df[on_det].reset_index(drop=True)
            _lbl_x  = x_px[on_det]
            _lbl_y  = y_px[on_det]
            _lbl_texts = [
                f"({int(r['h'])},{int(r['k'])},{int(r['l'])})"
                for _, r in _lbl_df.iterrows()
            ]
            fig_det.add_trace(go.Scatter(
                x=_lbl_x, y=_lbl_y,
                mode="text",
                text=_lbl_texts,
                textposition="top center",
                textfont=dict(size=hkl_label_size, color=t["font_color"]),
                showlegend=False,
                hoverinfo="skip",
                name="HKL labels",
            ))

        # ── Beamstop shadow ───────────────────────────────────────────────
        if show_beamstop:
            _bs_r_px = beamstop_r_mm / det_pixel_mm
            _bs_phi  = np.linspace(0, 2 * np.pi, 361)
            _bs_x    = det_cx + _bs_r_px * np.cos(_bs_phi)
            _bs_y    = det_cy + _bs_r_px * np.sin(_bs_phi)
            fig_det.add_trace(go.Scatter(
                x=np.concatenate([_bs_x, [None]]),
                y=np.concatenate([_bs_y, [None]]),
                mode="lines",
                fill="toself",
                fillcolor="rgba(30,30,30,0.55)" if st.session_state["dark_mode"]
                          else "rgba(180,180,180,0.50)",
                line=dict(color="#ef4444", width=1.4),
                name=f"Beamstop ({beamstop_r_mm:.1f} mm)",
                hovertemplate=(f"Beamstop radius = {beamstop_r_mm:.1f} mm"
                               f" = {_bs_r_px:.0f} px<extra></extra>"),
            ))

        # Beam centre crosshair (always on top — added last)
        fig_det.add_trace(go.Scatter(
            x=[det_cx], y=[det_cy], mode="markers+text",
            marker=dict(size=16, color="#ef4444", symbol="cross",
                        line=dict(width=2.5, color="#ef4444")),
            text=["Beam centre"], textposition="top right",
            textfont=dict(color="#ef4444", size=11),
            name="Beam centre", showlegend=True,
            hovertemplate=f"Beam centre ({det_cx}, {det_cy})<extra></extra>",
        ))

        apply_layout(fig_det,
            title=(f"{det_preset_name.split('(')[0].strip()}  —  "
                   f"D = {det_dist_mm:.0f} mm · pixel = {det_pixel_mm*1000:.1f} µm"),
            height=640,
            xaxis_title="x (pixels / fast axis)",
            yaxis_title="y (pixels / slow axis)",
            equal_aspect=True,
        )
        # Clip the view to slightly outside the detector boundary
        _pad = max(_det_nx, _det_ny) * 0.05
        fig_det.update_xaxes(range=[-_pad, _det_nx + _pad])
        fig_det.update_yaxes(range=[-_pad, _det_ny + _pad])
        fig_det.update_layout(legend=dict(
            orientation="v", x=1.01, y=1,
            font=dict(color=t["font_color"]),
        ))
        _det_sel = st.plotly_chart(
            fig_det,
            use_container_width=True,
            on_select="rerun",
            key="det_plotly_chart",
        )
        # Capture click → store pixel coordinates in session state
        _det_pts = (
            _det_sel.get("selection", {}).get("points", [])
            if isinstance(_det_sel, dict) else []
        )
        if _det_pts:
            _cp = _det_pts[0]
            st.session_state["det_clicked_px"] = float(_cp.get("x", det_cx))
            st.session_state["det_clicked_py"] = float(_cp.get("y", det_cy))

        # ── Stats row ──────────────────────────────────────────────────────
        _sc1, _sc2, _sc3, _sc4 = st.columns(4)
        _sc1.metric("On detector",    f"{on_det.sum():,} / {len(df):,}")
        _sc2.metric("r max (mm)",     f"{r_mm.max():.2f}")
        _sc3.metric("Det. size (mm)", f"{_det_nx*det_pixel_mm:.1f} × {_det_ny*det_pixel_mm:.1f}")
        # Beamstop-blocked count
        if show_beamstop:
            _bs_r_px_stat = beamstop_r_mm / det_pixel_mm
            _blocked = (np.hypot(x_px - det_cx, y_px - det_cy) < _bs_r_px_stat)
            _sc4.metric("Beamstop-blocked", f"{(_blocked & on_det).sum():,}")
        else:
            _sc4.metric("Beamstop-blocked", "—")

        # ── Sub-tabs: stats | CSV | simulated image ────────────────────────
        _dtab1, _dtab2, _dtab3, _dtab4 = st.tabs([
            "📊 Statistics", "💾 Export on-detector", "🖼️ Simulated image",
            "🔁 Pixel → Q → HKL"])

        with _dtab1:
            _det_col1, _det_col2 = st.columns(2)
            with _det_col1:
                st.markdown("**Projection statistics (all reflections)**")
                st.dataframe(
                    pd.DataFrame({"x (px)": x_px, "y (px)": y_px,
                                   "r (mm)": r_mm}).describe().round(2),
                    use_container_width=True,
                )
            with _det_col2:
                st.markdown("**Radial distance from beam centre**")
                fig_r = px.histogram(
                    pd.DataFrame({"r (mm)": r_mm}), x="r (mm)", nbins=60,
                    color_discrete_sequence=[t["accent"]],
                )
                fig_r.update_layout(
                    template=_plotly_template(),
                    plot_bgcolor=t["plot_bg"], paper_bgcolor=t["paper_bg"],
                    font=dict(color=t["font_color"]),
                    xaxis=dict(gridcolor=t["grid"], title="r (mm)"),
                    yaxis=dict(gridcolor=t["grid"], title="# reflections"),
                    height=300, margin=dict(l=40, r=10, t=30, b=40),
                )
                st.plotly_chart(fig_r, config={"responsive": True})

            # 2θ ring summary table
            if ring_angles:
                st.markdown("**2θ ring summary**")
                _ring_rows = []
                for _ang in ring_angles:
                    if _ang <= 0:
                        continue
                    _d = wavelength / (2 * np.sin(np.radians(_ang / 2)))
                    _r = det_dist_mm * np.tan(np.radians(_ang))
                    _r_px = _r / det_pixel_mm
                    _Q_row   = 1.0 / _d                                   # crystallographic = 1/d
                    _Qp_row  = 4 * np.pi * np.sin(np.radians(_ang / 2)) / wavelength  # physics = 2π/d
                    _ring_rows.append({
                        "2θ (°)": f"{_ang:.2f}",
                        "d (Å)": f"{_d:.4f}",
                        "|Q| Å⁻¹ (=1/d)": f"{_Q_row:.4f}",
                        "Q Å⁻¹ (=4π·sinθ/λ)": f"{_Qp_row:.4f}",
                        "r (mm)": f"{_r:.2f}",
                        "r (px)": f"{_r_px:.1f}",
                        "On detector?": "✅" if _r_px < min(_det_nx, _det_ny) / 2 else "⚠️",
                    })
                st.dataframe(pd.DataFrame(_ring_rows), use_container_width=True, hide_index=True)

        with _dtab2:
            st.markdown("**On-detector reflections** — download as CSV for further analysis.")
            _on_df = df[on_det].copy().reset_index(drop=True)
            _on_df["x_px"]  = x_px[on_det].round(2)
            _on_df["y_px"]  = y_px[on_det].round(2)
            _on_df["r_mm"]  = r_mm[on_det].round(4)
            if show_beamstop:
                _bs_r_px2 = beamstop_r_mm / det_pixel_mm
                _on_df["beamstop_blocked"] = (
                    np.hypot(_on_df["x_px"] - det_cx,
                             _on_df["y_px"] - det_cy) < _bs_r_px2
                )
            st.dataframe(_on_df, use_container_width=True, height=300)
            _csv_bytes = _on_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️  Download {len(_on_df):,} on-detector reflections (.csv)",
                data=_csv_bytes,
                file_name="on_detector_reflections.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with _dtab3:
            st.markdown(
                "**Simulated diffraction image** — Gaussian spot at each on-detector "
                "reflection. Intensity is 1 / multiplicity (flat structure factor).  \n"
                "⚠️ Very large detectors are downsampled to 512 px for speed."
            )
            _sim_sigma = st.slider("Spot σ (pixels)", 1, 20, 4, key="sim_sigma")
            _sim_log   = st.checkbox("Log scale", value=True, key="sim_log")

            # Downsample large detectors for rendering speed
            _SIM_MAX = 512
            _scale = min(1.0, _SIM_MAX / max(_det_nx, _det_ny))
            _sim_nx = max(1, int(_det_nx * _scale))
            _sim_ny = max(1, int(_det_ny * _scale))
            _sigma_s = max(0.5, _sim_sigma * _scale)

            # Build image array
            _img = np.zeros((_sim_ny, _sim_nx), dtype=np.float32)
            _xs = (x_px[on_det] * _scale).astype(int)
            _ys = (y_px[on_det] * _scale).astype(int)
            _valid = (_xs >= 0) & (_xs < _sim_nx) & (_ys >= 0) & (_ys < _sim_ny)
            for _xi, _yi in zip(_xs[_valid], _ys[_valid]):
                _img[_yi, _xi] += 1.0

            # Gaussian blur the spots (pure numpy, separable 1-D convolution)
            def _gauss_blur(arr, sig):
                if sig <= 0:
                    return arr
                _r = int(3 * sig + 0.5)
                _k = np.arange(-_r, _r + 1, dtype=np.float32)
                _kern = np.exp(-0.5 * (_k / sig) ** 2)
                _kern /= _kern.sum()
                _out = np.apply_along_axis(
                    lambda row: np.convolve(row, _kern, mode="same"), 1, arr)
                _out = np.apply_along_axis(
                    lambda col: np.convolve(col, _kern, mode="same"), 0, _out)
                return _out
            _img = _gauss_blur(_img, _sigma_s)

            if _sim_log:
                _img = np.log1p(_img)

            _fig_sim = go.Figure(data=go.Heatmap(
                z=_img,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title="log(I+1)" if _sim_log else "I (a.u.)",
                              thickness=14),
                hovertemplate="x=%{x}px  y=%{y}px  I=%{z:.3f}<extra></extra>",
            ))
            apply_layout(_fig_sim,
                title=f"Simulated image (σ={_sim_sigma} px, {'log' if _sim_log else 'linear'})",
                height=600,
                xaxis_title=f"x (downsampled {_scale:.2f}×)",
                yaxis_title=f"y (downsampled {_scale:.2f}×)",
                equal_aspect=True,
            )
            _fig_sim.update_layout(margin=dict(l=60, r=30, t=60, b=60))
            st.plotly_chart(_fig_sim, config={"responsive": True})
            st.caption(
                f"Image size: {_sim_nx} × {_sim_ny} px  "
                f"(scale factor {_scale:.3f}).  "
                "Original spot positions projected using flat-detector approximation."
            )

        # ── Sub-tab 4: Pixel → Q → HKL reverse projection ──────────────────
        with _dtab4:
            st.markdown(
                "### 🔁 Pixel → Q → HKL Reverse Projection\n"
                "Click a point on the detector map **above** (or enter pixel "
                "coordinates manually) to compute the corresponding Q vector "
                "and fractional Miller indices."
            )

            # ── Input: manual + click-from-plot ────────────────────────────
            _pq_col1, _pq_col2 = st.columns([1, 1])
            with _pq_col1:
                st.markdown("**Pixel coordinates**")
                _click_px = st.session_state.get("det_clicked_px", det_cx)
                _click_py = st.session_state.get("det_clicked_py", det_cy)
                _inp_px = st.number_input(
                    "Pixel X", value=float(_click_px),
                    step=1.0, format="%.1f", key="_pq_inp_px",
                )
                _inp_py = st.number_input(
                    "Pixel Y", value=float(_click_py),
                    step=1.0, format="%.1f", key="_pq_inp_py",
                )
                _pq_run = st.button("Compute ▶", key="_pq_compute",
                                    use_container_width=True)
                if st.session_state.get("det_clicked_px") is not None:
                    st.caption(
                        f"📍 Last click: ({_click_px:.1f}, {_click_py:.1f})"
                    )
                else:
                    st.caption("*Click on the detector map to auto-fill.*")

            with _pq_col2:
                st.markdown("**Detector / sample geometry**")
                st.markdown(
                    f"- **Beam centre:** ({det_cx:.1f}, {det_cy:.1f}) px\n"
                    f"- **Pixel size:** {det_pixel_mm:.4f} mm/px\n"
                    f"- **Distance:** {det_dist_mm:.2f} mm\n"
                    f"- **Wavelength:** {wavelength:.6f} Å"
                )

            st.divider()

            # ── Compute on button press OR whenever a new click arrives ─────
            _auto_run = (st.session_state.get("det_clicked_px") is not None)
            if _pq_run or _auto_run:
                _px_val = _inp_px
                _py_val = _inp_py

                try:
                    _Q_vec, _hkl_frac, _tth_r, _phi_r = pixel_to_Q(
                        px=_px_val, py=_py_val,
                        cx=det_cx, cy=det_cy,
                        pixel_mm=det_pixel_mm,
                        dist_mm=det_dist_mm,
                        wavelength=wavelength,
                        B=B,
                    )
                    _tth_deg = float(np.degrees(_tth_r))
                    _phi_deg = float(np.degrees(_phi_r))
                    _Qmag    = float(np.linalg.norm(_Q_vec))
                    _d_calc  = (1.0 / _Qmag) if _Qmag > 1e-9 else float("inf")
                    _h_frac, _k_frac, _l_frac = _hkl_frac
                    _h_int = int(round(_h_frac))
                    _k_int = int(round(_k_frac))
                    _l_int = int(round(_l_frac))

                    _rc1, _rc2, _rc3 = st.columns(3)
                    _rc1.metric("2θ (°)",  f"{_tth_deg:.4f}")
                    _rc2.metric("φ (°)",   f"{_phi_deg:.2f}")
                    _rc3.metric("|Q| (Å⁻¹)", f"{_Qmag:.5f}")

                    _rc4, _rc5 = st.columns(2)
                    _rc4.metric("d (Å)",   f"{_d_calc:.4f}")
                    _rc5.metric("Nearest HKL",
                                f"({_h_int}, {_k_int}, {_l_int})")

                    st.markdown("#### Q vector (lab frame, Å⁻¹)")
                    _q_df = pd.DataFrame({
                        "Component": ["Qx", "Qy", "Qz"],
                        "Value (Å⁻¹)": [
                            f"{_Q_vec[0]:.6f}",
                            f"{_Q_vec[1]:.6f}",
                            f"{_Q_vec[2]:.6f}",
                        ],
                    })
                    st.dataframe(_q_df, use_container_width=True,
                                 hide_index=True)

                    st.markdown("#### Fractional Miller indices (B⁻¹ · Q)")
                    _hkl_df = pd.DataFrame({
                        "Index": ["h", "k", "l"],
                        "Fractional": [
                            f"{_h_frac:.4f}",
                            f"{_k_frac:.4f}",
                            f"{_l_frac:.4f}",
                        ],
                        "Nearest integer": [
                            str(_h_int),
                            str(_k_int),
                            str(_l_int),
                        ],
                    })
                    st.dataframe(_hkl_df, use_container_width=True,
                                 hide_index=True)

                    # ── Nearest-neighbour search in the computed HKL list ───
                    if len(df) > 0 and all(
                        c in df.columns for c in ["h", "k", "l", "d(Å)", "2θ(°)"]
                    ):
                        _hkl_arr = df[["h", "k", "l"]].values.astype(float)
                        _dists   = np.linalg.norm(
                            _hkl_arr - np.array([_h_frac, _k_frac, _l_frac]),
                            axis=1,
                        )
                        _nn_idx  = int(np.argmin(_dists))
                        _nn_row  = df.iloc[_nn_idx]
                        _nn_dist = float(_dists[_nn_idx])

                        st.markdown("#### Nearest reflection in HKL list")
                        _nn_c1, _nn_c2, _nn_c3, _nn_c4 = st.columns(4)
                        _nn_c1.metric(
                            "HKL",
                            f"({int(_nn_row['h'])}, {int(_nn_row['k'])}, {int(_nn_row['l'])})",
                        )
                        _nn_c2.metric("d (Å)",  f"{_nn_row['d(Å)']:.4f}")
                        _nn_c3.metric("2θ (°)", f"{_nn_row['2θ(°)']:.4f}")
                        _nn_c4.metric("ΔHKL",   f"{_nn_dist:.4f}")

                except Exception as _pq_err:
                    st.error(f"Reverse projection failed: {_pq_err}")
            else:
                st.info(
                    "Enter pixel coordinates above and press **Compute ▶**, "
                    "or click directly on the detector map to auto-populate."
                )

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: BRAGG SCAN (only if scan was run)
    # ──────────────────────────────────────────────────────────────────────────
    if _has_bragg:
        with _ti["🔭 Bragg Scan"]:
            BR  = st.session_state["bragg"]
            hkl_b = BR["hkl"];  xy_b = BR["xy"];  Q_b = BR["Q"]
            st.markdown(
                f"**θ-scan Bragg positions** from `{os.path.basename(BR['poni'])}` + "
                f"`{os.path.basename(BR['cif'])}`  — {len(Q_b):,} reflections."
            )

            _bs1, _bs2, _bs3 = st.columns(3)
            _bs1.metric("Bragg reflections", f"{len(Q_b):,}")
            _bs2.metric("|Q| max (Å⁻¹)", f"{np.linalg.norm(Q_b,axis=1).max():.3f}")
            _bs3.metric("Qz range", f"{Q_b[:,2].min():.3f} → {Q_b[:,2].max():.3f}")

            _btab1, _btab2, _btab3 = st.tabs(["📍 Detector Positions", "🌐 Q-vectors 3D", "🔵 Q Polar"])

            with _btab1:
                bh_det = [
                    f"({int(hkl_b[i,0])},{int(hkl_b[i,1])},{int(hkl_b[i,2])})<br>"
                    f"x={xy_b[i,1]:.1f} px  y={xy_b[i,0]:.1f} px"
                    for i in range(len(xy_b))
                ]
                fig_bdet = go.Figure(data=[go.Scatter(
                    x=xy_b[:,1], y=xy_b[:,0], mode="markers",
                    marker=dict(size=max(2,marker_2d-2), color=t["accent"], opacity=0.8,
                                line=dict(width=0.3, color=t["marker_line"])),
                    text=bh_det, hovertemplate="%{text}<extra></extra>", name="Bragg",
                )])
                apply_layout(fig_bdet, title="Bragg Positions on Detector (pixel coords)",
                             height=520, xaxis_title="x (pixels)", yaxis_title="y (pixels)",
                             equal_aspect=True)
                st.plotly_chart(fig_bdet, config={"responsive": True})

            with _btab2:
                fig_bq3 = go.Figure(data=[go.Scatter3d(
                    x=Q_b[:,0], y=Q_b[:,1], z=Q_b[:,2], mode="markers",
                    marker=dict(size=marker_3d, color=Q_b[:,2], colorscale=colorscale,
                                colorbar=dict(title="Qz (Å⁻¹)", thickness=14),
                                opacity=0.85, line=dict(width=0)),
                    hovertemplate="Qx=%{x:.4f}<br>Qy=%{y:.4f}<br>Qz=%{z:.4f}<extra></extra>",
                )])
                apply_layout_3d(fig_bq3, title="Q-vectors from θ-scan (Q = UB · hkl)")
                st.plotly_chart(fig_bq3, config={"responsive": True})

            with _btab3:
                Qx_b = Q_b[:,0]; Qy_b = Q_b[:,1]
                phi_b = np.arctan2(Qy_b, Qx_b); r_b = np.hypot(Qx_b, Qy_b)
                mr_b  = float(np.max(r_b)) if r_b.size else 1.
                fig_bpol = go.Figure()
                for ang, lbl, col in [(0,"[100]","red"),(90,"[010]","limegreen"),(45,"[110]","dodgerblue")]:
                    fig_bpol.add_trace(go.Scatterpolar(r=[0,mr_b*1.05], theta=[ang,ang],
                        mode="lines", line=dict(color=col,dash="dash",width=1.8),
                        name=lbl, hoverinfo="skip"))
                fig_bpol.add_trace(go.Scatterpolar(
                    r=r_b, theta=np.rad2deg(phi_b), mode="markers",
                    marker=dict(size=marker_3d, color=r_b, colorscale=colorscale,
                                colorbar=dict(title="|Q⊥| (Å⁻¹)",thickness=14), opacity=0.85),
                    hovertemplate="φ=%{theta:.2f}°  |Q⊥|=%{r:.4f} Å⁻¹<extra></extra>",
                    name="|Q⊥|",
                ))
                apply_layout_polar(fig_bpol,
                    title="Q-vector Polar Representation (Qx–Qy plane)")
                st.plotly_chart(fig_bpol, config={"responsive": True})

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: POWDER PROFILE
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["📈 Powder Profile"]:
        st.markdown("**Powder diffraction stick plot** — height = multiplicity at that d-spacing.")

        df_pow = df.copy(); df_pow["d_round"] = df_pow["d (Å)"].round(4)
        grp = (df_pow.groupby("d_round")
               .agg(multiplicity=("h","count"), two_theta=("2θ (°)","first"),
                    d=("d (Å)","first"), absQ=("|Q| (Å⁻¹)","first"),
                    example_hkl=("h", lambda x:
                        f"({int(x.iloc[0])},{int(df_pow.loc[x.index[0],'k'])},{int(df_pow.loc[x.index[0],'l'])})")
               ).reset_index())

        hover_pow = [
            f"2θ = {r.two_theta:.3f}°<br>d = {r.d:.4f} Å<br>"
            f"|Q| = {r.absQ:.4f} Å⁻¹<br>Mult. = {r.multiplicity}<br>e.g. {r.example_hkl}"
            for r in grp.itertuples()
        ]

        fig_pow = go.Figure()
        for _, row in grp.iterrows():
            fig_pow.add_shape(type="line",
                x0=row.two_theta, x1=row.two_theta, y0=0., y1=float(row.multiplicity),
                line=dict(color=t["accent"], width=1.5))
        fig_pow.add_trace(go.Scatter(
            x=grp["two_theta"], y=grp["multiplicity"], mode="markers",
            marker=dict(size=7, color=grp["absQ"], colorscale=colorscale,
                        colorbar=dict(title="|Q| (Å⁻¹)",thickness=14)),
            text=hover_pow, hovertemplate="%{text}<extra></extra>", name="reflection",
        ))
        apply_layout(fig_pow,
            title=f"Powder Profile — λ = {prm['wavelength']:.5f} Å  ({prm['energy_kev']:.1f} keV)",
            height=480, xaxis_title="2θ (°)", yaxis_title="Multiplicity")
        st.plotly_chart(fig_pow, config={"responsive": True})

        with st.expander("d-spacing histogram"):
            fig_dh = px.histogram(df, x="d (Å)", nbins=60,
                                  color_discrete_sequence=[t["accent"]],
                                  title="d-spacing distribution")
            fig_dh.update_layout(plot_bgcolor=t["plot_bg"], paper_bgcolor=t["paper_bg"],
                                  font=dict(color=t["font_color"]),
                                  xaxis=dict(gridcolor=t["grid"]),
                                  yaxis=dict(gridcolor=t["grid"]), height=340,
                                  margin=dict(l=50,r=20,t=50,b=50))
            st.plotly_chart(fig_dh, config={"responsive": True})

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: B MATRIX
    # ──────────────────────────────────────────────────────────────────────────
    # ──────────────────────────────────────────────────────────────────────────
    # TAB: B MATRIX (new backend)
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🔢 B Matrix"]:
        st.markdown(
            "**Busing–Levy (1967) B matrix** — maps `[h, k, l]` → orthogonal `(Qx, Qy, Qz)` in Å⁻¹.  \n"
            "Full UB = U · B, where **U** encodes the crystal orientation (measured at QM2)."
        )
        # ── New backend ───────────────────────────────────────────────────────
        _B_new = busing_levy_B(
            prm["a"], prm["b"], prm["c"],
            prm["alpha"], prm["beta"], prm["gamma"],
        )
        _ok_B, _det_B = check_B_against_cell(
            prm["a"], prm["b"], prm["c"],
            prm["alpha"], prm["beta"], prm["gamma"],
        )
        _recip    = _det_B["from_B"]
        _recip_th = _det_B["theoretical"]

        # ── Q convention ──────────────────────────────────────────────────────
        st.info(
            "**⚙️ Q convention used in this app (Busing–Levy crystallographic):**\n\n"
            "| Quantity | Formula | Meaning |\n"
            "|---|---|---|\n"
            "| **\\|Q\\| (Å⁻¹)** | = 1/d | Used in this app (crystallographic) |\n"
            "| **Q (Å⁻¹)** | = 4π·sinθ/λ = 2π/d | Scattering physics / pyFAI |\n\n"
            "The B matrix follows **Busing & Levy, Acta Cryst. 22, 457 (1967)** — reciprocal lengths have **no 2π**.  \n"
            "Bragg law: **λ = 2d·sinθ → sinθ = λ·|Q|/2** (consistent with |Q| = 1/d).",
            icon="📐",
        )
        cb1, cb2 = st.columns(2)
        with cb1:
            st.markdown("#### B matrix (Å⁻¹)")
            _B_df = pd.DataFrame(
                _B_new,
                index=["x‖a*", "y", "z"],
                columns=["×h", "×k", "×l"],
            )
            st.dataframe(_B_df.style.format("{:.6f}"), use_container_width=True)

            st.markdown("#### Reciprocal lattice parameters (from B vs theory)")
            st.dataframe(
                pd.DataFrame({
                    "Parameter": ["a* (Å⁻¹)", "b* (Å⁻¹)", "c* (Å⁻¹)",
                                  "α* (°)", "β* (°)", "γ* (°)"],
                    "From B": [
                        f"{_recip['a_star']:.6f}", f"{_recip['b_star']:.6f}",
                        f"{_recip['c_star']:.6f}", f"{_recip['alpha_star']:.4f}",
                        f"{_recip['beta_star']:.4f}", f"{_recip['gamma_star']:.4f}",
                    ],
                    "Theory": [
                        f"{_recip_th['a_star']:.6f}", f"{_recip_th['b_star']:.6f}",
                        f"{_recip_th['c_star']:.6f}", f"{_recip_th['alpha_star']:.4f}",
                        f"{_recip_th['beta_star']:.4f}", f"{_recip_th['gamma_star']:.4f}",
                    ],
                }),
                use_container_width=True, hide_index=True,
            )
            if _ok_B:
                st.success("B matrix matches reciprocal-lattice theory ✔")
            else:
                st.error("B matrix does **not** match theoretical reciprocal parameters ❌")

        with cb2:
            st.info(
                "**Q = B · [h,k,l]ᵀ**\n\n"
                "**Q_lab = U · B · hkl = UB · hkl**\n\n"
                "U is determined from ≥2 reflections on the QM2 detector.",
                icon="📘",
            )
            st.info(
                f"**Bragg condition:** d ≥ λ/2 = {prm['wavelength']/2:.5f} Å  "
                f"at {prm['energy_kev']:.1f} keV",
                icon="📐",
            )
            st.info(
                f"**Centering — {prm['centering']}:**\n\n" +
                {
                    "P": "All reflections allowed",
                    "I": "h + k + l even",
                    "F": "h, k, l all-even or all-odd",
                    "C": "h + k even",
                    "A": "k + l even",
                    "B": "h + l even",
                    "R": "-h + k + l = 3n",
                }[prm["centering"]],
                icon="🔒",
            )
            st.info(
                f"**Unit-cell volume:** {_det_B['V']:.4f} Å³",
                icon="📦",
            )

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: UB REFINEMENT
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🎯 UB Refinement"]:
        st.markdown(
            "### QM2-Style Two-Reflection UB Refinement\n"
            "Enter the Miller indices and observed lab-frame **Q vectors** for two "
            "reflections measured on the QM2 detector. The app computes **U** such "
            "that `Q_lab = U·B·[h,k,l]ᵀ` using the Busing–Levy (1967) "
            "cross-product orthogonalisation method."
        )
        _ub_c1, _ub_c2 = st.columns(2)
        with _ub_c1:
            st.markdown("**Reflection 1**")
            _r1h = st.number_input("h₁", value=1, step=1, key="_ub_h1")
            _r1k = st.number_input("k₁", value=0, step=1, key="_ub_k1")
            _r1l = st.number_input("l₁", value=0, step=1, key="_ub_l1")
            _r1qx = st.number_input("Qx₁ (Å⁻¹)", value=0.0, format="%.5f", key="_ub_qx1")
            _r1qy = st.number_input("Qy₁ (Å⁻¹)", value=0.0, format="%.5f", key="_ub_qy1")
            _r1qz = st.number_input("Qz₁ (Å⁻¹)", value=1.0, format="%.5f", key="_ub_qz1")
        with _ub_c2:
            st.markdown("**Reflection 2**")
            _r2h = st.number_input("h₂", value=0, step=1, key="_ub_h2")
            _r2k = st.number_input("k₂", value=1, step=1, key="_ub_k2")
            _r2l = st.number_input("l₂", value=0, step=1, key="_ub_l2")
            _r2qx = st.number_input("Qx₂ (Å⁻¹)", value=0.0, format="%.5f", key="_ub_qx2")
            _r2qy = st.number_input("Qy₂ (Å⁻¹)", value=1.0, format="%.5f", key="_ub_qy2")
            _r2qz = st.number_input("Qz₂ (Å⁻¹)", value=0.0, format="%.5f", key="_ub_qz2")

        if st.button("▶ Refine UB", type="primary", key="_ub_refine_btn",
                     use_container_width=True):
            try:
                _UB_ref, _U_ref, _B_ref, _ub_info = refine_UB_from_two_reflections(
                    _r1h, _r1k, _r1l, _r1qx, _r1qy, _r1qz,
                    _r2h, _r2k, _r2l, _r2qx, _r2qy, _r2qz,
                    B,
                )
                st.session_state["ub_refined"] = {
                    "UB": _UB_ref, "U": _U_ref, "B": _B_ref, "info": _ub_info,
                }
            except Exception as _ub_err:
                st.error(f"UB refinement failed: {_ub_err}")

        if "ub_refined" in st.session_state:
            _ubr = st.session_state["ub_refined"]
            _UB_r = _ubr["UB"]; _U_r = _ubr["U"]; _info_r = _ubr["info"]
            st.divider()
            _mc1, _mc2, _mc3, _mc4 = st.columns(4)
            _mc1.metric("Residual |ΔQ₁| (Å⁻¹)", f"{_info_r['residual_1']:.2e}")
            _mc2.metric("Residual |ΔQ₂| (Å⁻¹)", f"{_info_r['residual_2']:.2e}")
            _mc3.metric("U ortho error",          f"{_info_r['U_ortho_error']:.2e}")
            _mc4.metric("det(U)",                 f"{_info_r['det_U']:.6f}")

            _ubc1, _ubc2 = st.columns(2)
            with _ubc1:
                st.markdown("#### UB matrix (Å⁻¹)")
                st.dataframe(
                    pd.DataFrame(_UB_r, index=["x","y","z"],
                                 columns=["×h","×k","×l"]).style.format("{:.6f}"),
                    use_container_width=True,
                )
            with _ubc2:
                st.markdown("#### U matrix (dimensionless)")
                st.dataframe(
                    pd.DataFrame(_U_r, index=["x","y","z"],
                                 columns=["a*","b*","c*"]).style.format("{:.6f}"),
                    use_container_width=True,
                )

            # ── UB-refined lab-frame projection of all reflections ─────────
            st.divider()
            st.markdown("#### UB-refined lab-frame projection")
            st.caption(
                "Q_lab = UB · [h,k,l]ᵀ  applied to every reflection in the computed list."
            )
            _hkl_mat = df[["h","k","l"]].values.T.astype(float)
            _Q_lab   = _UB_r @ _hkl_mat
            _df_lab  = df.copy()
            _df_lab["Qx_lab (Å⁻¹)"] = _Q_lab[0]
            _df_lab["Qy_lab (Å⁻¹)"] = _Q_lab[1]
            _df_lab["Qz_lab (Å⁻¹)"] = _Q_lab[2]
            st.session_state["df_lab"] = _df_lab

            _fig_ub = go.Figure(data=[go.Scatter3d(
                x=_Q_lab[0], y=_Q_lab[1], z=_Q_lab[2],
                mode="markers",
                marker=dict(size=marker_3d, color=_Q_lab[2],
                            colorscale=colorscale,
                            colorbar=dict(title="Qz_lab (Å⁻¹)", thickness=14),
                            opacity=0.85, line=dict(width=0)),
                hovertemplate=(
                    "(%{customdata[0]}, %{customdata[1]}, %{customdata[2]})<br>"
                    "Qx=%{x:.4f}  Qy=%{y:.4f}  Qz=%{z:.4f}<extra></extra>"
                ),
                customdata=df[["h","k","l"]].values.astype(int),
                name="UB·hkl",
            )])
            apply_layout_3d(_fig_ub,
                title="Reciprocal space — UB-refined lab frame (Q_lab = UB·hkl)")
            st.plotly_chart(_fig_ub, config={"responsive": True})
        else:
            st.info("Enter two reflections and click **▶ Refine UB** to compute U.", icon="📐")

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: U-MATRIX VISUALIZATION
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🔮 U-Matrix"]:
        st.markdown(
            "### U-Matrix Visualisation\n"
            "The **U matrix** encodes how the crystal is oriented relative to the "
            "lab frame. Each column is a reciprocal-lattice basis vector (a*, b*, c*) "
            "expressed in lab coordinates.  \n"
            "A perfect alignment gives U = I (identity).  \n"
            "`det(U) = +1` confirms a right-handed coordinate system."
        )
        if "ub_refined" in st.session_state:
            _U_vis  = st.session_state["ub_refined"]["U"]
            _UB_vis = st.session_state["ub_refined"]["UB"]

            _uc1, _uc2 = st.columns(2)
            with _uc1:
                st.markdown("#### U matrix")
                st.dataframe(
                    pd.DataFrame(_U_vis,
                                 index=["x_lab","y_lab","z_lab"],
                                 columns=["a*","b*","c*"]).style.format("{:.6f}"),
                    use_container_width=True,
                )
                st.markdown("#### UB matrix")
                st.dataframe(
                    pd.DataFrame(_UB_vis,
                                 index=["x_lab","y_lab","z_lab"],
                                 columns=["×h","×k","×l"]).style.format("{:.6f}"),
                    use_container_width=True,
                )

            with _uc2:
                # ── 3D arrow plot of U columns (a*, b*, c* in lab frame) ────
                _origin   = np.zeros((3, 3))
                _cols     = _U_vis.T            # shape (3,3): [a*_col, b*_col, c*_col]
                _labels   = ["a*", "b*", "c*"]
                _colors   = ["#dc2626", "#16a34a", "#2563eb"]
                _fig_U = go.Figure()
                for _vi, (_col, _lbl, _clr) in enumerate(
                        zip(_cols, _labels, _colors)):
                    _fig_U.add_trace(go.Scatter3d(
                        x=[0, _col[0]], y=[0, _col[1]], z=[0, _col[2]],
                        mode="lines+text",
                        line=dict(color=_clr, width=6),
                        text=["", _lbl],
                        textfont=dict(color=_clr, size=14),
                        name=_lbl,
                    ))
                    _fig_U.add_trace(go.Cone(
                        x=[_col[0]], y=[_col[1]], z=[_col[2]],
                        u=[_col[0]*0.15], v=[_col[1]*0.15], w=[_col[2]*0.15],
                        colorscale=[[0,_clr],[1,_clr]],
                        showscale=False, sizemode="absolute", sizeref=0.08,
                    ))
                apply_layout_3d(_fig_U,
                    title="U-matrix columns: a*, b*, c* in lab frame")
                st.plotly_chart(_fig_U, config={"responsive": True})

            # ── Euler angles (ZXZ convention) ─────────────────────────────
            st.markdown("#### Euler angles from U (ZXZ convention)")
            try:
                from scipy.spatial.transform import Rotation as _Rot
                _euler = _Rot.from_matrix(_U_vis).as_euler("ZXZ", degrees=True)
                _ec1, _ec2, _ec3 = st.columns(3)
                _ec1.metric("φ₁ (Z)", f"{_euler[0]:.4f}°")
                _ec2.metric("Φ  (X)", f"{_euler[1]:.4f}°")
                _ec3.metric("φ₂ (Z)", f"{_euler[2]:.4f}°")
            except Exception:
                st.warning("scipy not available — Euler angles skipped.")
        else:
            st.info("Run **UB Refinement** first to visualise the U matrix.", icon="🔮")

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: CRYSTALLOGRAPHY DIAGNOSTICS
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["🔬 Diagnostics"]:
        st.markdown("### Full Crystallography Diagnostics Panel")
        _ok_diag, _det_diag = check_B_against_cell(
            prm["a"], prm["b"], prm["c"],
            prm["alpha"], prm["beta"], prm["gamma"],
        )
        _r_diag    = _det_diag["from_B"]
        _r_th_diag = _det_diag["theoretical"]

        # ── Summary metrics ───────────────────────────────────────────────────
        _dm1, _dm2, _dm3, _dm4, _dm5 = st.columns(5)
        _dm1.metric("V (Å³)",       f"{_det_diag['V']:.4f}")
        _dm2.metric("a* (Å⁻¹)",    f"{_r_diag['a_star']:.6f}")
        _dm3.metric("b* (Å⁻¹)",    f"{_r_diag['b_star']:.6f}")
        _dm4.metric("c* (Å⁻¹)",    f"{_r_diag['c_star']:.6f}")
        _dm5.metric("B valid",      "✔ Yes" if _ok_diag else "❌ No")

        st.divider()
        _diag_c1, _diag_c2 = st.columns(2)

        with _diag_c1:
            st.markdown("#### Reciprocal lattice — B vs theory")
            _diag_tbl = pd.DataFrame({
                "Parameter": ["a* (Å⁻¹)","b* (Å⁻¹)","c* (Å⁻¹)",
                              "α* (°)","β* (°)","γ* (°)"],
                "From B":  [f"{_r_diag['a_star']:.6f}", f"{_r_diag['b_star']:.6f}",
                            f"{_r_diag['c_star']:.6f}", f"{_r_diag['alpha_star']:.4f}",
                            f"{_r_diag['beta_star']:.4f}", f"{_r_diag['gamma_star']:.4f}"],
                "Theory":  [f"{_r_th_diag['a_star']:.6f}", f"{_r_th_diag['b_star']:.6f}",
                            f"{_r_th_diag['c_star']:.6f}", f"{_r_th_diag['alpha_star']:.4f}",
                            f"{_r_th_diag['beta_star']:.4f}", f"{_r_th_diag['gamma_star']:.4f}"],
                "Δ":       [
                    f"{abs(_r_diag['a_star']     - _r_th_diag['a_star']):.2e}",
                    f"{abs(_r_diag['b_star']     - _r_th_diag['b_star']):.2e}",
                    f"{abs(_r_diag['c_star']     - _r_th_diag['c_star']):.2e}",
                    f"{abs(_r_diag['alpha_star'] - _r_th_diag['alpha_star']):.4f}",
                    f"{abs(_r_diag['beta_star']  - _r_th_diag['beta_star']):.4f}",
                    f"{abs(_r_diag['gamma_star'] - _r_th_diag['gamma_star']):.4f}",
                ],
            })
            st.dataframe(_diag_tbl, use_container_width=True, hide_index=True)

            # ── Orthogonality of B ─────────────────────────────────────────
            st.markdown("#### B^T · B (should equal G* = reciprocal metric tensor)")
            _Bmat  = busing_levy_B(prm["a"], prm["b"], prm["c"],
                                   prm["alpha"], prm["beta"], prm["gamma"])
            _BtB   = _Bmat.T @ _Bmat
            st.dataframe(
                pd.DataFrame(_BtB, index=["h","k","l"],
                             columns=["h","k","l"]).style.format("{:.6f}"),
                use_container_width=True,
            )

        with _diag_c2:
            st.markdown("#### Direct lattice parameters (input)")
            _dir_tbl = pd.DataFrame({
                "Parameter": ["a (Å)", "b (Å)", "c (Å)", "α (°)", "β (°)", "γ (°)"],
                "Value": [f"{prm['a']:.6f}", f"{prm['b']:.6f}", f"{prm['c']:.6f}",
                          f"{prm['alpha']:.4f}", f"{prm['beta']:.4f}", f"{prm['gamma']:.4f}"],
            })
            st.dataframe(_dir_tbl, use_container_width=True, hide_index=True)

            # ── UB diagnostics (if refined) ────────────────────────────────
            if "ub_refined" in st.session_state:
                st.markdown("#### UB refinement residuals")
                _ub_diag = st.session_state["ub_refined"]["info"]
                st.dataframe(pd.DataFrame({
                    "Metric": ["Residual |ΔQ₁| (Å⁻¹)", "Residual |ΔQ₂| (Å⁻¹)",
                               "U ortho error", "det(U)"],
                    "Value":  [f"{_ub_diag['residual_1']:.3e}",
                               f"{_ub_diag['residual_2']:.3e}",
                               f"{_ub_diag['U_ortho_error']:.3e}",
                               f"{_ub_diag['det_U']:.6f}"],
                }), use_container_width=True, hide_index=True)

                # ── |Q| comparison: computed vs UB-refined ─────────────────
                if "df_lab" in st.session_state:
                    _dfl = st.session_state["df_lab"]
                    _Q_lab_mag = np.linalg.norm(
                        _dfl[["Qx_lab (Å⁻¹)","Qy_lab (Å⁻¹)","Qz_lab (Å⁻¹)"]].values,
                        axis=1,
                    )
                    _dQ = _Q_lab_mag - _dfl["|Q| (Å⁻¹)"].values
                    st.markdown("#### |Q| consistency: UB-lab vs B-crystal")
                    _fig_dQ = px.histogram(
                        pd.DataFrame({"Δ|Q| (Å⁻¹)": _dQ}),
                        x="Δ|Q| (Å⁻¹)", nbins=60,
                        color_discrete_sequence=[t["accent"]],
                    )
                    _fig_dQ.update_layout(
                        template=_plotly_template(),
                        plot_bgcolor=t["plot_bg"], paper_bgcolor=t["paper_bg"],
                        font=dict(color=t["font_color"]),
                        height=250, margin=dict(l=40,r=10,t=30,b=40),
                    )
                    st.plotly_chart(_fig_dQ, config={"responsive": True})
                    st.caption(
                        f"Mean Δ|Q| = {_dQ.mean():.3e} Å⁻¹  |  "
                        f"Max Δ|Q| = {np.abs(_dQ).max():.3e} Å⁻¹  "
                        "(should be ~0 for U = identity)"
                    )
            else:
                st.info("Run **UB Refinement** to see residual diagnostics.", icon="🎯")

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: STRUCTURE FACTORS
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["⚗️ Structure Factors"]:
        t = theme()
        st.caption(
            "Define the atomic basis, apply crystal symmetry to generate equivalent "
            "positions, then compute F(hkl) for every reflection using the "
            "Cromer-Mann atomic form factors (International Tables vol. C)."
        )

        _sf_tab1, _sf_tab2, _sf_tab3, _sf_tab4 = st.tabs([
            "🔵 Alter Atomic Positions",
            "🔷 Alter Crystal Symmetry",
            "🟢 Calculate F(hkl)",
            "🔮 Crystal View",
        ])

        # ── shared presets (used across tabs) ────────────────────────────────
        _basis_presets = {
            "SrTiO3 — Pm-3m (full unit cell)": pd.DataFrame([
                {"label":"Sr1","element":"Sr","u":0.0,"v":0.0,"w":0.0,"occ":1.0,"Uiso":0.005},
                {"label":"Ti1","element":"Ti","u":0.5,"v":0.5,"w":0.5,"occ":1.0,"Uiso":0.005},
                {"label":"O1", "element":"O", "u":0.5,"v":0.5,"w":0.0,"occ":1.0,"Uiso":0.008},
                {"label":"O2", "element":"O", "u":0.5,"v":0.0,"w":0.5,"occ":1.0,"Uiso":0.008},
                {"label":"O3", "element":"O", "u":0.0,"v":0.5,"w":0.5,"occ":1.0,"Uiso":0.008},
            ]),
            "GdScO3 — Pnma (asymmetric unit)": pd.DataFrame([
                {"label":"Gd1","element":"Gd","u":0.0681,"v":0.2500,"w":0.9920,"occ":1.0,"Uiso":0.004},
                {"label":"Sc1","element":"Sc","u":0.0000,"v":0.0000,"w":0.5000,"occ":1.0,"Uiso":0.004},
                {"label":"O1", "element":"O", "u":0.4870,"v":0.2500,"w":0.0740,"occ":1.0,"Uiso":0.006},
                {"label":"O2", "element":"O", "u":0.3120,"v":0.0460,"w":0.6950,"occ":1.0,"Uiso":0.006},
            ]),
            "Si — Fd-3m (asymmetric unit)": pd.DataFrame([
                {"label":"Si1","element":"Si","u":0.0,"v":0.0,"w":0.0,"occ":1.0,"Uiso":0.005},
            ]),
            "LaAlO3 — R-3c (asymmetric unit)": pd.DataFrame([
                {"label":"La1","element":"La","u":0.0000,"v":0.0000,"w":0.2500,"occ":1.0,"Uiso":0.005},
                {"label":"Al1","element":"Al","u":0.0000,"v":0.0000,"w":0.0000,"occ":1.0,"Uiso":0.005},
                {"label":"O1", "element":"O", "u":0.4638,"v":0.0000,"w":0.2500,"occ":1.0,"Uiso":0.007},
            ]),
            "BaTiO3 — P4mm (full unit cell)": pd.DataFrame([
                {"label":"Ba1","element":"Ba","u":0.0,"v":0.0,"w":0.0000,"occ":1.0,"Uiso":0.005},
                {"label":"Ti1","element":"Ti","u":0.5,"v":0.5,"w":0.5120,"occ":1.0,"Uiso":0.005},
                {"label":"O1", "element":"O", "u":0.5,"v":0.5,"w":0.0240,"occ":1.0,"Uiso":0.008},
                {"label":"O2", "element":"O", "u":0.5,"v":0.0,"w":0.5150,"occ":1.0,"Uiso":0.008},
                {"label":"O3", "element":"O", "u":0.0,"v":0.5,"w":0.5150,"occ":1.0,"Uiso":0.008},
            ]),
        }

        # initialise session-state atom table
        if "sf_atoms" not in st.session_state:
            st.session_state["sf_atoms"] = _DEFAULT_ATOMS.copy()

        # ── 1. ALTER ATOMIC POSITIONS ─────────────────────────────────────────
        with _sf_tab1:
            st.markdown("#### Alter Atomic Positions")
            st.caption(
                "Equivalent to **xtl.Atoms** (asymmetric unit) and "
                "**xtl.Structure** (full P1 cell after generate_lattice). "
                "Edit the table directly, or use the forms below to "
                "`changeatom()` / `addatom()` / remove by index."
            )

            # ── Structure source selector ──────────────────────────────────────
            st.markdown("##### Load structure from")
            _src_cols = st.columns([2, 2, 2])
            with _src_cols[0]:
                _sidebar_cif_label = (
                    f"📂 `{os.path.basename(cif_path_input)}`"
                    if cif_ok else "⚠️ No CIF in sidebar"
                )
                st.caption(_sidebar_cif_label)
                if st.button("⬆ Load from sidebar CIF",
                             key="_sf_src_cif", use_container_width=True,
                             disabled=not cif_ok,
                             help="Load atomic positions from the CIF file set in the sidebar "
                                  "(same file used for Compute Reflections)"):
                    _cif_src_df = try_read_cif_atoms(cif_path_input)
                    if _cif_src_df is not None and len(_cif_src_df) > 0:
                        st.session_state["sf_atoms"] = _cif_src_df.reset_index(drop=True)
                        st.session_state.pop("sf_expanded_atoms", None)
                        st.success(
                            f"✅ Loaded {len(_cif_src_df)} atom(s) from "
                            f"`{os.path.basename(cif_path_input)}`"
                        )
                        st.rerun()
                    else:
                        st.error("Could not read atoms from CIF file.")

            with _src_cols[1]:
                st.caption(
                    f"a={prm['a']:.4f}  b={prm['b']:.4f}  c={prm['c']:.4f} Å  "
                    f"({prm.get('centering','P')})"
                )
                if st.button("📐 Use sidebar lattice params",
                             key="_sf_src_prm", use_container_width=True,
                             help="Sync lattice parameters from the sidebar "
                                  "(does not change atomic positions)"):
                    st.session_state["sf_sync_prm"] = {
                        "a": prm["a"], "b": prm["b"], "c": prm["c"],
                        "alpha": prm["alpha"], "beta": prm["beta"], "gamma": prm["gamma"],
                        "centering": prm.get("centering", "P"),
                        "energy_kev": prm["energy_kev"],
                        "wavelength": prm["wavelength"],
                    }
                    st.success(
                        f"✅ Lattice synced: a={prm['a']:.4f} b={prm['b']:.4f} "
                        f"c={prm['c']:.4f} Å"
                    )

            with _src_cols[2]:
                st.caption("CIF atoms + sidebar lattice together")
                if st.button("🔄 Load CIF + sync lattice",
                             key="_sf_src_both", use_container_width=True,
                             disabled=not cif_ok,
                             help="Load atoms from sidebar CIF and sync lattice parameters"):
                    _cif_both_df = try_read_cif_atoms(cif_path_input)
                    if _cif_both_df is not None and len(_cif_both_df) > 0:
                        st.session_state["sf_atoms"] = _cif_both_df.reset_index(drop=True)
                        st.session_state.pop("sf_expanded_atoms", None)
                    st.session_state["sf_sync_prm"] = {
                        "a": prm["a"], "b": prm["b"], "c": prm["c"],
                        "alpha": prm["alpha"], "beta": prm["beta"], "gamma": prm["gamma"],
                        "centering": prm.get("centering", "P"),
                        "energy_kev": prm["energy_kev"],
                        "wavelength": prm["wavelength"],
                    }
                    st.success(
                        f"✅ Loaded {len(_cif_both_df) if _cif_both_df is not None else 0} "
                        f"atom(s) + lattice synced."
                    )
                    st.rerun()

            # Show synced lattice params if available
            if "sf_sync_prm" in st.session_state:
                _sp = st.session_state["sf_sync_prm"]
                st.info(
                    f"**Synced lattice:** a={_sp['a']:.4f} b={_sp['b']:.4f} "
                    f"c={_sp['c']:.4f} Å  |  "
                    f"α={_sp['alpha']:.2f}° β={_sp['beta']:.2f}° γ={_sp['gamma']:.2f}°  |  "
                    f"Centering: {_sp['centering']}  |  "
                    f"{_sp['energy_kev']:.2f} keV / {_sp['wavelength']:.5f} Å",
                    icon="📐",
                )

            st.divider()

            # ── Preset loader ─────────────────────────────────────────────────
            _bp_c1, _bp_c2 = st.columns([4, 1])
            with _bp_c1:
                _basis_choice = st.selectbox(
                    "Load structure preset  (xtl = Crystal(preset))",
                    ["(keep current)"] + list(_basis_presets.keys()),
                    key="_sf_basis_preset")
            with _bp_c2:
                st.write(""); st.write("")
                if st.button("Load ▶", key="_sf_load_basis", use_container_width=True,
                             disabled=(_basis_choice == "(keep current)")):
                    st.session_state["sf_atoms"] = _basis_presets[_basis_choice].copy()
                    st.session_state.pop("sf_expanded_atoms", None)
                    st.rerun()

            # ── CIF file loader ───────────────────────────────────────────────
            _cif_c1, _cif_c2 = st.columns([4, 1])
            with _cif_c1:
                if cif_ok:
                    st.caption(
                        f"📂 **Load from CIF file:**  `{os.path.basename(cif_path_input)}`  "
                        "— reads all atomic sites (fractional coords, element, occ, Uiso)"
                    )
                else:
                    st.caption("⚠️ Set a valid **.cif** path in the sidebar to enable CIF loading")
            with _cif_c2:
                st.write("")
                if st.button("Load ▶", key="_sf_load_cif",
                             use_container_width=True, disabled=not cif_ok):
                    _cif_atoms_df = try_read_cif_atoms(cif_path_input)
                    if _cif_atoms_df is not None and len(_cif_atoms_df) > 0:
                        st.session_state["sf_atoms"] = _cif_atoms_df.reset_index(drop=True)
                        st.session_state.pop("sf_expanded_atoms", None)
                        st.success(
                            f"✅ Loaded **{len(_cif_atoms_df)} atom(s)** from "
                            f"`{os.path.basename(cif_path_input)}` — "
                            "P1 asymmetric unit ready to edit."
                        )
                        st.rerun()
                    else:
                        st.error(
                            "Could not read atoms from CIF.  "
                            "Check that ASE is installed and the file is valid."
                        )

            st.divider()

            # ── xtl.Atoms.info() — editable symmetric positions ───────────────
            st.markdown("**`xtl.Atoms.info()`  —  Symmetric positions (asymmetric unit)**")
            _edited = st.data_editor(
                st.session_state["sf_atoms"].reset_index(drop=True),
                num_rows="dynamic",
                use_container_width=True,
                key="_sf_atom_editor",
                column_config={
                    "label":   st.column_config.TextColumn("Label", width="small"),
                    "element": st.column_config.TextColumn("Element", width="small",
                                  help="Chemical symbol, e.g. Sr, Ti, O"),
                    "u": st.column_config.NumberColumn("u (x)", format="%.4f",
                                  min_value=0.0, max_value=1.0),
                    "v": st.column_config.NumberColumn("v (y)", format="%.4f",
                                  min_value=0.0, max_value=1.0),
                    "w": st.column_config.NumberColumn("w (z)", format="%.4f",
                                  min_value=0.0, max_value=1.0),
                    "occ":  st.column_config.NumberColumn("Occ", format="%.3f",
                                  min_value=0.0, max_value=1.0),
                    "Uiso": st.column_config.NumberColumn("U_iso (Å²)", format="%.4f",
                                  min_value=0.0, max_value=2.0),
                },
            )
            if _edited is not None:
                st.session_state["sf_atoms"] = _edited.reset_index(drop=True)

            _n_asym = len(st.session_state["sf_atoms"])
            st.caption(f"{_n_asym} atom(s) in asymmetric unit  ·  "
                       "Available elements: " + ", ".join(sorted(_CM_FF.keys())))

            st.divider()

            # ── changeatom() ──────────────────────────────────────────────────
            with st.expander("✏️  changeatom(idx, …)  — modify an existing atom"):
                _atoms_now = st.session_state["sf_atoms"]
                _ca_c1, _ca_c2 = st.columns([1, 3])
                with _ca_c1:
                    _ca_idx = st.number_input("idx", 0,
                                              max(0, len(_atoms_now)-1), 0,
                                              key="_ca_idx",
                                              help="Row index (0-based)")
                _ca_row = _atoms_now.iloc[_ca_idx] if len(_atoms_now) > 0 else {}
                with _ca_c2:
                    _ca_lbl = st.text_input("label",
                        value=str(_ca_row.get("label","?")),
                        key="_ca_label")
                _ca_col = st.columns(5)
                with _ca_col[0]: _ca_el  = st.text_input("element",
                    value=str(_ca_row.get("element","O")), key="_ca_el")
                with _ca_col[1]: _ca_u   = st.number_input("u", 0.0, 1.0,
                    float(_ca_row.get("u",0.0)),   format="%.4f", key="_ca_u")
                with _ca_col[2]: _ca_v   = st.number_input("v", 0.0, 1.0,
                    float(_ca_row.get("v",0.0)),   format="%.4f", key="_ca_v")
                with _ca_col[3]: _ca_w   = st.number_input("w", 0.0, 1.0,
                    float(_ca_row.get("w",0.0)),   format="%.4f", key="_ca_w")
                with _ca_col[4]: _ca_occ = st.number_input("occ", 0.0, 1.0,
                    float(_ca_row.get("occ",1.0)), format="%.3f", key="_ca_occ")
                _ca_c3, _ca_c4 = st.columns(2)
                with _ca_c3:
                    _ca_uiso = st.number_input("Uiso (Å²)", 0.0, 2.0,
                        float(_ca_row.get("Uiso",0.005)), format="%.4f", key="_ca_uiso")
                with _ca_c4:
                    st.write("")
                    if st.button("Apply changeatom()", key="_ca_apply",
                                 use_container_width=True):
                        _df_tmp = st.session_state["sf_atoms"].copy()
                        _df_tmp.iloc[_ca_idx] = {
                            "label":_ca_lbl, "element":_ca_el,
                            "u":_ca_u, "v":_ca_v, "w":_ca_w,
                            "occ":_ca_occ, "Uiso":_ca_uiso,
                        }
                        st.session_state["sf_atoms"] = _df_tmp.reset_index(drop=True)
                        st.session_state.pop("sf_expanded_atoms", None)
                        st.rerun()

            # ── addatom() ─────────────────────────────────────────────────────
            with st.expander("➕  addatom(…)  — insert a new atom"):
                _aa_cols = st.columns(7)
                labels_aa = ["label","element","u","v","w","occ","Uiso"]
                defaults  = ["New1","O",0.5,0.5,0.5,1.0,0.005]
                _aa_vals  = []
                for _ci, (_lbl, _dv) in enumerate(zip(labels_aa, defaults)):
                    with _aa_cols[_ci]:
                        if isinstance(_dv, str):
                            _aa_vals.append(st.text_input(_lbl, _dv,
                                key=f"_aa_{_lbl}"))
                        else:
                            _fmt = "%.3f" if _lbl == "occ" else "%.4f"
                            _aa_vals.append(st.number_input(_lbl, 0.0,
                                2.0 if _lbl=="Uiso" else 1.0,
                                float(_dv), format=_fmt, key=f"_aa_{_lbl}"))
                _aa_c1, _aa_c2 = st.columns(2)
                with _aa_c1:
                    _aa_ins_idx = st.number_input(
                        "Insert before index (−1 = append)", -1,
                        len(st.session_state["sf_atoms"]), -1, key="_aa_idx")
                with _aa_c2:
                    st.write("")
                    if st.button("Apply addatom()", key="_aa_apply",
                                 use_container_width=True):
                        _new_row = pd.DataFrame([{
                            "label":_aa_vals[0], "element":_aa_vals[1],
                            "u":float(_aa_vals[2]), "v":float(_aa_vals[3]),
                            "w":float(_aa_vals[4]),
                            "occ":float(_aa_vals[5]), "Uiso":float(_aa_vals[6]),
                        }])
                        _df_tmp = st.session_state["sf_atoms"].copy()
                        if _aa_ins_idx < 0 or _aa_ins_idx >= len(_df_tmp):
                            _df_tmp = pd.concat([_df_tmp, _new_row],
                                                ignore_index=True)
                        else:
                            _top = _df_tmp.iloc[:_aa_ins_idx]
                            _bot = _df_tmp.iloc[_aa_ins_idx:]
                            _df_tmp = pd.concat([_top, _new_row, _bot],
                                                ignore_index=True)
                        st.session_state["sf_atoms"] = _df_tmp.reset_index(drop=True)
                        st.session_state.pop("sf_expanded_atoms", None)
                        st.rerun()

            # ── remove atom ───────────────────────────────────────────────────
            with st.expander("🗑️  Remove atom by index"):
                _rm_c1, _rm_c2 = st.columns(2)
                with _rm_c1:
                    _rm_idx = st.number_input("idx to remove", 0,
                        max(0, len(st.session_state["sf_atoms"])-1), 0,
                        key="_rm_idx")
                with _rm_c2:
                    st.write("")
                    if st.button("Remove atom", key="_rm_apply",
                                 use_container_width=True,
                                 disabled=(len(st.session_state["sf_atoms"])==0)):
                        _df_tmp = st.session_state["sf_atoms"].drop(
                            index=_rm_idx).reset_index(drop=True)
                        st.session_state["sf_atoms"] = _df_tmp
                        st.session_state.pop("sf_expanded_atoms", None)
                        st.rerun()

            st.divider()

            # ── generate_lattice() + Structure.info() ─────────────────────────
            st.markdown("**`xtl.generate_lattice()`  —  expand to full P1 structure**")
            _symops_for_gen = st.session_state.get(
                "sf_symops_text",
                _SYMOP_PRESETS["Pm-3m (#221)  —  cubic perovskite (SrTiO3, BaTiO3)"])
            _n_ops_gen = len([l for l in _symops_for_gen.splitlines()
                              if l.strip() and not l.strip().startswith("#")])
            st.caption(f"Using {_n_ops_gen} symmetry op(s) from the "
                       "**Alter Crystal Symmetry** tab.")

            if st.button("▶  generate_lattice()", use_container_width=True,
                         key="_gen_lat_btn"):
                _expanded = expand_by_symmetry(
                    st.session_state["sf_atoms"], _symops_for_gen)
                st.session_state["sf_expanded_atoms"] = _expanded
                st.success(
                    f"Generated **{len(_expanded)}** sites  "
                    f"({len(st.session_state['sf_atoms'])} asym. × {_n_ops_gen} ops)")

            # ── xtl.Structure.info() ──────────────────────────────────────────
            if "sf_expanded_atoms" in st.session_state:
                _exp = st.session_state["sf_expanded_atoms"]
                st.markdown(
                    f"**`xtl.Structure.info()`  —  All positions in P1 symmetry "
                    f"({len(_exp)} sites)**")
                _disp_c = ["label","element","u","v","w","occ","Uiso","symop"]
                st.dataframe(
                    _exp[[c for c in _disp_c if c in _exp.columns]]
                    .style.format({"u":"{:.4f}","v":"{:.4f}","w":"{:.4f}",
                                   "occ":"{:.3f}","Uiso":"{:.4f}"}),
                    use_container_width=True, height=280,
                )
                _exp_c1, _exp_c2 = st.columns(2)
                with _exp_c1:
                    if st.button("📋 Load P1 structure into atom list",
                                 key="_sf_use_expanded", use_container_width=True):
                        st.session_state["sf_atoms"] = (
                            _exp[["label","element","u","v","w","occ","Uiso"]]
                            .reset_index(drop=True))
                        st.rerun()
                with _exp_c2:
                    _csv_str = _exp.to_csv(index=False).encode("utf-8")
                    st.download_button("⬇ Download P1 structure CSV",
                        _csv_str, file_name="structure_P1.csv",
                        mime="text/csv", key="_dl_p1")

            # ── missing element warning ───────────────────────────────────────
            _missing_el = [
                str(r.get("element","")).strip().capitalize()
                for _, r in st.session_state["sf_atoms"].iterrows()
                if str(r.get("element","")).strip().capitalize() not in _CM_FF
            ]
            if _missing_el:
                st.warning(
                    f"⚠️ Form-factor data missing for: "
                    f"**{', '.join(set(_missing_el))}** "
                    "— a fallback (f ≈ Z·exp(−3s²)) will be used."
                )

        # ── 2. CRYSTAL SYMMETRY ───────────────────────────────────────────────
        with _sf_tab2:
            st.markdown("#### Symmetry operations")
            st.caption(
                "Operations are written in coordinate triplet notation: e.g. "
                "`x,y,z` or `-x+1/2,-y,z+1/2`.  One operation per line.  "
                "Fractional translations like `1/2` are evaluated numerically. "
                "Results are wrapped to [0, 1)."
            )

            # Preset selector
            _sp_choice = st.selectbox(
                "Space-group preset",
                list(_SYMOP_PRESETS.keys()),
                key="_sf_sg_preset",
            )
            if st.button("Apply preset to text box", key="_sf_apply_preset",
                        ):
                st.session_state["sf_symops_text"] = _SYMOP_PRESETS[_sp_choice]
                st.rerun()

            # Editable text area
            _default_symop_text = st.session_state.get(
                "sf_symops_text", _SYMOP_PRESETS["Pm-3m (#221)  —  cubic perovskite (SrTiO3, BaTiO3)"]
            )
            _symops_text = st.text_area(
                "Symmetry operations (one per line)",
                value=_default_symop_text,
                height=220,
                key="_sf_symops_textarea",
            )
            st.session_state["sf_symops_text"] = _symops_text

            _n_ops = len([l for l in _symops_text.splitlines()
                          if l.strip() and not l.strip().startswith("#")])
            st.caption(f"**{_n_ops}** symmetry operation(s) defined")

            if st.button("▶ Generate equivalent positions", use_container_width=True,
                         key="_sf_gen_eq"):
                _atoms_in = st.session_state.get("sf_atoms", _DEFAULT_ATOMS)
                _expanded = expand_by_symmetry(_atoms_in, _symops_text)
                st.session_state["sf_expanded_atoms"] = _expanded
                st.success(
                    f"Generated **{len(_expanded)}** equivalent sites "
                    f"from {len(_atoms_in)} asymmetric-unit atom(s) and "
                    f"{_n_ops} symmetry operation(s)."
                )

            # Show expanded atoms if available
            if "sf_expanded_atoms" in st.session_state:
                _exp = st.session_state["sf_expanded_atoms"]
                st.markdown(f"**Expanded unit cell — {len(_exp)} sites**")
                _disp_cols = ["label","element","u","v","w","occ","Uiso","symop"]
                st.dataframe(
                    _exp[[c for c in _disp_cols if c in _exp.columns]].style.format(
                        {"u":"{:.4f}","v":"{:.4f}","w":"{:.4f}",
                         "occ":"{:.3f}","Uiso":"{:.4f}"}),
                    use_container_width=True, height=300,
                )
                if st.button("📋 Use expanded list for F(hkl) calculation",
                             key="_sf_use_expanded_sym", use_container_width=True):
                    _exp_clean = _exp[["label","element","u","v","w","occ","Uiso"]].copy()
                    st.session_state["sf_atoms"] = _exp_clean.reset_index(drop=True)
                    st.success("Expanded atom list loaded into Atomic Basis tab.")

        # ── 3. CALCULATE F(hkl) ───────────────────────────────────────────────
        with _sf_tab3:
            st.markdown("#### Structure factor F(hkl) → Powder pattern  "
                        "`simulate_powder()`")

            # ── formula display ───────────────────────────────────────────────
            _f3c1, _f3c2 = st.columns(2)
            with _f3c1:
                st.latex(
                    r"F(\mathbf{Q}) = \sum_j occ_j \cdot f_j(s) \cdot "
                    r"e^{-B_j s^2} \cdot e^{2\pi i(hu_j+kv_j+lw_j)}"
                )
                st.caption(
                    "**X-ray:** f_j(s) = Cromer-Mann (IT vol. C),  s = sinθ/λ = 1/(2d)\n\n"
                    "**Neutron:** replace f_j with b_coh (fm, Q-independent, NIST)"
                )
            with _f3c2:
                st.latex(
                    r"I_{powder}(d) = \sum_{\text{equiv}} |F(hkl)|^2 \cdot L_P(\theta)"
                )
                st.caption(
                    "Σ_equiv sums all equivalent reflections at same d-spacing  "
                    "= multiplicity × |F|²\n\n"
                    "L_P = (1+cos²2θ) / (sin²θ · cosθ)"
                )

            st.divider()

            # ── controls ──────────────────────────────────────────────────────
            _atoms_for_sf = st.session_state.get("sf_atoms", _DEFAULT_ATOMS)
            st.info(
                f"Using **{len(_atoms_for_sf)}** atom(s).  "
                "Edit in **Atomic Basis** → apply symmetry in **Crystal Symmetry** "
                "→ load P1 list back into Atomic Basis before computing.",
                icon="ℹ️",
            )

            _sf3_c1, _sf3_c2, _sf3_c3 = st.columns(3)
            with _sf3_c1:
                _sf_scatter_type = st.radio(
                    "Scattering type",
                    ["X-ray", "Neutron"],
                    horizontal=True,
                    key="_sf_scatter_type",
                    help=(
                        "**X-ray** uses Cromer-Mann form factors f(s) that fall off with Q.  "
                        "**Neutron** uses tabulated coherent scattering lengths b_coh (fm, "
                        "Q-independent) — this makes high-angle peaks relatively stronger."
                    ),
                )
            with _sf3_c2:
                _sf_include_lp = st.checkbox(
                    "Lorentz-Polarisation  L_P",
                    value=True,
                    help=(
                        "Apply L_P = (1+cos²2θ)/(sin²θ·cosθ).  "
                        "Essential for realistic relative intensities in a powder pattern."
                    ),
                )
            with _sf3_c3:
                _sf_fwhm = st.number_input(
                    "Peak FWHM (°)",
                    value=0.15, min_value=0.01, max_value=5.0,
                    step=0.01, format="%.3f",
                    key="_sf_fwhm",
                    help="Gaussian FWHM applied to each reflection peak (degrees 2θ).",
                )

            # ── auto-expand row ───────────────────────────────────────────────
            _sf_ae_c1, _sf_ae_c2 = st.columns([2, 3])
            with _sf_ae_c1:
                _sf_auto_expand = st.checkbox(
                    "Auto-apply symmetry before computing  *(recommended)*",
                    value=True,
                    key="_sf_auto_expand",
                    help=(
                        "**Why this matters:** For a correct powder pattern the structure "
                        "factor must be computed from the **full unit cell** (P1 structure), "
                        "not just the asymmetric unit.\n\n"
                        "When checked, the asymmetric-unit atoms are automatically expanded "
                        "using the symmetry operations stored in the Crystal Symmetry tab "
                        "before F(hkl) is calculated.  Equivalent reflections then give the "
                        "same |F|, so Σ_equiv|F|² = m × |F₀|² as required.\n\n"
                        "Uncheck only if you have already loaded the full P1 structure "
                        "into the atom list manually."
                    ),
                )
            with _sf_ae_c2:
                _n_symops_stored = len([
                    ln for ln in st.session_state.get(
                        "sf_symops_text",
                        _SYMOP_PRESETS[list(_SYMOP_PRESETS.keys())[0]]
                    ).splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ])
                st.caption(
                    f"Asymmetric unit: **{len(_atoms_for_sf)} atom(s)**  ·  "
                    f"Symmetry operations stored: **{_n_symops_stored}**  "
                    "*(set in 🔷 Crystal Symmetry tab)*"
                )

            _sf_btn_c, _sf_topn_c = st.columns([3, 1])
            with _sf_btn_c:
                _compute_clicked = st.button(
                    "▶ Compute F(hkl)  +  Powder Pattern",
                    use_container_width=True, key="_sf_compute_btn",
                )
            with _sf_topn_c:
                _sf_top_n = st.number_input(
                    "Label top N", value=40,
                    min_value=5, max_value=500, step=5, key="_sf_top_n",
                    help="How many strongest peaks to label in the stick chart.",
                )

            if _compute_clicked:
                try:
                    # ── optionally expand asymmetric unit → full P1 cell ───────
                    _atoms_to_use = _atoms_for_sf
                    _n_atoms_used = len(_atoms_for_sf)
                    _expand_note  = ""
                    if _sf_auto_expand:
                        _symops_for_comp = st.session_state.get(
                            "sf_symops_text",
                            _SYMOP_PRESETS[list(_SYMOP_PRESETS.keys())[0]],
                        )
                        _atoms_exp = expand_by_symmetry(
                            _atoms_for_sf, _symops_for_comp)
                        if len(_atoms_exp) > len(_atoms_for_sf):
                            _atoms_to_use = _atoms_exp[
                                ["label","element","u","v","w","occ","Uiso"]
                            ].reset_index(drop=True)
                            _n_atoms_used = len(_atoms_to_use)
                            _expand_note = (
                                f"  ·  expanded {len(_atoms_for_sf)} → "
                                f"**{_n_atoms_used} atoms** (P1)"
                            )

                    _F = compute_structure_factors(
                        _atoms_to_use, df,
                        scattering_type=(
                            "neutron" if _sf_scatter_type == "Neutron" else "xray"),
                    )
                    _absF  = np.abs(_F)
                    _absF2 = _absF ** 2
                    _phase = np.degrees(np.angle(_F))

                    # Lorentz-Polarisation: standard powder formula
                    _tth_rad = np.radians(df["2θ (°)"].values)
                    _sin_t   = np.clip(np.sin(_tth_rad / 2.0), 1e-6, 1.0 - 1e-6)
                    _cos2    = np.cos(_tth_rad)
                    if _sf_include_lp:
                        _Lp = (1.0 + _cos2 ** 2) / (_sin_t ** 2 * np.sqrt(1.0 - _sin_t**2) + 1e-30)
                    else:
                        _Lp = np.ones(len(df))

                    _raw_I = _absF2 * _Lp

                    # ── per-reflection table ───────────────────────────────────
                    _sfr = df[["h", "k", "l", "d (Å)", "2θ (°)"]].copy()
                    _sfr["|F|"]       = _absF
                    _sfr["|F|²"]      = _absF2
                    _sfr["Phase (°)"] = _phase
                    _sfr["I (raw)"]   = _raw_I

                    # ── group by d-spacing → sum I (= multiplicity × |F|²×Lp) ─
                    #    Rounding to 4 decimal places merges all symmetry-equiv hkls
                    _sfr["_d_key"] = _sfr["d (Å)"].round(4)
                    _grp_rows = []
                    for _dk, _grp in _sfr.groupby("_d_key", sort=False):
                        _r0 = _grp.iloc[0]
                        _grp_rows.append({
                            "example_hkl": (
                                f"({int(_r0['h'])},{int(_r0['k'])},{int(_r0['l'])})"),
                            "d (Å)":        float(_r0["d (Å)"]),
                            "2θ (°)":       float(_r0["2θ (°)"]),
                            "mult":         len(_grp),
                            "|F|_max":      float(_grp["|F|"].max()),
                            "|F|²_sum":     float(_grp["|F|²"].sum()),
                            "I_sum":        float(_grp["I (raw)"].sum()),
                        })
                    _grouped = (
                        pd.DataFrame(_grp_rows)
                        .sort_values("2θ (°)")
                        .reset_index(drop=True)
                    )
                    _I_max = _grouped["I_sum"].max()
                    _grouped["I / I_max (%)"] = (
                        100.0 * _grouped["I_sum"] / _I_max
                        if _I_max > 0 else 0.0
                    )

                    # ── Gaussian-broadened SF powder profile ──────────────────
                    _tth_ax, _prof = compute_powder_profile(
                        _grouped["2θ (°)"].values,
                        _grouped["I_sum"].values,
                        fwhm_deg=float(_sf_fwhm),
                    )

                    # ── geometric multiplicity reference (from raw HKL list) ───
                    # Group df by d-spacing and count → pure multiplicity, no |F|²
                    _mult_rows = []
                    for _dk2, _gm in (
                        df.assign(_dk2=df["d (Å)"].round(4))
                          .groupby("_dk2", sort=False)
                    ):
                        _r2 = _gm.iloc[0]
                        _mult_rows.append({
                            "2θ (°)": float(_r2["2θ (°)"]),
                            "mult":   len(_gm),
                        })
                    _mult_df = (
                        pd.DataFrame(_mult_rows)
                        .sort_values("2θ (°)")
                        .reset_index(drop=True)
                    )
                    _tth_ax_mult, _prof_mult = compute_powder_profile(
                        _mult_df["2θ (°)"].values,
                        _mult_df["mult"].values.astype(float),
                        fwhm_deg=float(_sf_fwhm),
                    )

                    # persist to session state
                    st.session_state["sf_result"]     = _sfr.drop(
                        columns=["_d_key"], errors="ignore")
                    st.session_state["sf_grouped"]    = _grouped
                    st.session_state["sf_profile"]    = (_tth_ax, _prof)
                    st.session_state["sf_mult_ref"]   = (_tth_ax_mult, _prof_mult)
                    st.session_state["sf_fwhm_used"]  = float(_sf_fwhm)
                    st.session_state["sf_scatter"]    = _sf_scatter_type

                    st.success(
                        f"✅ Computed |F|² for **{len(_sfr):,} reflections** → "
                        f"**{len(_grouped)} unique d-spacings**"
                        f"{_expand_note}.  "
                        f"|F|_max = {_absF.max():.2f}  ·  "
                        f"I_max (Σ|F|²·L_P) = {_I_max:.1f}"
                    )
                except Exception as _sf_exc:
                    import traceback as _tb
                    st.error(f"Structure factor error: {_sf_exc}")
                    with st.expander("Traceback"):
                        st.code(_tb.format_exc())

            # ── Results ────────────────────────────────────────────────────────
            if "sf_result" in st.session_state:
                _sfr     = st.session_state["sf_result"]
                _grouped = st.session_state["sf_grouped"]
                _tth_ax, _prof         = st.session_state["sf_profile"]
                _tth_ax_mult, _prof_mult = st.session_state.get(
                    "sf_mult_ref", (_tth_ax, np.zeros_like(_prof)))
                _used_scat = st.session_state.get("sf_scatter", "X-ray")
                _used_fwhm = st.session_state.get("sf_fwhm_used", 0.15)

                # ── Physics explanation ────────────────────────────────────────
                st.info(
                    "**Why the SF pattern differs from the Powder Profile multiplicity plot:**\n\n"
                    "- **Geometric multiplicity** (gray) = how many equivalent planes exist "
                    "at each d-spacing — purely from crystal symmetry, no atomic scattering.\n"
                    "- **SF intensity** (colored) = Σ_equiv |F(hkl)|² × L_P — includes "
                    "structure-factor extinction, Debye-Waller, and Lorentz-Polarisation.\n\n"
                    "Peaks present in the multiplicity plot but **missing** in the SF plot "
                    "are **systematic absences** (|F|≈0 due to destructive interference).  "
                    "Peaks present in both but with different relative heights are modulated "
                    "by atomic form factors and L_P.",
                    icon="💡",
                )

                # ── 1. Continuous powder profile (simulate_powder) ────────────
                st.markdown(
                    f"##### 📈 Powder diffraction profile  —  {_used_scat}  "
                    f"·  λ = {prm['wavelength']:.5f} Å  "
                    f"({prm['energy_kev']:.1f} keV)  ·  FWHM = {_used_fwhm:.3f}°"
                )

                _fig_pow = go.Figure()

                # ── gray reference: geometric multiplicity (normalised) ────────
                _fig_pow.add_trace(go.Scatter(
                    x=_tth_ax_mult, y=_prof_mult,
                    mode="lines",
                    line=dict(color="gray", width=1.2, dash="dot"),
                    opacity=0.55,
                    name="Multiplicity (ref)",
                    hovertemplate=(
                        "2θ = %{x:.3f}°<br>mult/max = %{y:.1f}%<extra></extra>"),
                ))

                # ── colored SF powder profile ─────────────────────────────────
                _fig_pow.add_trace(go.Scatter(
                    x=_tth_ax, y=_prof,
                    mode="lines",
                    line=dict(color=t["accent"], width=1.8),
                    name=f"I ∝ Σ|F|²·L_P  ({_used_scat})",
                    hovertemplate=(
                        "2θ = %{x:.3f}°<br>I/I_max = %{y:.2f}%<extra></extra>"),
                ))

                # ── stick markers below baseline ──────────────────────────────
                _sx, _sy, _sh = [], [], []
                for _, _row in _grouped.iterrows():
                    _pct = _row["I / I_max (%)"]
                    _sx += [_row["2θ (°)"], _row["2θ (°)"], None]
                    _sy += [0.0, -12.0 * _pct / 100.0, None]
                    _absent = "  ⚠ ABSENT" if _pct < 0.01 else ""
                    _htxt = (
                        f"{_row['example_hkl']}{_absent}<br>"
                        f"2θ = {_row['2θ (°)']:.3f}°  ·  d = {_row['d (Å)']:.4f} Å<br>"
                        f"mult = {int(_row['mult'])}  ·  |F|²_sum = {_row['|F|²_sum']:.2f}<br>"
                        f"I/I_max = {_pct:.2f}%"
                    )
                    _sh += [_htxt, _htxt, _htxt]

                _fig_pow.add_trace(go.Scatter(
                    x=_sx, y=_sy,
                    mode="lines",
                    line=dict(color=t["accent"], width=1.0),
                    opacity=0.75,
                    name="SF sticks",
                    hovertext=_sh, hoverinfo="text",
                    showlegend=False,
                ))
                _fig_pow.add_hline(y=0,
                    line=dict(color=t["grid"], width=0.8, dash="solid"))

                apply_layout(
                    _fig_pow,
                    title=(
                        f"Powder Pattern  ({_used_scat})  —  "
                        f"λ = {prm['wavelength']:.5f} Å  "
                        f"({prm['energy_kev']:.1f} keV)  ·  "
                        "gray dotted = geometric multiplicity (reference)"
                    ),
                    height=540,
                    xaxis_title="2θ (°)",
                    yaxis_title="Intensity / I_max  (%, normalised separately)",
                )
                _fig_pow.update_yaxes(range=[-15, 115])
                st.plotly_chart(_fig_pow, config={"responsive": True})

                # ── 2. Stick bar chart (sorted by 2θ, top N by intensity) ─────
                with st.expander(
                    f"📊 Stick pattern — top {int(_sf_top_n)} reflections by I"
                ):
                    _top = (
                        _grouped
                        .sort_values("I_sum", ascending=False)
                        .head(int(_sf_top_n))
                        .sort_values("2θ (°)")
                        .reset_index(drop=True)
                    )
                    _hov_bar = [
                        f"{r['example_hkl']}<br>"
                        f"2θ = {r['2θ (°)']:.3f}°  ·  d = {r['d (Å)']:.4f} Å<br>"
                        f"mult = {int(r['mult'])}  ·  |F|²_sum = {r['|F|²_sum']:.1f}<br>"
                        f"I/I_max = {r['I / I_max (%)']:.2f}%"
                        for _, r in _top.iterrows()
                    ]
                    _fig_bar = go.Figure()
                    _fig_bar.add_trace(go.Bar(
                        x=_top["2θ (°)"],
                        y=_top["I / I_max (%)"],
                        text=_top["example_hkl"],
                        textposition="outside",
                        textfont=dict(size=8, color=t["font_color"]),
                        hovertext=_hov_bar, hoverinfo="text",
                        marker=dict(
                            color=_top["|F|²_sum"],
                            colorscale="Viridis",
                            showscale=True,
                            colorbar=dict(
                                title="Σ|F|²",
                                tickfont=dict(color=t["font_color"])),
                            line=dict(width=0),
                        ),
                        name="I / I_max",
                    ))
                    apply_layout(
                        _fig_bar,
                        title=(
                            f"Top {int(_sf_top_n)} reflections  ({_used_scat}, "
                            f"sorted by 2θ)"),
                        height=420,
                        xaxis_title="2θ (°)",
                        yaxis_title="I / I_max (%)",
                    )
                    st.plotly_chart(_fig_bar, config={"responsive": True})

                # ── 3. |F| vs d-spacing ───────────────────────────────────────
                with st.expander("🔵 |F| vs d-spacing  (per reflection)"):
                    _hov_fd = [
                        f"({int(r['h'])},{int(r['k'])},{int(r['l'])})<br>"
                        f"d = {r['d (Å)']:.4f} Å  ·  |F| = {r['|F|']:.3f}"
                        for _, r in _sfr.iterrows()
                    ]
                    _fig_fd = go.Figure()
                    _fig_fd.add_trace(go.Scatter(
                        x=_sfr["d (Å)"], y=_sfr["|F|"],
                        mode="markers",
                        marker=dict(
                            size=4, color=_sfr["|F|²"],
                            colorscale="Plasma", showscale=True,
                            colorbar=dict(title="|F|²"),
                            line=dict(width=0.3, color=t["marker_line"]),
                        ),
                        hovertext=_hov_fd, hoverinfo="text",
                    ))
                    apply_layout(_fig_fd, title="|F| vs d-spacing",
                                 height=400,
                                 xaxis_title="d (Å)", yaxis_title="|F|")
                    _fig_fd.update_xaxes(autorange="reversed")
                    st.plotly_chart(_fig_fd, config={"responsive": True})

                # ── 4. Tables ─────────────────────────────────────────────────
                with st.expander("🔢 Grouped powder table  (unique d-spacings)"):
                    _grouped_disp = _grouped.copy()
                    _grouped_disp["status"] = _grouped_disp["I / I_max (%)"].apply(
                        lambda v: "❌ absent" if v < 0.01
                                  else ("⚠ weak" if v < 1.0 else "✅ allowed"))
                    st.dataframe(
                        _grouped_disp.style.format({
                            "d (Å)": "{:.4f}", "2θ (°)": "{:.3f}",
                            "|F|_max": "{:.3f}", "|F|²_sum": "{:.2f}",
                            "I_sum": "{:.2f}", "I / I_max (%)": "{:.3f}",
                        }),
                        use_container_width=True, height=400,
                    )
                    _n_absent = ((_grouped_disp["status"] == "❌ absent")).sum()
                    if _n_absent > 0:
                        st.caption(
                            f"**{_n_absent} systematic absence(s)** (|F|≈0): "
                            "destructive interference from the atomic positions — "
                            "these are present in the geometric multiplicity plot "
                            "but correctly extinguished here."
                        )
                    st.download_button(
                        "⬇ Download powder table CSV",
                        _grouped.to_csv(index=False).encode("utf-8"),
                        file_name="powder_intensities.csv",
                        mime="text/csv", key="_dl_pow_csv",
                    )

                with st.expander("🔢 Full per-reflection F(hkl) table"):
                    _sfr_disp = _sfr.sort_values("I (raw)", ascending=False)
                    st.dataframe(
                        _sfr_disp.style.format({
                            "d (Å)": "{:.4f}", "2θ (°)": "{:.3f}",
                            "|F|": "{:.3f}", "|F|²": "{:.2f}",
                            "Phase (°)": "{:.2f}", "I (raw)": "{:.4f}",
                        }),
                        use_container_width=True, height=400,
                    )
                    st.download_button(
                        "⬇ Download F(hkl) CSV",
                        _sfr_disp.to_csv(index=False).encode("utf-8"),
                        file_name="structure_factors.csv",
                        mime="text/csv", key="_dl_sf_csv",
                    )

                # ── convention note ────────────────────────────────────────────
                st.info(
                    "**Convention  (Dans_Diffraction / International Tables):**\n\n"
                    "- **X-ray** f(s): Cromer-Mann 4-Gaussian+const (IT vol. C, Table 6.1.1.4);"
                    "  s = sinθ/λ = 1/(2d)\n"
                    "- **Neutron** b_coh (fm): NIST table, Q-independent; "
                    "  elements with large σ_abs (Gd, Sm, Dy, B) may need corrections\n"
                    "- Debye-Waller: T = exp(−B·s²),  B = 8π²·U_iso  (U_iso in Å²)\n"
                    "- L_P = (1+cos²2θ)/(sin²θ·cosθ)  — standard powder correction\n"
                    "- Powder I = Σ_equiv |F(hkl)|² · L_P  "
                    "(Σ runs over all symmetry-equivalent reflections at same d)",
                    icon="📐",
                )

        # ── 4. CRYSTAL VIEW ───────────────────────────────────────────────────
        with _sf_tab4:
            st.markdown("#### Crystal View")
            st.caption(
                "Equivalent to **xtl.Plot.plot_crystal()** (3D) and "
                "**xtl.Plot.plot_layers()** (2D projection).  "
                "Atoms are shown at their fractional-coordinate positions "
                "converted to Cartesian Å using the current lattice parameters."
            )

            # choose which atom list to plot
            _cv_src = st.radio(
                "Atom source",
                ["Asymmetric unit  (xtl.Atoms)",
                 "Full P1 structure  (xtl.Structure, after generate_lattice)"],
                horizontal=True, key="_cv_src",
            )
            _use_expanded_cv = "P1" in _cv_src
            if _use_expanded_cv and "sf_expanded_atoms" in st.session_state:
                _cv_atoms = st.session_state["sf_expanded_atoms"][
                    ["label","element","u","v","w","occ","Uiso"]]
            else:
                _cv_atoms = st.session_state.get("sf_atoms", _DEFAULT_ATOMS)
                if _use_expanded_cv:
                    st.info("Run **generate_lattice()** in the Alter Atomic Positions "
                            "tab first to see the full P1 structure.", icon="ℹ️")

            # build direct-lattice matrix from current sidebar params
            _M = direct_lattice_matrix(a, b, c, alpha, beta, gamma)

            # supercell selector
            _cv_c1, _cv_c2, _cv_c3, _cv_c4 = st.columns(4)
            with _cv_c1: _sc_a = st.number_input("Supercell a", 1, 4, 1, key="_sc_a")
            with _cv_c2: _sc_b = st.number_input("Supercell b", 1, 4, 1, key="_sc_b")
            with _cv_c3: _sc_c = st.number_input("Supercell c", 1, 4, 1, key="_sc_c")
            with _cv_c4:
                _cv_show_cell = st.checkbox("Show unit-cell box", True, key="_cv_cell")

            # expand atoms into supercell
            _cv_rows = []
            for _, _at in _cv_atoms.iterrows():
                for _ia in range(int(_sc_a)):
                    for _ib in range(int(_sc_b)):
                        for _ic in range(int(_sc_c)):
                            _cv_rows.append({
                                "label":   str(_at.get("label","?")),
                                "element": str(_at.get("element","O")).strip().capitalize(),
                                "u": float(_at.get("u",0)) + _ia,
                                "v": float(_at.get("v",0)) + _ib,
                                "w": float(_at.get("w",0)) + _ic,
                            })
            _cv_df = pd.DataFrame(_cv_rows)

            if len(_cv_df) == 0:
                st.warning("No atoms to plot. Add atoms in the Alter Atomic Positions tab.")
            else:
                # fractional → Cartesian
                _uvw = _cv_df[["u","v","w"]].values.T      # shape (3, N)
                _xyz = (_M @ _uvw).T                        # shape (N, 3)
                _cv_df["x"] = _xyz[:, 0]
                _cv_df["y"] = _xyz[:, 1]
                _cv_df["z"] = _xyz[:, 2]

                # element colours and sizes
                _cv_df["color"]  = _cv_df["element"].map(
                    lambda e: ELEMENT_COLORS.get(e, _EL_DEFAULT_COLOR))
                _cv_df["radius"] = _cv_df["element"].map(
                    lambda e: ELEMENT_RADII.get(e, _EL_DEFAULT_RADIUS))
                _cv_df["hover"] = [
                    f"{r['label']} ({r['element']})<br>"
                    f"u={r['u']:.4f}  v={r['v']:.4f}  w={r['w']:.4f}<br>"
                    f"x={r['x']:.3f}  y={r['y']:.3f}  z={r['z']:.3f} Å"
                    for _, r in _cv_df.iterrows()
                ]

                # ── 3-D plot (xtl.Plot.plot_crystal()) ───────────────────────
                st.markdown("##### `xtl.Plot.plot_crystal()`  —  3D crystal structure")
                _fig3d_cv = go.Figure()

                # atoms by element group (for legend)
                for _el in _cv_df["element"].unique():
                    _sub = _cv_df[_cv_df["element"] == _el]
                    _col = ELEMENT_COLORS.get(_el, _EL_DEFAULT_COLOR)
                    _rad = ELEMENT_RADII.get(_el, _EL_DEFAULT_RADIUS)
                    _fig3d_cv.add_trace(go.Scatter3d(
                        x=_sub["x"], y=_sub["y"], z=_sub["z"],
                        mode="markers",
                        name=_el,
                        marker=dict(
                            size=max(4, min(20, _rad * 9)),
                            color=_col,
                            line=dict(width=1, color="#333333"),
                            opacity=0.92,
                        ),
                        hovertext=_sub["hover"].tolist(),
                        hoverinfo="text",
                    ))

                # unit-cell box edges (12 edges of the parallelepiped × supercell)
                if _cv_show_cell:
                    for _ia in range(int(_sc_a)):
                        for _ib in range(int(_sc_b)):
                            for _ic in range(int(_sc_c)):
                                _orig = np.array([_ia, _ib, _ic], dtype=float)
                                _verts_f = np.array([
                                    _orig+[0,0,0], _orig+[1,0,0],
                                    _orig+[0,1,0], _orig+[1,1,0],
                                    _orig+[0,0,1], _orig+[1,0,1],
                                    _orig+[0,1,1], _orig+[1,1,1],
                                ]).T
                                _verts_c = (_M @ _verts_f).T   # (8, 3)
                                _edges = [(0,1),(0,2),(0,4),(1,3),(1,5),
                                          (2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]
                                for _e0, _e1 in _edges:
                                    _ex = [_verts_c[_e0,0], _verts_c[_e1,0], None]
                                    _ey = [_verts_c[_e0,1], _verts_c[_e1,1], None]
                                    _ez = [_verts_c[_e0,2], _verts_c[_e1,2], None]
                                    _fig3d_cv.add_trace(go.Scatter3d(
                                        x=_ex, y=_ey, z=_ez,
                                        mode="lines",
                                        line=dict(color=t["accent"], width=2),
                                        showlegend=False, hoverinfo="skip",
                                    ))

                apply_layout_3d(_fig3d_cv,
                    title=f"Crystal structure  ·  {int(_sc_a)}×{int(_sc_b)}×{int(_sc_c)} supercell  ·  "
                          f"a={a:.3f} b={b:.3f} c={c:.3f} Å",
                    height=560)
                _fig3d_cv.update_layout(scene=dict(
                    xaxis_title="x (Å)", yaxis_title="y (Å)", zaxis_title="z (Å)"))
                st.plotly_chart(_fig3d_cv, config={"responsive": True})

                st.divider()

                # ── 2-D plot (xtl.Plot.plot_layers()) ────────────────────────
                st.markdown("##### `xtl.Plot.plot_layers()`  —  2D layer projection")
                _plane_choice = st.radio(
                    "Projection plane",
                    ["ab (top view — c axis up)",
                     "ac (side view — b axis up)",
                     "bc (side view — a axis up)"],
                    horizontal=True, key="_cv_plane",
                )
                if "ab" in _plane_choice:
                    _hx, _hy, _plane_lbl = "x", "y", "ab-plane  (c ⊥ screen)"
                elif "ac" in _plane_choice:
                    _hx, _hy, _plane_lbl = "x", "z", "ac-plane  (b ⊥ screen)"
                else:
                    _hx, _hy, _plane_lbl = "y", "z", "bc-plane  (a ⊥ screen)"

                _fig2d_cv = go.Figure()
                for _el in _cv_df["element"].unique():
                    _sub = _cv_df[_cv_df["element"] == _el]
                    _col = ELEMENT_COLORS.get(_el, _EL_DEFAULT_COLOR)
                    _rad = ELEMENT_RADII.get(_el, _EL_DEFAULT_RADIUS)
                    _fig2d_cv.add_trace(go.Scatter(
                        x=_sub[_hx], y=_sub[_hy],
                        mode="markers+text",
                        name=_el,
                        marker=dict(
                            size=max(8, min(36, _rad * 16)),
                            color=_col,
                            line=dict(width=1.2, color="#333333"),
                            opacity=0.88,
                        ),
                        text=_sub["label"].tolist(),
                        textposition="top center",
                        textfont=dict(size=8, color=t["font_color"]),
                        hovertext=_sub["hover"].tolist(),
                        hoverinfo="text",
                    ))

                apply_layout(_fig2d_cv,
                    title=f"Layer projection — {_plane_lbl}",
                    height=460,
                    xaxis_title=f"{_hx} (Å)",
                    yaxis_title=f"{_hy} (Å)",
                    equal_aspect=True,
                )
                st.plotly_chart(_fig2d_cv, config={"responsive": True})

    # ──────────────────────────────────────────────────────────────────────────
    # TAB: DATA TABLE
    # ──────────────────────────────────────────────────────────────────────────
    with _ti["📊 Data Table"]:
        st.markdown("**Full reflection list — filter by h, k, l**")
        fc = st.columns(3)
        with fc[0]: h_filt = st.text_input("h (comma-sep)", "")
        with fc[1]: k_filt = st.text_input("k (comma-sep)", "")
        with fc[2]: l_filt = st.text_input("l (comma-sep)", "")

        df_show = df.copy()
        for fv, cn in [(h_filt,"h"),(k_filt,"k"),(l_filt,"l")]:
            if fv.strip():
                try:
                    vals = [int(v.strip()) for v in fv.split(",")]
                    df_show = df_show[df_show[cn].isin(vals)]
                except ValueError:
                    st.warning(f"Invalid filter for {cn}")

        st.dataframe(
            df_show.style.format({
                "Qx (Å⁻¹)":"{:.5f}","Qy (Å⁻¹)":"{:.5f}","Qz (Å⁻¹)":"{:.5f}",
                "|Q| (Å⁻¹)":"{:.5f}","d (Å)":"{:.5f}","2θ (°)":"{:.4f}",
            }),
            use_container_width=True, height=460,
        )
        st.download_button("⬇ Download CSV",
            df_show.to_csv(index=False).encode("utf-8"),
            file_name="hkl_reflections.csv", mime="text/csv")

# ── Placeholder (before first compute) ───────────────────────────────────────
else:
    st.info("👈 Set lattice parameters in the sidebar and click **▶ Compute Reflections**.", icon="🚀")
    with st.expander("ℹ️ About this app — Digital Twin · QM2 Beamline", expanded=True):
        _doc_color  = "#111111" if not st.session_state["dark_mode"] else "#f0f0f0"
        _head_color = "#b91c1c" if not st.session_state["dark_mode"] else "#f87171"
        st.markdown(f"""
<div style="color:{_doc_color}; font-size:0.95rem; line-height:1.7;">

<h2 style="color:{_head_color};">Digital Twin — Quantum Materials Beamline (QM2)</h2>
<strong>Cornell High Energy Synchrotron Source (CHESS)</strong>

<p>This application is a browser-based digital twin of the QM2 beamline at CHESS.
It allows experimenters to plan, visualise, and analyse diffraction experiments
entirely within a web interface — before, during, or after beam time.</p>

<hr/>

<h3 style="color:{_head_color};">What can I do with this app?</h3>

<h4 style="color:{_head_color};">🔷 HKL / Reciprocal-Space Visualisation</h4>
<p>Enter unit-cell lattice parameters and an X-ray energy to instantly compute every
Bragg reflection accessible under the Ewald-sphere constraint (d ≥ λ/2).
Reflections are displayed in interactive 2D and 3D reciprocal-space maps,
colour-coded by |Q|, d-spacing, or 2θ angle.</p>

<h4 style="color:{_head_color};">📐 B-Matrix Formalism (Busing &amp; Levy 1967)</h4>
<p>The app uses the crystallographic B matrix to convert Miller indices [h,k,l] into
orthogonal Q-vectors (Å⁻¹) without any 2π prefactor — the convention used in
single-crystal diffraction:</p>
<pre style="background:#f3f4f6; color:#111; padding:0.6rem 1rem; border-radius:6px;">Q = B · [h, k, l]ᵀ          |Q| = 1/d</pre>
<p>The B matrix is constructed from the six lattice parameters (a, b, c, α, β, γ)
following the Busing &amp; Levy (1967) Acta Cryst. 22, 457 formalism.</p>

<h4 style="color:{_head_color};">🖥️ Virtual Detector Simulator</h4>
<p>Project every reflection onto a flat 2D pixel detector positioned at a chosen
sample-to-detector distance. Configure beam centre, pixel size, and detector
dimensions. A beamstop mask is optionally applied. The detector view shows
which reflections fall on the active area, their pixel coordinates, and radial
distance from the primary beam.</p>

<h4 style="color:{_head_color};">🔁 Pixel → Q → HKL Reverse Projection</h4>
<p>Click any point on the virtual detector image to instantly compute the
corresponding Q vector and fractional Miller indices — useful for identifying
unknown spots on a real diffraction image.</p>

<h4 style="color:{_head_color};">⚛️ Structure Factor Calculator F(hkl)</h4>
<p>Input an atomic structure (manually, from a CIF file, or by applying crystal
symmetry operations) and compute the kinematic structure factor:</p>
<pre style="background:#f3f4f6; color:#111; padding:0.6rem 1rem; border-radius:6px;">F(hkl) = Σⱼ occ · f(s) · exp(−B·s²) · exp(2πi(hu+kv+lw))</pre>
<p>Supports both <strong>X-ray</strong> (Cromer–Mann form factors) and <strong>neutron</strong> (NIST coherent
scattering lengths) scattering. A simulated powder diffraction pattern (Gaussian
broadened Lp-weighted profile) is displayed alongside a multiplicity reference.
Systematic absences are flagged automatically.</p>

<h4 style="color:{_head_color};">🔭 Bragg θ-Scan Simulator</h4>
<p>Given a pyFAI <code>.poni</code> geometry file and a CIF structure, simulate a full θ-scan
and determine which reflections land on the real detector at each angular step.
Results are displayed as Q-space maps, polar plots, and a detector position overlay.</p>

<h4 style="color:{_head_color};">🌐 Crystal Symmetry &amp; Atomic Positions</h4>
<p>Apply space-group symmetry operations to an asymmetric unit to generate all
symmetry-equivalent atomic sites. Visualise the 3D crystal structure and 2D
layer projections directly in the browser.</p>

<hr/>

<h3 style="color:{_head_color};">Physics conventions used</h3>
<table style="width:100%; border-collapse:collapse; font-size:0.9rem;">
  <thead>
    <tr style="border-bottom:2px solid {_head_color};">
      <th style="text-align:left; padding:0.4rem 0.8rem; color:{_head_color};">Quantity</th>
      <th style="text-align:left; padding:0.4rem 0.8rem; color:{_head_color};">Convention</th>
    </tr>
  </thead>
  <tbody>
    <tr><td style="padding:0.35rem 0.8rem;">Q magnitude</td><td style="padding:0.35rem 0.8rem;">|Q| = 1/d (crystallographic, no 2π)</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">B matrix</td><td style="padding:0.35rem 0.8rem;">Busing &amp; Levy (1967) Acta Cryst. 22, 457</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">Form factors</td><td style="padding:0.35rem 0.8rem;">Cromer–Mann (International Tables Vol. C)</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">Neutron lengths</td><td style="padding:0.35rem 0.8rem;">NIST coherent b_coh (fm)</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">Debye–Waller</td><td style="padding:0.35rem 0.8rem;">T = exp(−B·s²), s = sinθ/λ = |Q|/2</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">Lorentz–Polarisation</td><td style="padding:0.35rem 0.8rem;">Lp = (1+cos²2θ)/(sin²θ·cosθ)</td></tr>
    <tr><td style="padding:0.35rem 0.8rem;">Detector projection</td><td style="padding:0.35rem 0.8rem;">Flat-detector: r = D·tan(2θ)</td></tr>
  </tbody>
</table>

<hr/>

<h3 style="color:{_head_color};">Data files</h3>
<p>The app reads data from the QM2 beamline filesystem at:</p>
<pre style="background:#f3f4f6; color:#111; padding:0.6rem 1rem; border-radius:6px;">/nfs/chess/id4baux/digital_twin/</pre>
<p>CIF crystal structure files and pyFAI <code>.poni</code> detector geometry files can be
browsed and loaded directly from this directory tree.</p>

<hr/>

<p><em>Developed for the QM2 beamline · Cornell High Energy Synchrotron Source (CHESS)</em></p>

</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Digital Twin — Quantum Materials Beamline · "
    "QM2 Beamline · Cornell High Energy Synchrotron Source (CHESS)"
)
