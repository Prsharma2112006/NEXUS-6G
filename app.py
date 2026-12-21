"""NEXUS 6G - Industrial Intelligence Platform.

Predictive maintenance and anomaly detection for 6G-integrated smart manufacturing.
Retrospective batch analytics on a static telemetry dataset (not a live monitoring system).

Run:  python -m streamlit run app.py
Data: place Thales_Group_Manufacturing.csv next to this file, or upload it from the sidebar.

Architecture
  1. Design tokens   - one palette/typography/spacing source feeding both the stylesheet and Plotly.
  2. Stylesheet      - one CSS string built on those tokens (no stacked overrides).
  3. UI primitives   - HTML components (header, KPI grid, panels, alert cards) and chart helpers.
  4. Analytics       - Isolation Forest pipeline, incident logic and rule-based diagnostic engine.
  5. Application     - sidebar controls, derived tables and the four workspaces.
"""
import inspect
import os
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="NEXUS 6G | Industrial Intelligence", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")

# ==============================================================================================
# 1. DESIGN TOKENS  (single source of truth for the stylesheet and every chart)
# ==============================================================================================
T = dict(
    bg="#0B0D10", surface="#12161C", surface2="#171C24", raised="#1D232C",
    border="#252C37", border2="#323B49",
    text="#E7EAEE", text2="#AAB3C0", muted="#8B95A4",
    accent="#5B8DEF", accent_text="#9BBBF6", accent_soft="#16233D",
    low="#2FB67C", medium="#E5A03A", high="#E5484D",          # fills, bars, dots, chart marks
    low_t="#5FD9A3", medium_t="#F2B95C", high_t="#FF8085",    # text and badge foreground (AA contrast)
)
COL = {"Low": T["low"], "Medium": T["medium"], "High": T["high"]}
COL_T = {"Low": T["low_t"], "Medium": T["medium_t"], "High": T["high_t"]}
RISKS = ["Low", "Medium", "High"]
FONT = ('Inter, "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, '
        'Roboto, "Helvetica Neue", Arial, sans-serif')
MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", "Roboto Mono", Consolas, "Liberation Mono", monospace'


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


# ==============================================================================================
# 2. STYLESHEET  (built on the tokens above; Streamlit hooks use stable data-testid / key classes)
# ==============================================================================================
CSS = r"""
/* ---- Foundations -------------------------------------------------------------------- */
html, body, .stApp { background: var(--nx-bg); color: var(--nx-text); }
.stApp, .stApp button, .stApp input, .stApp textarea, .stApp select, [data-baseweb] {
  font-family: var(--nx-font); }
.stApp { font-size: 15px; line-height: 1.5; -webkit-font-smoothing: antialiased; }
[data-testid="stHeader"] { background: transparent; height: 2.75rem; }
[data-testid="stMainBlockContainer"] {
  max-width: 1480px; padding: 2.75rem clamp(1rem, 2.4vw, 2.5rem) 3rem; }
hr { border-color: var(--nx-border); margin: 1.25rem 0; }
::selection { background: var(--nx-accent-soft); color: var(--nx-text); }
* { scrollbar-width: thin; scrollbar-color: var(--nx-border2) transparent; }

/* Root-cause fix for touching blocks: Streamlit gives every markdown container margin-bottom:-1rem
   to cancel the last paragraph's margin. Raw HTML blocks have no last paragraph, so they were pulled
   1rem into the layout gap and touched whatever followed. Neutralise it for our HTML blocks only. */
[data-testid="stMarkdownContainer"]:has(> .nx-html) { margin-bottom: 0 !important; }

/* ---- Sidebar ------------------------------------------------------------------------ */
[data-testid="stSidebar"] { background: var(--nx-surface); border-right: 1px solid var(--nx-border); }
[data-testid="stSidebar"][data-collapsed="false"], [data-testid="stSidebar"][aria-expanded="true"] { min-width: 336px; }
[data-testid="stSidebarHeader"] {            /* overlay the collapse control; removes the empty 60px strip */
  position: absolute; top: 14px; right: 10px; z-index: 5; width: auto; height: auto;
  padding: 0; margin: 0; background: transparent; }
[data-testid="stSidebarUserContent"] { padding: 16px 16px 40px !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .75rem; }
.nx-sb-brand { display: flex; align-items: center; gap: 10px; padding-right: 36px; }
.nx-mark { --s: 32px; width: var(--s); height: var(--s); box-sizing: border-box; border-radius: 9px; flex: none;
  background: var(--nx-accent-soft); border: 1px solid rgba(91,141,239,.55); display: inline-flex; align-items: flex-end;
  justify-content: center; gap: 3px; padding-bottom: calc(var(--s) * .25); }
.nx-mark i { display: block; width: 4px; border-radius: 2px; background: var(--nx-accent-text); }
.nx-mark i:nth-child(1) { height: calc(var(--s) * .20); opacity: .55; }
.nx-mark i:nth-child(2) { height: calc(var(--s) * .34); opacity: .8; }
.nx-mark i:nth-child(3) { height: calc(var(--s) * .48); }
.nx-mark.lg { --s: 42px; border-radius: 11px; gap: 4px; } .nx-mark.lg i { width: 5px; }
.nx-wordmark { font-size: 16px; font-weight: 700; letter-spacing: .06em; color: var(--nx-text); line-height: 1.15; }
.nx-eyebrow { font-size: 12.5px; color: var(--nx-muted); line-height: 1.3; }
.nx-group { font-size: 11.5px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
  color: var(--nx-muted); margin: 12px 0 -2px; padding-top: 12px; border-top: 1px solid var(--nx-border); }
.nx-thresholds { display: flex; gap: 8px; }
.nx-thr { flex: 1; background: var(--nx-surface2); border: 1px solid var(--nx-border); border-radius: 8px;
  padding: 7px 10px; font-size: 12.5px; color: var(--nx-text2); }
.nx-thr b { display: block; font-size: 16px; font-variant-numeric: tabular-nums; line-height: 1.3; }
.nx-note { font-size: 13px; color: var(--nx-muted); line-height: 1.45; }

/* ---- Widgets ------------------------------------------------------------------------ */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {
  font-size: 13.5px; font-weight: 500; color: var(--nx-text2); }
/* Control surfaces. Newer Streamlit renders react-aria widgets; older releases render BaseWeb. Both are styled. */
.react-aria-ComboBox > [role="group"], [data-testid="stDateInputField"], [data-testid="stNumberInputContainer"],
[data-testid="stTextInputRootElement"], [data-baseweb="select"] > div, [data-baseweb="base-input"], [data-baseweb="input"] {
  background: var(--nx-surface2) !important; border-color: var(--nx-border2) !important; border-radius: 8px !important; }
.react-aria-ComboBox > [role="group"]:hover, [data-testid="stDateInputField"]:hover, [data-testid="stNumberInputContainer"]:hover,
[data-testid="stTextInputRootElement"]:hover,
[data-baseweb="select"] > div:hover, [data-baseweb="base-input"]:hover { border-color: var(--nx-muted) !important; }
.react-aria-ComboBox > [role="group"]:focus-within, [data-testid="stDateInputField"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
[data-baseweb="select"]:focus-within > div, [data-baseweb="base-input"]:focus-within {
  border-color: var(--nx-accent) !important; box-shadow: 0 0 0 3px rgba(91,141,239,.22) !important; }
/* Selected-value tags: quiet tinted chips instead of solid primary-colour blocks */
[data-tag], [data-baseweb="tag"] { background: var(--nx-accent-soft) !important; border: 1px solid rgba(91,141,239,.35) !important;
  border-radius: 6px !important; color: var(--nx-accent-text) !important; }
[data-tag] *, [data-baseweb="tag"] span { color: var(--nx-accent-text) !important; font-size: 13px; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--nx-raised) !important;
  border: 1px solid var(--nx-border2); border-radius: 8px; }
[data-baseweb="popover"] li:hover { background: var(--nx-surface2) !important; }
[data-testid="stSlider"] [data-testid="stThumbValue"] { color: var(--nx-accent-text); font-size: 13px;
  font-variant-numeric: tabular-nums; }
[data-testid="stSlider"] [data-testid^="stTickBar"], [data-testid="stSlider"] [data-testid^="stTickBar"] * {
  color: var(--nx-muted) !important; font-size: 11.5px !important; font-family: var(--nx-font) !important; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stNumberInput"] button { background: transparent !important; color: var(--nx-text2); }
[data-testid="stNumberInput"] button:hover { color: var(--nx-text); background: var(--nx-raised) !important; }
.stButton > button, [data-testid="stDownloadButton"] button {
  background: var(--nx-surface2); color: var(--nx-text); border: 1px solid var(--nx-border2);
  border-radius: 8px; font-size: 14px; font-weight: 500; min-height: 36px; padding: 4px 14px;
  transition: background .12s, border-color .12s; }
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover {
  background: var(--nx-raised); border-color: var(--nx-accent); color: var(--nx-text); }
.stButton > button:focus-visible, [data-testid="stDownloadButton"] button:focus-visible,
[data-testid="stExpander"] summary:focus-visible {
  outline: 2px solid var(--nx-accent); outline-offset: 2px; box-shadow: none; }
.st-key-reset_filters button { min-height: 32px; font-size: 13.5px; color: var(--nx-text2); background: transparent; }
[data-testid="stAlert"] { background: var(--nx-surface2); border: 1px solid var(--nx-border2); border-radius: 10px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--nx-text2); font-size: 13.5px; }
[data-testid="stExpander"] details { background: var(--nx-surface); border: 1px solid var(--nx-border) !important;
  border-radius: 10px; }
[data-testid="stExpander"] summary { padding: 10px 14px; border-radius: 10px; }
[data-testid="stExpander"] summary:hover { background: var(--nx-surface2); }
[data-testid="stExpander"] summary p { font-size: 14.5px; font-weight: 600; color: var(--nx-text); }
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: 13.5px; }

[data-testid="stDateInput"] input { font-size: 12px; letter-spacing: -.02em; padding-left: 8px; padding-right: 2px; }
[data-testid="stDateInputField"] { font-size: 12px; } [data-testid="stDateInputFieldsScroller"] [role="spinbutton"] { padding-left: 1px; padding-right: 1px; }
[data-testid="stDateInputFieldsScroller"] { gap: 0; }
.nx-alert-in { border: 0 !important; border-left: 4px solid var(--nx-border2) !important; border-radius: 0 !important; background: transparent !important;
  padding: 4px 4px 4px 16px !important; }

.stButton > button:active, [data-testid="stDownloadButton"] button:active { background: var(--nx-surface); border-color: var(--nx-accent); }
[data-testid="stSlider"] [role="slider"]:focus-visible { outline: 2px solid var(--nx-accent); outline-offset: 3px; box-shadow: none; }
[data-testid="stExpander"] details[open] > summary { border-bottom: 1px solid var(--nx-border); border-radius: 10px 10px 0 0; }
[data-testid="stTextInputRootElement"] input::placeholder { color: var(--nx-muted); opacity: 1; }

/* ---- Workspace navigation (segmented control built on st.radio) ---------------------- */
.st-key-nx_nav [data-testid="stRadio"] [role="radiogroup"] {
  display: flex; flex-wrap: wrap; gap: 4px; padding: 4px; width: fit-content; max-width: 100%;
  background: var(--nx-surface); border: 1px solid var(--nx-border); border-radius: 10px; }
.st-key-nx_nav label:has(input[type="radio"]) {
  margin: 0; padding: 7px 16px; border-radius: 7px; border: 1px solid transparent; cursor: pointer;
  transition: background .12s, color .12s; }
/* hide the radio dot: newer Streamlit nests it one level deeper than older releases */
.st-key-nx_nav label[data-baseweb="radio"] > div:first-child,
.st-key-nx_nav label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-nx_nav label:has(input[type="radio"]) p { margin: 0; font-size: 14.5px; font-weight: 500;
  color: var(--nx-text2); white-space: nowrap; }
.st-key-nx_nav label:has(input[type="radio"]):hover { background: var(--nx-surface2); }
.st-key-nx_nav label:has(input[type="radio"]):hover p { color: var(--nx-text); }
.st-key-nx_nav label:has(input:checked) { background: var(--nx-accent-soft); border-color: rgba(91,141,239,.45); }
.st-key-nx_nav label:has(input:checked) p { color: var(--nx-accent-text); font-weight: 600; }
.st-key-nx_nav label:has(input:focus-visible) { outline: 2px solid var(--nx-accent); outline-offset: 2px; }

/* ---- Product header ----------------------------------------------------------------- */
.nx-header { background: var(--nx-surface); border: 1px solid var(--nx-border); border-radius: 12px; padding: 14px 18px; }
.nx-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px 24px; }
.nx-header .nx-brand { display: flex; align-items: center; gap: 14px; }
.nx-header .nx-title { font-size: 20px; font-weight: 750; letter-spacing: .09em; color: var(--nx-text); line-height: 1.2; }
.nx-header .nx-sub { font-size: 13.5px; color: var(--nx-text2); line-height: 1.4; margin-top: 3px; }
.nx-meta { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
.nx-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; font-size: 13px; line-height: 1.3;
  color: var(--nx-text2); background: var(--nx-surface2); border: 1px solid var(--nx-border); border-radius: 999px; }
.nx-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--nx-low); display: inline-block; flex: none; }
.nx-limits { display: flex; align-items: flex-start; gap: 8px; margin-top: 12px; padding-top: 10px;
  border-top: 1px solid var(--nx-border); font-size: 13px; line-height: 1.5; color: var(--nx-text2); }
.nx-limits i { width: 7px; height: 7px; margin-top: 6px; border-radius: 2px; background: var(--nx-medium); flex: none; }
.nx-limits b { color: var(--nx-medium-t); font-weight: 600; }

/* ---- Page structure ----------------------------------------------------------------- */
.nx-pagehead h2 { font-size: 24px; font-weight: 650; letter-spacing: -.015em; margin: 0; padding: 0; color: var(--nx-text); }
.nx-pagehead p { font-size: 14.5px; color: var(--nx-text2); margin: 4px 0 0; }
.nx-sec { display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  margin: 14px 0 -2px; padding-bottom: 8px; border-bottom: 1px solid var(--nx-border); }
.nx-sec h3 { font-size: 15px; font-weight: 650; letter-spacing: .01em; margin: 0; padding: 0; color: var(--nx-text); }
.nx-sec span { font-size: 13.5px; color: var(--nx-muted); }

/* ---- KPI grid ----------------------------------------------------------------------- */
.nx-grid { --n: 3; display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(max(210px, calc((100% - (var(--n) - 1) * 12px) / var(--n))), 1fr)); }
.nx-grid.n1 { --n: 1; } .nx-grid.n2 { --n: 2; } .nx-grid.n4 { --n: 4; } .nx-grid.n5 { --n: 5; }
.nx-kpi { display: flex; flex-direction: column; gap: 8px; min-width: 0; background: var(--nx-surface);
  border: 1px solid var(--nx-border); border-radius: 10px; padding: 16px 18px; }
.nx-kpi .l { display: flex; align-items: center; justify-content: space-between; gap: 8px;
  font-size: 13.5px; font-weight: 500; color: var(--nx-text2); }
.nx-kpi .v { font-size: 32px; font-weight: 650; line-height: 1.1; letter-spacing: -.02em;
  font-variant-numeric: tabular-nums; color: var(--nx-text); overflow-wrap: anywhere; }
.nx-kpi .u { font-size: 14px; font-weight: 500; letter-spacing: 0; color: var(--nx-muted); margin-left: 6px; }
.nx-kpi .s { font-size: 13.5px; line-height: 1.45; color: var(--nx-text2); }
.nx-kpi.low .v { color: var(--nx-low-t); } .nx-kpi.medium .v { color: var(--nx-medium-t); }
.nx-kpi.high .v { color: var(--nx-high-t); } .nx-kpi.accent .v { color: var(--nx-accent-text); }
.nx-tag { font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; padding: 2px 7px;
  border-radius: 5px; color: var(--nx-text2); border: 1px solid var(--nx-border2); white-space: nowrap; }
.nx-tag.est { color: var(--nx-medium-t); border-color: rgba(229,160,58,.4); background: rgba(229,160,58,.08); }

/* ---- Panels, chips, badges ---------------------------------------------------------- */
.nx-panel { background: var(--nx-surface); border: 1px solid var(--nx-border); border-radius: 10px; padding: 16px 18px; }
.nx-panel h4 { font-size: 14.5px; font-weight: 650; margin: 0 0 8px; color: var(--nx-text); }
.nx-panel ul { margin: 0; padding-left: 18px; } .nx-panel li { font-size: 14px; line-height: 1.55; color: var(--nx-text2); margin: 5px 0; }
.nx-panel li b, .nx-panel p b { color: var(--nx-text); font-weight: 600; }
.nx-panel p { font-size: 14px; color: var(--nx-text2); margin: 0 0 6px; }
.nx-empty { background: var(--nx-surface); border: 1px dashed var(--nx-border2); border-radius: 10px;
  padding: 28px 20px; text-align: center; }
.nx-empty b { display: block; font-size: 15px; color: var(--nx-text); margin-bottom: 4px; }
.nx-empty span { font-size: 14px; color: var(--nx-text2); }
.nx-badge { display: inline-block; font-size: 11.5px; font-weight: 700; letter-spacing: .07em; padding: 3px 9px;
  border-radius: 6px; border: 1px solid transparent; vertical-align: middle; }
.nx-badge.Low { color: var(--nx-low-t); background: rgba(47,182,124,.12); border-color: rgba(47,182,124,.35); }
.nx-badge.Medium { color: var(--nx-medium-t); background: rgba(229,160,58,.12); border-color: rgba(229,160,58,.35); }
.nx-badge.High { color: var(--nx-high-t); background: rgba(229,72,77,.13); border-color: rgba(229,72,77,.4); }
.nx-chip { display: inline-block; font-size: 13px; padding: 3px 9px; margin: 0 6px 6px 0; border-radius: 6px;
  color: var(--nx-text2); background: var(--nx-surface2); border: 1px solid var(--nx-border); }
.nx-chip.P1 { color: var(--nx-high-t); border-color: rgba(229,72,77,.4); background: rgba(229,72,77,.1); }
.nx-chip.P2 { color: var(--nx-medium-t); border-color: rgba(229,160,58,.4); background: rgba(229,160,58,.1); }
.nx-chip.P3 { color: var(--nx-accent-text); border-color: rgba(91,141,239,.4); background: rgba(91,141,239,.1); }

/* ---- Maintenance alert card --------------------------------------------------------- */
.nx-alert { background: var(--nx-surface); border: 1px solid var(--nx-border); border-left: 4px solid var(--nx-border2);
  border-radius: 10px; padding: 16px 18px; }
.nx-alert.High, .nx-alert-in.High { border-left-color: var(--nx-high) !important; }
.nx-alert.Medium, .nx-alert-in.Medium { border-left-color: var(--nx-medium) !important; }
.nx-alert.Low, .nx-alert-in.Low { border-left-color: var(--nx-low) !important; }
.nx-alert-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
.nx-asset { font-size: 18px; font-weight: 650; letter-spacing: -.01em; margin-right: 8px; }
.nx-asi { font-size: 13.5px; color: var(--nx-muted); text-align: right; }
.nx-asi b { font-size: 24px; font-weight: 650; color: var(--nx-text); font-variant-numeric: tabular-nums; margin-right: 4px; }
.nx-meter { position: relative; height: 6px; border-radius: 3px; background: var(--nx-raised); margin: 12px 0 4px; }
.nx-meter i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; background: var(--nx-accent); }
.nx-meter u { position: absolute; top: -3px; bottom: -3px; width: 2px; text-decoration: none; }
.nx-meter-legend { font-size: 12.5px; color: var(--nx-muted); }
.nx-fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px 28px; margin-top: 14px; }
.nx-fld .k { font-size: 11.5px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--nx-muted); margin-bottom: 3px; }
.nx-fld .t { font-size: 14.5px; line-height: 1.55; color: var(--nx-text); }
.nx-fld .t.mono { font-family: var(--nx-mono); font-size: 13.5px; color: var(--nx-text2); }
.nx-disc { margin-top: 14px; padding-top: 10px; border-top: 1px dashed var(--nx-border2); font-size: 13px;
  color: var(--nx-muted); line-height: 1.5; }

/* ---- Charts and tables as cards ----------------------------------------------------- */
[data-testid="stPlotlyChart"] { background: var(--nx-surface); border: 1px solid var(--nx-border);
  border-radius: 10px; overflow: hidden; }
[data-testid="stDataFrame"] { border: 1px solid var(--nx-border); border-radius: 10px; overflow: hidden; }
.nx-credit { color: var(--nx-text2); white-space: nowrap; margin-left: auto; }
.nx-footer { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px 28px; margin-top: 8px; padding-top: 14px; border-top: 1px solid var(--nx-border); font-size: 13px;
  color: var(--nx-muted); line-height: 1.6; }

/* ---- Responsive --------------------------------------------------------------------- */
@media (max-width: 900px) {
  .nx-header { padding: 12px 14px; } .nx-meta { justify-content: flex-start; }
  .nx-kpi .v { font-size: 28px; } .nx-fields { grid-template-columns: 1fr; }
}
"""


def inject_css() -> None:
    tokens = "".join(f"--nx-{k.replace('_', '-')}:{v};" for k, v in T.items())
    tokens += f"--nx-font:{FONT};--nx-mono:{MONO};"
    st.markdown(f"<style>:root{{{tokens}}}{CSS}</style>", unsafe_allow_html=True)


inject_css()

# ==============================================================================================
# 3. UI PRIMITIVES AND CHART SYSTEM
# ==============================================================================================
PLOT_TEMPLATE = go.layout.Template(layout=dict(
    paper_bgcolor=T["surface"], plot_bgcolor=T["surface"],
    font=dict(family=FONT, size=13, color=T["text2"]),
    title=dict(font=dict(size=15, color=T["text"], family=FONT), x=0.0, xanchor="left", y=0.98, yanchor="top",
               pad=dict(t=16, l=16)),
    margin=dict(l=58, r=24, t=84, b=54),
    xaxis=dict(gridcolor=T["border"], linecolor=T["border2"], zeroline=False, ticks="outside", tickcolor=T["border2"],
               tickfont=dict(size=12.5), title=dict(font=dict(size=13, color=T["text2"]), standoff=12), automargin=True),
    yaxis=dict(gridcolor=T["border"], linecolor=T["border2"], zeroline=False, tickfont=dict(size=12.5),
               title=dict(font=dict(size=13, color=T["text2"]), standoff=12), automargin=True),
    legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)", traceorder="normal",
                font=dict(size=13, color=T["text2"])),
    hoverlabel=dict(bgcolor=T["raised"], bordercolor=T["border2"], font=dict(family=FONT, size=13.5, color=T["text"])),
    colorway=[T["accent"], "#8E9BB0", T["medium"], T["high"], T["low"], "#A78BFA"],
))


def style(fig: go.Figure, title: str, subtitle: str = "", height: int = 400, xt=None, yt=None, top: int = 0) -> go.Figure:
    """Apply the one shared chart system to every figure in the application."""
    t = dict(text=title)
    if subtitle:
        t["subtitle"] = dict(text=subtitle, font=dict(size=13, color=T["muted"]))
    fig.update_layout(template=PLOT_TEMPLATE, title=t, height=height)
    legend_items = sum(1 for tr in fig.data if tr.showlegend is not False and getattr(tr, "name", None))
    top_margin = (124 if subtitle else 100) if legend_items > 1 else (90 if subtitle else 64)
    fig.update_layout(margin=dict(t=top or top_margin))
    if xt is not None:
        fig.update_xaxes(title_text=xt)
    if yt is not None:
        fig.update_yaxes(title_text=yt)
    return fig


def threshold_lines(fig: go.Figure, med_t: float, hi_t: float) -> None:
    """Horizontal Medium/High threshold lines with labels in the right margin so they never overlap the data."""
    for val, color, text_color, label in ((hi_t, T["high"], T["high_t"], "High"), (med_t, T["medium"], T["medium_t"], "Medium")):
        fig.add_hline(y=val, line_dash="dash", line_color=color, line_width=1.2)
        fig.add_annotation(xref="paper", x=1.0, y=val, text=f"{label} ≥ {val:.1f}", showarrow=False, xanchor="left", xshift=6,
                           font=dict(size=12, color=text_color))
    fig.update_layout(margin=dict(r=104))


def _call_stretch(fn, *args, **kwargs):
    """Full-width rendering across Streamlit versions (width='stretch' on new, use_container_width on old)."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return fn(*args, width="stretch", **kwargs)
    except (TypeError, ValueError, st.errors.StreamlitAPIException):
        pass
    return fn(*args, use_container_width=True, **kwargs)


def show(fig: go.Figure) -> None:
    _call_stretch(st.plotly_chart, fig, theme=None, config={"displaylogo": False, "displayModeBar": "hover"})


def render_table(data, **kwargs) -> None:
    try:
        st.dataframe(data, width="stretch", hide_index=True, **kwargs)
    except (TypeError, st.errors.StreamlitAPIException):
        st.dataframe(data, use_container_width=True, hide_index=True, **kwargs)


def html(markup: str) -> None:
    st.markdown(f'<div class="nx-html">{markup}</div>', unsafe_allow_html=True)


def page_head(title: str, desc: str) -> None:
    html(f'<div class="nx-pagehead"><h2>{escape(title)}</h2><p>{escape(desc)}</p></div>')


def section(title: str, hint: str = "") -> None:
    h = f"<span>{escape(hint)}</span>" if hint else ""
    html(f'<div class="nx-sec"><h3>{escape(title)}</h3>{h}</div>')


def kpi_grid(items, n=None) -> None:
    """items: (label, value, unit, subtitle, tone, tag). One CSS grid per row keeps card heights equal."""
    n = n or len(items)
    cards = []
    for it in items:
        label, value, unit, sub = it[:4]
        tone = it[4] if len(it) > 4 else ""
        tag = it[5] if len(it) > 5 else ""
        tag_html = f'<span class="nx-tag {"est" if tag.lower().startswith("est") else ""}">{escape(tag)}</span>' if tag else ""
        unit_html = f'<span class="u">{escape(unit)}</span>' if unit else ""
        cards.append(f'<div class="nx-kpi {tone}"><div class="l"><span>{escape(label)}</span>{tag_html}</div>'
                     f'<div class="v">{escape(str(value))}{unit_html}</div><div class="s">{escape(sub)}</div></div>')
    html(f'<div class="nx-grid n{n}">{"".join(cards)}</div>')   # column count via class: inline custom properties are stripped by older Streamlit


def panel(title: str, body: str) -> None:
    html(f'<div class="nx-panel"><h4>{escape(title)}</h4>{body}</div>')


def empty_state(title: str, text: str) -> None:
    html(f'<div class="nx-empty"><b>{escape(title)}</b><span>{escape(text)}</span></div>')


def fmt_asi(x) -> str:
    return "N/A" if x is None or pd.isna(x) else f"{x:.1f}"


# ==============================================================================================
# 4. ANALYTICS  (methodology unchanged: baselines, features, Isolation Forest, ASI, incidents)
# ==============================================================================================
SENS = ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Error_Rate_%"]
SENS_LABEL = {"Temperature_C": "Temperature", "Vibration_Hz": "Vibration",
              "Power_Consumption_kW": "Power", "Error_Rate_%": "Error rate"}
MODEL_FEATURES = [
    "Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Error_Rate_%", "Network_Latency_ms", "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%", "Production_Speed_units_per_hr", "Predictive_Maintenance_Score",
    "dev_Temperature_C", "dev_Vibration_Hz", "dev_Power_Consumption_kW", "dev_Error_Rate_%",
    "Vib_Power_Ratio", "VPR_roll_std", "Err_Trend", "Score_Decay", "Network_Stress_Index"]
REQUIRED = ["Timestamp", "Machine_ID", "Operation_Mode", "Network_Latency_ms", "Packet_Loss_%",
            "Quality_Control_Defect_Rate_%", "Production_Speed_units_per_hr", "Predictive_Maintenance_Score"] + SENS
CSV_NAME = "Thales_Group_Manufacturing.csv"
CSV = Path(__file__).resolve().parent / CSV_NAME


@st.cache_data(show_spinner=False)
def load_csv(path: str, mtime: float) -> pd.DataFrame:
    """Read the bundled dataset once; mtime is part of the cache key so edits to the file are picked up."""
    return pd.read_csv(path)


@st.cache_data(show_spinner="Scoring machines with Isolation Forest and 6G analytics...")
def build(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.rename(columns={"Timestamp": "Time"}).copy()
    # Record-sequence timeline (one-minute spacing in file order); NOT verified real-world event time.
    d["Datetime"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(len(d)), unit="min")
    d["Day"] = d.Datetime.dt.floor("D")
    d = d.sort_values(["Machine_ID", "Datetime"]).reset_index(drop=True)
    g = d.groupby("Machine_ID")
    n = g["Machine_ID"].transform("size")
    rk = g.cumcount()
    for c in SENS:  # machine baseline = first 30% of that machine's history
        b = d[rk < n * 0.3].groupby("Machine_ID")[c].agg(["mean", "std"])
        d["dev_" + c] = (d[c] - d.Machine_ID.map(b["mean"])) / (d.Machine_ID.map(b["std"]) + 1e-6)
    d["Vib_Power_Ratio"] = d.Vibration_Hz / (d.Power_Consumption_kW + 1e-5)
    d["VPR_roll_std"] = g["Vib_Power_Ratio"].transform(lambda s: s.rolling(20, min_periods=5).std()).fillna(0)
    d["Err_Trend"] = g["Error_Rate_%"].transform(lambda s: s.rolling(20, min_periods=5).mean().diff(5)).fillna(0)
    d["Score_Decay"] = g["Predictive_Maintenance_Score"].transform(lambda s: s.rolling(20, min_periods=5).mean().diff(5)).fillna(0)
    d["Network_Stress_Index"] = d["Network_Latency_ms"] * d["Packet_Loss_%"]
    X = d[MODEL_FEATURES].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    Xs = StandardScaler().fit_transform(X)
    raw_s = -IsolationForest(n_estimators=300, contamination=0.05, random_state=42, n_jobs=-1).fit(Xs).score_samples(Xs)
    d["Raw_IF_Score"] = raw_s                                   # preserved technical score
    span = raw_s.max() - raw_s.min()
    d["Anomaly_Score"] = ((raw_s - raw_s.min()) / span * 100.0) if span > 0 else np.zeros(len(d))  # ASI 0-100
    d["Anomaly_Score_Index"] = d["Anomaly_Score"]               # presentation alias
    return d


@st.cache_data(show_spinner=False)
def fleet_reference(df: pd.DataFrame) -> dict:
    cols = ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Quality_Control_Defect_Rate_%", "Error_Rate_%",
            "Network_Latency_ms", "Packet_Loss_%", "Network_Stress_Index", "Vib_Power_Ratio", "VPR_roll_std"]
    ref = {c: np.sort(df[c].to_numpy(dtype=float)) for c in cols}
    lo, hi = df["VPR_roll_std"].quantile([0.01, 0.99])
    ref["_vpr_lo"], ref["_vpr_hi"] = float(lo), float(hi)
    return ref


def pct(ref: dict, col: str, val: float) -> float:
    arr = ref[col]
    return float(np.searchsorted(arr, val, side="right") / len(arr) * 100.0)


def vpr_index(x: float, ref: dict) -> float:
    span = ref["_vpr_hi"] - ref["_vpr_lo"]
    return float(np.clip((x - ref["_vpr_lo"]) / span, 0, 1) * 100.0) if span > 0 else 0.0


def slope30(g: pd.DataFrame) -> float:
    return float(np.polyfit(np.arange(len(g)), g["Anomaly_Score"].to_numpy(), 1)[0] * 30) if len(g) > 2 else 0.0


def incident_table(f: pd.DataFrame, cooldown_h: float = 24.0) -> pd.DataFrame:
    """Distinct incident = a contiguous run of Medium/High readings (per machine) that reaches High; runs whose
    first High reading falls within `cooldown_h` hours of the previous incident on the same machine are merged.
    Lead = hours between the start of the incident's run and its first High reading (record-sequence time)."""
    cols = ["Machine_ID", "start", "incident_time", "lead_h"]
    if f.empty:
        return pd.DataFrame(columns=cols)
    x = f[["Machine_ID", "Datetime", "Risk"]].sort_values(["Machine_ID", "Datetime"]).copy()
    elev = x["Risk"] != "Low"
    x["run"] = (~elev).groupby(x["Machine_ID"]).cumsum()
    e = x[elev]
    if e.empty:
        return pd.DataFrame(columns=cols)
    start = e.groupby(["Machine_ID", "run"])["Datetime"].min().rename("start")
    hi = e[e.Risk == "High"].groupby(["Machine_ID", "run"])["Datetime"].min().rename("incident_time")
    inc = pd.concat([start, hi], axis=1).dropna().reset_index()
    inc = inc.sort_values(["Machine_ID", "incident_time"]).reset_index(drop=True)
    gap_h = inc.groupby("Machine_ID")["incident_time"].diff().dt.total_seconds().div(3600.0)
    new_incident = gap_h.isna() | (gap_h > cooldown_h)
    inc = inc[new_incident].copy()
    inc["lead_h"] = (inc["incident_time"] - inc["start"]).dt.total_seconds() / 3600.0
    return inc[cols]


# ---- Rule-based diagnostic engine (unchanged logic; produces hypotheses, never confirmed faults) ----
FLAG_STRENGTH = 90.0     # a signal is flagged when its strength (0-100) is >= 90
DEV_FULL = 2.5           # |baseline deviation| of 2.5 sigma maps to strength 100

CATS = {
    "Thermal anomaly": dict(
        cause="Possible thermal instability, for example reduced cooling efficiency, elevated thermal load, or poor heat dissipation.",
        action="Inspect cooling efficiency, thermal load and heat dissipation; compare against the machine's baseline temperature."),
    "Kinematic vibration anomaly": dict(
        cause="Potential bearing degradation, shaft misalignment, loose mounting or mechanical imbalance (hypothesis only).",
        action="Inspect bearing condition, shaft alignment, mounting and mechanical imbalance; confirm with a handheld vibration measurement."),
    "Electrical / power instability": dict(
        cause="Possible electrical or load instability, such as motor load variation, loose connections or supply fluctuation.",
        action="Inspect electrical connections, motor load and power-supply stability; check for abnormal current draw."),
    "Production quality anomaly": dict(
        cause="Possible process drift, for example calibration error or tooling wear, driving errors and defects.",
        action="Inspect process calibration, tooling and production parameters; sample recent output for defects."),
    "6G network stress": dict(
        cause="Possible communication congestion or unreliable telemetry transmission affecting data integrity.",
        action="Investigate communication congestion, telemetry transmission and network reliability; verify sensor data integrity before mechanical work."),
}


def diagnose(row: pd.Series, ref: dict) -> dict:
    """Score five diagnostic categories from the machine's triggering reading (latest High reading, else latest)."""
    def dev(v, positive=True):
        z = v if positive else abs(v)
        return float(np.clip(z / DEV_FULL, 0, 1) * 100.0)

    def p(c):
        return pct(ref, c, row[c])
    sig = {
        "Thermal anomaly": (max(p("Temperature_C"), dev(row["dev_Temperature_C"])),
                            f"Temperature {row['Temperature_C']:.1f} °C ({row['dev_Temperature_C']:+.2f}σ vs own baseline, fleet P{p('Temperature_C'):.0f})"),
        "Kinematic vibration anomaly": (max(p("Vibration_Hz"), p("VPR_roll_std"), p("Vib_Power_Ratio"), dev(row["dev_Vibration_Hz"])),
                                        f"Vibration {row['Vibration_Hz']:.2f} Hz ({row['dev_Vibration_Hz']:+.2f}σ), vib/power ratio {row['Vib_Power_Ratio']:.2f} (P{p('Vib_Power_Ratio'):.0f}), ratio variability {row['VPR_roll_std']:.2f} (P{p('VPR_roll_std'):.0f})"),
        "Electrical / power instability": (max(p("Power_Consumption_kW"), 100 - p("Power_Consumption_kW"), dev(row["dev_Power_Consumption_kW"], False)),
                                           f"Power {row['Power_Consumption_kW']:.2f} kW ({row['dev_Power_Consumption_kW']:+.2f}σ, fleet P{p('Power_Consumption_kW'):.0f})"),
        "Production quality anomaly": (max(p("Quality_Control_Defect_Rate_%"), p("Error_Rate_%"), dev(row["dev_Error_Rate_%"])),
                                       f"Defect rate {row['Quality_Control_Defect_Rate_%']:.2f}% (P{p('Quality_Control_Defect_Rate_%'):.0f}), error rate {row['Error_Rate_%']:.2f}% ({row['dev_Error_Rate_%']:+.2f}σ)"),
        "6G network stress": (max(p("Network_Stress_Index"), p("Network_Latency_ms"), p("Packet_Loss_%")),
                              f"Latency {row['Network_Latency_ms']:.1f} ms, packet loss {row['Packet_Loss_%']:.2f}%, stress index {row['Network_Stress_Index']:.1f} (P{p('Network_Stress_Index'):.0f})"),
    }
    ranked = sorted(((k, s, e) for k, (s, e) in sig.items()), key=lambda t: t[1], reverse=True)
    return dict(ranked=ranked, flagged=[t for t in ranked if t[1] >= FLAG_STRENGTH])


def priority_label(latest_risk, high_share, fleet_high_share, trend) -> str:
    if latest_risk == "High" and (trend > 0 or high_share >= 1.25 * fleet_high_share):
        return "P1 - Immediate engineering review"
    if latest_risk == "High" or high_share >= fleet_high_share:
        return "P2 - Prioritised inspection"
    if latest_risk == "Medium":
        return "P3 - Scheduled inspection / watchlist"
    return "P4 - Routine monitoring"


def build_alert(mid, ms_row, f, ref, fleet_high_share, cost_hr, hrs_inc, inc) -> dict:
    fm = f[f.Machine_ID == mid].sort_values("Datetime")
    highs = fm[fm.Risk == "High"]
    trig = highs.iloc[-1] if not highs.empty else fm.iloc[-1]
    latest = fm.iloc[-1]
    dg = diagnose(trig, ref)
    if dg["flagged"]:
        pn, ps, pe = dg["flagged"][0]
        finding = f"{pn} (signal strength {ps:.0f}/100)"
        cause, action = CATS[pn]["cause"], CATS[pn]["action"]
        sec = [f"{k} ({s:.0f})" for k, s, _ in dg["flagged"][1:3]]
        evidence = pe + "".join(f" | Secondary: {e}" for _, _, e in dg["flagged"][1:2])
    else:
        tk, ts, te = dg["ranked"][0]
        finding = "Multivariate anomaly with no single dominant signal"
        cause = f"Combination of moderately elevated signals (strongest: {tk.lower()}, {ts:.0f}/100); a sensor-data quality issue cannot be excluded."
        action = "Place on watchlist, verify sensor calibration and data integrity, and review the combined telemetry before scheduling mechanical work."
        sec = [f"{k} ({s:.0f})" for k, s, _ in dg["ranked"][:2]]
        evidence = te
    pr = priority_label(latest["Risk"], ms_row["High_Share"], fleet_high_share, ms_row["Trend_per_30d"])
    n_inc = int((inc.Machine_ID == mid).sum()) if not inc.empty else 0
    exp_h = n_inc * hrs_inc
    exposure = (f"{n_inc} distinct high-risk incident(s) in the selected window; potential exposure about {exp_h:.1f} h "
                f"(~${exp_h * cost_hr:,.0f}) under the stated assumptions ({hrs_inc:g} h per incident, ${cost_hr:,.0f}/h). Estimate, not verified loss.")
    return dict(mid=mid, risk=latest["Risk"], asi=float(latest["Anomaly_Score"]), finding=finding, evidence=evidence,
                cause=cause, action=action, secondary=sec, priority=pr, exposure=exposure,
                trig_time=trig["Datetime"], trig_risk=trig["Risk"], latest=latest)


def alert_card(a: dict, med_t: float, hi_t: float) -> str:
    pcode = a["priority"].split(" ")[0]
    chips = "".join(f'<span class="nx-chip">{escape(s)}</span>' for s in a["secondary"]) or '<span class="nx-chip">none flagged</span>'
    ticks = (f'<u style="left:{med_t:.1f}%;background:{T["medium"]}"></u><u style="left:{hi_t:.1f}%;background:{T["high"]}"></u>')
    return (f'<div class="nx-alert nx-alert-in {a["risk"]}">'
            f'<div class="nx-alert-head"><div><span class="nx-asset">Asset {a["mid"]}</span>'
            f'<span class="nx-badge {a["risk"]}">LATEST: {a["risk"].upper()}</span> '
            f'<span class="nx-chip {pcode}" style="margin-left:6px">{escape(a["priority"])}</span></div>'
            f'<div class="nx-asi"><b>{a["asi"]:.1f}</b>/ 100 ASI</div></div>'
            f'<div class="nx-meter"><i style="width:{min(max(a["asi"], 0), 100):.1f}%"></i>{ticks}</div>'
            f'<div class="nx-meter-legend">Medium threshold {med_t:.1f} · High threshold {hi_t:.1f}</div>'
            f'<div class="nx-fields">'
            f'<div class="nx-fld"><div class="k">Primary diagnostic finding</div><div class="t">{escape(a["finding"])}</div></div>'
            f'<div class="nx-fld"><div class="k">Potential root cause (hypothesis)</div><div class="t">{escape(a["cause"])}</div></div>'
            f'<div class="nx-fld"><div class="k">Telemetry evidence · record {a["trig_time"]:%Y-%m-%d %H:%M} ({a["trig_risk"]}-risk reading)</div>'
            f'<div class="t mono">{escape(a["evidence"])}</div></div>'
            f'<div class="nx-fld"><div class="k">Suggested maintenance action</div><div class="t">{escape(a["action"])}</div></div>'
            f'<div class="nx-fld"><div class="k">Estimated operational exposure</div><div class="t">{escape(a["exposure"])}</div></div>'
            f'<div class="nx-fld"><div class="k">Secondary signals</div><div class="t">{chips}</div></div></div>'
            f'<div class="nx-disc">Diagnostic hypothesis generated by rule-based telemetry analysis. It is not a confirmed engineering diagnosis; '
            f'verify on site before acting.</div></div>')


# ==============================================================================================
# 5. APPLICATION
# ==============================================================================================
PAGES = ["Fleet Overview", "Machine Diagnostics", "Maintenance Alert Queue", "Historical Risk Analysis"]
FILTER_KEYS = ("asset_filter", "mode_filter", "date_filter", "hi_filter", "med_filter",
               "cost_filter", "hours_filter", "cooldown_filter", "capture_filter")

# ---- Sidebar: branding, reset, data source ----------------------------------------------------
sb = st.sidebar
sb.markdown('<div class="nx-html"><div class="nx-sb-brand"><span class="nx-mark"><i></i><i></i><i></i></span><div>'
            '<div class="nx-wordmark">NEXUS 6G</div><div class="nx-eyebrow">Industrial intelligence · offline batch analytics</div>'
            '</div></div></div>', unsafe_allow_html=True)
if sb.button("Reset filters", key="reset_filters"):
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)
    st.rerun()

source_name = CSV_NAME
if CSV.exists():
    raw = load_csv(str(CSV), CSV.stat().st_mtime)
else:
    up = sb.file_uploader(f"Upload {CSV_NAME}", type="csv")
    if up is None:
        empty_state("No dataset loaded", f"Place {CSV_NAME} next to app.py, or upload it using the sidebar.")
        st.stop()
    raw, source_name = pd.read_csv(up), up.name
if raw.empty:
    st.error("The dataset contains no readings.")
    st.stop()
missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(f"The dataset is missing required columns: {', '.join(missing)}")
    st.stop()

df_base = build(raw)
ref = fleet_reference(df_base)
machines = sorted(df_base.Machine_ID.unique())

# ---- Sidebar: filters ------------------------------------------------------------------------
sb.markdown('<div class="nx-html"><div class="nx-group">Scope</div></div>', unsafe_allow_html=True)
sel = sb.multiselect("Asset / Machine Selector (empty = all)", machines, key="asset_filter", placeholder="All assets")
all_modes = sorted(df_base.Operation_Mode.unique())
modes = sb.multiselect("Operation Mode Filter", all_modes, default=all_modes, key="mode_filter")
dmin, dmax = df_base.Day.min().date(), df_base.Day.max().date()
win = sb.date_input("Time Range Window (record sequence)", (dmin, dmax), min_value=dmin, max_value=dmax, key="date_filter")

sb.markdown('<div class="nx-html"><div class="nx-group">Risk thresholds · ASI 0-100</div></div>', unsafe_allow_html=True)
hi_pct = sb.slider("High-Risk Percentile Threshold", 80.0, 99.5, 95.0, 0.5, key="hi_filter")
if st.session_state.get("med_filter", 0) > hi_pct - 0.5:
    st.session_state["med_filter"] = hi_pct - 0.5
med_pct = sb.slider("Medium-Risk Percentile Threshold", 50.0, hi_pct - 0.5, min(80.0, hi_pct - 0.5), 0.5, key="med_filter")
hi_t = float(df_base.Anomaly_Score.quantile(hi_pct / 100))
med_t = float(df_base.Anomaly_Score.quantile(med_pct / 100))
sb.markdown(
    f'<div class="nx-html"><div class="nx-thresholds">'
    f'<div class="nx-thr">Medium ≥<b style="color:{T["medium_t"]}">{med_t:.1f}</b></div>'
    f'<div class="nx-thr">High ≥<b style="color:{T["high_t"]}">{hi_t:.1f}</b></div></div>'
    f'<div class="nx-note" style="margin-top:8px">Low is below the Medium threshold. One rule applies on every workspace.</div></div>',
    unsafe_allow_html=True)

sb.markdown('<div class="nx-html"><div class="nx-group">Estimation assumptions</div></div>', unsafe_allow_html=True)
with sb.expander("Edit assumptions", expanded=False):
    cost_hr = st.number_input("Downtime cost (USD / hour)", min_value=0.0, value=4500.0, step=500.0, key="cost_filter",
                              help="Illustrative assumption; replace with the plant's actual cost of downtime.")
    hrs_inc = st.number_input("Downtime per unplanned incident (hours)", min_value=0.0, value=2.0, step=0.5, key="hours_filter",
                              help="Assumed duration of a breakdown that early action could avoid.")
    cooldown_h = st.number_input("Incident cooldown (hours)", min_value=1.0, value=24.0, step=1.0, key="cooldown_filter",
                                 help="High-risk readings on the same machine closer together than this are counted as ONE incident.")
    capture = st.slider("Share of incidents preventable by early action (%)", 0, 100, 50, 5, key="capture_filter",
                        help="Assumption. No ground-truth failure data exists in the dataset to calibrate this.")
sb.markdown('<div class="nx-html"><div class="nx-note" style="margin-top:4px">Estimates only. They do not represent verified savings.</div></div>',
            unsafe_allow_html=True)

# ---- Filtered dataset and derived tables -------------------------------------------------------
df = df_base.assign(Risk=np.where(df_base.Anomaly_Score >= hi_t, "High", np.where(df_base.Anomaly_Score >= med_t, "Medium", "Low")))
f = df[df.Operation_Mode.isin(modes)]
if isinstance(win, (tuple, list)) and len(win) == 2:
    f = f[(f.Day.dt.date >= win[0]) & (f.Day.dt.date <= win[1])]
if sel:
    f = f[f.Machine_ID.isin(sel)]

n_scope, n_assets = len(f), (f.Machine_ID.nunique() if len(f) else 0)
html(f'<div class="nx-header"><div class="nx-top"><div class="nx-brand"><span class="nx-mark lg"><i></i><i></i><i></i></span><div>'
     f'<div class="nx-title">NEXUS 6G</div>'
     f'<div class="nx-sub">Predictive maintenance &amp; anomaly detection · 6G-integrated smart manufacturing</div></div></div>'
     f'<div class="nx-meta">'
     f'<span class="nx-pill"><i class="nx-dot"></i>Batch analysis complete</span>'
     f'<span class="nx-pill">{n_scope:,} of {len(df_base):,} readings · {n_assets} assets</span>'
     f'<span class="nx-pill">{escape(source_name)}</span></div></div>'
     f'<div class="nx-limits"><i></i><span><b>Dataset limitations.</b> Static dataset on a record-sequence timeline (not verified operating dates). '
     f'Retrospective anomaly analysis, not live monitoring or validated failure forecasting. Financial and warning-time figures are estimates.</span></div></div>')

with st.container(key="nx_nav"):
    page = st.radio("Workspace", PAGES, horizontal=True, label_visibility="collapsed", key="workspace")

if f.empty:
    empty_state("No telemetry matches the current filters",
                "Widen the asset, operation-mode or time-window filters in the sidebar, or use Reset filters.")
    st.stop()

ms = f.groupby("Machine_ID").agg(Records=("Risk", "size"), Mean_Score=("Anomaly_Score", "mean"),
                                 High_Share=("Risk", lambda s: (s == "High").mean()),
                                 Med_Share=("Risk", lambda s: (s == "Medium").mean()))
daily = f.groupby(["Machine_ID", "Day"])[["Anomaly_Score"]].mean().reset_index()
ms["Trend_per_30d"] = pd.Series({m: slope30(g) for m, g in daily.groupby("Machine_ID")})
ms["Trend_per_30d"] = ms["Trend_per_30d"].fillna(0.0)
hs_max = max(ms.High_Share.max(), 1e-9)
ms_max = max(ms.Mean_Score.max(), 1e-9)
tr_span = max(ms.Trend_per_30d.max() - ms.Trend_per_30d.min(), 1e-9)
ms["Priority"] = (0.5 * ms.High_Share / hs_max + 0.3 * ms.Mean_Score / ms_max
                  + 0.2 * (ms.Trend_per_30d - ms.Trend_per_30d.min()) / tr_span)
ms = ms.sort_values("Priority", ascending=False)
ms["High_Risk_Machine"] = ms.High_Share > ms.High_Share.quantile(0.8)
inc = incident_table(f, cooldown_h)
fleet_high_share = float((f.Risk == "High").mean())
fleet_asi = float(f.Anomaly_Score.mean())
lead_mean = float(inc.lead_h.mean()) if not inc.empty else np.nan
n_inc_total = len(inc)
dpi_usd = n_inc_total * hrs_inc * capture / 100.0 * cost_hr
nsi_mean = float(f.Network_Stress_Index.mean())
vpr_idx_fleet = vpr_index(float(f.VPR_roll_std.mean()), ref)
fleet_risk_pct = float((f.Risk != "Low").mean() * 100)
health_idx = float(np.clip(100 - fleet_asi, 0, 100))
n_high = int((f.Risk == "High").sum())

# ---- Workspace 1: Fleet Overview ------------------------------------------------------------------
if page == "Fleet Overview":
    page_head("Fleet overview", "Fleet-wide anomaly and risk posture for the selected scope. All values respond to the sidebar filters.")
    section("Executive KPIs")
    lead_txt = "N/A" if pd.isna(lead_mean) else f"{lead_mean:.1f}"
    kpi_grid([
        ("Total readings analysed", f"{len(f):,}", "readings", f"Across {n_assets} assets in the selected window"),
        ("Monitored assets", f"{n_assets}", "assets", "Machines with readings under current filters"),
        ("High-risk readings", f"{n_high:,}", "readings",
         f"{n_inc_total:,} distinct incidents (High readings merged within {cooldown_h:g} h per machine)", "high"),
        ("Avg anomaly score index", fmt_asi(fleet_asi), "/ 100", f"ASI 0-100; High ≥ {hi_t:.1f}, Medium ≥ {med_t:.1f}"),
        ("Downtime prevention value", f"${dpi_usd:,.0f}", "USD",
         f"POTENTIAL, not verified: {n_inc_total:,} incidents × {hrs_inc:g} h × {capture}% × ${cost_hr:,.0f}/h", "", "Estimate"),
        ("Early-warning lead time", lead_txt, "hours",
         "ESTIMATED from record order: start of the Medium/High run to its first High reading; not validated against real failures",
         "", "Estimate"),
    ], n=3)
    section("Operational indicators")
    kpi_grid([
        ("6G network stress index", f"{nsi_mean:.1f}", "ms × %", "Derived: latency × packet loss. Not a standardised 6G metric", "", "Derived"),
        ("Vib-to-power instability", f"{vpr_idx_fleet:.0f}", "/ 100",
         "Index of rolling vib/power ratio variability (1st-99th pct scaled); indicative only", "", "Indicative"),
        ("Fleet risk percentage", f"{fleet_risk_pct:.1f}", "%", "Share of readings rated Medium or High", "medium"),
        ("Overall machine health index", f"{health_idx:.1f}", "/ 100",
         "100 minus mean ASI; a relative index, not a physical condition measure", "low", "Derived"),
    ], n=4)

    section("Fleet risk analytics")
    a, b = st.columns(2)
    with a:
        counts = f.Risk.value_counts().reindex(RISKS).fillna(0)
        fig = go.Figure(go.Pie(
            labels=RISKS, values=counts.values, hole=0.64, sort=False, direction="clockwise",
            marker=dict(colors=[COL[r] for r in RISKS], line=dict(color=T["surface"], width=3)),
            textinfo="percent", textposition="outside", textfont=dict(size=13, color=T["text2"]),
            hovertemplate="%{label} risk<br>%{value:,} readings (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b style='font-size:26px;color:{T['text']}'>{fleet_risk_pct:.0f}%</b><br>"
                                f"<span style='color:{T['muted']}'>Medium + High</span>", showarrow=False, font=dict(size=13))
        fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.04, yanchor="top"), margin=dict(b=40))
        show(style(fig, "Fleet maintenance risk distribution", "Share of readings by risk category", 420, top=124))
    with b:
        top = ms.head(15).reset_index().iloc[::-1]
        names = "Asset " + top.Machine_ID.astype(str)
        fig = go.Figure()
        fig.add_bar(y=names, x=top.High_Share * 100, name="High", orientation="h", marker_color=T["high"],
                    hovertemplate="%{y}<br>High-risk share %{x:.1f}%<extra></extra>")
        fig.add_bar(y=names, x=top.Med_Share * 100, name="Medium", orientation="h", marker_color=T["medium"],
                    hovertemplate="%{y}<br>Medium-risk share %{x:.1f}%<extra></extra>")
        fig.add_scatter(y=names, x=(top.High_Share + top.Med_Share) * 100 + 0.6, mode="text", showlegend=False, hoverinfo="skip",
                        text=[f"{v:.1f}%" for v in (top.High_Share + top.Med_Share) * 100], textposition="middle right",
                        textfont=dict(size=12, color=T["text2"]))
        fig.update_layout(barmode="stack", bargap=0.35)
        fig.update_yaxes(type="category", showgrid=False)
        fig.update_xaxes(range=[0, max(30.0, float(((top.High_Share + top.Med_Share) * 100).max()) * 1.18)])
        show(style(fig, "Top 15 machine risk comparison", "Ranked by composite priority score, highest at top", 420,
                   "Share of readings (%)", None))
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for r in RISKS:
            fig.add_histogram(x=f.loc[f.Risk == r, "Anomaly_Score"], name=r, marker_color=COL[r],
                              xbins=dict(start=0, end=100, size=2), hovertemplate="ASI %{x}<br>%{y:,} readings<extra></extra>")
        fig.update_layout(barmode="stack", bargap=0.04)
        for val, color, tcolor, label, ypos in ((med_t, T["medium"], T["medium_t"], "Medium", 1.0),
                                                 (hi_t, T["high"], T["high_t"], "High", 0.78)):
            fig.add_vline(x=val, line_dash="dash", line_color=color, line_width=1.2)
            # two-line labels, staggered vertically, so the close Medium/High thresholds never collide
            fig.add_annotation(x=val, y=ypos, xref="x", yref="paper", text=f"{label}<br>{val:.1f}", showarrow=False, yanchor="top",
                               xanchor="left", xshift=5, align="left", font=dict(size=12, color=tcolor))
        show(style(fig, "Anomaly Score Index distribution", "Readings per 2-point ASI bin, coloured by risk category", 380,
                   "Anomaly Score Index (0-100)", "Readings"))
    with c2:
        modes_hi = f.groupby("Operation_Mode")["Risk"].apply(lambda s: (s == "High").mean() * 100)
        top3 = ", ".join(str(i) for i in ms.head(3).index)
        panel("Fleet health summary", f"""<ul>
<li><b>{len(f):,}</b> readings from <b>{n_assets}</b> assets; mean ASI <b>{fleet_asi:.1f}</b>/100 (health index {health_idx:.1f}).</li>
<li><b>{(f.Risk == 'High').mean() * 100:.1f}%</b> High, <b>{(f.Risk == 'Medium').mean() * 100:.1f}%</b> Medium, <b>{(f.Risk == 'Low').mean() * 100:.1f}%</b> Low at current thresholds.</li>
<li>Highest-priority assets: <b>{top3}</b>.</li>
<li>High-risk share by mode: highest <b>{escape(str(modes_hi.idxmax()))}</b> ({modes_hi.max():.1f}%), lowest {escape(str(modes_hi.idxmin()))} ({modes_hi.min():.1f}%).</li>
<li>Asset High-risk shares range from <b>{ms.High_Share.min() * 100:.1f}%</b> to <b>{ms.High_Share.max() * 100:.1f}%</b>; a narrow range means rankings are an ordering aid, not proof that any asset is failing.</li>
</ul>""")

# ---- Workspace 2: Machine Diagnostics -----------------------------------------------------------
if page == "Machine Diagnostics":
    page_head("Machine diagnostics", "Asset-level anomaly trajectory, sensor deviation from the machine's own baseline, and vibration-power behaviour.")
    opts = sorted(f.Machine_ID.unique())
    sc1, sc2 = st.columns([1, 2])
    with sc1:
        m = st.selectbox("Select asset for deep telemetry inspection", opts)
    fm = f[f.Machine_ID == m].sort_values("Datetime")
    if fm.empty:
        empty_state("No telemetry for this asset", "No records are available for this asset under the active filters.")
    else:
        lat = fm.iloc[-1]
        mean_s, max_s = float(fm.Anomaly_Score.mean()), float(fm.Anomaly_Score.max())
        medhi_share = float((fm.Risk != "Low").mean() * 100)
        health_txt = "Stable" if medhi_share <= fleet_risk_pct else "Watch"
        section("Asset status", f"Asset {m} · {len(fm):,} readings in window")
        kpi_grid([
            ("Machine ID", f"{m}", "", f"{len(fm):,} readings in window"),
            ("Latest anomaly score index", fmt_asi(lat.Anomaly_Score), "/ 100", f"Latest record {lat.Datetime:%Y-%m-%d %H:%M} (record order)"),
            ("Current risk category", lat.Risk.upper(), "", f"Medium ≥ {med_t:.1f} | High ≥ {hi_t:.1f}", lat.Risk.lower()),
            ("Mean / max ASI", f"{mean_s:.1f}", f"/ {max_s:.1f}", "Mean and maximum anomaly score index for this asset"),
        ], n=4)
        kpi_grid([
            ("Machine health indicator", health_txt, "", f"{medhi_share:.1f}% Medium/High vs fleet {fleet_risk_pct:.1f}%",
             "low" if health_txt == "Stable" else "medium", "Derived"),
            ("Vibration-to-power ratio", f"{lat.Vib_Power_Ratio:.2f}", "Hz/kW",
             f"Rolling variability {lat.VPR_roll_std:.2f}; raw ratio, not proof of wear"),
            ("6G network stress index", f"{lat.Network_Stress_Index:.1f}", "ms × %",
             f"Asset mean {fm.Network_Stress_Index.mean():.1f} vs fleet {nsi_mean:.1f}", "", "Derived"),
        ], n=3)

        section("Anomaly trajectory", "Record-sequence timeline, not verified operating dates")
        fm = fm.assign(Smoothed=fm.Anomaly_Score.rolling(30, min_periods=1).mean())
        fig = go.Figure()
        for r, size, op in (("Low", 4, 0.5), ("Medium", 5, 0.8), ("High", 7, 0.95)):
            sub = fm[fm.Risk == r]
            fig.add_scatter(x=sub.Datetime, y=sub.Anomaly_Score, mode="markers", name=f"{r} reading",
                            marker=dict(size=size, color=COL[r], opacity=op, line=dict(width=0)),
                            customdata=np.stack([sub.Operation_Mode, sub["Error_Rate_%"]], axis=-1) if len(sub) else None,
                            hovertemplate=f"%{{x|%b %d %H:%M}}<br>ASI %{{y:.1f}} · {r}<br>Mode %{{customdata[0]}}<extra></extra>")
        fig.add_scatter(x=fm.Datetime, y=fm.Smoothed, name="30-reading rolling mean", line=dict(color=T["accent"], width=2.4),
                        hovertemplate="Rolling mean ASI %{y:.1f}<extra></extra>")
        threshold_lines(fig, med_t, hi_t)
        fig.update_yaxes(range=[0, 100]).update_xaxes(tickformat="%b %d")
        show(style(fig, f"Anomaly score trajectory · Asset {m}", "Each point is one reading; the line is a 30-reading rolling mean", 420,
                   "Record-sequence time", "Anomaly Score Index (0-100)"))

        section("Sensor behaviour")
        k1, k2 = st.columns([3, 1])
        with k1:
            sv = st.multiselect("Sensor deviations to plot", SENS, default=["Temperature_C", "Vibration_Hz"],
                                format_func=lambda s: SENS_LABEL[s])
        with k2:
            win_n = st.select_slider("Smoothing window (readings)", options=[1, 6, 12, 24, 48, 96], value=24)
        col_x, col_y = st.columns(2)
        with col_x:
            if sv:
                fig = make_subplots(rows=len(sv), cols=1, shared_xaxes=True, vertical_spacing=0.07 if len(sv) > 1 else 0.0)
                for i, s in enumerate(sv, start=1):
                    series = fm["dev_" + s]
                    fig.add_scatter(x=fm.Datetime, y=series, mode="lines", line=dict(color=T["accent"], width=0.8), opacity=0.28,
                                    name="Raw deviation", legendgroup="raw", showlegend=(i == 1),
                                    hovertemplate="%{x|%b %d %H:%M}<br>%{y:+.2f}σ<extra>" + SENS_LABEL[s] + "</extra>", row=i, col=1)
                    if win_n > 1:
                        fig.add_scatter(x=fm.Datetime, y=series.rolling(win_n, min_periods=1).mean(), mode="lines",
                                        line=dict(color=T["accent_text"], width=2.2), name=f"{win_n}-reading mean",
                                        legendgroup="sm", showlegend=(i == 1),
                                        hovertemplate="%{x|%b %d %H:%M}<br>mean %{y:+.2f}σ<extra>" + SENS_LABEL[s] + "</extra>",
                                        row=i, col=1)
                    for lv in (2, -2):
                        fig.add_hline(y=lv, line_dash="dot", line_color=T["border2"], line_width=1, row=i, col=1)
                    fig.update_yaxes(title_text=f"{SENS_LABEL[s]} (σ)", row=i, col=1)
                fig.update_xaxes(tickformat="%b %d")
                show(style(fig, "Sensor deviation from machine baseline", "Dotted lines mark ±2σ from the asset's own baseline",
                           150 + 130 * len(sv), None, None))
            else:
                empty_state("No sensor selected", "Select at least one sensor to plot its deviation from baseline.")
        with col_y:
            sz = (fm.Network_Stress_Index.clip(lower=0) / max(fm.Network_Stress_Index.max(), 1e-9)) * 9 + 4
            sc = fm.assign(_sz=sz).sort_values("Anomaly_Score")
            lo_stop, hi_stop = med_t / 100.0, hi_t / 100.0
            scale = [[0, "#3A4A66"], [lo_stop, "#3A4A66"], [lo_stop, T["medium"]], [hi_stop, T["medium"]],
                     [hi_stop, T["high"]], [1, T["high"]]]
            fig = go.Figure(go.Scatter(
                x=sc.Vibration_Hz, y=sc.Power_Consumption_kW, mode="markers",
                marker=dict(size=sc._sz, color=sc.Anomaly_Score, colorscale=scale, cmin=0, cmax=100, opacity=0.6,
                            line=dict(width=0), colorbar=dict(title=dict(text="ASI", font=dict(size=12)), thickness=10, len=0.8,
                                                              tickfont=dict(size=11), outlinewidth=0)),
                customdata=np.stack([sc.Anomaly_Score, sc.Network_Stress_Index, sc.Operation_Mode, sc["Error_Rate_%"]], axis=-1),
                hovertemplate="Vibration %{x:.2f} Hz<br>Power %{y:.2f} kW<br>ASI %{customdata[0]:.1f}"
                              "<br>Network stress %{customdata[1]:.1f}<br>Mode %{customdata[2]} · Error %{customdata[3]:.2f}%<extra></extra>"))
            show(style(fig, "Vibration vs power", "Colour = ASI risk band; marker size = network stress",
                       150 + 130 * max(len(sv), 1), "Vibration (Hz)", "Power consumption (kW)"))

# ---- Workspace 3: Maintenance Alert Queue ----------------------------------------------------------
if page == "Maintenance Alert Queue":
    page_head("Maintenance alert queue", "Assets ranked by composite priority, with diagnostic hypotheses derived from actual telemetry.")
    st.caption("A signal is flagged at fleet percentile ≥ 90 or baseline deviation ≥ 2.25σ. Diagnostics are hypotheses for engineers "
               "to verify, not confirmed faults.")
    max_cards = min(10, len(ms))
    s1, _ = st.columns([1, 2])
    with s1:
        n_cards = st.slider("Alert cards to display", 1, max_cards, min(5, max_cards)) if max_cards > 1 else 1
    alerts = {mid: build_alert(mid, ms.loc[mid], f, ref, fleet_high_share, cost_hr, hrs_inc, inc) for mid in ms.index[:15]}
    section("Priority alerts", f"Top {n_cards} of {len(ms)} assets")
    for mid in list(ms.index[:n_cards]):
        a = alerts[mid]
        # bool() converts the NumPy boolean produced by the comparison; st.expander requires a native bool.
        with st.expander(f"Asset {mid}  ·  Priority score {ms.loc[mid, 'Priority']:.2f}  ·  {a['priority']}  ·  Latest risk {a['risk']}",
                         expanded=bool(mid == ms.index[0])):
            html(alert_card(a, med_t, hi_t))

    section("Priority queue", "Composite score: 50% High share · 30% mean ASI · 20% trend")
    k = ms.reset_index().head(15)
    rows = []
    for rank, (_, r) in enumerate(k.iterrows(), start=1):
        a = alerts[r.Machine_ID]
        lt = a["latest"]
        rows.append({"Rank": rank, "Machine": int(r.Machine_ID), "Priority score": r.Priority, "Latest ASI": a["asi"],
                     "Latest risk": a["risk"], "High-risk share (%)": r.High_Share * 100, "Mean ASI": r.Mean_Score,
                     "Trend (ASI / 30 d)": r.Trend_per_30d, "Temp (°C)": lt["Temperature_C"], "Vib (Hz)": lt["Vibration_Hz"],
                     "Power (kW)": lt["Power_Consumption_kW"], "Error (%)": lt["Error_Rate_%"],
                     "Diagnostic interpretation": a["finding"], "Maintenance priority": a["priority"],
                     "Recommended action": a["action"]})
    queue = pd.DataFrame(rows)
    q1, q2 = st.columns([3, 1])
    with q1:
        search = st.text_input("Search priority queue", placeholder="Machine ID, risk level, diagnostic finding or priority")
    with q2:
        st.markdown('<div style="height:1.65rem"></div>', unsafe_allow_html=True)
        st.download_button("Export queue (CSV)", queue.to_csv(index=False).encode("utf-8"), "priority_queue.csv", "text/csv",
                           key="dl_queue")
    visible = (queue[queue.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)]
               if search else queue)
    if visible.empty:
        empty_state("No matching assets", f"Nothing in the priority queue matches “{search}”. Try a machine ID, a risk level or a finding.")
    else:
        sty = visible.style.format({"Priority score": "{:.2f}", "Latest ASI": "{:.1f}", "High-risk share (%)": "{:.1f}",
                                    "Mean ASI": "{:.1f}", "Trend (ASI / 30 d)": "{:+.2f}", "Temp (°C)": "{:.1f}",
                                    "Vib (Hz)": "{:.2f}", "Power (kW)": "{:.2f}", "Error (%)": "{:.2f}"})
        mapper = getattr(sty, "map", None) or sty.applymap
        sty = mapper(lambda v: f"color: {COL_T.get(v, T['text'])}; font-weight: 600", subset=["Latest risk"])
        render_table(sty, column_config={
            "Latest ASI": st.column_config.ProgressColumn("Latest ASI", format="%.1f", min_value=0, max_value=100),
            "Recommended action": st.column_config.TextColumn(width="large"),
            "Diagnostic interpretation": st.column_config.TextColumn(width="medium"),
            "Maintenance priority": st.column_config.TextColumn(width="medium")})
        st.caption(f"Showing {len(visible)} of {len(queue)} assets in the priority queue.")

    section("Latest high-risk readings", "20 most recent High readings in record order")
    hs = f[f.Risk == "High"].sort_values("Datetime", ascending=False).head(20)
    if hs.empty:
        empty_state("No High-risk readings", "No readings reach the High threshold under the current filters and thresholds.")
    else:
        t = hs[["Datetime", "Machine_ID", "Operation_Mode", "Anomaly_Score", "Temperature_C", "Vibration_Hz",
                "Power_Consumption_kW", "Network_Stress_Index", "Error_Rate_%"]].rename(
            columns={"Datetime": "Record time", "Anomaly_Score": "ASI (0-100)"})
        st.download_button("Export readings (CSV)", t.to_csv(index=False).encode("utf-8"), "high_risk_readings.csv", "text/csv",
                           key="dl_high")
        render_table(t, column_config={
            "Record time": st.column_config.DatetimeColumn("Record time", format="YYYY-MM-DD HH:mm"),
            "Machine_ID": st.column_config.NumberColumn("Machine", format="%d"),
            "Operation_Mode": st.column_config.TextColumn("Mode"),
            "ASI (0-100)": st.column_config.NumberColumn(format="%.1f"), "Temperature_C": st.column_config.NumberColumn("Temp (°C)", format="%.1f"),
            "Vibration_Hz": st.column_config.NumberColumn("Vib (Hz)", format="%.2f"),
            "Power_Consumption_kW": st.column_config.NumberColumn("Power (kW)", format="%.2f"),
            "Network_Stress_Index": st.column_config.NumberColumn("Network stress", format="%.1f"),
            "Error_Rate_%": st.column_config.NumberColumn("Error (%)", format="%.2f")})

# ---- Workspace 4: Historical Risk Analysis ----------------------------------------------------------
if page == "Historical Risk Analysis":
    page_head("Historical risk analysis", "How risk evolves across the record-sequence timeline. Dates are derived from record order, not verified operating dates.")
    section("Temporal risk escalation")
    fw = f.assign(Week=f.Datetime.dt.to_period("W").dt.start_time)
    wk = fw.groupby(["Week", "Risk"]).size().unstack(fill_value=0).reindex(columns=RISKS, fill_value=0)
    days_in_week = fw.groupby("Week").Day.nunique()
    share = wk.div(wk.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig = go.Figure()
    for r, rank in (("High", 3), ("Medium", 2), ("Low", 1)):   # High at the base keeps the small categories readable
        fig.add_scatter(x=share.index, y=share[r], name=r, mode="lines", stackgroup="risk", legendrank=rank,
                        line=dict(color=COL[r], width=1.2), fillcolor=rgba(COL[r], 0.55 if r != "Low" else 0.28),
                        hovertemplate="Week of %{x|%b %d}<br>%{y:.1%}<extra>" + r + "</extra>")
    fig.update_yaxes(tickformat=".0%", range=[0, 1]).update_xaxes(tickformat="%b %d")
    show(style(fig, "Weekly fleet risk distribution", "Share of readings per record-sequence week, stacked to 100%", 380,
               "Record-sequence week", "Share of readings"))
    c1, c2 = st.columns(2)
    with c1:
        dd = f.groupby("Day").Anomaly_Score.agg(["mean", "max"]).reset_index()
        fig = go.Figure()
        fig.add_scatter(x=dd.Day, y=dd["mean"], name="Fleet mean ASI", line=dict(color=T["accent"], width=2.4),
                        hovertemplate="%{x|%b %d}<br>Mean ASI %{y:.1f}<extra></extra>")
        fig.add_scatter(x=dd.Day, y=dd["max"], name="Daily max ASI", line=dict(color="#8E9BB0", width=1.3, dash="dot"),
                        hovertemplate="%{x|%b %d}<br>Max ASI %{y:.1f}<extra></extra>")
        threshold_lines(fig, med_t, hi_t)
        fig.update_yaxes(range=[0, 100]).update_xaxes(tickformat="%b %d")
        show(style(fig, "Anomaly score trend", "Daily mean and daily maximum ASI across the selected assets", 380,
                   "Record-sequence day", "Anomaly Score Index (0-100)", top=124))
    with c2:
        if inc.empty:
            empty_state("No distinct high-risk incidents", "No incidents are detected under the current filters and thresholds.")
        else:
            iw = inc.assign(Week=inc.incident_time.dt.to_period("W").dt.start_time).groupby("Week").size().reset_index(name="Incidents")
            partial = iw.Week.map(lambda w: int(days_in_week.get(w, 7)) < 7)
            fig = go.Figure(go.Bar(x=iw.Week, y=iw.Incidents, marker_color=[rgba(T["high"], 0.45) if p else T["high"] for p in partial],
                                   customdata=np.where(partial, "partial week", "full week"),
                                   hovertemplate="Week of %{x|%b %d}<br>%{y} incidents (%{customdata})<extra></extra>"))
            fig.update_xaxes(tickformat="%b %d")
            show(style(fig, "High-risk event frequency", "Distinct incidents per week; lighter bars are partial weeks", 380,
                       "Record-sequence week", "Incidents", top=124))
    c3, c4 = st.columns(2)
    rising = ms.sort_values("Trend_per_30d", ascending=False).head(10).reset_index()
    with c3:
        rr = rising.iloc[::-1]
        fig = go.Figure(go.Bar(x=rr.Trend_per_30d, y="Asset " + rr.Machine_ID.astype(str), orientation="h", marker_color=T["accent"],
                               text=[f"{v:+.2f}" for v in rr.Trend_per_30d], textposition="outside",
                               textfont=dict(size=12, color=T["text2"]), cliponaxis=False,
                               hovertemplate="%{y}<br>Slope %{x:+.2f} ASI per 30 days<extra></extra>"))
        fig.update_yaxes(type="category", showgrid=False).update_layout(bargap=0.35)
        show(style(fig, "Fastest rising asset risk slopes", "Top 10 by change in daily mean ASI per 30 days", 400,
                   "ASI change per 30 days (record-sequence)", None))
    with c4:
        allm = ms.reset_index()
        fig = go.Figure(go.Scatter(
            x=allm.Mean_Score, y=allm.High_Share * 100, mode="markers", customdata=np.stack([allm.Machine_ID, allm.Trend_per_30d], axis=-1),
            marker=dict(size=11, color=allm.Trend_per_30d, colorscale=[[0, "#2A3B5C"], [1, T["accent_text"]]], opacity=0.9,
                        line=dict(color=T["surface"], width=1), colorbar=dict(title=dict(text="Trend", font=dict(size=12)),
                                                                          thickness=10, len=0.8, tickfont=dict(size=11), outlinewidth=0)),
            hovertemplate="Asset %{customdata[0]}<br>Mean ASI %{x:.1f}<br>High share %{y:.1f}%<br>Trend %{customdata[1]:+.2f} ASI/30 d<extra></extra>"))
        fig.add_vline(x=float(allm.Mean_Score.mean()), line_dash="dot", line_color=T["border2"])
        fig.add_hline(y=float(allm.High_Share.mean() * 100), line_dash="dot", line_color=T["border2"])
        for _, r in allm.head(3).iterrows():
            fig.add_annotation(x=r.Mean_Score, y=r.High_Share * 100, text=f"{int(r.Machine_ID)}", showarrow=False, yshift=14,
                               font=dict(size=12, color=T["text"]))
        show(style(fig, "Machine-wise risk comparison", "One point per asset; dotted lines = fleet average; labels = top-3 priority",
                   400, "Mean ASI (0-100)", "High-risk share (%)"))

    section("Risk escalation summary")
    wk_hi = (wk["High"] / wk.sum(axis=1).replace(0, np.nan)).dropna()
    if len(wk_hi) >= 2:
        partial_note = " The last week is a partial week." if int(days_in_week.iloc[-1]) < 7 else ""
        wk_txt = (f"High-risk share moved from <b>{wk_hi.iloc[0] * 100:.1f}%</b> in the first record-week to <b>{wk_hi.iloc[-1] * 100:.1f}%</b> "
                  f"in the last ({(wk_hi.iloc[-1] - wk_hi.iloc[0]) * 100:+.1f} percentage points).{partial_note}")
    else:
        wk_txt = "Fewer than two record-weeks are available, so a weekly escalation comparison is not possible."
    n_rising = int((ms.Trend_per_30d > 0).sum())
    lead_med = f"{inc.lead_h.median():.1f} h" if not inc.empty else "N/A"
    panel("What the history shows", f"""<ul>
<li>{wk_txt}</li>
<li><b>{n_rising}</b> of <b>{len(ms)}</b> assets have a positive ASI slope; steepest is asset <b>{rising.Machine_ID.iloc[0]}</b> ({rising.Trend_per_30d.iloc[0]:+.2f} ASI per 30 days).</li>
<li><b>{n_inc_total:,}</b> distinct high-risk incidents; median estimated warning run before the first High reading: <b>{lead_med}</b> (record-sequence based).</li>
<li>Slopes use daily mean ASI per asset; with few days or readings they are noisy and indicate ranking, not confirmed degradation.</li></ul>""")
    st.download_button("Export asset risk summary (CSV)", ms.reset_index().to_csv(index=False).encode("utf-8"),
                       "asset_risk_summary.csv", "text/csv", key="dl_summary")

    section("Post-maintenance behavioural recovery comparison")
    x = f.sort_values(["Machine_ID", "Datetime"])
    prev = x.groupby("Machine_ID").Operation_Mode.shift(1)
    post = x[(prev == "Maintenance") & (x.Operation_Mode != "Maintenance")]
    pre = x[prev.notna() & (prev != "Maintenance") & (x.Operation_Mode != "Maintenance")]
    if post.empty or pre.empty:
        empty_state("No post-maintenance readings", "The selected data contains no readings immediately following Maintenance mode, "
                                                    "so no recovery comparison can be made.")
    else:
        kpi_grid([
            ("Readings after Maintenance mode", f"{len(post):,}", "readings", "Non-maintenance readings directly following a Maintenance reading"),
            ("Mean ASI after Maintenance", fmt_asi(post.Anomaly_Score.mean()), "/ 100", f"High share {(post.Risk == 'High').mean() * 100:.1f}%"),
            ("Mean ASI, standard operation", fmt_asi(pre.Anomaly_Score.mean()), "/ 100", f"High share {(pre.Risk == 'High').mean() * 100:.1f}%"),
        ], n=3)
        st.caption(f"Difference after maintenance: {post.Anomaly_Score.mean() - pre.Anomaly_Score.mean():+.2f} ASI points. "
                   "Maintenance events are inferred from the Operation_Mode label, not from verified service records.")

# ---- Methodology and footer (every workspace) ------------------------------------------------------
st.write("")
with st.expander("Methodology and limitations", expanded=False):
    st.markdown(
        "- **Model.** Isolation Forest (300 trees, 5% contamination, fixed seed) on 18 engineered features: machine-specific "
        "baseline deviations (first 30% of each machine's history), vibration-to-power ratio and its rolling variability, error and "
        "maintenance-score trends, and the 6G network stress index.\n"
        "- **Anomaly Score Index (ASI).** The raw model score min-max scaled to 0-100. Higher means more anomalous. Risk tiers use "
        "fleet-relative percentile thresholds set in the sidebar, so a fixed share of readings is always flagged by design.\n"
        "- **Retrospective analysis.** This is anomaly analysis of a static dataset, not live monitoring and not validated failure forecasting.\n"
        "- **Timeline.** Timestamps are record order at one-minute spacing, not verified operating times.\n"
        "- **Estimates.** Downtime prevention value and early-warning lead time rest on stated assumptions and are not verified savings or "
        "validated predictive performance.\n"
        "- **Diagnostic hypotheses.** Findings come from a rule-based engine and require engineering verification; they are not confirmed faults.")
html('<div class="nx-footer"><span>NEXUS 6G · Industrial intelligence · Retrospective anomaly analytics on a static telemetry dataset. '
     'Dollar values and warning lead times are assumption-based estimates; timelines follow record order, not verified event time.</span>'
     '<span class="nx-credit">Developed by Priyanshu Sharma</span></div>')