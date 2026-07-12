"""Sovereign's Ledger — theme tokens, CSS injection, and inline SVG builders.

All visual dressing lives here. app.py imports from this module but keeps
its own pipeline-calling logic untouched.
"""

import streamlit as st

# ── Design tokens ────────────────────────────────────────────────
INK_THRONE = "#150E24"
ROYAL_PURPLE = "#3B1E66"
REGAL_GOLD = "#D4AF37"
PARCHMENT = "#F1E7CE"
CRIMSON_SEAL = "#8C1F3B"
VERDIGRIS = "#4F7A72"

PARCHMENT_GRID = "rgba(241, 231, 206, 0.13)"

# ── Fonts ────────────────────────────────────────────────────────
GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700"
    "&family=Spectral:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap"
)

# ── CSS ──────────────────────────────────────────────────────────
_GLOBAL_CSS = f"""
<style>
@import url('{GOOGLE_FONTS_URL}');

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   0. FORCE DARK BASE — override Streamlit's light-theme variables
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
:root {{
    --text-color: {PARCHMENT} !important;
    --text-color-light: {PARCHMENT} !important;
    --text-color-full: {PARCHMENT} !important;
    --background-color: {INK_THRONE} !important;
    --secondary-background-color: {ROYAL_PURPLE} !important;
    --secondary-background-color-50: {ROYAL_PURPLE} !important;
    --font: 'Spectral', serif !important;
    --font-code: 'IBM Plex Mono', monospace !important;
}}

/* ── Page ──────────────────────────────────────────────── */
.stApp {{
    background-color: {INK_THRONE};
    color: {PARCHMENT};
    font-family: 'Spectral', serif;
}}
header[data-testid="stHeader"] {{
    background-color: {INK_THRONE};
}}
header[data-testid="stHeader"] * {{
    color: {PARCHMENT};
}}

/* ── Typography roles ──────────────────────────────────── */
h1, [data-testid="stMarkdownContainer"] h1 {{
    font-family: 'Cormorant Garamond', serif;
    color: {REGAL_GOLD} !important;
    font-weight: 700;
}}
h2, h3, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {{
    font-family: 'Cormorant Garamond', serif;
    color: {PARCHMENT} !important;
    font-weight: 600;
}}

/* ── BRUTE-FORCE TEXT COLOR DEFAULT ──────────────────────
   Force parchment on every text-bearing Streamlit widget
   container. Specific overrides follow below.               */
.stApp .stMarkdown,
.stApp .stTextInput,
.stApp .stSelectbox,
.stApp .stMultiSelect,
.stApp .stSlider,
.stApp .stNumberInput,
.stApp .stRadio,
.stApp .stCheckbox,
.stApp .stTextArea,
.stApp .stButton,
.stApp .stDownloadButton,
.stApp .stProgress,
.stApp .stStatus,
.stApp .stAlert,
.stApp .stWarning,
.stApp .stError,
.stApp .stInfo,
.stApp .stMetric,
.stApp .stDataFrame,
.stApp .stTabs,
.stApp .stSpinner,
.stApp .stCaption,
.stApp p,
.stApp span,
.stApp label,
.stApp li {{
    color: {PARCHMENT} !important;
}}

/* ── Metric cards ──────────────────────────────────────── */
div[data-testid="stMetric"] {{
    background: {ROYAL_PURPLE};
    border: 1px solid {REGAL_GOLD}44;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    color: {PARCHMENT} !important;
}}
div[data-testid="stMetric"] label {{
    font-family: 'IBM Plex Mono', monospace;
    color: {PARCHMENT}aa !important;
    font-size: 0.8rem;
}}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
    color: {PARCHMENT} !important;
    font-family: 'Cormorant Garamond', serif;
    font-weight: 700;
}}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] > div {{
    color: {PARCHMENT} !important;
}}

/* ── Tab styling ───────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 0;
    background: transparent;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'Cormorant Garamond', serif;
    font-weight: 600;
    font-size: 1.05rem;
    color: {PARCHMENT}99 !important;
    background: transparent;
    border: none;
    padding: 0.6rem 1.5rem;
}}
.stTabs [aria-selected="true"] {{
    color: {REGAL_GOLD} !important;
    border-bottom: 2px solid {REGAL_GOLD};
}}
.stTabs [data-baseweb="tab-highlight"] {{
    display: none;
}}
.stTabs [data-baseweb="tab-border"] {{
    display: none;
}}
.stTabs [data-baseweb="tab-panel"] {{
    color: {PARCHMENT} !important;
}}

/* ── Buttons ───────────────────────────────────────────── */
.stButton > button,
.stDownloadButton > button {{
    font-family: 'Cormorant Garamond', serif;
    font-weight: 600;
    border-radius: 6px;
    transition: background 0.2s;
}}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {{
    background: {REGAL_GOLD};
    color: {INK_THRONE};
    border: none;
}}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {{
    background: {REGAL_GOLD}cc;
}}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {{
    background: {ROYAL_PURPLE};
    color: {PARCHMENT} !important;
    border: 1px solid {REGAL_GOLD}55;
}}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {{
    background: {REGAL_GOLD}33;
    border-color: {REGAL_GOLD};
    color: {REGAL_GOLD} !important;
}}

/* ── Progress bar ──────────────────────────────────────── */
.stProgress > div > div > div {{
    background-color: {ROYAL_PURPLE};
}}
.stProgress [data-baseweb="progress"] {{
    background-color: {ROYAL_PURPLE};
}}
.stProgress [data-baseweb="progress"] > div {{
    background-color: {REGAL_GOLD};
}}
.stProgress label {{
    color: {PARCHMENT} !important;
}}
.stProgress [data-testid="stMarkdownContainer"] {{
    color: {PARCHMENT} !important;
}}

/* ── Status / Spinner ──────────────────────────────────── */
[data-testid="stStatus"] {{
    background: {ROYAL_PURPLE};
    border: 1px solid {REGAL_GOLD}33;
    border-radius: 8px;
    color: {PARCHMENT} !important;
}}
[data-testid="stStatus"] summary,
[data-testid="stStatus"] summary span,
[data-testid="stStatus"] summary p {{
    color: {PARCHMENT} !important;
}}
[data-testid="stStatus"] pre,
[data-testid="stStatus"] code {{
    color: {PARCHMENT} !important;
}}
[data-testid="stStatus"] div {{
    color: {PARCHMENT} !important;
}}
[data-baseweb="spinner"] > div {{
    border-color: {REGAL_GOLD} transparent transparent transparent !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   1. TEXT INPUT — the key broken widget
   BaseWeb renders:  div[data-baseweb="input"] > div > input
   The INPUT element carries typed text (::placeholder is separate)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stTextInput label,
.stNumberInput label {{
    color: {PARCHMENT}cc !important;
    font-family: 'Spectral', serif;
}}
/* Outer wrapper — dark background, gold border */
div[data-baseweb="input"] {{
    background-color: {ROYAL_PURPLE} !important;
    border-color: {REGAL_GOLD}55 !important;
    border-radius: 6px;
    color: {PARCHMENT} !important;
}}
/* Inner wrapper */
div[data-baseweb="input"] > div {{
    background-color: {ROYAL_PURPLE} !important;
    color: {PARCHMENT} !important;
}}
/* THE INPUT — typed value text */
div[data-baseweb="input"] input,
div[data-baseweb="input"] input[type="text"],
div[data-baseweb="input"] input[type="number"],
div[data-baseweb="input"] input[type="password"],
div[data-baseweb="input"] input:where(:not([type])) {{
    color: {PARCHMENT} !important;
    background-color: transparent !important;
    -webkit-text-fill-color: {PARCHMENT} !important;
    caret-color: {REGAL_GOLD} !important;
}}
/* Placeholder text */
div[data-baseweb="input"] input::placeholder {{
    color: {PARCHMENT}66 !important;
    -webkit-text-fill-color: {PARCHMENT}66 !important;
    opacity: 1 !important;
}}
/* Focus ring */
div[data-baseweb="input"]:focus-within,
div[data-baseweb="input"]:focus {{
    border-color: {REGAL_GOLD} !important;
    box-shadow: 0 0 0 1px {REGAL_GOLD}44 !important;
}}
/* Clear button inside input */
div[data-baseweb="input"] button {{
    color: {PARCHMENT}66 !important;
}}
div[data-baseweb="input"] button:hover {{
    color: {REGAL_GOLD} !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   2. SELECTBOX — closed state + open dropdown
   BaseWeb renders:  div[data-baseweb="select"] > div (trigger button)
     Inside trigger:  div > span (selected value text) or placeholder
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stSelectbox label {{
    color: {PARCHMENT}cc !important;
    font-family: 'Spectral', serif;
}}
/* Closed trigger button */
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div[role="combobox"],
div[data-baseweb="select"] button {{
    background-color: {ROYAL_PURPLE} !important;
    border-color: {REGAL_GOLD}55 !important;
    border-radius: 6px;
    color: {PARCHMENT} !important;
}}
/* The SELECTED VALUE text inside the trigger */
div[data-baseweb="select"] span,
div[data-baseweb="select"] div[role="combobox"] span,
div[data-baseweb="select"] [data-baseweb="select-label"] {{
    color: {PARCHMENT} !important;
    -webkit-text-fill-color: {PARCHMENT} !important;
}}
/* Placeholder text in selectbox */
div[data-baseweb="select"] span[style*="color"],
div[data-baseweb="select"] div[role="combobox"] span:first-child {{
    color: {PARCHMENT}66 !important;
}}
/* Chevron icon */
div[data-baseweb="select"] svg {{
    fill: {PARCHMENT} !important;
    color: {PARCHMENT} !important;
}}
/* Focus ring */
div[data-baseweb="select"]:focus-within,
div[data-baseweb="select"]:focus {{
    border-color: {REGAL_GOLD} !important;
    box-shadow: 0 0 0 1px {REGAL_GOLD}44 !important;
}}

/* ── SELECTBOX DROPDOWN POPOVER ─────────────────────────
   This is the white box that appears when opened.
   BaseWeb renders it outside the select wrapper:
     div[data-baseweb="popover"]
       ul[role="listbox"]
         li[role="option"]
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
div[data-baseweb="popover"] {{
    background-color: {ROYAL_PURPLE} !important;
    border: 1px solid {REGAL_GOLD}55 !important;
    border-radius: 6px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5) !important;
}}
div[data-baseweb="popover"] ul[role="listbox"] {{
    background-color: {ROYAL_PURPLE} !important;
    border: none;
}}
div[data-baseweb="popover"] ul[role="listbox"] li {{
    color: {PARCHMENT} !important;
    font-family: 'Spectral', serif;
    padding: 0.5rem 0.75rem;
}}
div[data-baseweb="popover"] ul[role="listbox"] li[aria-selected="true"],
div[data-baseweb="popover"] ul[role="listbox"] li[data-focus="true"] {{
    background-color: {REGAL_GOLD}44 !important;
    color: {REGAL_GOLD} !important;
}}
div[data-baseweb="popover"] ul[role="listbox"] li:hover {{
    background-color: {REGAL_GOLD}33 !important;
    color: {REGAL_GOLD} !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   3. SLIDER — track, thumb, and VALUE LABEL
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stSlider label {{
    color: {PARCHMENT}cc !important;
    font-family: 'Spectral', serif;
}}
.stSlider [data-baseweb="slider"] {{
    color: {PARCHMENT} !important;
}}
.stSlider [data-baseweb="slider"] div {{
    color: {PARCHMENT} !important;
}}
/* Slider value tooltip / label */
.stSlider [data-baseweb="thumb"] ~ div,
.stSlider [data-baseweb="track"] + div {{
    color: {PARCHMENT} !important;
}}
/* Thumb */
.stSlider [data-baseweb="thumb"] {{
    background: {REGAL_GOLD} !important;
    border-color: {REGAL_GOLD} !important;
}}
/* Tick marks */
.stSlider [data-baseweb="tick"] {{
    background: {PARCHMENT}44 !important;
}}
.stSlider [data-baseweb="tick-bar"] {{
    background: {REGAL_GOLD} !important;
}}
/* Slider rail */
.stSlider [data-baseweb="track"] {{
    background: {ROYAL_PURPLE} !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   4. RADIO BUTTONS
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stRadio > div,
.stRadio label,
.stRadio span {{
    color: {PARCHMENT} !important;
    font-family: 'Spectral', serif;
}}
.stRadio > div > label {{
    color: {PARCHMENT}cc !important;
}}
.stRadio [data-baseweb="radio"] span {{
    color: {PARCHMENT} !important;
}}
.stRadio [data-baseweb="radio"] {{
    color: {PARCHMENT} !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   5. DATAFRAME / TABLE
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stDataFrame {{
    border: 1px solid {REGAL_GOLD}33;
    border-radius: 6px;
}}
[data-testid="stDataFrame"] {{
    background: {INK_THRONE} !important;
    color: {PARCHMENT} !important;
}}
[data-testid="stDataFrame"] div[role="grid"] {{
    background: {INK_THRONE} !important;
}}
[data-testid="stDataFrame"] div[role="gridcell"],
[data-testid="stDataFrame"] div[role="columnheader"] {{
    background: {INK_THRONE} !important;
    color: {PARCHMENT} !important;
    border-color: {PARCHMENT}11;
}}
[data-testid="stDataFrame"] div[role="gridcell"]:focus {{
    outline-color: {REGAL_GOLD};
}}
[data-testid="stDataFrame"] div[data-baseweb="table"] {{
    background: {INK_THRONE} !important;
}}
[data-testid="stDataFrame"] div[data-baseweb="table-cell"] {{
    background: {INK_THRONE} !important;
    color: {PARCHMENT} !important;
}}
[data-testid="stDataFrame"] div[data-baseweb="table-header"] {{
    background: {ROYAL_PURPLE} !important;
    color: {REGAL_GOLD} !important;
}}
/* Styled dataframe (pandas .style) — white text override */
[data-testid="stDataFrame"] [style*="color: white"] {{
    color: {PARCHMENT} !important;
}}
[data-testid="stDataFrame"] [style*="background-color"] {{
    color: white !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   6. ALERTS — ensure content text is parchment
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stAlert, [data-testid="stAlert"] {{
    border-radius: 6px;
    color: {PARCHMENT} !important;
}}
.stAlert p, .stAlert div, .stAlert span,
[data-testid="stAlert"] p, [data-testid="stAlert"] div, [data-testid="stAlert"] span {{
    color: {PARCHMENT} !important;
}}
.stWarning {{
    border-color: {REGAL_GOLD}66;
    background-color: {REGAL_GOLD}11 !important;
}}
.stWarning p, .stWarning div, .stWarning span {{
    color: {PARCHMENT} !important;
}}
.stError {{
    border-color: {CRIMSON_SEAL}66;
    background-color: {CRIMSON_SEAL}11 !important;
}}
.stError p, .stError div, .stError span {{
    color: {PARCHMENT} !important;
}}
.stInfo {{
    border-color: {PARCHMENT}44;
    background-color: {PARCHMENT}08 !important;
}}
.stInfo p, .stInfo div, .stInfo span {{
    color: {PARCHMENT} !important;
}}

/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   7. CAPTION / HELPERS
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
.stCaption, small, .stMarkdown small {{
    color: {PARCHMENT}aa !important;
}}
[data-testid="stCaptionContainer"] {{
    color: {PARCHMENT}aa !important;
}}

/* ── Parchment card helper (applied via inline style) ──── */
.sovereign-card {{
    background: {ROYAL_PURPLE};
    border: 1px solid {REGAL_GOLD}55;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}}
.sovereign-card-gold {{
    background: {ROYAL_PURPLE};
    border: 2px solid {REGAL_GOLD};
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}}
.sovereign-card-crimson {{
    background: {ROYAL_PURPLE};
    border: 2px solid {CRIMSON_SEAL};
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}}

/* ── Verdict text ──────────────────────────────────────── */
.verdict-text {{
    font-family: 'Cormorant Garamond', serif;
    font-weight: 700;
    font-size: 1.6rem;
}}
.verdict-sae {{ color: {CRIMSON_SEAL}; }}
.verdict-safe {{ color: {VERDIGRIS}; }}

/* ── Seal animation ────────────────────────────────────── */
@keyframes stamp {{
    0%   {{ transform: scale(1.8); opacity: 0; }}
    60%  {{ transform: scale(0.95); opacity: 1; }}
    100% {{ transform: scale(1); opacity: 1; }}
}}
.seal-stamp {{ animation: stamp 0.35s ease-out; }}

@keyframes crack {{
    0%   {{ transform: translateX(0); }}
    100% {{ transform: translateX(6px); }}
}}
.seal-crack {{ animation: crack 0.3s ease-out; }}

@media (prefers-reduced-motion: reduce) {{
    .seal-stamp, .seal-crack {{ animation: none; }}
}}

/* ── Chain links ───────────────────────────────────────── */
.chain-link {{
    display: inline-block;
    width: 14px; height: 14px;
    border-radius: 50%;
    border: 2px solid {REGAL_GOLD};
    background: transparent;
    margin: 0 2px;
    vertical-align: middle;
    cursor: pointer;
    transition: background 0.15s;
}}
.chain-link:hover {{ background: {REGAL_GOLD}44; }}
.chain-link-ok {{ border-color: {REGAL_GOLD}; }}
.chain-link-broken {{ border-color: {CRIMSON_SEAL}; background: {CRIMSON_SEAL}66; }}
.chain-connector {{
    display: inline-block;
    width: 12px; height: 2px;
    background: {REGAL_GOLD};
    vertical-align: middle;
    margin: 0 1px;
}}
.chain-connector-broken {{
    background: {CRIMSON_SEAL};
    border-top: 1px dashed {CRIMSON_SEAL};
    height: 0;
}}

/* ── Census bars ───────────────────────────────────────── */
.census-bar {{
    border-radius: 4px;
    height: 22px;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    padding-left: 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: {INK_THRONE};
    font-weight: 500;
}}

/* ── Cold-start banner ─────────────────────────────────── */
.cold-start-banner {{
    background: {ROYAL_PURPLE};
    border: 1px solid {REGAL_GOLD}44;
    border-radius: 6px;
    padding: 0.4rem 1rem;
    font-family: 'Spectral', serif;
    font-style: italic;
    font-size: 0.85rem;
    color: {PARCHMENT}aa;
    text-align: center;
    margin-bottom: 0.5rem;
}}

/* ── Empty state ───────────────────────────────────────── */
.empty-state {{
    font-family: 'Spectral', serif;
    font-style: italic;
    color: {PARCHMENT}77;
    text-align: center;
    padding: 2rem;
    font-size: 1.05rem;
}}
</style>
"""


def inject_theme():
    """Call once at the top of app.py before any other st.element."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


# ── Census Sankey ────────────────────────────────────────────────
def census_sankey(n_train: int, n_val: int, n_test: int,
                  pos_rate_train: float = 0.0, pos_rate_val: float = 0.0,
                  pos_rate_test: float = 0.0):
    """Plotly Sankey: Raw Cases → Train / Validation / Test."""
    import plotly.graph_objects as go

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            label=[
                "Raw Cases",
                f"Train (n={n_train})",
                f"Validation (n={n_val})",
                f"Test (n={n_test})",
            ],
            color=[REGAL_GOLD, VERDIGRIS, REGAL_GOLD, CRIMSON_SEAL],
            pad=24,
            thickness=18,
        ),
        link=dict(
            source=[0, 0, 0],
            target=[1, 2, 3],
            value=[n_train, n_val, n_test],
            color=[
                f"rgba(79,122,114,0.35)",
                f"rgba(212,175,55,0.35)",
                f"rgba(140,31,59,0.35)",
            ],
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color=PARCHMENT, size=12),
        margin=dict(l=10, r=10, t=10, b=10),
        height=220,
    )
    return fig


# ── Crown Gauge SVG ──────────────────────────────────────────────
def crown_gauge_svg(probability: float) -> str:
    """Inline SVG: a crown whose jewels light up with probability."""
    n_jewels = 7
    thresholds = [i / n_jewels for i in range(1, n_jewels + 1)]

    if probability < 0.20:
        jewel_color = VERDIGRIS
    elif probability < 0.50:
        jewel_color = REGAL_GOLD
    elif probability < 0.80:
        jewel_color = "#CC6600"
    else:
        jewel_color = CRIMSON_SEAL

    lit_count = sum(1 for t in thresholds if probability >= t - 1e-9)

    crown_width = 300
    crown_height = 130
    band_y = 95
    band_height = 14
    jewel_radius = 8
    base_x = 50
    spacing = (crown_width - 100) / (n_jewels - 1) if n_jewels > 1 else 0

    jewels_svg = ""
    for i in range(n_jewels):
        cx = base_x + i * spacing
        fill = jewel_color if i < lit_count else ROYAL_PURPLE
        stroke = jewel_color if i < lit_count else f"{PARCHMENT}44"
        jewels_svg += (
            f'<circle cx="{cx}" cy="{band_y - 2}" r="{jewel_radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )

    points = "50,40  80,20  120,5  150,0  180,5  220,20  250,40  260,80  240,90  60,90  40,80"

    pulse = ""
    if probability >= 0.80:
        pulse = (
            '<animate attributeName="opacity" values="0.7;1;0.7" dur="1.5s" '
            'repeatCount="indefinite"/>'
        )

    pct_label = f"{probability:.0%}"

    svg = f"""
    <svg viewBox="0 0 {crown_width} {crown_height + 25}" xmlns="http://www.w3.org/2000/svg"
         style="max-width:320px; display:block; margin:0 auto;">
      <!-- Crown body -->
      <polygon points="{points}" fill="{ROYAL_PURPLE}" stroke="{REGAL_GOLD}" stroke-width="2"
               stroke-linejoin="round">
        {pulse}
      </polygon>
      <!-- Band -->
      <rect x="45" y="{band_y - band_height // 2}" width="{crown_width - 90}"
            height="{band_height}" rx="3" fill="{REGAL_GOLD}33" stroke="{REGAL_GOLD}"
            stroke-width="1"/>
      <!-- Jewels -->
      {jewels_svg}
      <!-- Percentage label -->
      <text x="{crown_width // 2}" y="{crown_height + 2}" text-anchor="middle"
            fill="{PARCHMENT}" font-family="IBM Plex Mono, monospace" font-size="18"
            font-weight="500">{pct_label}</text>
    </svg>
    """
    return svg


# ── Wax Seal SVG ─────────────────────────────────────────────────
_SEAL_COUNTER = 0


def wax_seal_svg(verified: bool, animating: bool = False) -> str:
    """Inline SVG: intact gold seal or cracked crimson seal."""
    global _SEAL_COUNTER
    _SEAL_COUNTER += 1
    uid = _SEAL_COUNTER

    seal_color = REGAL_GOLD if verified else CRIMSON_SEAL
    inner_color = f"{REGAL_GOLD}88" if verified else f"{CRIMSON_SEAL}88"
    stamp_cls = "seal-stamp" if animating else ""

    if verified:
        svg = f"""
        <div style="text-align:center; margin:0.5rem 0;">
          <svg viewBox="0 0 84 84" xmlns="http://www.w3.org/2000/svg"
               style="max-width:100px; display:inline-block;" class="{stamp_cls}">
            <circle cx="42" cy="42" r="40" fill="{seal_color}" stroke="{INK_THRONE}" stroke-width="2"/>
            <circle cx="42" cy="42" r="32" fill="none" stroke="{inner_color}" stroke-width="1.5"/>
            <path d="M42,35 L48,48 L65,48 L51,57 L56,70 L42,61 L28,70 L33,57 L19,48 L36,48 Z"
                  fill="{INK_THRONE}" opacity="0.3"/>
            <text x="42" y="42" text-anchor="middle" dominant-baseline="central"
                  fill="{INK_THRONE}" font-family="IBM Plex Mono, monospace" font-size="6"
                  font-weight="500" letter-spacing="0.5">VERIFIED</text>
          </svg>
        </div>
        """
    else:
        svg = f"""
        <div style="text-align:center; margin:0.5rem 0;">
          <svg viewBox="-8 -2 100 88" xmlns="http://www.w3.org/2000/svg"
               style="max-width:130px; display:inline-block;">
            <!-- Layer 1: Background circles (drawn first, behind text) -->
            <g transform="translate(-6, 0)">
              <circle cx="42" cy="42" r="40" fill="{seal_color}" stroke="{INK_THRONE}" stroke-width="2"/>
              <circle cx="42" cy="42" r="32" fill="none" stroke="{inner_color}" stroke-width="1.5"/>
            </g>
            <g transform="translate(6, 0)">
              <circle cx="42" cy="42" r="40" fill="{seal_color}" stroke="{INK_THRONE}" stroke-width="2"/>
              <circle cx="42" cy="42" r="32" fill="none" stroke="{inner_color}" stroke-width="1.5"/>
            </g>
            <!-- Layer 2: Text (drawn on top, split by clipPaths) -->
            <clipPath id="seal-left-{uid}"><rect x="-8" y="-2" width="50" height="88"/></clipPath>
            <clipPath id="seal-right-{uid}"><rect x="42" y="-2" width="58" height="88"/></clipPath>
            <text x="42" y="42" text-anchor="middle" dominant-baseline="central"
                  fill="{PARCHMENT}" font-family="IBM Plex Mono, monospace" font-size="6"
                  font-weight="500" letter-spacing="0.5"
                  clip-path="url(#seal-left-{uid})">BROKEN</text>
            <text x="42" y="42" text-anchor="middle" dominant-baseline="central"
                  fill="{PARCHMENT}" font-family="IBM Plex Mono, monospace" font-size="6"
                  font-weight="500" letter-spacing="0.5"
                  clip-path="url(#seal-right-{uid})">BROKEN</text>
          </svg>
        </div>
        """
    return svg


# ── Chain SVG ────────────────────────────────────────────────────
def chain_svg_html(entries: list[dict], broken_at: int | None = None) -> str:
    """Render log entries as a horizontal chain of linked circles.

    Each entry becomes a gold circle; entries after *broken_at* turn crimson
    with a gapped connector. Returns an SVG wrapped in HTML for st.markdown.
    """
    if not entries:
        return '<div class="empty-state">No entries in the chronicle.</div>'

    n = len(entries)
    r = 10
    link_w = r * 2 + 4
    conn_w = 10
    total_w = n * link_w + max(n - 1, 0) * conn_w
    row_w = 900
    n_rows = max(1, (total_w + row_w - 1) // row_w)
    per_row = max(1, n // n_rows) if n_rows > 1 else n

    rows_html = ""
    row_idx = 0
    for start in range(0, n, per_row):
        chunk = entries[start:start + per_row]
        cx = r + 2
        cy = r + 2
        circles = ""
        connectors = ""
        for j, entry in enumerate(chunk):
            idx = start + j
            is_broken = broken_at is not None and idx >= broken_at
            fill = f"{CRIMSON_SEAL}66" if is_broken else "none"
            stroke = CRIMSON_SEAL if is_broken else REGAL_GOLD
            text_color = CRIMSON_SEAL if is_broken else PARCHMENT

            step = entry.get("step", "?")
            status = entry.get("status", "?")
            title = f"#{idx + 1}: {step} ({status})"

            circles += (
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="1.5"/>'
                f'<text x="{cx}" y="{cy + 1}" text-anchor="middle" dominant-baseline="central" '
                f'fill="{text_color}" font-family="IBM Plex Mono, monospace" font-size="7" '
                f'font-weight="500">{idx + 1}</text>'
                f'<title>{title}</title>'
            )

            if j < len(chunk) - 1:
                next_cx = cx + link_w + conn_w
                if is_broken and (start + j + 1) >= (broken_at or n):
                    conn_color = CRIMSON_SEAL
                    dash = ' stroke-dasharray="3,2"'
                else:
                    conn_color = REGAL_GOLD if not is_broken else CRIMSON_SEAL
                    dash = ""
                connectors += (
                    f'<line x1="{cx + r + 1}" y1="{cy}" x2="{next_cx - r - 1}" y2="{cy}" '
                    f'stroke="{conn_color}" stroke-width="1.5"{dash}/>'
                )
                cx = next_cx

        row_total_w = cx + r + 2
        rows_html += (
            f'<svg width="{row_total_w}" height="{cy + r + 2}" '
            f'xmlns="http://www.w3.org/2000/svg" '
            f'style="display:block; margin:0 auto 4px auto;">'
            f'{connectors}{circles}</svg>'
        )
        row_idx += 1

    return f'<div style="margin:0.5rem 0;">{rows_html}</div>'


# ── Census pre-flight bars ───────────────────────────────────────
def census_bars_html(n_train: int, n_val: int, n_test: int) -> str:
    """Three horizontal bars showing expected split proportions."""
    total = n_train + n_val + n_test
    if total == 0:
        return '<div class="empty-state">No case has yet been heard.</div>'

    bars = [
        (VERDIGRIS, "Train", n_train),
        (REGAL_GOLD, "Validation", n_val),
        (CRIMSON_SEAL, "Test", n_test),
    ]
    parts = []
    for color, label, count in bars:
        pct = count / total * 100
        parts.append(
            f'<div class="census-bar" style="width:{max(pct, 8):.0f}%; background:{color};">'
            f'{label}: {count:,} ({pct:.0f}%)</div>'
        )
    return "".join(parts)


# ── Privy Council line chart ─────────────────────────────────────
def privy_council_chart(sweep_results: list[dict], best_rf: float):
    """Plotly line chart: F1 vs RF weight, gold marker at winner."""
    import plotly.graph_objects as go

    rf_weights = [r["rf_weight"] for r in sweep_results]
    f1_scores = [r["f1"] for r in sweep_results]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rf_weights, y=f1_scores,
        mode="lines",
        name="F1",
        line=dict(color=PARCHMENT, width=2),
    ))
    # Gold crown marker at the best
    best_f1 = next((r["f1"] for r in sweep_results if abs(r["rf_weight"] - best_rf) < 1e-6), None)
    if best_f1 is not None:
        fig.add_trace(go.Scatter(
            x=[best_rf], y=[best_f1],
            mode="markers",
            name="Winner",
            marker=dict(color=REGAL_GOLD, size=14, symbol="star",
                        line=dict(color=INK_THRONE, width=1.5)),
        ))

    fig.update_layout(
        xaxis_title="RF Weight",
        yaxis_title="F1 Score",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color=PARCHMENT, size=11),
        margin=dict(l=40, r=20, t=10, b=40),
        xaxis=dict(gridcolor=PARCHMENT_GRID, zerolinecolor=PARCHMENT_GRID),
        yaxis=dict(gridcolor=PARCHMENT_GRID, zerolinecolor=PARCHMENT_GRID),
        height=280,
        showlegend=False,
    )
    return fig
