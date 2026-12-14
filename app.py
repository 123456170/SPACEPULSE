# ============================================================
# SPACEPULSE — Privacy-first Workspace Utilization Simulator
# Single-file Streamlit app. Synthetic data only. No faces,
# no identities, no API keys. Savings are SIMULATED estimates.
# Run:  streamlit run app.py
# ============================================================
import json
import math
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import simpy
import cv2
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SpacePulse · Workspace Utilization Simulator",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# Palette & constants
# ------------------------------------------------------------
INK = "#070d16"; SURF = "#0c1626"; SURF2 = "#101f33"; LINE = "#1c3350"
TXT = "#e8f1f8"; MUT = "#8fa6bd"
CYAN = "#22d3ee"; TEAL = "#0e7490"; LIME = "#a3e635"; AMBER = "#fbbf24"
MAGENTA = "#f472b6"; RED = "#f87171"; GREEN = "#34d399"; BLUE = "#60a5fa"

CAT_COLOR = {"desks": CYAN, "meeting": LIME, "focus": MAGENTA, "booth": BLUE, "amenity": AMBER}
CAT_LABEL = {"desks": "Desk neighborhoods", "meeting": "Meeting rooms",
             "focus": "Focus pods", "booth": "Phone booths", "amenity": "Social & break"}
HEAT_STOPS = [(0.0, "#0a1a2f"), (0.22, "#0e7490"), (0.45, "#22d3ee"),
              (0.65, "#a3e635"), (0.82, "#fbbf24"), (1.0, "#f87171")]

BINS = 24  # 07:00 → 19:00, 30-min bins
BIN_LABELS = [f"{7 + b // 2:02d}:{'30' if b % 2 else '00'}" for b in range(BINS)]
HOURS = np.array([7 + b * 0.5 + 0.25 for b in range(BINS)])
DOW_MULT = [0.82, 1.08, 1.12, 1.04, 0.62]
ANCHOR_MULT = [0.55, 1.25, 1.28, 1.22, 0.50]
DOW_NAME = ["Mon", "Tue", "Wed", "Thu", "Fri"]

BASE = "Status quo — assigned desks"
STRATEGIES = [BASE, "Hot-desk pool", "Smart right-sizing", "Hybrid neighborhoods"]
STRAT_DESC = {
    BASE: "Everyone owns a desk. Rooms are booked ad-hoc; ghost bookings hold empty rooms. No setbacks.",
    "Hot-desk pool": "Desks shrink to a shared pool sized by the desk-ratio slider. First come, first served — watch overflow.",
    "Smart right-sizing": "Shared pool + meetings matched to the smallest fitting room, ghost bookings auto-released, low-use rooms converted to focus pods, HVAC setback on quiet zones.",
    "Hybrid neighborhoods": "Team anchor days (Tue–Thu) concentrate attendance. Shared pool + no-show release + setbacks. Cheaper on average, peakier on anchors.",
}
HISTORY_SEED = 7

DEFAULTS = dict(floor="Level 7 · Product & Engineering", strategy="Smart right-sizing",
                headcount=180, hybrid=62, ratio=0.70, intensity=1.1, noshow=18,
                convert=2, release=True, setback=True, price=0.28, rent=28,
                seed=42, days=3, live_on=True)

ss = st.session_state
for k, v in DEFAULTS.items():
    if k not in ss:
        ss[k] = v
for k, v in dict(tick=0, paused=False, scrub=0).items():
    if k not in ss:
        ss[k] = v


def _randomize():
    r = np.random.default_rng()
    ss.seed = int(r.integers(1, 9999))
    ss.headcount = int(r.choice([120, 150, 180, 220, 260]))
    ss.hybrid = int(r.integers(40, 85))
    ss.ratio = float(np.round(r.uniform(0.5, 0.9), 2))
    ss.intensity = float(np.round(r.uniform(0.7, 1.8), 1))
    ss.noshow = int(r.integers(5, 30))
    ss.convert = int(r.integers(0, 4))
    ss.strategy = str(r.choice(STRATEGIES[1:]))
    ss.tick = 0; ss.scrub = 0; ss.paused = False
    st.toast("🎲 Scenario randomized — simulation re-ran with a new seed")


def _reset():
    for k, v in DEFAULTS.items():
        ss[k] = v
    ss.tick = 0; ss.scrub = 0; ss.paused = False
    st.toast("↺ Controls restored to the reference scenario")


def _scrub_cb():
    ss.tick = int(ss.scrub)
    ss.paused = True


def _pause_cb():
    ss.paused = not ss.paused


def _restart_cb():
    ss.tick = 0; ss.scrub = 0; ss.paused = False


# ------------------------------------------------------------
# CSS — the artifact's own visual language
# ------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html, body, .stApp { font-family:'Sora',system-ui,sans-serif; color:#e8f1f8; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(14,116,144,.28), transparent 60%),
    radial-gradient(800px 520px at 100% 12%, rgba(244,114,182,.10), transparent 60%),
    radial-gradient(1000px 700px at 50% 115%, rgba(163,230,53,.07), transparent 60%),
    linear-gradient(180deg,#081120 0%, #070d16 55%, #060b13 100%);
}
.stApp::before { content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.05;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.6'/%3E%3C/svg%3E"); }
[data-testid="stAppViewContainer"]{ position:relative; z-index:1; }
[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer { visibility:hidden; }
.block-container{ padding-top:1.2rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3{ color:#e8f1f8; font-family:'Sora'; }
p, li, label, span, div { color:inherit; }
[data-testid="stMarkdownContainer"] p { color:#c9d9e8; }
[data-testid="stCaptionContainer"], .stCaption { color:#8fa6bd !important; }
a { color:#22d3ee; text-decoration:none; }
.anchor{ scroll-margin-top:90px; }
html { scroll-behavior:smooth; }

/* scrollbars in our palette */
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-track{ background:#081120; }
::-webkit-scrollbar-thumb{ background:linear-gradient(180deg,#0e7490,#22d3ee); border-radius:8px; border:2px solid #081120; }
::-webkit-scrollbar-thumb:hover{ background:linear-gradient(180deg,#22d3ee,#a3e635); }
* { scrollbar-width:thin; scrollbar-color:#0e7490 #081120; }

/* sidebar */
[data-testid="stSidebar"]{ background:linear-gradient(180deg,#0a1424,#081020); border-right:1px solid #14304d; }
[data-testid="stSidebar"] * { color:#dbe7f3; }
[data-testid="stSidebar"] hr{ border-color:#16304c; }
.side-title{ font-family:'IBM Plex Mono'; font-size:.72rem; letter-spacing:.22em; color:#22d3ee; text-transform:uppercase; margin:.6rem 0 .2rem; }
.side-note{ font-size:.72rem; color:#7e95ac !important; line-height:1.45; }

/* widgets */
.stButton>button, .stDownloadButton>button{
  background:linear-gradient(135deg,#0e7490,#155e75); color:#e0f2fe; border:1px solid rgba(34,211,238,.45);
  border-radius:11px; font-family:'Sora'; font-weight:600; padding:.45rem .9rem; transition:all .18s ease; width:100%; }
.stButton>button:hover, .stDownloadButton>button:hover{
  border-color:#a3e635; color:#f4ffe0; transform:translateY(-1px); box-shadow:0 6px 22px rgba(34,211,238,.25); }
.stButton>button:active{ transform:scale(.98); }
div[data-baseweb="slider"] div[role="slider"]{ background:#22d3ee !important; border:2px solid #0b1220 !important; box-shadow:0 0 12px rgba(34,211,238,.7) !important; }
div[data-baseweb="slider"]>div>div{ background:rgba(34,211,238,.28) !important; }
div[data-baseweb="select"]>div{ background:#0e1a2b !important; border-color:#1e3a5f !important; color:#e6edf3 !important; }
div[data-baseweb="select"] span{ color:#e6edf3 !important; }
ul[data-baseweb="menu"]{ background:#0e1a2b !important; border:1px solid #1e3a5f !important; }
ul[data-baseweb="menu"] li{ color:#dbe7f3 !important; }
ul[data-baseweb="menu"] li:hover{ background:#123049 !important; }
div[data-baseweb="input"]{ background:#0e1a2b !important; border-color:#1e3a5f !important; }
div[data-baseweb="input"] input{ color:#e6edf3 !important; }
div[data-baseweb="input"] button svg{ fill:#8fa6bd; }
[data-testid="stToggle"] input:checked + div{ background:#0e7490 !important; }
[data-baseweb="checkbox"] [aria-checked="true"]{ background-color:#0e7490 !important; }
[data-testid="stToggle"] label p, [data-testid="stWidgetLabel"] p{ color:#c9d9e8 !important; }
details[data-testid="stExpander"]{ background:#0c1626; border:1px solid #1c3350; border-radius:14px; }
details[data-testid="stExpander"] summary p{ color:#9fb6cc !important; }
[data-testid="stAlert"]{ background:rgba(34,211,238,.07); border:1px solid rgba(34,211,238,.35); color:#cfe9f5; border-radius:12px; }
[data-testid="stToast"]{ background:#0e1a2b; border:1px solid #22d3ee66; color:#e8f1f8; }

/* header */
.hero{ display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  padding:1.1rem 1.3rem; border:1px solid #16304c; border-radius:18px;
  background:linear-gradient(120deg, rgba(14,116,144,.16), rgba(12,22,38,.85) 45%, rgba(244,114,182,.06)); }
.brand{ display:flex; align-items:center; gap:.9rem; }
.brand-name{ font-weight:800; font-size:1.55rem; letter-spacing:.04em;
  background:linear-gradient(90deg,#22d3ee,#a3e635); -webkit-background-clip:text; background-clip:text; color:transparent; }
.brand-sub{ font-size:.8rem; color:#8fa6bd; margin-top:.1rem; }
.chip{ display:inline-flex; align-items:center; gap:.35rem; font-family:'IBM Plex Mono'; font-size:.66rem; letter-spacing:.08em;
  padding:.28rem .6rem; border-radius:999px; border:1px solid #1e3a5f; background:#0d1a2c; color:#9fc3d8; margin:.12rem; white-space:nowrap; }
.chip.ok{ border-color:rgba(52,211,153,.5); color:#7ee7bd; }
.chip.warn{ border-color:rgba(251,191,36,.5); color:#fcd34d; }
.chip.hot{ border-color:rgba(244,114,182,.5); color:#f9a8d4; }
.navchips a{ margin-right:.15rem; }
.navchips a .chip:hover{ border-color:#22d3ee; color:#e0f2fe; }

/* KPI cards */
.kpi-grid{ display:grid; grid-template-columns:repeat(6,1fr); gap:.7rem; margin:.9rem 0 .4rem; }
.kpi-card{ background:linear-gradient(180deg,#0e1c30,#0b1526); border:1px solid #1a3050; border-top:3px solid var(--acc,#22d3ee);
  border-radius:14px; padding:.75rem .85rem .6rem; transition:transform .18s ease, box-shadow .18s ease; }
.kpi-card:hover{ transform:translateY(-3px); box-shadow:0 10px 28px rgba(3,10,20,.6), 0 0 0 1px var(--acc,#22d3ee); }
.kpi-label{ font-family:'IBM Plex Mono'; font-size:.62rem; letter-spacing:.16em; text-transform:uppercase; color:#8fa6bd; }
.kpi-value{ font-family:'IBM Plex Mono'; font-weight:600; font-size:1.5rem; color:#eef6fc; margin:.15rem 0 .05rem; }
.kpi-delta{ font-family:'IBM Plex Mono'; font-size:.68rem; }
.kpi-delta.up{ color:#34d399; } .kpi-delta.down{ color:#f87171; } .kpi-delta.flat{ color:#8fa6bd; }

/* sections & panels */
.section-head{ display:flex; align-items:center; gap:.7rem; margin:1.6rem 0 .7rem; }
.num-badge{ font-family:'IBM Plex Mono'; font-size:.7rem; color:#070d16; background:linear-gradient(135deg,#22d3ee,#a3e635);
  padding:.22rem .5rem; border-radius:8px; font-weight:600; }
.section-title{ font-size:1.12rem; font-weight:700; letter-spacing:.02em; }
.section-rule{ flex:1; height:1px; background:linear-gradient(90deg,#1c3350,transparent); }
.glass{ background:rgba(12,22,38,.78); border:1px solid #1a3050; border-radius:16px; padding:1rem 1.1rem; }
.rail-clock{ font-family:'IBM Plex Mono'; font-size:2.3rem; font-weight:600; color:#eef6fc; line-height:1;
  text-shadow:0 0 24px rgba(34,211,238,.45); }
.rail-day{ font-family:'IBM Plex Mono'; font-size:.68rem; color:#8fa6bd; letter-spacing:.14em; margin-top:.2rem; }
.stat-row{ margin:.55rem 0; }
.stat-top{ display:flex; justify-content:space-between; font-family:'IBM Plex Mono'; font-size:.7rem; color:#a9c2d8; }
.bar{ height:7px; border-radius:6px; background:#122238; overflow:hidden; margin-top:.25rem; }
.bar>i{ display:block; height:100%; border-radius:6px; background:linear-gradient(90deg,var(--c1,#0e7490),var(--c2,#22d3ee)); transition:width .5s ease; }
.ticker-item{ font-family:'IBM Plex Mono'; font-size:.68rem; padding:.4rem .5rem; border-left:2px solid var(--tc,#22d3ee);
  background:#0d1a2c; border-radius:0 8px 8px 0; margin:.32rem 0; color:#c9d9e8; }
.ticker-item b{ color:#eef6fc; font-weight:600; }
.caption-line{ font-size:.8rem; color:#9fb6cc; font-style:italic; margin-top:.4rem; }
.legend-dot{ display:inline-block; width:9px; height:9px; border-radius:3px; margin-right:.3rem; }
.legend-row{ font-family:'IBM Plex Mono'; font-size:.66rem; color:#8fa6bd; margin-top:.35rem; }
.legend-row span{ margin-right:.9rem; white-space:nowrap; }

/* tables */
.tbl{ width:100%; border-collapse:collapse; font-size:.78rem; }
.tbl th{ font-family:'IBM Plex Mono'; font-size:.62rem; letter-spacing:.14em; text-transform:uppercase; color:#7e95ac;
  text-align:left; padding:.45rem .5rem; border-bottom:1px solid #1c3350; }
.tbl td{ padding:.5rem .5rem; border-bottom:1px solid #12233a; color:#d7e5f2; }
.tbl tr:hover td{ background:#0e1e33; }
.mini-bar{ width:110px; height:6px; background:#122238; border-radius:5px; overflow:hidden; display:inline-block; vertical-align:middle; }
.mini-bar>i{ display:block; height:100%; background:linear-gradient(90deg,#0e7490,#22d3ee); }
.stamp{ display:inline-block; font-family:'IBM Plex Mono'; font-size:.62rem; letter-spacing:.2em; color:#fcd34d;
  border:1.5px dashed rgba(251,191,36,.65); padding:.3rem .7rem; border-radius:8px; transform:rotate(-2deg); }
.savings-grid{ display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin-top:.7rem; }
.sav-cell{ text-align:center; padding:.7rem .4rem; background:#0d1a2c; border:1px solid #1a3050; border-radius:12px; }
.sav-val{ font-family:'IBM Plex Mono'; font-size:1.35rem; font-weight:600; color:#a3e635; }
.sav-lab{ font-family:'IBM Plex Mono'; font-size:.6rem; letter-spacing:.14em; color:#8fa6bd; text-transform:uppercase; margin-top:.2rem; }
.feas-item{ display:flex; gap:.55rem; align-items:flex-start; font-size:.78rem; padding:.4rem 0; border-bottom:1px dashed #14273f; color:#c9d9e8; }
.feas-ico{ font-family:'IBM Plex Mono'; font-weight:600; }
.test-grid{ display:grid; grid-template-columns:repeat(4,1fr); gap:.7rem; }
.test-card{ background:#0d1a2c; border:1px solid #1a3050; border-radius:14px; padding:.85rem .95rem; }
.test-name{ font-family:'IBM Plex Mono'; font-size:.62rem; letter-spacing:.16em; text-transform:uppercase; color:#8fa6bd; }
.test-val{ font-family:'IBM Plex Mono'; font-size:1.25rem; color:#eef6fc; margin:.25rem 0 .15rem; }
.test-detail{ font-size:.7rem; color:#8fa6bd; line-height:1.45; }
.privacy-strip{ margin-top:.9rem; padding:.8rem 1rem; border:1px solid rgba(52,211,153,.35); border-radius:14px;
  background:rgba(52,211,153,.05); font-size:.78rem; color:#b9e8d4; }
.footer{ margin-top:2rem; padding-top:1rem; border-top:1px solid #14273f; font-size:.72rem; color:#7e95ac; }

@media (max-width:1100px){ .kpi-grid{ grid-template-columns:repeat(3,1fr); } .test-grid,.savings-grid{ grid-template-columns:repeat(2,1fr);} }
@media (max-width:800px){
  .kpi-grid{ grid-template-columns:repeat(2,1fr); }
  [data-testid="stHorizontalBlock"]{ flex-wrap:wrap; }
  [data-testid="column"]{ min-width:100% !important; flex:1 1 100% !important; }
  .rail-clock{ font-size:1.8rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------
# Floor models
# ------------------------------------------------------------
def _room(rid, name, cat, cap, x, y, w, h):
    return dict(id=rid, name=name, cat=cat, cap=cap, x=x, y=y, w=w, h=h,
                area=round(w * h * 1.1))

FLOORS = {
    "Level 7 · Product & Engineering": dict(short="L7", rooms=[
        _room("aur", "Aurora", "meeting", 12, 2, 2, 16, 14),
        _room("bor", "Borealis", "meeting", 8, 20, 2, 13, 14),
        _room("cir", "Cirrus", "meeting", 6, 35, 2, 11, 14),
        _room("dri", "Drift", "meeting", 4, 48, 2, 9, 14),
        _room("foc", "Focus Pods", "focus", 8, 59, 2, 12, 14),
        _room("pho", "Phone Booths", "booth", 4, 73, 2, 8, 14),
        _room("com", "Commons", "amenity", 20, 83, 2, 15, 26),
        _room("gal", "Galley", "amenity", 12, 86, 30, 12, 14),
        _room("kes", "Kestrel", "meeting", 10, 86, 46, 12, 14),
        _room("dna", "Neighborhood North", "desks", 100, 2, 34, 46, 26),
        _room("dnb", "Neighborhood South", "desks", 80, 50, 34, 34, 26),
        _room("lib", "Quiet Library", "focus", 6, 2, 18, 24, 12),
    ]),
    "Level 8 · Sales & Operations": dict(short="L8", rooms=[
        _room("brd", "Boardroom", "meeting", 16, 2, 2, 20, 14),
        _room("sum", "Summit", "meeting", 10, 24, 2, 14, 14),
        _room("cas", "Cascade", "meeting", 8, 40, 2, 12, 14),
        _room("rap", "Rapid", "meeting", 6, 54, 2, 10, 14),
        _room("hud", "Huddle", "meeting", 4, 66, 2, 8, 14),
        _room("sig", "Signal Booths", "booth", 4, 76, 2, 8, 14),
        _room("sky", "Sky Lounge", "amenity", 22, 86, 2, 12, 26),
        _room("esp", "Espresso Bar", "amenity", 12, 86, 30, 12, 14),
        _room("dwk", "Deep Work", "focus", 6, 86, 46, 12, 14),
        _room("fro", "Front Office", "desks", 90, 2, 34, 44, 26),
        _room("csu", "Client Success", "desks", 60, 48, 34, 36, 26),
        _room("pod", "Focus Nook", "focus", 4, 2, 18, 20, 12),
    ]),
}
FLOOR_KEYS = list(FLOORS.keys())


# ------------------------------------------------------------
# Synthetic history: anonymized occupancy + bookings
# ------------------------------------------------------------
def _cat_curve(cat, h):
    if cat == "desks":
        v = .78 * np.exp(-((h - 10.3) / 2.2) ** 2) + .72 * np.exp(-((h - 15.2) / 2.4) ** 2) \
            - .20 * np.exp(-((h - 12.4) / .7) ** 2) + .05
    elif cat == "meeting":
        v = .58 * np.exp(-((h - 10.2) / 1.1) ** 2) + .62 * np.exp(-((h - 14.4) / 1.4) ** 2) + .10
    elif cat == "focus":
        v = .42 + .28 * np.exp(-((h - 14.0) / 3.0) ** 2)
    elif cat == "booth":
        v = .28 + .32 * np.exp(-((h - 11.0) / 1.5) ** 2) + .22 * np.exp(-((h - 15.5) / 1.5) ** 2)
    else:
        v = .08 + .78 * np.exp(-((h - 12.5) / .8) ** 2)
    return float(np.clip(v, .02, .97))


@st.cache_data(show_spinner=False)
def gen_history(seed):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-11", periods=30)
    rows, bookings = [], []
    bid = 1000
    for fk in FLOOR_KEYS:
        ff = 1.0 if FLOORS[fk]["short"] == "L7" else 0.88
        for r in FLOORS[fk]["rooms"]:
            for d in dates:
                dow = d.weekday()
                day_noise = rng.normal(1.0, 0.07)
                for b in range(BINS):
                    f = _cat_curve(r["cat"], HOURS[b]) * DOW_MULT[dow] * ff * day_noise
                    f = float(np.clip(f * (1 + rng.normal(0, .08)), 0, 1))
                    occ = int(round(r["cap"] * f))
                    booked = 0
                    if r["cat"] in ("meeting", "focus", "booth"):
                        booked = int(f > .22)
                        if booked and rng.random() < .16:
                            occ = 0  # ghost booking: reserved, nobody came
                    rows.append((str(d.date()), dow, b, fk, r["id"], r["name"], r["cat"], r["cap"], occ, booked))
                if r["cat"] == "meeting":
                    n = rng.poisson(2.6 * DOW_MULT[dow])
                    for _ in range(n):
                        sb = int(rng.choice([4, 5, 6, 7, 12, 13, 14, 15, 16, 17],
                                            p=[.10, .14, .12, .08, .10, .14, .12, .08, .07, .05]))
                        du = int(rng.choice([1, 2, 3], p=[.45, .40, .15]))
                        size = int(rng.integers(2, r["cap"] + 1))
                        ns = rng.random() < .18
                        bookings.append(dict(id=f"BK-{bid}", date=str(d.date()), floor=fk, room=r["name"],
                                             category=r["cat"], start=BIN_LABELS[sb], bins=du, seats=size,
                                             status="No-show" if ns else "Attended"))
                        bid += 1
    obs = pd.DataFrame(rows, columns=["date", "dow", "bin", "floor", "room_id", "room", "cat", "cap", "occ", "booked"])
    return obs, pd.DataFrame(bookings)


@st.cache_data(show_spinner=False)
def room_util_table(floor_key):
    obs, _ = gen_history(HISTORY_SEED)
    o = obs[(obs.floor == floor_key) & (obs.bin >= 4) & (obs.bin <= 20)]
    g = o.groupby(["room_id", "room", "cat", "cap"], as_index=False).agg(
        util=("occ", "mean"), booked=("booked", "mean"))
    g["util"] = g["util"] / g["cap"]
    ghost = o[o.booked == 1].groupby("room_id").apply(lambda x: float((x.occ == 0).mean()), include_groups=False)
    g["ghost"] = g["room_id"].map(ghost).fillna(0.0)
    return g.sort_values("util")


# ------------------------------------------------------------
# Computer vision: anonymized blob-count occupancy estimation
# ------------------------------------------------------------
def _cv_frame(truth, rng, min_area):
    img = np.zeros((96, 160), np.uint8)
    for _ in range(truth):
        cx, cy = int(rng.integers(10, 150)), int(rng.integers(10, 86))
        ax, ay = int(rng.integers(5, 9)), int(rng.integers(7, 12))
        cv2.ellipse(img, (cx, cy), (ax, ay), int(rng.integers(0, 180)), 0, 360, 255, -1)
    sm = cv2.GaussianBlur(img, (3, 3), 0)
    _, th = cv2.threshold(sm, 90, 255, cv2.THRESH_BINARY)
    n, _, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    est = 0
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a >= min_area:
            est += max(1, int(round(a / 150)))
    return est, th


@st.cache_data(show_spinner=False)
def cv_validation(seed, min_area):
    rng = np.random.default_rng(seed + 500)
    truths, errs, exact = [], [], 0
    for _ in range(48):
        t = int(rng.integers(0, 15))
        e, _m = _cv_frame(t, rng, min_area)
        truths.append(t); errs.append(abs(e - t)); exact += int(e == t)
    mae = float(np.mean(errs))
    acc = 1.0 - float(np.sum(errs)) / max(1, float(np.sum(truths)))
    show_rng = np.random.default_rng(seed + 999)
    est, mask = _cv_frame(9, show_rng, min_area)
    blur = cv2.GaussianBlur(mask, (9, 9), 0)
    stops = np.array([s[0] for s in HEAT_STOPS]) * 255
    cols = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for _, h in HEAT_STOPS])
    lut = np.stack([np.interp(np.arange(256), stops, cols[:, c]) for c in range(3)], axis=1).astype(np.uint8)
    rgb = lut[blur]
    return dict(mae=mae, acc=acc, exact=exact / 48.0, frames=48, rgb=rgb, truth=9, est=est)


# ------------------------------------------------------------
# Demand forecasting: ridge on harmonics + weekday, backtested
# ------------------------------------------------------------
def _features(b, dow):
    x = [1.0, math.sin(2 * math.pi * b / BINS), math.cos(2 * math.pi * b / BINS),
         math.sin(4 * math.pi * b / BINS), math.cos(4 * math.pi * b / BINS)]
    x += [1.0 if dow == k else 0.0 for k in range(4)]
    return x


@st.cache_data(show_spinner=False)
def forecast_floor(floor_key):
    obs, _ = gen_history(HISTORY_SEED)
    o = obs[obs.floor == floor_key]
    dates = sorted(o.date.unique())
    train_d, test_d = dates[:24], dates[24:]
    out = {}
    for cat in ["meeting", "desks", "focus", "booth"]:
        oc = o[o.cat == cat]
        agg = oc.groupby(["date", "dow", "bin"], as_index=False).agg(occ=("occ", "sum"), cap=("cap", "sum"))
        agg["y"] = agg.occ / agg.cap
        tr, te = agg[agg.date.isin(train_d)], agg[agg.date.isin(test_d)]
        X = np.array([_features(r.bin, r.dow) for r in tr.itertuples()])
        y = tr.y.values
        w = np.linalg.solve(X.T @ X + 2.0 * np.eye(X.shape[1]), X.T @ y)
        Xt = np.array([_features(r.bin, r.dow) for r in te.itertuples()])
        pred = np.clip(Xt @ w, 0, 1)
        resid = pred - te.y.values
        mae_p = float(np.mean(np.abs(resid)) * te.cap.mean())
        mask = te.y.values > .05
        mape = float(np.mean(np.abs(resid[mask] / te.y.values[mask]))) if mask.any() else 0.0
        ss_res = float(np.sum(resid ** 2)); ss_tot = float(np.sum((te.y.values - te.y.values.mean()) ** 2))
        r2 = 1 - ss_res / max(ss_tot, 1e-9)
        band = 1.96 * float(np.std(resid))
        future_dates = pd.bdate_range(start="2026-12-14", periods=5)
        fut = {}
        for d in future_dates:
            fut[str(d.date())] = np.clip([float(np.dot(w, _features(b, d.weekday()))) for b in range(BINS)], 0, 1)
        hist_curve = tr.groupby("bin").y.mean().reindex(range(BINS)).values
        cat_cap = int(oc.groupby(["date", "bin"]).cap.sum().mean())
        out[cat] = dict(mae=mae_p, mape=mape, r2=r2, band=band, future=fut,
                        hist=hist_curve, cap=cat_cap)
    return out


# ------------------------------------------------------------
# SimPy discrete-event simulation core
# ------------------------------------------------------------
def sim_core(floor_key, strategy, headcount, hybrid, ratio, intensity, noshow,
             convert, release, setback, days, seed):
    is_base = strategy == BASE
    rooms = [dict(r) for r in FLOORS[floor_key]["rooms"]]
    utils = room_util_table(floor_key)
    conv_names = []
    if not is_base and convert > 0:
        cand = utils[utils.cat == "meeting"].sort_values("util")
        for rid in cand.room_id.head(int(convert)):
            r = next(x for x in rooms if x["id"] == rid)
            r["cat"] = "focus"; r["cap"] = 4
            conv_names.append(r["name"]); r["name"] = r["name"] + " ⟶ Pods"
    desk_zones = [r for r in rooms if r["cat"] == "desks"]
    base_pool = int(math.ceil(headcount * 1.08))
    pool = base_pool if is_base else max(8, int(math.ceil(headcount * ratio)))
    zA = int(math.ceil(pool * 0.56)); zB = pool - zA
    desk_zones[0]["cap"] = zA; desk_zones[1]["cap"] = zB
    meet_rooms = [r for r in rooms if r["cat"] == "meeting"]
    focus_rooms = [r for r in rooms if r["cat"] == "focus"]
    booth_rooms = [r for r in rooms if r["cat"] == "booth"]
    amen_rooms = [r for r in rooms if r["cat"] == "amenity"]
    focus_cap = sum(r["cap"] for r in focus_rooms)
    booth_cap = sum(r["cap"] for r in booth_rooms)
    area_total = sum(r["area"] for r in rooms)
    rel_eff = bool(release) and not is_base
    set_eff = bool(setback) and not is_base
    right_size = strategy in ("Smart right-sizing", "Hybrid neighborhoods")
    desk_area = sum(r["area"] for r in desk_zones)
    conv_area = sum(r["area"] for r in rooms if r["id"] in
                    [c for c in utils.room_id if next(x for x in rooms if x["id"] == c)["name"].endswith("Pods")])
    released = 0.0 if is_base else desk_area * (1 - pool / base_pool) + conv_area * 0.85
    amb = [0.8 + 0.35 * math.exp(-((HOURS[b] - 13.5) / 3) ** 2) for b in range(BINS)]

    all_series, live, day_events, day_mtgs = [], None, None, None
    denied_tot = bumped_tot = 0
    att_samples = []

    for d in range(int(days)):
        rng = np.random.default_rng(int(seed) * 1000 + d)
        dow = d % 5
        p = hybrid / 100.0 * DOW_MULT[dow]
        if strategy == "Hybrid neighborhoods":
            p *= ANCHOR_MULT[dow]
        p = min(p, .97)
        att = rng.random(headcount) < p
        n_att = int(att.sum())
        att_samples.append(n_att)
        arr = np.clip(rng.normal(120, 45, n_att), 0, 300)
        dep = np.clip(rng.normal(600, 60, n_att), 420, 720)
        dep = np.maximum(dep, arr + 60)
        order = np.argsort(arr)
        arr, dep = arr[order], dep[order]

        n_mtg = int(rng.poisson(headcount * 0.13 * intensity))
        sizes = rng.choice([2, 3, 4, 5, 6, 8, 10, 12], n_mtg,
                           p=[.16, .18, .16, .14, .12, .10, .08, .06])
        starts = rng.choice([120, 150, 180, 210, 240, 360, 390, 420, 450, 480], n_mtg,
                            p=[.10, .13, .11, .08, .06, .11, .13, .11, .10, .07])
        durs = rng.choice([30, 60, 90], n_mtg, p=[.45, .40, .15])
        busy = {r["id"]: [] for r in meet_rooms}
        mtgs, bumped = [], 0

        def free(rid, s, e):
            return all(e <= bs or s >= be for bs, be in busy[rid])

        for j in np.argsort(starts):
            size, s, du = int(sizes[j]), int(starts[j]), int(durs[j])
            ns = bool(rng.random() < noshow / 100.0)
            eff = 10 if (ns and rel_eff) else du
            fitting = [r for r in meet_rooms if r["cap"] >= size and free(r["id"], s, s + eff)]
            if not fitting:
                bumped += 1
                mtgs.append(dict(s=s, e=s + eff, room=None, size=size, ns=ns, bumped=True, released=False))
                continue
            pick = min(fitting, key=lambda r: r["cap"]) if right_size else fitting[int(rng.integers(len(fitting)))]
            busy[pick["id"]].append((s, s + eff))
            mtgs.append(dict(s=s, e=s + eff, room=pick["id"], size=0 if ns else size,
                             ns=ns, bumped=False, released=ns and rel_eff))
        bumped_tot += bumped

        env = simpy.Environment()
        desks = None if is_base else simpy.Resource(env, capacity=pool)
        focusR = simpy.Resource(env, capacity=max(1, focus_cap))
        boothR = simpy.Resource(env, capacity=max(1, booth_cap))
        present = [0]; zone_counts = [0, 0]; denied = [0]
        samples = []; events = []; lunch_iv = []

        def stay(dep_t):
            if focus_cap > 0 and rng.random() < .22:
                fs = float(np.clip(rng.normal(255, 90), env.now + 20, dep_t - 45))
                yield env.timeout(max(fs - env.now, 0))
                with focusR.request() as fr:
                    res = yield fr | env.timeout(10)
                    if fr in res:
                        yield env.timeout(int(rng.choice([30, 60])))
            if booth_cap > 0 and rng.random() < .15:
                bs = float(np.clip(rng.normal(430, 80), env.now + 10, dep_t - 35))
                yield env.timeout(max(bs - env.now, 0))
                with boothR.request() as br:
                    res = yield br | env.timeout(10)
                    if br in res:
                        yield env.timeout(30)
            yield env.timeout(max(dep_t - env.now, 0))

        def agent(i, a, dp):
            yield env.timeout(a)
            present[0] += 1
            if rng.random() < .7:
                ls = float(np.clip(rng.normal(315, 40), 270, 390))
                lunch_iv.append((ls, ls + 30))
            if desks is None:
                zi = i % 2
                zone_counts[zi] += 1
                yield from stay(dp)
                zone_counts[zi] -= 1
            else:
                with desks.request() as req:
                    res = yield req | env.timeout(15)
                    if req not in res:
                        denied[0] += 1
                        events.append((env.now, "denied", f"Desk pool full — teammate redirected", 1))
                        yield env.timeout(25)
                        present[0] -= 1
                        return
                    zi = 0 if zone_counts[0] / max(zA, 1) <= zone_counts[1] / max(zB, 1) else 1
                    zone_counts[zi] += 1
                    yield from stay(dp)
                    zone_counts[zi] -= 1
            present[0] -= 1

        def meeting_proc(m):
            yield env.timeout(m["s"])
            if m["bumped"]:
                events.append((env.now, "bumped", "No fitting room free — meeting bumped", m["size"]))
                return
            rn = next(r["name"] for r in meet_rooms if r["id"] == m["room"])
            if m["ns"] and m["released"]:
                events.append((env.now, "release", f"Ghost booking released · {rn}", 0))
            elif m["ns"]:
                events.append((env.now + 15, "ghost", f"Ghost booking holds {rn} (empty)", 0))
            else:
                events.append((env.now, "meeting", f"{rn} · {m['size']} seats", m["size"]))
            yield env.timeout(max(m["e"] - m["s"], 1))

        def monitor():
            for b in range(BINS):
                t = b * 30 + 15
                yield env.timeout(t - env.now)
                room_occ = {}
                for r in meet_rooms:
                    n = 0
                    for m in mtgs:
                        if m["room"] == r["id"] and m["s"] <= t < m["e"]:
                            n = m["size"]; break
                    room_occ[r["id"]] = n
                lunch_n = sum(1 for a, z in lunch_iv if a <= t < z)
                dn = desks.count if desks else sum(zone_counts)
                samples.append(dict(bin=b, present=present[0], deskN=dn, z0=zone_counts[0], z1=zone_counts[1],
                                    focus=focusR.count, booth=boothR.count, lunch=lunch_n,
                                    rooms=dict(room_occ), denied=denied[0]))

        for i, (a, dp) in enumerate(zip(arr, dep)):
            env.process(agent(i, float(a), float(dp)))
        for m in mtgs:
            env.process(meeting_proc(m))
        env.process(monitor())
        env.run(until=721)
        denied_tot += denied[0]

        for s in samples:
            zone_occ = {desk_zones[0]["id"]: s["z0"], desk_zones[1]["id"]: s["z1"]}
            zone_occ.update(s["rooms"])
            fc = s["focus"]; bc = s["booth"]; lu = s["lunch"]
            for r in focus_rooms:
                share = r["cap"] / max(focus_cap, 1)
                zone_occ[r["id"]] = int(round(fc * share))
            for r in booth_rooms:
                zone_occ[r["id"]] = bc
            for k, r in enumerate(amen_rooms):
                zone_occ[r["id"]] = int(round(lu * (0.6 if k == 0 else 0.4)))
            kwh = 0.0
            for r in rooms:
                n = zone_occ.get(r["id"], 0)
                u = n / max(r["cap"], 1)
                light = 9.0 * (0.9 if n > 0 else 0.22)
                hvac = 14.0 * amb[s["bin"]]
                if set_eff and u < 0.2:
                    hvac *= 0.35
                kwh += r["area"] * (light + hvac) * 0.5 / 1000.0
            kwh += s["present"] * 0.045
            all_series.append(dict(day=d, bin=s["bin"], present=s["present"],
                                   desk_util=s["deskN"] / pool,
                                   room_util=sum(1 for v in s["rooms"].values() if v > 0) / max(len(meet_rooms), 1),
                                   focus_util=s["focus"] / max(focus_cap, 1),
                                   energy=kwh))
            if d == 0:
                if live is None:
                    live = []
                live.append(dict(bin=s["bin"], zone_occ=dict(zone_occ), present=s["present"],
                                 deskN=s["deskN"], kwh=kwh, denied=s["denied"],
                                 rooms_busy=sum(1 for v in s["rooms"].values() if v > 0)))
        if d == 0:
            day_events = sorted(events)
            day_mtgs = mtgs

    ser = pd.DataFrame(all_series)
    core_bins = ser[(ser.bin >= 4) & (ser.bin <= 20)]
    kpis = dict(
        pool=pool, base_pool=base_pool,
        desk_util=float(core_bins.desk_util.mean()),
        desk_peak=float(ser.desk_util.max()),
        room_util=float(core_bins.room_util.mean()),
        focus_util=float(core_bins.focus_util.mean()),
        peak_present=int(ser.present.max()),
        denied_day=denied_tot / days, bumped_day=bumped_tot / days,
        energy_day=float(ser.groupby("day").energy.sum().mean()),
        released=float(released), area_total=area_total,
        attendance=float(np.mean(att_samples)),
        conv_names=conv_names, meet_caps=[r["cap"] for r in meet_rooms],
    )
    return dict(series=ser, live=live, events=day_events, kpis=kpis, rooms=rooms,
                desk_ids=[desk_zones[0]["id"], desk_zones[1]["id"]])


@st.cache_data(show_spinner=False)
def run_sim(floor_key, strategy, headcount, hybrid, ratio, intensity, noshow,
            convert, release, setback, days, seed):
    return sim_core(floor_key, strategy, headcount, hybrid, ratio, intensity, noshow,
                    convert, release, setback, days, seed)


def _sim_hash(res):
    payload = json.dumps({k: round(v, 6) if isinstance(v, float) else v
                          for k, v in res["kpis"].items() if not isinstance(v, list)},
                         sort_keys=True) + res["series"].round(6).to_json()
    return hashlib.sha256(payload.encode()).hexdigest()


@st.cache_data(show_spinner=False)
def reproducibility_check(floor_key, strategy, headcount, hybrid, ratio, intensity,
                          noshow, convert, release, setback, seed):
    a = sim_core(floor_key, strategy, headcount, hybrid, ratio, intensity, noshow,
                 convert, release, setback, 1, seed)
    b = sim_core(floor_key, strategy, headcount, hybrid, ratio, intensity, noshow,
                 convert, release, setback, 1, seed)
    ha, hb = _sim_hash(a), _sim_hash(b)
    return ha == hb, ha[:12]


# ------------------------------------------------------------
# Current scenario handles
# ------------------------------------------------------------
def sim_args():
    return dict(floor_key=ss.floor, headcount=int(ss.headcount), hybrid=int(ss.hybrid),
                ratio=float(ss.ratio), intensity=float(ss.intensity), noshow=int(ss.noshow),
                convert=int(ss.convert), release=bool(ss.release), setback=bool(ss.setback),
                days=int(ss.days), seed=int(ss.seed))


def get_sims():
    a = sim_args()
    alt_name = ss.strategy if ss.strategy != BASE else "Smart right-sizing"
    base = run_sim(strategy=BASE, **a)
    alt = run_sim(strategy=alt_name, **a)
    return base, alt, alt_name


# ------------------------------------------------------------
# Figure helpers
# ------------------------------------------------------------
def hex_lerp(u):
    u = float(np.clip(u, 0, 1))
    stops = [s[0] for s in HEAT_STOPS]
    cols = [[int(h[i:i + 2], 16) for i in (1, 3, 5)] for _, h in HEAT_STOPS]
    rgb = [int(np.interp(u, stops, [c[k] for c in cols])) for k in range(3)]
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def base_layout(fig, height=380, title=None):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,20,34,0.55)",
        font=dict(family="IBM Plex Mono", color="#cfe0ee", size=11),
        margin=dict(l=44, r=16, t=34 if title else 16, b=36),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0f1b2b", bordercolor="#22d3ee", font=dict(family="IBM Plex Mono", color="#e8f1f8")),
        title=dict(text=title, font=dict(size=13, color="#9fc3d8")) if title else None,
        colorway=[CYAN, LIME, MAGENTA, AMBER, BLUE, GREEN, RED, TEAL],
    )
    fig.update_xaxes(gridcolor="rgba(148,180,210,.10)", zerolinecolor="rgba(148,180,210,.15)", linecolor="#1c3350")
    fig.update_yaxes(gridcolor="rgba(148,180,210,.10)", zerolinecolor="rgba(148,180,210,.15)", linecolor="#1c3350")
    return fig


def sparkline(vals, color):
    v = np.asarray(vals, float)
    if len(v) < 2 or v.max() - v.min() < 1e-9:
        v = np.array([0.0, 1.0])
    vn = (v - v.min()) / (v.max() - v.min() + 1e-9)
    pts = " ".join(f"{i * 90 / (len(vn) - 1):.1f},{22 - 20 * y:.1f}" for i, y in enumerate(vn))
    return (f"<svg width='90' height='24' viewBox='0 0 90 24' style='margin-top:4px'>"
            f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='1.6' opacity='.9'/>"
            f"<polygon points='0,24 {pts} 90,24' fill='{color}' opacity='.12'/></svg>")


def floor_fig(sim, tick):
    frame = sim["live"][tick]
    rooms = sim["rooms"]
    fig = go.Figure()
    shapes, anns = [], []
    hover_x, hover_y, hover_t = [], [], []
    rng = np.random.default_rng(int(ss.seed) * 7 + tick)
    dx, dy, dc = [], [], []
    for r in rooms:
        n = frame["zone_occ"].get(r["id"], 0)
        u = n / max(r["cap"], 1)
        fill = hex_lerp(u)
        converted = r["name"].endswith("Pods")
        shapes.append(dict(type="rect", x0=r["x"], y0=r["y"], x1=r["x"] + r["w"], y1=r["y"] + r["h"],
                           fillcolor=fill, opacity=.82,
                           line=dict(color=LIME if converted else "rgba(232,241,248,.14)",
                                     width=1.6 if converted else 1, dash="dot" if converted else None)))
        anns.append(dict(x=r["x"] + r["w"] / 2, y=r["y"] + 2.6, text=f"<b>{r['name']}</b>",
                         showarrow=False, font=dict(size=9.5, color="#eef6fc", family="Sora")))
        anns.append(dict(x=r["x"] + r["w"] / 2, y=r["y"] + 5.4, text=f"{n}/{r['cap']}",
                         showarrow=False, font=dict(size=10, color="#dff3ff", family="IBM Plex Mono")))
        hover_x.append(r["x"] + r["w"] / 2); hover_y.append(r["y"] + r["h"] / 2)
        hover_t.append(f"<b>{r['name']}</b><br>{CAT_LABEL[r['cat']]}<br>Occupancy {n}/{r['cap']} ({u:.0%})<br>Area {r['area']} m²")
        if r["cat"] == "desks":
            gx = np.linspace(r["x"] + 3, r["x"] + r["w"] - 3, 10)
            gy = np.linspace(r["y"] + 9, r["y"] + r["h"] - 3, 5)
            for xx in gx:
                for yy in gy:
                    dx.append(xx); dy.append(yy)
        m = min(n, 48)
        for k in range(m):
            px = r["x"] + 2.5 + (r["w"] - 5) * ((k * 0.618 + rng.random() * .12) % 1)
            py = r["y"] + 8 + (r["h"] - 10.5) * ((k * 0.377 + rng.random() * .15) % 1)
            dx.append(px); dy.append(py); dc.append(CAT_COLOR[r["cat"]])
    fig.add_trace(go.Scatter(x=dx[:100], y=dy[:100], mode="markers",
                             marker=dict(symbol="square-open", size=6, color="rgba(34,211,238,.22)"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=dx[100:], y=dy[100:], mode="markers",
                             marker=dict(size=7, color=dc, opacity=.95,
                                         line=dict(width=.6, color="rgba(7,13,22,.8)")),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=hover_x, y=hover_y, mode="markers",
                             marker=dict(size=26, color="rgba(0,0,0,0)"),
                             text=hover_t, hoverinfo="text", showlegend=False))
    anns.append(dict(x=50, y=31.6, text="· · ·  C O R R I D O R  · · ·", showarrow=False,
                     font=dict(size=8, color="rgba(143,166,189,.5)", family="IBM Plex Mono")))
    fig.update_layout(shapes=shapes, annotations=anns)
    fig.update_xaxes(range=[-2, 102], visible=False, fixedrange=True)
    fig.update_yaxes(range=[64, -2], visible=False, fixedrange=True)
    fig.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,17,30,.6)",
                      margin=dict(l=4, r=4, t=4, b=4), dragmode=False,
                      hoverlabel=dict(bgcolor="#0f1b2b", bordercolor="#22d3ee",
                                      font=dict(family="IBM Plex Mono", color="#e8f1f8")))
    return fig


def heatmap_fig(floor_key):
    obs, _ = gen_history(HISTORY_SEED)
    o = obs[obs.floor == floor_key]
    piv = o.groupby(["room", "bin"]).apply(lambda x: x.occ.sum() / x.cap.sum(), include_groups=False).unstack()
    piv = piv.reindex(columns=range(BINS))
    order = o.groupby("room").cat.first().sort_values().index
    piv = piv.reindex(order)
    mat = np.ascontiguousarray(piv.values, dtype=np.float32)
    mat = cv2.GaussianBlur(mat, (3, 3), 0.8)
    fig = go.Figure(go.Heatmap(
        z=mat, x=BIN_LABELS, y=list(piv.index),
        colorscale=[[s, c] for s, c in HEAT_STOPS], zmin=0, zmax=1,
        colorbar=dict(tickvals=[0, .25, .5, .75, 1], ticktext=["0%", "25%", "50%", "75%", "100%"],
                      tickfont=dict(color="#8fa6bd", size=10), outlinewidth=0, thickness=12),
        hovertemplate="<b>%{y}</b> · %{x}<br>Mean utilization %{z:.0%}<extra></extra>"))
    return base_layout(fig, 430, "Mean utilization by room × time of day — CV-smoothed density surface")


def trend_fig(floor_key):
    obs, _ = gen_history(HISTORY_SEED)
    o = obs[obs.floor == floor_key]
    fig = go.Figure()
    for cat in ["desks", "meeting", "focus"]:
        g = o[o.cat == cat].groupby("date").apply(lambda x: x.occ.sum() / x.cap.sum(), include_groups=False)
        fig.add_trace(go.Scatter(x=list(g.index), y=g.values, name=CAT_LABEL[cat],
                                 mode="lines+markers", line=dict(color=CAT_COLOR[cat], width=2),
                                 marker=dict(size=4),
                                 hovertemplate="%{x}<br>" + CAT_LABEL[cat] + " %{y:.0%}<extra></extra>"))
        roll = pd.Series(g.values).rolling(7, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=list(g.index), y=roll.values, name=f"{cat} · 7-day",
                                 mode="lines", line=dict(color=CAT_COLOR[cat], width=1, dash="dot"),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickangle=-45, nticks=10)
    return base_layout(fig, 430, "Six-week usage trend — Friday collapse is the hybrid signature")


def forecast_fig(fc, cat):
    d = fc[cat]
    fig = go.Figure()
    mon = list(d["future"].values())[0]
    thu = list(d["future"].values())[3]
    up = np.clip(np.array(mon) + d["band"], 0, 1)
    lo = np.clip(np.array(mon) - d["band"], 0, 1)
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=up, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(163,230,53,.13)", name="95% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=d["hist"], name="Historical mean (train)",
                             mode="lines", line=dict(color=MUT, width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=mon, name="Forecast · Mon Dec 14",
                             mode="lines+markers", line=dict(color=LIME, width=2.5), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=thu, name="Forecast · Thu Dec 17",
                             mode="lines", line=dict(color=CYAN, width=2, dash="dash")))
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return base_layout(fig, 400, f"{CAT_LABEL[cat]} — demand forecast for this week (backtested ridge model)")


def compare_bars(base, alt, alt_name):
    cats = ["Desk pool", "Meeting rooms", "Focus pods"]
    b = [base["kpis"]["desk_util"], base["kpis"]["room_util"], base["kpis"]["focus_util"]]
    a = [alt["kpis"]["desk_util"], alt["kpis"]["room_util"], alt["kpis"]["focus_util"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=cats, y=b, name="Status quo", marker_color="rgba(143,166,189,.55)",
                         text=[f"{v:.0%}" for v in b], textposition="outside"))
    fig.add_trace(go.Bar(x=cats, y=a, name=alt_name, marker_color=CYAN,
                         text=[f"{v:.0%}" for v in a], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
    return base_layout(fig, 360, "Core-hours utilization — same seed, same demand, different rules")


def energy_fig(base, alt, alt_name):
    b = base["series"].groupby("bin").energy.mean()
    a = alt["series"].groupby("bin").energy.mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=b.values, name="Status quo", fill="tozeroy",
                             line=dict(color=AMBER, width=2), fillcolor="rgba(251,191,36,.10)"))
    fig.add_trace(go.Scatter(x=BIN_LABELS, y=a.values, name=alt_name, fill="tozeroy",
                             line=dict(color=GREEN, width=2), fillcolor="rgba(52,211,153,.12)"))
    fig.update_yaxes(title="kWh per 30-min bin")
    return base_layout(fig, 360, "Estimated energy draw across the day — HVAC setback + lighting follow occupancy")


# ------------------------------------------------------------
# HTML builders
# ------------------------------------------------------------
def kpi_card(label, value, delta, dcls, acc, spark):
    return (f"<div class='kpi-card' style='--acc:{acc}'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div><div class='kpi-delta {dcls}'>{delta}</div>{spark}</div>")


def section(num, title, anchor):
    st.markdown(f"<div id='{anchor}' class='anchor'></div>"
                f"<div class='section-head'><span class='num-badge'>{num}</span>"
                f"<span class='section-title'>{title}</span><span class='section-rule'></span></div>",
                unsafe_allow_html=True)


def bar_row(label, val, txt, c1, c2):
    return (f"<div class='stat-row'><div class='stat-top'><span>{label}</span><span>{txt}</span></div>"
            f"<div class='bar' style='--c1:{c1};--c2:{c2}'><i style='width:{min(val * 100, 100):.0f}%'></i></div></div>")


def fmt_clock(tick):
    m = tick * 30
    return f"{7 + m // 60:02d}:{m % 60:02d}"


NARRATIVE = [
    (0, 3, "Dawn patrol — HVAC idles while the floor sleeps. This is the space you pay for at 07:00."),
    (4, 7, "The commute lands: desks fill, kettles win. Watch the neighborhoods light up."),
    (8, 11, "Meeting storm — in the status quo, big rooms host tiny calls. Right-sizing fixes exactly this."),
    (12, 13, "Lunch dip — the setback window. Empty zones breathe cheaply instead of at full blast."),
    (14, 17, "Second wind: focus pods earn their keep while meetings cluster at 14:30."),
    (18, 21, "The long tail — a few night owls, a lot of empty square meters."),
    (22, 23, "Lights down. Tomorrow, we run it smarter."),
]


def narrative(tick):
    for a, b, t in NARRATIVE:
        if a <= tick <= b:
            return t
    return ""


def ticker_html(sim, tick):
    now = tick * 30 + 29
    items = []
    hist = np.histogram([0], bins=1)  # placeholder avoided below
    arr_counts = {}
    for e in sim["events"]:
        t, kind, txt, n = e
        if t <= now:
            arr_counts.setdefault(t // 30, []).append((t, kind, txt))
    picks = []
    for b in range(tick, -1, -1):
        for t, kind, txt in arr_counts.get(b, []):
            picks.append((t, kind, txt))
        if len(picks) >= 4:
            break
    picks = picks[:4]
    color = {"meeting": LIME, "release": GREEN, "ghost": AMBER, "denied": RED, "bumped": MAGENTA}
    icon = {"meeting": "▣", "release": "↺", "ghost": "👻", "denied": "⚠", "bumped": "✕"}
    if not picks:
        return "<div class='ticker-item' style='--tc:#1c3350'>Floor quiet — first arrivals expected ~08:30.</div>"
    out = []
    for t, kind, txt in picks:
        tm = f"{7 + int(t) // 60:02d}:{int(t) % 60:02d}"
        out.append(f"<div class='ticker-item' style='--tc:{color.get(kind, CYAN)}'>"
                   f"<b>{tm}</b> {icon.get(kind, '·')} {txt}</div>")
    return "".join(out)


# ------------------------------------------------------------
# Sidebar — permanent live control deck
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='brand' style='margin-bottom:.2rem'>"
                "<svg width='34' height='34' viewBox='0 0 40 40'><defs>"
                "<linearGradient id='lg' x1='0' y1='0' x2='1' y2='1'>"
                "<stop offset='0' stop-color='#22d3ee'/><stop offset='1' stop-color='#a3e635'/></linearGradient></defs>"
                "<rect x='4' y='4' width='14' height='14' rx='3' fill='none' stroke='url(#lg)' stroke-width='2'/>"
                "<rect x='22' y='4' width='14' height='14' rx='3' fill='url(#lg)' opacity='.85'/>"
                "<rect x='4' y='22' width='14' height='14' rx='3' fill='url(#lg)' opacity='.45'/>"
                "<circle cx='29' cy='29' r='6' fill='none' stroke='#f472b6' stroke-width='2'/>"
                "<circle cx='29' cy='29' r='2' fill='#f472b6'/></svg>"
                "<div><div style='font-weight:800;font-size:1.05rem'>SPACEPULSE</div>"
                "<div class='side-note'>control deck · everything applies live</div></div></div>",
                unsafe_allow_html=True)
    st.markdown("<div class='side-title'>Scenario</div>", unsafe_allow_html=True)
    st.selectbox("Floor", FLOOR_KEYS, key="floor")
    st.selectbox("Allocation strategy", STRATEGIES, key="strategy")
    st.caption(STRAT_DESC[ss.strategy])
    st.markdown("<div class='side-title'>Demand</div>", unsafe_allow_html=True)
    st.slider("Team size on floor", 60, 320, step=10, key="headcount")
    st.slider("Hybrid attendance (%)", 30, 95, key="hybrid")
    st.slider("Meeting intensity ×", 0.5, 2.0, step=0.1, key="intensity")
    st.slider("Booking no-show rate (%)", 0, 35, key="noshow")
    st.markdown("<div class='side-title'>Allocation levers</div>", unsafe_allow_html=True)
    st.slider("Desk pool ratio (of headcount)", 0.40, 1.00, step=0.05, key="ratio")
    st.number_input("Convert low-use rooms → focus pods", 0, 3, key="convert")
    st.toggle("Auto-release ghost bookings (10 min)", key="release")
    st.toggle("HVAC setback on quiet zones", key="setback")
    st.markdown("<div class='side-title'>Economics & engine</div>", unsafe_allow_html=True)
    st.slider("Energy price (€/kWh)", 0.10, 0.60, step=0.01, key="price")
    st.slider("Rent (€/m²/month)", 10, 60, key="rent")
    st.number_input("Simulation seed", 1, 99999, key="seed")
    st.selectbox("Simulated workdays", [1, 3, 5], key="days")
    st.toggle("▶ Live playback", key="live_on")
    c1, c2 = st.columns(2)
    c1.button("🎲 Randomize", on_click=_randomize, use_container_width=True)
    c2.button("↺ Reset", on_click=_reset, use_container_width=True)
    st.markdown("<div class='side-title'>Navigate</div>", unsafe_allow_html=True)
    st.markdown("<div class='navchips'>"
                "<a href='#live' target='_self'><span class='chip'>01 · Live floor</span></a>"
                "<a href='#intel' target='_self'><span class='chip'>02 · Occupancy</span></a>"
                "<a href='#forecast' target='_self'><span class='chip'>03 · Forecast</span></a>"
                "<a href='#lab' target='_self'><span class='chip'>04 · Allocation lab</span></a>"
                "<a href='#trust' target='_self'><span class='chip'>05 · Trust</span></a></div>",
                unsafe_allow_html=True)
    st.markdown("<p class='side-note'>Baseline ignores the levers — it is the as-is building. "
                "Every lever re-runs the SimPy engine instantly (cached by scenario).</p>",
                unsafe_allow_html=True)

# ------------------------------------------------------------
# Compute current world
# ------------------------------------------------------------
obs_df, bookings_df = gen_history(HISTORY_SEED)
base_sim, alt_sim, alt_name = get_sims()
bk, ak = base_sim["kpis"], alt_sim["kpis"]
util_tbl = room_util_table(ss.floor)
fc = forecast_floor(ss.floor)

energy_delta = bk["energy_day"] - ak["energy_day"]
rent_yr = ak["released"] * float(ss.rent) * 12
energy_yr = energy_delta * float(ss.price) * 250
co2_yr = energy_delta * 0.32 * 250 / 1000.0
ghost_rate = float((obs_df[(obs_df.floor == ss.floor) & (obs_df.booked == 1)].occ == 0).mean())
underused = util_tbl[(util_tbl.cat != "amenity") & (util_tbl.util < 0.35)]

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    "<div class='hero'><div class='brand'>"
    "<svg width='52' height='52' viewBox='0 0 40 40'><defs>"
    "<linearGradient id='hg' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0' stop-color='#22d3ee'/><stop offset='1' stop-color='#a3e635'/></linearGradient></defs>"
    "<rect x='4' y='4' width='14' height='14' rx='3' fill='none' stroke='url(#hg)' stroke-width='2'/>"
    "<rect x='22' y='4' width='14' height='14' rx='3' fill='url(#hg)' opacity='.85'/>"
    "<rect x='4' y='22' width='14' height='14' rx='3' fill='url(#hg)' opacity='.45'/>"
    "<circle cx='29' cy='29' r='6' fill='none' stroke='#f472b6' stroke-width='2'/>"
    "<circle cx='29' cy='29' r='2' fill='#f472b6'/></svg>"
    "<div><div class='brand-name'>SPACEPULSE</div>"
    "<div class='brand-sub'>Privacy-first workspace utilization simulator · computer vision counts, "
    "SimPy allocation engine, backtested demand forecasts</div></div></div>"
    "<div style='text-align:right'>"
    "<span class='chip ok'>🔒 no faces · no identities · ephemeral counts</span><br>"
    "<span class='chip'>SYNTHETIC DEMO DATA</span>"
    f"<span class='chip hot'>seed {int(ss.seed)}</span>"
    f"<span class='chip warn'>savings = simulated, not guaranteed</span>"
    "</div></div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# KPI band
# ------------------------------------------------------------
alt_series = alt_sim["series"].groupby("bin").mean(numeric_only=True)
hist_desk = obs_df[(obs_df.floor == ss.floor) & (obs_df.cat == "desks")].groupby("date").apply(
    lambda x: x.occ.sum() / x.cap.sum(), include_groups=False)
cards = [
    kpi_card("Peak occupancy", f"{ak['peak_present']}", f"of {int(ss.headcount)} teammates · avg day {ak['attendance']:.0f}",
             "flat", CYAN, sparkline(alt_series.present.values, CYAN)),
    kpi_card("Desk utilization", f"{ak['desk_util']:.0%}", f"{'▲' if ak['desk_util'] >= bk['desk_util'] else '▼'} vs {bk['desk_util']:.0%} status quo",
             "up" if ak["desk_util"] >= bk["desk_util"] else "down", LIME, sparkline(alt_series.desk_util.values, LIME)),
    kpi_card("Room utilization", f"{ak['room_util']:.0%}", f"{'▲' if ak['room_util'] >= bk['room_util'] else '▼'} vs {bk['room_util']:.0%} status quo",
             "up" if ak["room_util"] >= bk["room_util"] else "down", MAGENTA, sparkline(alt_series.room_util.values, MAGENTA)),
    kpi_card("Ghost bookings", f"{ghost_rate:.0%}", "reserved but empty · historical", "down", AMBER,
             sparkline(hist_desk.values * 0 + ghost_rate + np.linspace(-.03, .03, len(hist_desk)), AMBER)),
    kpi_card("Energy / day", f"{ak['energy_day']:.0f} kWh", f"{'▼' if energy_delta >= 0 else '▲'} {abs(energy_delta):.0f} kWh vs status quo",
             "up" if energy_delta >= 0 else "down", GREEN, sparkline(alt_series.energy.values, GREEN)),
    kpi_card("Simulated € / yr", f"€{rent_yr + energy_yr:,.0f}", "space + energy · not guaranteed", "flat", BLUE,
             sparkline(np.cumsum(np.maximum(alt_series.energy.values * 0 + energy_delta, 0)), BLUE)),
]
st.markdown("<div class='kpi-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# 01 · Live floor simulation (auto-playing on load)
# ------------------------------------------------------------
section("01", "Live floor simulation — a simulated workday, playing now", "live")


def render_live():
    _, live_sim, live_name = get_sims()
    playing = bool(ss.live_on) and not bool(ss.paused)
    speed = 1
    if playing and HAS_FRAG:
        pass  # advance after speed widget read below
    colA, colB = st.columns([2.6, 1])
    with colB:
        st.markdown("<div class='glass'>", unsafe_allow_html=True)
        tick = int(ss.tick)
        frame = live_sim["live"][tick]
        st.markdown(f"<div class='rail-clock'>{fmt_clock(tick)}</div>"
                    f"<div class='rail-day'>MON · SIMULATED DAY · {live_name.upper()}</div>",
                    unsafe_allow_html=True)
        pool = live_sim["kpis"]["pool"]
        rooms_total = sum(1 for r in live_sim["rooms"] if r["cat"] == "meeting")
        st.markdown(
            bar_row("Present on floor", frame["present"] / max(int(ss.headcount), 1),
                    f"{frame['present']} / {int(ss.headcount)}", TEAL, CYAN)
            + bar_row("Desk pool", frame["deskN"] / max(pool, 1), f"{frame['deskN']} / {pool}", "#155e75", LIME)
            + bar_row("Meeting rooms busy", frame["rooms_busy"] / max(rooms_total, 1),
                      f"{frame['rooms_busy']} / {rooms_total}", "#4d7c0f", LIME)
            + bar_row("Power draw", min(frame["kwh"] * 2 / 60, 1.0), f"{frame['kwh'] * 2:.0f} kW", "#b45309", AMBER),
            unsafe_allow_html=True)
        st.markdown("<div class='side-title' style='margin-top:.7rem'>Happening now</div>", unsafe_allow_html=True)
        st.markdown(ticker_html(live_sim, tick), unsafe_allow_html=True)
        pc1, pc2 = st.columns(2)
        pc1.button("⏸ Pause" if not ss.paused else "▶ Resume", on_click=_pause_cb,
                   use_container_width=True, key="pause_btn")
        pc2.button("⟲ Replay day", on_click=_restart_cb, use_container_width=True, key="restart_btn")
        spd = st.selectbox("Playback speed", ["1×", "2×", "3×"], index=0, key="speed_sel")
        speed = int(spd[0])
        st.markdown("</div>", unsafe_allow_html=True)
    with colA:
        if playing and HAS_FRAG:
            ss.tick = (int(ss.tick) + speed) % BINS
            tick = int(ss.tick)
        ss.scrub = tick if playing else int(ss.scrub)
        st.plotly_chart(floor_fig(live_sim, tick), use_container_width=True,
                        config={"displayModeBar": False}, key="live_floor")
        st.slider("Scrub the simulated day", 0, BINS - 1, key="scrub", on_change=_scrub_cb,
                  format="%d", help="Dragging pauses playback; press Resume to continue.")
        st.markdown(
            "<div class='legend-row'>"
            + "".join(f"<span><i class='legend-dot' style='background:{c}'></i>{CAT_LABEL[k]}</span>"
                      for k, c in CAT_COLOR.items())
            + "<span><i class='legend-dot' style='background:transparent;border:1.5px dotted #a3e635'></i>converted room</span></div>"
            + f"<div class='caption-line'>“{narrative(tick)}”</div>", unsafe_allow_html=True)


HAS_FRAG = hasattr(st, "fragment")
if HAS_FRAG and ss.live_on:
    st.fragment(run_every=0.7)(render_live)()
else:
    render_live()
if not ss.live_on:
    st.caption("Live playback is off — scrub the slider above, or flip “▶ Live playback” in the control deck.")

# ------------------------------------------------------------
# 02 · Occupancy intelligence
# ------------------------------------------------------------
section("02", "Occupancy intelligence — where the empty square meters hide", "intel")
c1, c2 = st.columns([1.5, 1])
with c1:
    st.plotly_chart(heatmap_fig(ss.floor), use_container_width=True, config={"displayModeBar": False})
with c2:
    st.plotly_chart(trend_fig(ss.floor), use_container_width=True, config={"displayModeBar": False})

c3, c4 = st.columns([1, 1.6])
with c3:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.markdown("**Computer-vision occupancy check** — anonymized top-down blobs, never faces")
    min_area = st.slider("Detection min blob area (px)", 20, 80, value=40, key="cv_area")
    cvr = cv_validation(int(ss.seed), int(min_area))
    st.image(cvr["rgb"], width=300,
             caption=f"Synthetic frame · ground truth {cvr['truth']} people · CV estimate {cvr['est']}")
    st.markdown(
        f"<span class='chip ok'>count accuracy {cvr['acc']:.1%}</span>"
        f"<span class='chip'>MAE {cvr['mae']:.2f} people</span>"
        f"<span class='chip'>exact frames {cvr['exact']:.0%}</span>"
        f"<span class='chip'>{cvr['frames']} frames tested</span>", unsafe_allow_html=True)
    st.caption("Connected-component analysis on thresholded silhouettes. No biometrics, no identity, "
               "no persistent tracking — counts dissolve after aggregation.")
    st.markdown("</div>", unsafe_allow_html=True)
with c4:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.markdown("**Underused rooms & ghost bookings — reclaim candidates**")
    rows = []
    for r in underused.head(6).itertuples():
        badge = ("<span class='chip warn'>ghost bookings</span>" if r.ghost > .15
                 else "<span class='chip hot'>reclaim candidate</span>")
        rows.append(f"<tr><td><b>{r.room}</b></td><td>{CAT_LABEL[r.cat]}</td>"
                    f"<td><span class='mini-bar'><i style='width:{r.util * 100:.0f}%'></i></span> "
                    f"<span style='font-family:IBM Plex Mono;font-size:.7rem'>{r.util:.0%}</span></td>"
                    f"<td style='font-family:IBM Plex Mono;font-size:.7rem'>{r.ghost:.0%}</td><td>{badge}</td></tr>")
    if not rows:
        rows.append("<tr><td colspan='5'>No room below 35% utilization on this floor — tighten the scenario levers.</td></tr>")
    st.markdown("<table class='tbl'><tr><th>Room</th><th>Category</th><th>Core-hours util</th>"
                "<th>Ghost share</th><th>Verdict</th></tr>" + "".join(rows) + "</table>",
                unsafe_allow_html=True)
    st.caption("“Smart right-sizing” converts the lowest-utilization meeting rooms into focus pods "
               "and releases ghost bookings after 10 minutes.")
    st.markdown("</div>", unsafe_allow_html=True)

with st.expander("🔎 Inspect the anonymized booking ledger (search · filter · export)"):
    e1, e2, e3 = st.columns([1.4, 1, 1])
    q = e1.text_input("Search room", value="", key="bk_q")
    st_f = e2.multiselect("Status", ["Attended", "No-show"], default=["Attended", "No-show"], key="bk_status")
    sort_by = e3.selectbox("Sort by", ["date", "room", "seats", "start"], key="bk_sort")
    bdf = bookings_df[bookings_df.floor == ss.floor]
    if q:
        bdf = bdf[bdf.room.str.contains(q, case=False)]
    bdf = bdf[bdf.status.isin(st_f)].sort_values(sort_by, ascending=(sort_by != "seats"))
    st.caption(f"{len(bdf)} bookings match · identities never stored, only seat counts")
    show = bdf.head(120)
    trows = "".join(
        f"<tr><td style='font-family:IBM Plex Mono;font-size:.7rem'>{r.id}</td><td>{r.date}</td>"
        f"<td><b>{r.room}</b></td><td>{r.start}</td><td>{r.bins * 30} min</td><td>{r.seats}</td>"
        f"<td>{'<span class=\"chip warn\">No-show</span>' if r.status == 'No-show' else '<span class=\"chip ok\">Attended</span>'}</td></tr>"
        for r in show.itertuples())
    st.markdown("<div style='max-height:300px;overflow:auto'><table class='tbl'>"
                "<tr><th>ID</th><th>Date</th><th>Room</th><th>Start</th><th>Length</th><th>Seats</th><th>Status</th></tr>"
                + trows + "</table></div>", unsafe_allow_html=True)
    st.download_button("⬇ Download filtered bookings (CSV)", bdf.to_csv(index=False),
                       file_name="spacepulse_bookings.csv", mime="text/csv")

# ------------------------------------------------------------
# 03 · Demand forecast
# ------------------------------------------------------------
section("03", "Demand forecasting — plan rooms for the week ahead, not the week past", "forecast")
f1, f2 = st.columns([2.2, 1])
with f1:
    cat_sel = st.selectbox("Room category", ["meeting", "desks", "focus", "booth"],
                           format_func=lambda c: CAT_LABEL[c], key="fc_cat")
    st.plotly_chart(forecast_fig(fc, cat_sel), use_container_width=True, config={"displayModeBar": False})
with f2:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.markdown("**Backtest — held-out final week**")
    frows = []
    for cat in ["meeting", "desks", "focus", "booth"]:
        d = fc[cat]
        ok = d["mape"] <= .25
        frows.append(f"<tr><td><b>{CAT_LABEL[cat]}</b></td>"
                     f"<td style='font-family:IBM Plex Mono'>{d['mae']:.1f} ppl</td>"
                     f"<td style='font-family:IBM Plex Mono'>{d['mape']:.0%}</td>"
                     f"<td style='font-family:IBM Plex Mono'>{d['r2']:.2f}</td>"
                     f"<td>{'<span class=\"chip ok\">PASS</span>' if ok else '<span class=\"chip warn\">WATCH</span>'}</td></tr>")
    st.markdown("<table class='tbl'><tr><th>Category</th><th>MAE</th><th>MAPE</th><th>R²</th><th>≤25%</th></tr>"
                + "".join(frows) + "</table>", unsafe_allow_html=True)
    st.markdown("**Next-week peaks & room advice**")
    prows = []
    for cat in ["meeting", "desks", "focus", "booth"]:
        d = fc[cat]
        peaks = [(day, float(np.max(v)), int(np.argmax(v))) for day, v in d["future"].items()]
        day, pk, b = max(peaks, key=lambda x: x[1])
        ppl = pk * d["cap"]
        prows.append(f"<tr><td><b>{CAT_LABEL[cat]}</b></td>"
                     f"<td style='font-family:IBM Plex Mono;font-size:.7rem'>{DOW_NAME[pd.Timestamp(day).weekday()]} {BIN_LABELS[b]}</td>"
                     f"<td style='font-family:IBM Plex Mono'>{ppl:.0f} ppl</td></tr>")
    st.markdown("<table class='tbl'><tr><th>Category</th><th>Peak slot</th><th>Expected</th></tr>"
                + "".join(prows) + "</table>", unsafe_allow_html=True)
    st.caption("Ridge regression on daily/harmonic seasonality + weekday effects, trained on 4 weeks, "
               "validated on the 5th. Bands are ±1.96σ of hold-out residuals.")
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# 04 · Allocation lab
# ------------------------------------------------------------
section("04", "Allocation lab — status quo vs. your scenario, same seed & demand", "lab")
l1, l2 = st.columns(2)
with l1:
    st.markdown(f"<div class='glass'><span class='chip'>BASELINE</span> <b>{BASE}</b>"
                f"<p style='font-size:.78rem;color:#9fb6cc;margin:.4rem 0'>{STRAT_DESC[BASE]}</p>"
                f"<span class='chip'>desks {bk['pool']}</span><span class='chip'>desk util {bk['desk_util']:.0%}</span>"
                f"<span class='chip'>room util {bk['room_util']:.0%}</span>"
                f"<span class='chip'>{bk['energy_day']:.0f} kWh/day</span>"
                f"<span class='chip warn'>ghosts held {bk['bumped_day']:.1f} bumps/day</span></div>",
                unsafe_allow_html=True)
with l2:
    conv = ", ".join(ak["conv_names"]) if ak["conv_names"] else "none"
    st.markdown(f"<div class='glass' style='border-color:rgba(34,211,238,.5)'>"
                f"<span class='chip ok'>ALTERNATIVE</span> <b>{alt_name}</b>"
                f"<p style='font-size:.78rem;color:#9fb6cc;margin:.4rem 0'>{STRAT_DESC[alt_name]}</p>"
                f"<span class='chip'>desks {ak['pool']}</span><span class='chip'>desk util {ak['desk_util']:.0%}</span>"
                f"<span class='chip'>room util {ak['room_util']:.0%}</span>"
                f"<span class='chip'>{ak['energy_day']:.0f} kWh/day</span>"
                f"<span class='chip hot'>converted: {conv}</span>"
                f"<span class='chip warn'>{ak['denied_day']:.1f} desk denials/day</span></div>",
                unsafe_allow_html=True)

g1, g2 = st.columns(2)
with g1:
    st.plotly_chart(compare_bars(base_sim, alt_sim, alt_name), use_container_width=True,
                    config={"displayModeBar": False})
with g2:
    st.plotly_chart(energy_fig(base_sim, alt_sim, alt_name), use_container_width=True,
                    config={"displayModeBar": False})

# Feasibility
rng_f = np.random.default_rng(int(ss.seed) + 31)
att_draws = []
for dow in range(5):
    p = min(float(ss.hybrid) / 100 * DOW_MULT[dow] *
            (ANCHOR_MULT[dow] if alt_name == "Hybrid neighborhoods" else 1.0), .97)
    att_draws += list(rng_f.binomial(int(ss.headcount), p, 60))
p95 = float(np.quantile(att_draws, .95))
max_room = max(ak["meet_caps"]) if ak["meet_caps"] else 0
feas = [
    ("Desk pool covers p95 attendance", ak["pool"] >= p95,
     f"pool {ak['pool']} vs p95 {p95:.0f} people" + ("" if ak["pool"] >= p95 else " — expect overflow on anchor days")),
    ("Largest meetings still fit a room", max_room >= 10,
     f"largest remaining room seats {max_room}; p95 meeting ≈ 10–12 seats"),
    ("Occupant density within 1 person / 5 m²", ak["peak_present"] <= ak["area_total"] / 5,
     f"peak {ak['peak_present']} people on {ak['area_total']} m²"),
    ("Focus supply meets modelled demand", sum(r['cap'] for r in alt_sim['rooms'] if r['cat'] == 'focus') >= max(4, int(ss.headcount * ss.hybrid / 100 * .12)),
     "focus seats vs expected daily focus-block demand"),
]
feas_pass = sum(1 for _, ok, _ in feas if ok)

s1, s2 = st.columns([1.7, 1])
with s1:
    st.markdown(
        "<div class='glass'><span class='stamp'>SIMULATED ESTIMATE · NOT GUARANTEED</span>"
        "<div class='savings-grid'>"
        f"<div class='sav-cell'><div class='sav-val'>{ak['released']:.0f} m²</div><div class='sav-lab'>space releasable</div></div>"
        f"<div class='sav-cell'><div class='sav-val'>€{rent_yr:,.0f}</div><div class='sav-lab'>rent / year</div></div>"
        f"<div class='sav-cell'><div class='sav-val'>€{energy_yr:,.0f}</div><div class='sav-lab'>energy / year</div></div>"
        f"<div class='sav-cell'><div class='sav-val'>{co2_yr:.1f} t</div><div class='sav-lab'>CO₂e / year</div></div>"
        "</div><p style='font-size:.72rem;color:#8fa6bd;margin-top:.6rem'>"
        f"Based on {int(ss.days)} simulated workday(s) at seed {int(ss.seed)}, €{float(ss.price):.2f}/kWh, "
        f"€{int(ss.rent)}/m²/month, 250 working days, 0.32 kg CO₂e/kWh. Real buildings vary — validate with a pilot.</p></div>",
        unsafe_allow_html=True)
with s2:
    st.markdown("<div class='glass'><b>Allocation feasibility</b> "
                f"<span class='chip {'ok' if feas_pass == len(feas) else 'warn'}'>{feas_pass}/{len(feas)} checks pass</span>",
                unsafe_allow_html=True)
    st.markdown("".join(
        f"<div class='feas-item'><span class='feas-ico' style='color:{GREEN if ok else AMBER}'>"
        f"{'✓' if ok else '⚠'}</span><span><b>{name}</b><br><span style='color:#8fa6bd;font-size:.7rem'>{detail}</span></span></div>"
        for name, ok, detail in feas) + "</div>", unsafe_allow_html=True)

report = dict(
    product="SpacePulse", generated="2026-12-14",
    disclaimer="All figures are SIMULATED estimates on synthetic data — not guaranteed savings.",
    scenario=dict(floor=ss.floor, strategy=alt_name, headcount=int(ss.headcount),
                  hybrid_attendance_pct=int(ss.hybrid), desk_ratio=float(ss.ratio),
                  meeting_intensity=float(ss.intensity), noshow_pct=int(ss.noshow),
                  rooms_converted=int(ss.convert), ghost_release=bool(ss.release),
                  hvac_setback=bool(ss.setback), seed=int(ss.seed), days=int(ss.days)),
    baseline_kpis={k: (round(v, 4) if isinstance(v, float) else v) for k, v in bk.items() if not isinstance(v, list)},
    alternative_kpis={k: (round(v, 4) if isinstance(v, float) else v) for k, v in ak.items() if not isinstance(v, list)},
    simulated_savings=dict(released_m2=round(ak["released"], 1), rent_eur_yr=round(rent_yr),
                           energy_eur_yr=round(energy_yr), co2_tonnes_yr=round(co2_yr, 2)),
    feasibility=[dict(check=n, passed=bool(o), detail=d) for n, o, d in feas],
)
x1, x2 = st.columns(2)
x1.download_button("⬇ Export scenario report (JSON)", json.dumps(report, indent=2),
                   file_name="spacepulse_scenario_report.json", mime="application/json",
                   use_container_width=True)
merged = alt_sim["series"].groupby("bin").mean(numeric_only=True).round(4)
merged["baseline_energy"] = base_sim["series"].groupby("bin").energy.mean().round(4)
merged.index = BIN_LABELS
x2.download_button("⬇ Export simulation timeseries (CSV)", merged.to_csv(),
                   file_name="spacepulse_timeseries.csv", mime="text/csv", use_container_width=True)

# ------------------------------------------------------------
# 05 · Validation & trust
# ------------------------------------------------------------
section("05", "Validation & trust — the four tests this platform must pass", "trust")
repro_ok, repro_hash = reproducibility_check(ss.floor, alt_name, int(ss.headcount), int(ss.hybrid),
                                             float(ss.ratio), float(ss.intensity), int(ss.noshow),
                                             int(ss.convert), bool(ss.release), bool(ss.setback), int(ss.seed))
cvr2 = cv_validation(int(ss.seed), int(ss.cv_area))
fc_meet = fc["meeting"]
tests = [
    ("Occupancy estimation", f"{cvr2['acc']:.1%}", cvr2["acc"] >= .85,
     f"CV blob counts vs ground truth on {cvr2['frames']} synthetic frames · MAE {cvr2['mae']:.2f} people"),
    ("Forecast error", f"MAPE {fc_meet['mape']:.0%}", fc_meet["mape"] <= .25,
     f"Meeting-room demand, held-out week · MAE {fc_meet['mae']:.1f} people · R² {fc_meet['r2']:.2f}"),
    ("Allocation feasibility", f"{feas_pass}/{len(feas)}", feas_pass == len(feas),
     "Desk coverage at p95, room fit, density code, focus supply — computed from this scenario"),
    ("Reproducibility", "IDENTICAL" if repro_ok else "DRIFT", repro_ok,
     f"Two independent SimPy runs, seed {int(ss.seed)} → SHA-256 {repro_hash}… {'matches' if repro_ok else 'differs'}"),
]
st.markdown("<div class='test-grid'>" + "".join(
    f"<div class='test-card'><div class='test-name'>{n}</div><div class='test-val'>{v}</div>"
    f"<span class='chip {'ok' if ok else 'warn'}'>{'PASS' if ok else 'REVIEW'}</span>"
    f"<div class='test-detail' style='margin-top:.4rem'>{d}</div></div>"
    for n, v, ok, d in tests) + "</div>", unsafe_allow_html=True)
st.markdown("<div class='privacy-strip'>🔒 <b>Privacy by design.</b> Synthetic demo data only. The vision layer counts "
            "anonymized silhouettes — no facial recognition, no biometrics, no persistent individual IDs. Agents in the "
            "simulation are ephemeral and dissolve at day end; only aggregate counts are stored. Built for facilities "
            "teams and property managers who need utilization truth without surveillance.</div>",
            unsafe_allow_html=True)

st.markdown("<div class='footer'>SPACEPULSE · SimPy discrete-event engine · OpenCV occupancy estimation · ridge demand "
            "forecasting · Plotly floor telemetry · Streamlit control deck<br>"
            "All occupancy, bookings and savings on this page are <b>synthetic and simulated</b> — estimates for "
            "exploration, never guaranteed outcomes. © 2026 SpacePulse demo.</div>", unsafe_allow_html=True)