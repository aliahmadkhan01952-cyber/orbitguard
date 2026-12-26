import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components
import xgboost as xgb
from plotly.subplots import make_subplots

from train import avg_precision, build_features

HIGH = -6.0

ACCENT, VIOLET, RED, GREEN, AMBER = "#38bdf8", "#a78bfa", "#fb7185", "#34d399", "#fbbf24"
ACCENT, VIOLET, RED, GREEN, AMBER = "#38bdf8", "#a78bfa", "#fb7185", "#34d399", "#fbbf24"
_ax = dict(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,.28)", ticks="outside", tickcolor="rgba(255,255,255,.28)",
           tickfont=dict(size=11, color="#94a3b8"), title=dict(font=dict(size=12, color="#94a3b8")), automargin=True)
pio.templates["og"] = go.layout.Template(layout=dict(
    font=dict(color="#cbd5e1", family="Inter, sans-serif", size=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[ACCENT, RED, AMBER, GREEN, VIOLET], xaxis=_ax,
    yaxis=dict(_ax, showgrid=True, gridcolor="rgba(255,255,255,.08)", gridwidth=1, linecolor="rgba(0,0,0,0)", ticks=""),
    title=dict(font=dict(size=13, color="#e2e8f0", family="JetBrains Mono, monospace"), x=0, xanchor="left"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#cbd5e1")),
    hoverlabel=dict(bgcolor="#0b1222", font_color="#e2e8f0", bordercolor="rgba(255,255,255,.25)", font_size=12)))
pio.templates.default = "og"
px.defaults.template = "og"
_plotly_chart = st.plotly_chart
st.plotly_chart = lambda *args, **kw: _plotly_chart(*args, **{"theme": None, **kw})

@st.cache_resource
def hero_uris():
    """Optional photos: hero.jpg, hero1.jpg, hero2.jpg ... (or a photos/ folder) next to app.py. Returns small data URIs."""
    import base64
    import glob
    import io

    from PIL import Image
    d = os.path.dirname(os.path.abspath(__file__))
    files = sorted(f for ext in ("jpg", "jpeg", "png", "webp") for pat in (f"hero*.{ext}", f"photos/*.{ext}")
                   for f in glob.glob(os.path.join(d, pat)))
    out = []
    for p in files[:8]:
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((1400, 1400))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=72, optimize=True)
            out.append("data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode())
        except Exception:
            pass
    return out


HERO = hero_uris()

st.set_page_config(page_title="OrbitGuard", page_icon="🛰️", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
html,body,.stApp,.stMarkdown,p,label,h1,h2,h3,h4,button,input,textarea{font-family:'Inter',system-ui,sans-serif}
.stApp{background:linear-gradient(180deg,#071433 0%,#0b1d44 60%,#0d2250 100%);color:#e2e8f0}
.stApp::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background-size:cover;background-position:center}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background-image:radial-gradient(1px 1px at 207px 338px,rgba(255,255,255,0.52),transparent),radial-gradient(1.4px 1px at 192px 303px,rgba(255,255,255,0.53),transparent),radial-gradient(1.4px 1px at 24px 49px,rgba(255,255,255,0.72),transparent),radial-gradient(1px 1px at 51px 287px,rgba(255,255,255,0.71),transparent),radial-gradient(1.4px 1px at 119px 327px,rgba(255,255,255,0.81),transparent),radial-gradient(1px 1.4px at 304px 208px,rgba(255,255,255,0.52),transparent),radial-gradient(1px 1px at 290px 73px,rgba(255,255,255,0.64),transparent),radial-gradient(1px 1.4px at 65px 297px,rgba(255,255,255,0.65),transparent),radial-gradient(1.4px 1px at 57px 302px,rgba(255,255,255,0.79),transparent),radial-gradient(1px 1px at 54px 285px,rgba(255,255,255,0.86),transparent),radial-gradient(1.4px 1px at 321px 110px,rgba(255,255,255,0.75),transparent),radial-gradient(1.4px 1px at 165px 243px,rgba(255,255,255,0.79),transparent),radial-gradient(1px 1px at 158px 132px,rgba(255,255,255,0.90),transparent),radial-gradient(1.4px 1px at 46px 299px,rgba(255,255,255,0.65),transparent),radial-gradient(1px 1px at 234px 152px,rgba(255,255,255,0.80),transparent),radial-gradient(1px 1px at 267px 219px,rgba(255,255,255,0.58),transparent),radial-gradient(1px 1px at 255px 220px,rgba(255,255,255,0.52),transparent),radial-gradient(1.4px 1px at 290px 298px,rgba(255,255,255,0.89),transparent),radial-gradient(1px 1px at 184px 309px,rgba(255,255,255,0.75),transparent),radial-gradient(1px 1px at 52px 143px,rgba(255,255,255,0.74),transparent),radial-gradient(1.4px 1px at 36px 163px,rgba(255,255,255,0.82),transparent),radial-gradient(1.4px 1px at 150px 202px,rgba(255,255,255,0.94),transparent),radial-gradient(1px 1px at 241px 186px,rgba(255,255,255,0.58),transparent),radial-gradient(1px 1px at 35px 116px,rgba(255,255,255,0.88),transparent),radial-gradient(1px 1.4px at 131px 208px,rgba(255,255,255,0.70),transparent),radial-gradient(1px 1px at 90px 234px,rgba(255,255,255,0.70),transparent),radial-gradient(1px 1px at 225px 286px,rgba(255,255,255,0.64),transparent),radial-gradient(1px 1px at 354px 199px,rgba(255,255,255,0.98),transparent),radial-gradient(1px 1px at 185px 159px,rgba(255,255,255,0.62),transparent),radial-gradient(1px 1px at 501px 191px,rgba(255,255,255,0.63),transparent),radial-gradient(1px 1px at 434px 552px,rgba(255,255,255,0.68),transparent),radial-gradient(1.4px 1px at 133px 532px,rgba(255,255,255,0.98),transparent),radial-gradient(1.4px 1.4px at 60px 472px,rgba(255,255,255,0.95),transparent),radial-gradient(1.4px 1.4px at 406px 412px,rgba(255,255,255,0.70),transparent),radial-gradient(1px 1px at 415px 68px,rgba(255,255,255,0.60),transparent),radial-gradient(1px 1px at 171px 117px,rgba(255,255,255,0.67),transparent),radial-gradient(1px 1px at 5px 159px,rgba(255,255,255,0.77),transparent),radial-gradient(1px 1.4px at 31px 77px,rgba(255,255,255,0.94),transparent),radial-gradient(1.4px 1px at 157px 263px,rgba(255,255,255,0.98),transparent),radial-gradient(1.4px 1px at 490px 130px,rgba(255,255,255,0.56),transparent),radial-gradient(1px 1px at 496px 500px,rgba(255,255,255,0.66),transparent),radial-gradient(1px 1px at 355px 276px,rgba(255,255,255,0.74),transparent),radial-gradient(1.4px 1px at 533px 28px,rgba(255,255,255,0.60),transparent),radial-gradient(1.4px 1px at 155px 32px,rgba(255,255,255,0.88),transparent),radial-gradient(1px 1.4px at 98px 272px,rgba(255,255,255,0.76),transparent),radial-gradient(1px 1px at 233px 550px,rgba(255,255,255,0.77),transparent),radial-gradient(1.4px 1px at 233px 204px,rgba(255,255,255,0.90),transparent),radial-gradient(1px 1.4px at 237px 209px,rgba(255,255,255,0.76),transparent),radial-gradient(1px 1.4px at 34px 33px,rgba(255,255,255,0.90),transparent),radial-gradient(1px 1px at 203px 357px,rgba(255,255,255,0.72),transparent),
 radial-gradient(900px 500px at 12% -5%,rgba(56,189,248,.16),transparent),radial-gradient(800px 460px at 100% 10%,rgba(167,139,250,.16),transparent);
 background-size:360px 360px,560px 560px,100% 100%,100% 100%;background-repeat:repeat,repeat,no-repeat,no-repeat;animation:tw 7s ease-in-out infinite alternate}
@keyframes tw{from{opacity:.45}to{opacity:1}}
[data-testid="stAppViewContainer"],[data-testid="stSidebar"]{position:relative;z-index:1}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.block-container{padding-top:1.2rem;max-width:1220px;animation:fade .45s ease}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes flow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(251,113,133,.4)}50%{box-shadow:0 0 0 12px rgba(251,113,133,0)}}
@keyframes kb{from{transform:scale(1) translate(0,0)}to{transform:scale(1.14) translate(-2.2%,-1.6%)}}
iframe{border:none!important;background:transparent!important;border-radius:0;box-shadow:none}
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#07101f,#14285a,#2b2a7a,#4c2a8a);background-size:240% 240%;animation:flow 14s ease infinite;
 border:1px solid rgba(255,255,255,.1);border-radius:24px;padding:38px 42px;margin-bottom:24px}
.hero .t{font-size:2.2rem;font-weight:800;color:#fff;line-height:1.15;letter-spacing:-.02em}
.hero .s{margin-top:12px;color:#bfdbfe;font-size:1.05rem;max-width:720px}
.banner{position:relative;overflow:hidden;border-radius:22px;margin:2px 0 16px;padding:22px 26px;border:1px solid rgba(255,255,255,.14);box-shadow:0 22px 50px -24px #000}
.bimg{position:absolute;inset:-6%;background:linear-gradient(120deg,#0b1d44,#1b3a8a,#3b3fc4);background-size:cover;background-position:center;animation:kb 36s ease-in-out infinite alternate}
.bshade{position:absolute;inset:0;background:linear-gradient(90deg,rgba(4,9,24,.85),rgba(4,9,24,.4) 65%,rgba(4,9,24,.12))}
.ph{position:relative;display:flex;align-items:center;gap:14px;margin:0}
.ph .pi{width:50px;height:50px;border-radius:15px;display:flex;align-items:center;justify-content:center;font-size:25px;background:linear-gradient(135deg,#0ea5e9,#6366f1);box-shadow:0 8px 24px rgba(56,189,248,.35)}
.ph .pt{font-size:1.75rem;font-weight:800;letter-spacing:-.02em;color:#fff}
.sec{font:600 .74rem 'JetBrains Mono',monospace;letter-spacing:.16em;text-transform:uppercase;color:#7dd3fc;margin:22px 0 8px}
.card{position:relative;border:1px solid rgba(255,255,255,.1);background:rgba(8,16,40,.62);backdrop-filter:blur(14px);border-radius:18px;padding:18px 20px;height:100%;
 border-top:3px solid var(--tone,#38bdf8);transition:transform .18s,box-shadow .18s;box-shadow:0 14px 34px -18px #000}
.card:hover{transform:translateY(-4px);box-shadow:0 16px 36px -14px rgba(56,189,248,.35)}
.card .ic{position:absolute;right:16px;top:14px;font-size:1.5rem}
.card .lbl{font:600 .68rem 'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:.12em;color:#94a3b8}
.card .val{font-size:1.9rem;font-weight:800;margin-top:6px;letter-spacing:-.02em;color:#fff}
.card .sub{font-size:.85rem;color:#94a3b8;margin-top:2px}
.step .n{display:inline-flex;width:34px;height:34px;align-items:center;justify-content:center;border-radius:11px;background:linear-gradient(135deg,#0ea5e9,#6366f1);color:#fff;font-weight:800;margin-bottom:10px}
.verdict{border-radius:18px;padding:18px 22px;margin:6px 0 14px;backdrop-filter:blur(10px)}
.verdict.hi{background:rgba(251,113,133,.12);border:1px solid rgba(251,113,133,.55);animation:pulse 2.4s infinite}
.verdict.lo{background:rgba(52,211,153,.1);border:1px solid rgba(52,211,153,.5)}
.verdict .h{font-size:1.25rem;font-weight:800;color:#fff}
.chip{display:inline-block;padding:6px 14px;border-radius:999px;background:rgba(56,189,248,.12);border:1px solid rgba(56,189,248,.4);font-size:.84rem;margin:0 8px 10px 0;font-weight:500;color:#bae6fd}
.muted{color:#94a3b8;font-size:.88rem}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:13px;padding:.55rem 1.1rem;font-weight:600;border:1px solid rgba(56,189,248,.45);background:rgba(8,16,40,.6);color:#e2e8f0;transition:all .18s}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{transform:translateY(-2px);border-color:#38bdf8;box-shadow:0 8px 24px rgba(56,189,248,.28);color:#fff}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid^="stBaseButton-primary"]{background:linear-gradient(135deg,#0ea5e9,#6366f1)!important;color:#fff!important;border:none!important;box-shadow:0 8px 24px rgba(56,189,248,.35)}
button[data-baseweb="tab"]{font-weight:700;font-size:.98rem;border-radius:12px 12px 0 0;padding:10px 18px;color:#94a3b8}
button[data-baseweb="tab"][aria-selected="true"]{color:#fff}
[data-baseweb="tab-highlight"]{background:#38bdf8;height:3px;border-radius:3px;box-shadow:0 0 12px #38bdf8}
[data-baseweb="tab-border"]{background:rgba(255,255,255,.1)}
[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:12px!important;background:rgba(8,16,40,.7)!important}
[data-testid="stSlider"] [role="slider"]{background:#38bdf8;border-color:#38bdf8;box-shadow:0 0 12px #38bdf8}
[data-testid="stFileUploaderDropzone"]{border:2px dashed rgba(56,189,248,.5);border-radius:20px;padding:30px;background:rgba(56,189,248,.05);transition:all .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:rgba(56,189,248,.12);border-color:#38bdf8}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{border:1px solid rgba(255,255,255,.1);border-radius:18px;padding:6px;background:rgba(8,16,40,.55);backdrop-filter:blur(10px);overflow:hidden}
[data-testid="stExpander"]{border-radius:14px;background:rgba(8,16,40,.5)}
[data-testid="stMain"] div[role="radiogroup"]{gap:8px;flex-wrap:wrap}
[data-testid="stMain"] div[role="radiogroup"] label{border:1px solid rgba(255,255,255,.14);border-radius:999px;padding:7px 16px;background:rgba(8,16,40,.6);transition:all .15s}
[data-testid="stMain"] div[role="radiogroup"] label>div:first-child{display:none}
[data-testid="stMain"] div[role="radiogroup"] label:hover{border-color:#38bdf8}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#0ea5e9,#6366f1);border-color:transparent}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked) *{color:#fff!important}
[data-testid="stSidebar"]{background:rgba(5,9,18,.88);backdrop-filter:blur(18px);border-right:1px solid rgba(255,255,255,.08)}
[data-testid="stSidebar"] *{color:#e0e7ff}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.1)}
.brand{display:flex;align-items:center;gap:12px;margin:4px 0 4px}
.brand .lg{width:44px;height:44px;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:23px;background:linear-gradient(135deg,#0ea5e9,#a78bfa);box-shadow:0 8px 24px rgba(56,189,248,.5)}
.brand .nm{font-size:1.3rem;font-weight:800;color:#fff!important}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:4px}
[data-testid="stSidebar"] div[role="radiogroup"] label{width:100%;padding:11px 14px;border-radius:13px;transition:all .15s;margin:0}
[data-testid="stSidebar"] div[role="radiogroup"] label>div:first-child{display:none}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.08);transform:translateX(3px)}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#0ea5e9,#6366f1);box-shadow:0 8px 22px rgba(56,189,248,.4)}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) *{color:#fff!important;font-weight:700}
.sb-card{border:1px solid rgba(255,255,255,.12);background:rgba(255,255,255,.05);border-radius:16px;padding:14px;font-size:.84rem}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#34d399;margin-right:7px;box-shadow:0 0 10px #34d399}
.hh{display:flex;gap:26px;align-items:center;min-height:72vh;padding:10px 6px;margin-bottom:8px}
.hh .hl{flex:1.3;min-width:0}.hh .hr{flex:.9;display:flex;flex-direction:column;align-items:center;gap:14px}
.hh .tag{display:inline-flex;align-items:center;gap:8px;font:600 10px 'JetBrains Mono',monospace;letter-spacing:.16em;color:#7dd3fc}
.hh .ht{margin:12px 0 10px;font-size:clamp(1.8rem,3.6vw,2.9rem);line-height:1.08;font-weight:800;letter-spacing:-.025em;color:#fff;text-shadow:0 2px 6px rgba(0,0,0,.9),0 6px 30px rgba(0,0,0,.7)}
.hh .hs{color:#dbeafe;font-size:1.05rem;line-height:1.55;max-width:560px;text-shadow:0 1px 4px rgba(0,0,0,.95),0 3px 16px rgba(0,0,0,.8)}
.hh .hst{display:flex;gap:12px;margin-top:20px;flex-wrap:wrap}
.hh .hst div{min-width:120px;background:rgba(5,12,32,.28);backdrop-filter:blur(4px);border:1px solid rgba(255,255,255,.22);border-radius:14px;padding:11px 14px}
.hh .hst b{display:block;font-size:1.45rem;color:#fff}.hh .hst span{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#bae6fd}
.hh .dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#34d399;box-shadow:0 0 12px #34d399;animation:blink 1.6s infinite}
@keyframes blink{50%{opacity:.3}}@keyframes spin{to{transform:rotate(360deg)}}@keyframes ping{0%{transform:scale(.4);opacity:.95}100%{transform:scale(2.6);opacity:0}}
.radar{position:relative;width:min(290px,100%);aspect-ratio:1}
.radar .core{position:absolute;inset:35%;border-radius:50%;background:radial-gradient(circle at 35% 30%,#7cc4ff,#1565c0 55%,#0a2f6a);box-shadow:0 0 40px rgba(56,189,248,.7),inset -8px -8px 18px rgba(0,0,0,.45)}
.radar .orb{position:absolute;border:1px dashed rgba(125,211,252,.55);border-radius:50%;animation:spin 16s linear infinite}
.radar .o1{inset:15%}.radar .o2{inset:3%;animation-duration:24s;animation-direction:reverse;border-color:rgba(251,113,133,.5)}
.radar .orb b{position:absolute;left:50%;top:0;width:11px;height:11px;margin:-5.5px 0 0 -5.5px;border-radius:50%;background:#7dd3fc;box-shadow:0 0 16px #7dd3fc}
.radar .o2 b{background:#fb7185;box-shadow:0 0 16px #fb7185}
.radar .o1 em{position:absolute;left:50%;top:0;font-style:normal;font-size:24px;margin:-14px 0 0 -12px;animation:spin 16s linear infinite reverse}
.radar .cap{position:absolute;right:9%;top:21%;width:16px;height:16px;margin:-8px;border-radius:50%;border:2px solid #fde047;animation:ping 2s ease-out infinite}
.radar .capl{position:absolute;right:-2%;top:8%;font:600 9px 'JetBrains Mono',monospace;letter-spacing:.1em;color:#fef08a;text-shadow:0 1px 8px #000}
.hh .ev{width:100%;max-width:290px;background:rgba(5,12,32,.3);backdrop-filter:blur(4px);border:1px solid rgba(255,255,255,.22);border-radius:16px;padding:14px 16px}
.hh .ev .k{font:600 10px 'JetBrains Mono',monospace;letter-spacing:.14em;color:#bae6fd}.hh .ev .n{margin:5px 0 0;font-weight:700;color:#fff}
.hh .ev .c{font-size:1.9rem;font-weight:800;color:#fda4af}
.hh .bar{height:6px;border-radius:99px;background:rgba(255,255,255,.16);margin-top:6px;overflow:hidden}.hh .bar i{display:block;height:100%;background:linear-gradient(90deg,#fbbf24,#fb7185)}
@media(max-width:850px){.hh{flex-direction:column;padding:24px}}
.banner{background:rgba(5,12,32,.5);backdrop-filter:blur(10px)}.bimg,.bshade{display:none}
.card{background:rgba(6,14,36,.76)}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:rgba(6,14,36,.76)}
[data-testid="stFileUploaderDropzone"]{background:rgba(6,14,36,.72)}
[data-testid="stExpander"]{background:rgba(6,14,36,.72)}
[data-baseweb="input"],[data-baseweb="select"]>div{background:rgba(6,14,36,.8)!important}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{text-shadow:0 2px 10px rgba(0,0,0,.7)}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,[data-testid="stCaptionContainer"]{text-shadow:0 1px 8px rgba(0,0,0,.75)}
/* flat, box-free look */
.card{background:none!important;border:none;border-top:2px solid var(--tone,#38bdf8);border-radius:0;box-shadow:none;backdrop-filter:none;padding:12px 4px 0 0}
.card:hover{transform:none;box-shadow:none}
.card .val{font-size:2rem}
.step .n{background:none;width:auto;height:auto;font-size:1.7rem;color:#38bdf8;margin-bottom:2px;justify-content:flex-start}
.chip{background:none;border:none;padding:0 18px 0 0;margin:0 0 10px;color:#bae6fd;font-weight:600}
.chip:before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;background:#38bdf8;margin-right:8px}
.banner{background:none;border:none;box-shadow:none;backdrop-filter:none;padding:4px 0 2px;margin:0 0 8px;border-radius:0}
.ph .pt{font-size:2.1rem}
.verdict{background:none!important;border:none;border-left:3px solid;border-radius:0;box-shadow:none;animation:none;backdrop-filter:none;padding:4px 0 4px 16px;margin:6px 0 14px}
.verdict.hi{border-left-color:#fb7185}.verdict.lo{border-left-color:#34d399}
.hh .hst div,.hh .ev{background:none!important;border:none;border-left:2px solid rgba(255,255,255,.4);border-radius:0;backdrop-filter:none;padding:2px 0 2px 14px;min-width:0}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:none!important;border:none;box-shadow:none;padding:0;backdrop-filter:none;border-radius:0}
[data-testid="stExpander"],[data-testid="stExpander"] details{background:none!important;border:none!important;border-bottom:1px solid rgba(255,255,255,.18)!important;border-radius:0!important}
[data-baseweb="input"],[data-baseweb="select"]>div{background:transparent!important;border:none!important;border-bottom:1px solid rgba(255,255,255,.4)!important;border-radius:0!important}
[data-testid="stFileUploaderDropzone"]{background:transparent;border:1px dashed rgba(255,255,255,.45);border-radius:6px}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{background:transparent!important;border:none!important;
 border-bottom:1px solid rgba(255,255,255,.55)!important;border-radius:0!important;box-shadow:none!important;padding:.4rem .15rem;color:#fff}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{transform:none;border-bottom-color:#38bdf8!important;color:#7dd3fc}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid^="stBaseButton-primary"]{background:transparent!important;border:none!important;
 border-bottom:2px solid #38bdf8!important;border-radius:0!important;box-shadow:none!important;color:#7dd3fc!important;font-weight:700}
[data-testid="stMain"] div[role="radiogroup"] label{border:none;border-bottom:2px solid transparent;border-radius:0;background:none;padding:4px 2px;margin-right:16px}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked){background:none!important;border-bottom-color:#38bdf8}
[data-testid="stSidebar"]{background:rgba(4,9,24,.4);backdrop-filter:blur(6px);border-right:none}
.brand .lg{display:none}
[data-testid="stSidebar"] div[role="radiogroup"] label{padding:9px 6px 9px 14px;border-radius:0;border-left:2px solid transparent}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:none;border-left-color:rgba(255,255,255,.45);transform:none}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:none!important;box-shadow:none!important;border-left-color:#38bdf8}
iframe{color-scheme:dark!important}
/* clear, modern buttons */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{background:rgba(255,255,255,.07)!important;
 border:1.5px solid rgba(255,255,255,.6)!important;border-radius:999px!important;padding:.55rem 1.5rem!important;color:#fff!important;
 font-weight:600;box-shadow:none!important;transition:all .18s}
.stButton>button p,.stDownloadButton>button p,[data-testid="stFormSubmitButton"]>button p{color:inherit!important;margin:0}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{background:rgba(56,189,248,.2)!important;
 border-color:#38bdf8!important;color:#fff!important;transform:translateY(-2px);box-shadow:0 10px 22px -10px rgba(56,189,248,.8)!important}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid^="stBaseButton-primary"]{background:linear-gradient(135deg,#0ea5e9,#6366f1)!important;
 border:none!important;border-radius:999px!important;color:#fff!important;font-weight:700;padding:.6rem 1.6rem!important;
 box-shadow:0 10px 24px -8px rgba(14,165,233,.85)!important}
button[kind="primary"]:hover,button[kind="primaryFormSubmit"]:hover,[data-testid^="stBaseButton-primary"]:hover{filter:brightness(1.12);color:#fff!important;
 transform:translateY(-2px);box-shadow:0 14px 28px -8px rgba(14,165,233,.95)!important;background:linear-gradient(135deg,#0ea5e9,#6366f1)!important}
</style>""", unsafe_allow_html=True)



TONES = [("Critical", RED), ("Missed", RED), ("False", AMBER), ("Alert", AMBER), ("Caught", GREEN)]


def card(label, value, sub=""):
    tone = next((c for k, c in TONES if k.lower() in label.lower()), ACCENT)
    return (f'<div class="card" style="--tone:{tone}"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def head(icon, title):
    st.markdown(f'<div class="banner"><div class="ph"><div class="pt">{title}</div></div></div>', unsafe_allow_html=True)


def verdict(alert, p=None):
    extra = f" ({p:.0%} estimated chance)" if p is not None else ""
    if alert:
        return ('<div class="verdict hi"><div class="h">High risk' + extra + '</div>'
                'Recommended: prioritise this event for analyst review and prepare a manoeuvre plan.</div>')
    return ('<div class="verdict lo"><div class="h">Low risk' + extra + '</div>'
            'Recommended: continue routine monitoring.</div>')


@st.cache_resource
def load(stamp):  # stamp = file time, so a replaced model.joblib is reloaded
    return joblib.load("model.joblib")


try:
    D = load(os.path.getmtime("model.joblib"))
except FileNotFoundError:
    st.error("model.joblib not found. Add it next to app.py (created by train.py).")
    st.stop()
CORE = {"model", "X", "y", "proba", "flag", "baseline", "per_fold", "metrics", "thr",
        "history", "importance", "meta"}
if CORE - set(D):
    st.error("model.joblib is outdated (missing: " + ", ".join(sorted(CORE - set(D))) + "). "
             "Run the latest train.py and replace model.joblib.")
    st.stop()

X, y, P, FLAG, base = D["X"], D["y"], D["proba"], D["flag"], D["baseline"]
M, meta, THR, model = D["metrics"], D["meta"], D["thr"], D["model"]
COLS = D.get("columns", list(X.columns))
HAS_QUICK = all(k in D for k in ("compact", "feats", "thr_c", "defaults", "bounds"))
B, XG = M["baseline"], M["xgboost"]

def make_example():
    """Rebuild a small real-data example (25 events) from the events saved inside model.joblib."""
    ids = list(y.index[y >= HIGH][:5]) + list(y.index[y < HIGH][:20])
    ex = D["history"][D["history"].event_id.isin(ids)].reset_index(drop=True)
    last = ex.sort_values("time_to_tca").groupby("event_id").head(1).index
    extra = [c for c in X.columns if c not in ("event_id", "time_to_tca", "risk", "n_messages", "risk_change", "risk_max")]
    vals = X.loc[ex.loc[last, "event_id"].values, extra].reset_index(drop=True)
    for c in extra:
        ex[c] = np.nan
        ex.loc[last, c] = vals[c].values
    return ex


EXAMPLE = D["example"] if "example" in D else make_example()
_ids = [i for i in EXAMPLE.event_id.unique() if i in y.index]  # add each event's real final risk (for validation)
EXAMPLE_FIN = pd.concat([EXAMPLE, pd.DataFrame({"event_id": _ids, "time_to_tca": 0.5, "risk": y.reindex(_ids).values})], ignore_index=True)


yb = (y >= HIGH).to_numpy()
p_arr = P.to_numpy()
PI_DATA = float(yb.mean())


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt_fit(p, t):
    """Platt scaling: calibrated = sigmoid(a * logit(p) + b), fitted by Newton steps."""
    x, a_, b_ = logit(p), 1.0, 0.0
    for _ in range(60):
        q = 1 / (1 + np.exp(-(a_ * x + b_)))
        w = q * (1 - q) + 1e-9
        g = np.array([((q - t) * x).sum(), (q - t).sum()])
        H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        s_ = np.linalg.solve(H, g)
        a_, b_ = a_ - s_[0], b_ - s_[1]
        if np.abs(s_).max() < 1e-9:
            break
    return a_, b_


CA, CB = platt_fit(p_arr, yb.astype(float))


def calibrate(p, prior=None):
    z = CA * logit(np.asarray(p, dtype=float)) + CB
    if prior is not None:  # shift to the operator's own base rate
        z = z + np.log(prior / (1 - prior)) - np.log(PI_DATA / (1 - PI_DATA))
    return 1 / (1 + np.exp(-z))


EDGES = np.unique(np.quantile(p_arr, np.linspace(0, 1, 9)))


def similar(p):
    """How often events with a similar score really were high-risk (ESA data, with a 95% range)."""
    i = int(np.clip(np.searchsorted(EDGES, p, side="right") - 1, 0, max(len(EDGES) - 2, 0)))
    m = (p_arr >= EDGES[i]) & (p_arr <= EDGES[min(i + 1, len(EDGES) - 1)])
    k, n = int(yb[m].sum()), int(m.sum())
    return (k, n) + wilson(k, n)


def rates(flag, truth=None):
    t = yb if truth is None else truth
    tp, fn = int((flag & t).sum()), int((~flag & t).sum())
    fp, tn = int((flag & ~t).sum()), int((~flag & ~t).sum())
    return tp / max(tp + fn, 1), fp / max(fp + tn, 1)


def f2_of(prec, rec):
    return 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0


def metr(t, flag, score):
    tp, fp, fn = int((t & flag).sum()), int((~t & flag).sum()), int((t & ~flag).sum())
    pr_, rc_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return np.array([pr_, rc_, f2_of(pr_, rc_), avg_precision(t, score)])


def boot_metrics(t, flag, score, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    n = len(t)
    out = np.array([metr(t[i], flag[i], score[i]) for i in (rng.integers(0, n, n) for _ in range(reps))])
    return metr(t, flag, score), np.percentile(out, 2.5, axis=0), np.percentile(out, 97.5, axis=0)


@st.cache_data
def boot_topk(n_events, fracs=(0.01, 0.02, 0.05, 0.10, 0.20), reps=200):
    rng, res = np.random.default_rng(1), {}
    for f in fracs:
        v = []
        for _ in range(reps):
            i = rng.integers(0, len(p_arr), len(p_arr))
            pp, yy = p_arr[i], yb[i]
            k = max(1, int(f * len(pp)))
            v.append(yy[np.argpartition(-pp, k - 1)[:k]].sum() / max(yy.sum(), 1))
        k = max(1, int(f * len(p_arr)))
        res[f] = (yb[np.argpartition(-p_arr, k - 1)[:k]].sum() / yb.sum(), *np.percentile(v, [2.5, 97.5]))
    return res


def read_any(up):
    comp = "zip" if up.name.lower().endswith(".zip") else "infer"
    try:
        return pd.read_csv(up, compression=comp)
    except Exception:
        up.seek(0)
        return pd.read_csv(up, sep=None, engine="python", compression=comp)


def prep(raw):
    """Features, scores and (when the file has finished events) the real final risk."""
    F = build_features(raw)
    if F.empty:
        return None
    pr = pd.Series(model.predict_proba(F.reindex(columns=COLS))[:, 1], index=F.index)
    srt = raw.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    fin = srt.groupby("event_id").tail(1).set_index("event_id")
    fin = fin[(fin.time_to_tca < 1) & np.isfinite(fin["risk"])]
    return F, pr, fin["risk"].reindex(F.index)


PAGES = ["Home", "Assess an event", "Score a file", "Explore events", "Performance", "Operator Lab", "Guide"]
st.session_state.setdefault("nav", PAGES[0])


def go_to(page):
    st.session_state["nav"] = page


with st.sidebar:
    st.markdown('<div class="brand"><div><div class="nm">OrbitGuard</div>'
                '<div class="muted">Collision risk assistant</div></div></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Menu", PAGES, key="nav", label_visibility="collapsed")

if HERO and page != PAGES[0]:  # every content page gets its own full-screen photo (Home has the slideshow)
    st.markdown('<style>.stApp::before{background-image:linear-gradient(180deg,rgba(4,9,24,.58),rgba(4,9,24,.86)),url("'
                + HERO[PAGES.index(page) % len(HERO)] + '");animation:kbg 44s ease-in-out infinite alternate}'
                '@keyframes kbg{from{transform:scale(1)}to{transform:scale(1.13) translate(-1.4%,-1%)}}</style>',
                unsafe_allow_html=True)
    st.write("")
    if st.get_option("theme.base") != "dark":
        st.warning("For the intended look, add .streamlit/config.toml (see README).")


def sty(f, h=340):
    f.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", title_font=dict(size=13), legend=dict(orientation="h", y=-0.18))
    return f


def gauge(p, thr):
    f = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if p >= thr else GREEN},
               "steps": [{"range": [0, thr * 100], "color": "rgba(16,185,129,.18)"},
                         {"range": [thr * 100, 100], "color": "rgba(239,68,68,.18)"}],
               "threshold": {"line": {"color": AMBER, "width": 4}, "value": thr * 100}}))
    f.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0))
    return f


def drivers(mdl, row, title="What pushed the score"):
    c = mdl.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    s = pd.Series(c, index=row.columns)
    s = s[s.abs().sort_values(ascending=False).head(8).index].sort_values()
    f = px.bar(s, orientation="h", color=(s > 0).map({True: "Raises risk", False: "Lowers risk"}),
               color_discrete_map={"Raises risk": RED, "Lowers risk": GREEN},
               labels={"value": "Effect on score", "index": "", "color": ""}, title=title)
    f.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
    return f


# ------------------------------------------------------------------ HOME
if page == PAGES[0]:
    here = os.path.dirname(os.path.abspath(__file__))

    def show_html(name, height, extra=None):
        p_ = os.path.join(here, name)
        if not os.path.exists(p_):
            return False
        html = open(p_, encoding="utf-8").read()
        vals = {"__EVENTS__": f"{meta['events']:,}", "__HIGH__": str(meta["high"]), "__AP__": f"{XG['ap']:.2f}",
                "__BASEAP__": f"{B['ap']:.2f}", "__TOP__": str(P.idxmax()), "__CHANCE__": f"{P.max() * 100:.0f}", **(extra or {})}
        for k_, v_ in vals.items():
            html = html.replace(k_, v_)
        if hasattr(st, "iframe"):
            st.iframe(html, height=height)
        else:
            components.html(html, height=height)
        return True

    if HERO:  # full-screen, animated photo background for the whole Home page
        n_ = len(HERO)
        scrim = "linear-gradient(90deg,rgba(4,9,24,.55),rgba(4,9,24,0) 62%),linear-gradient(180deg,rgba(4,9,24,.12),rgba(4,9,24,.5))"
        seg, fr = 100 / n_, []
        for k_ in range(n_):
            s_ = k_ * seg
            fr.append(f"{s_:.2f}%{{background-image:{scrim},var(--i{k_});opacity:0;transform:scale(1)}}")
            fr.append(f"{s_ + .08 * seg:.2f}%{{opacity:1}}{s_ + .90 * seg:.2f}%{{opacity:1}}")
            fr.append(f"{s_ + seg - .02:.2f}%{{background-image:{scrim},var(--i{k_});opacity:0;transform:scale(1.12)}}")
        vars_ = "".join(f'--i{k_}:url("{u_}");' for k_, u_ in enumerate(HERO))
        st.markdown(f"<style>.stApp::before{{{vars_}animation:hshow {n_ * 13}s linear infinite}}"
                    f"@keyframes hshow{{{''.join(fr)}100%{{opacity:0}}}}</style>", unsafe_allow_html=True)
    st.markdown(f'''<div class="hh"><div class="hl"><div class="tag"><span class="dot"></span>REAL SATELLITE DATA · ESA</div>
<div class="ht">Spot dangerous satellite close approaches early</div>
<div class="hs">OrbitGuard estimates the chance that a debris encounter ends up high-risk, using only warnings from 2+ days before the closest approach.</div>
<div class="hst"><div><b>{meta["events"]:,}</b><span>Events</span></div><div><b>{meta["high"]}</b><span>High-risk</span></div>
<div><b>{XG["ap"]:.2f}</b><span>Ranking (base {B["ap"]:.2f})</span></div></div></div>
<div class="hr"><div class="radar"><div class="orb o2"><b></b></div><div class="orb o1"><b></b></div><div class="core"></div>
<div class="cap"></div><div class="capl">CLOSE APPROACH</div></div>
<div class="ev"><div class="k">HIGHEST-RISK EVENT IN DATA</div><div class="n">Event {P.idxmax()}</div><div class="c">{P.max() * 100:.0f}%</div>
<div class="muted">estimated chance of a high-risk outcome</div><div class="bar"><i style="width:{P.max() * 100:.0f}%"></i></div></div></div></div>''',
                unsafe_allow_html=True)
    st.markdown('<div class="sec">Live orbit view</div>', unsafe_allow_html=True)
    show_html("globe.html", 480)
    st.write("")
    c = st.columns(4)
    c[0].markdown(card("Events analysed", f"{meta['events']:,}", "real close approaches"), unsafe_allow_html=True)
    c[1].markdown(card("High-risk events", f"{meta['high']}", "less than 1% of all events"), unsafe_allow_html=True)
    c[2].markdown(card("Ranking quality", f"{XG['ap']:.2f}", f"avg precision, baseline {B['ap']:.2f}"), unsafe_allow_html=True)
    c[3].markdown(card("Alert precision", f"{XG['precision']:.0%}", f"baseline {B['precision']:.0%}"), unsafe_allow_html=True)
    st.write("")
    st.subheader("How it works")
    s = st.columns(3)
    for col, n, t, d in zip(s, "123", ["Collect warnings", "Score the risk", "Prioritise"],
            ["Satellite tracking sends updating warning messages for each close approach.",
             "The model reads the warnings from 2+ days before and estimates the chance of a high-risk outcome.",
             "Analysts get a ranked alert list with the reasons behind every score."]):
        col.markdown(f'<div class="card step"><div class="n">{n}</div><div style="font-weight:700">{t}</div>'
                     f'<div class="muted">{d}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Start here")
    b = st.columns(3)
    b[0].button("Assess one event", on_click=go_to, args=(PAGES[1],), width="stretch", type="primary")
    b[1].button("Score a whole file", on_click=go_to, args=(PAGES[2],), width="stretch")
    b[2].button("Explore real events", on_click=go_to, args=(PAGES[3],), width="stretch")
    st.write("")
    st.subheader("Highest-risk events in the data")
    top = pd.DataFrame({"Chance of high risk": P * 100, "Latest risk": base, "Actual final risk": y}) \
        .sort_values("Chance of high risk", ascending=False).head(10)
    top["Status"] = np.where(FLAG[top.index], "Alert", "OK")
    st.dataframe(top.round(2), width="stretch", column_config={"Chance of high risk": st.column_config.ProgressColumn(
        format="%.0f%%", min_value=0, max_value=100)})

# ------------------------------------------------------------------ ASSESS
elif page == PAGES[1]:
    head("🔮", "Assess one close approach")
    st.caption("Enter the latest values from 2+ days before the closest approach, or try an example.")
    if not HAS_QUICK:
        st.info("This page needs the newest model file. Run the latest train.py and replace model.joblib.")
    else:
        feats, dfl, bnd, cm = D["feats"], D["defaults"], D["bounds"], D["compact"]
        for f in feats:
            st.session_state.setdefault(f"in_{f}", float(dfl[f]))

        def preset(kind):
            r = dfl if kind == "safe" else X.loc[P.idxmax(), feats].fillna(dfl)
            for f in feats:
                st.session_state[f"in_{f}"] = float(r[f])

        e = st.columns([1, 1, 3])
        e[0].button("Try a typical event", on_click=preset, args=("safe",), width="stretch")
        e[1].button("Try a risky event", on_click=preset, args=("risky",), width="stretch")
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            with st.form("single"):
                cc = st.columns(2)
                vals = {f: cc[i % 2].number_input(f, key=f"in_{f}", format="%.6g",
                        help=f"Typical range: {bnd[f].iloc[0]:.3g} to {bnd[f].iloc[1]:.3g}")
                        for i, f in enumerate(feats)}
                ok = st.form_submit_button("Assess risk", type="primary", width="stretch")
            st.caption("Quick mode uses the 8 most informative inputs, so it is less accurate than scoring a file "
                       "with the full model.")
        if ok:
            row = pd.DataFrame([vals])[feats]
            p = float(cm.predict_proba(row)[0, 1])
            st.session_state["last"] = (p, row)
            st.session_state.setdefault("log", []).append(
                {"Chance of high risk": round(p, 4), "Alert": p >= D["thr_c"], **vals})
        with right:
            if "last" in st.session_state:
                p, row = st.session_state["last"]
                st.markdown(verdict(p >= D["thr_c"], p), unsafe_allow_html=True)
                st.plotly_chart(gauge(p, D["thr_c"]), width="stretch")
                st.caption("Yellow line = alert threshold. Above it the event is flagged.")
                st.plotly_chart(drivers(cm, row), width="stretch")
            else:
                st.info("Fill in the values on the left and press **Assess risk**.")
        if st.session_state.get("log"):
            with st.expander(f"Assessments this session ({len(st.session_state['log'])})"):
                lg = pd.DataFrame(st.session_state["log"])
                st.dataframe(lg, width="stretch")
                st.download_button("Download log (CSV)", lg.to_csv(index=False), "assessments.csv")

# ------------------------------------------------------------------ BATCH
elif page == PAGES[2]:
    st.markdown('<div class="hero"><div class="t">Upload a file. Get the whole picture.</div><div class="s">Drop in '
                'conjunction messages (CSV or ZIP, ESA format) and the dashboard below builds itself: alerts, risk '
                'tiers, charts and a deep dive on every event.</div></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 3])
    if True:
        c1.download_button("Example file", EXAMPLE.to_csv(index=False), "example_upload.csv", width="stretch")
        c2.button("Try the example", on_click=lambda: st.session_state.update(use_ex=True), width="stretch", type="primary")
    up = st.file_uploader("Upload CSV or ZIP", type=["csv", "zip"], label_visibility="collapsed")
    raw, src = None, None
    try:
        if up is not None:
            src = up.name
            comp = "zip" if up.name.lower().endswith(".zip") else "infer"
            try:
                raw = pd.read_csv(up, compression=comp)
            except Exception:
                up.seek(0)
                raw = pd.read_csv(up, sep=None, engine="python", compression=comp)
            st.session_state["use_ex"] = False
        elif st.session_state.get("use_ex"):
            raw, src = EXAMPLE.copy(), "built-in example"
    except Exception as ex:
        st.error(f"Could not read this file: {ex}")
    if raw is None:
        st.info("Upload a file or press **Try the example** to see the dashboard.")
        st.stop()
    miss = {"event_id", "time_to_tca", "risk"} - set(raw.columns)
    if miss:
        st.error(f"Your file is missing required columns: {sorted(miss)}")
        st.stop()
    key = (src, len(raw))
    if st.session_state.get("sc_key") != key:
        with st.status("Building your dashboard...", expanded=False) as stt:
            F = build_features(raw)
            if not F.empty:
                Fm = F.reindex(columns=COLS)
                pr = pd.Series(model.predict_proba(Fm)[:, 1], index=F.index)
                srt = raw.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
                fin = srt.groupby("event_id").tail(1).set_index("event_id")
                fin = fin[(fin.time_to_tca < 1) & np.isfinite(fin["risk"])]
                top = pr.sort_values(ascending=False).head(300).index
                cb = np.abs(model.get_booster().predict(xgb.DMatrix(Fm.loc[top]), pred_contribs=True)[:, :-1]).mean(0)
                st.session_state.update(sc_key=key, sc_F=F, sc_pr=pr, sc_act=fin["risk"].reindex(F.index), sc_raw=raw,
                                        sc_glob=pd.Series(cb, index=COLS))
            stt.update(label="Dashboard ready", state="complete")
    if st.session_state.get("sc_key") != key:
        st.warning("No messages found that are 2+ days before the closest approach, so nothing can be scored.")
        st.stop()
    F, pr, act, raw, glob = (st.session_state[k] for k in ("sc_F", "sc_pr", "sc_act", "sc_raw", "sc_glob"))
    present = [c for c in COLS if c in F.columns and F[c].notna().any()]
    cov = len(present) / len(COLS)
    thr_u = st.slider("Alert sensitivity: alert when the chance is above", 1, 95, int(round(THR * 100)),
                      format="%d%%", help="Lower = more alerts (fewer misses, more false alarms).") / 100
    alert = pr >= thr_u
    tier = pd.cut(pr, [-1, thr_u / 2, thr_u, max(0.6, thr_u + 0.01), 2],
                  labels=["Low", "Watch", "Alert", "Critical"]).astype(str)
    st.markdown(f'<span class="chip">{src}</span><span class="chip">{len(raw):,} messages</span>'
                f'<span class="chip">{len(pr):,} events scored</span><span class="chip">{cov:.0%} of model inputs found</span>',
                unsafe_allow_html=True)
    k = st.columns(5)
    k[0].markdown(card("Events", f"{len(pr):,}", "scored"), unsafe_allow_html=True)
    k[1].markdown(card("Alerts", f"{int(alert.sum())}", f"{alert.mean():.0%} of events"), unsafe_allow_html=True)
    k[2].markdown(card("Critical", f"{int((tier == 'Critical').sum())}", "needs action now"), unsafe_allow_html=True)
    k[3].markdown(card("Highest chance", f"{pr.max():.0%}", f"event {pr.idxmax()}"), unsafe_allow_html=True)
    k[4].markdown(card("Typical chance", f"{pr.median():.1%}", "median event"), unsafe_allow_html=True)
    if cov < 0.6:
        st.warning("Your file has only some of the inputs the model was trained on. Missing inputs are treated as "
                   "unknown, so these scores are less reliable than scores for full ESA data.")
    st.write("")
    out = pd.DataFrame({"Chance of high risk": (pr * 100).round(1), "Tier": tier, "Status": np.where(alert, "Alert", "OK"),
                        "Latest risk": F["risk"].round(2), "Messages": F["n_messages"].astype(int)})
    out["Calibrated (ESA basis)"] = (calibrate(pr.to_numpy()) * 100).round(1)
    known = act.notna()
    if known.any():
        hi = act >= HIGH
        out["Actual final risk"] = act.round(2)
        out["Outcome"] = np.select([known & alert & hi, known & alert & ~hi, known & ~alert & hi, known & ~alert & ~hi],
                                   ["Caught", "False alarm", "Missed", "Correctly safe"], "")
    out = out.sort_values("Chance of high risk", ascending=False)
    TC = {"Critical": RED, "Alert": AMBER, "Watch": ACCENT, "Low": GREEN}
    tOv, tEv, tDive, tQ = st.tabs(["Overview", "Events", "Deep dive", "Data quality"])

    with tOv:
        r1 = st.columns(3)
        cnt = tier.value_counts().reindex(["Critical", "Alert", "Watch", "Low"]).fillna(0)
        dn = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.62, sort=False,
                              marker=dict(colors=[TC[i] for i in cnt.index]), textinfo="value"))
        dn.update_layout(title="Risk tiers", annotations=[dict(text=f"{len(pr):,}<br>events", showarrow=False, font_size=15)])
        r1[0].plotly_chart(sty(dn), width="stretch")
        hf = px.histogram(pr * 100, nbins=25, log_y=True, title="Spread of scores", color_discrete_sequence=[ACCENT],
                          labels={"value": "Chance of high risk (%)"})
        hf.add_vline(x=thr_u * 100, line_dash="dash", line_color=AMBER)
        r1[1].plotly_chart(sty(hf.update_layout(showlegend=False)), width="stretch")
        t10 = (pr * 100).sort_values().tail(10)
        bf = go.Figure(go.Bar(x=t10.values, y=t10.index.astype(str), orientation="h",
                              marker_color=[TC[tier[i]] for i in t10.index], text=[f"{v:.0f}%" for v in t10.values]))
        bf.update_layout(title="Top 10 events", xaxis_title="Chance (%)", yaxis_type="category")
        r1[2].plotly_chart(sty(bf), width="stretch")
        mx = pd.DataFrame({"Latest risk": F["risk"].clip(lower=-30), "Chance (%)": pr * 100, "Tier": tier,
                           "Messages": F["n_messages"], "Event": F.index.astype(str)})
        sc = px.scatter(mx, x="Latest risk", y="Chance (%)", color="Tier", size="Messages", hover_name="Event",
                        color_discrete_map=TC, title="Risk map: latest warning vs model chance", size_max=16, opacity=.8)
        sc.add_vline(x=HIGH, line_dash="dot", line_color=AMBER, annotation_text="ESA high-risk line")
        sc.add_hline(y=thr_u * 100, line_dash="dash", line_color=AMBER)
        r2 = st.columns([1.6, 1])
        r2[0].plotly_chart(sty(sc, 400), width="stretch")
        gl = glob.sort_values().tail(8)
        gf = px.bar(gl, orientation="h", title="What drives scores in this file", color_discrete_sequence=[ACCENT],
                    labels={"value": "Average influence", "index": ""})
        r2[1].plotly_chart(sty(gf.update_layout(showlegend=False), 400), width="stretch")
        tops = list(out.index[:6])
        sm = make_subplots(rows=2, cols=3, subplot_titles=[f"Event {i} · {pr[i]:.0%}" for i in tops], vertical_spacing=.22)
        for n, i in enumerate(tops):
            h = raw[raw.event_id == i].sort_values("time_to_tca", ascending=False)
            sm.add_trace(go.Scatter(x=h.time_to_tca, y=h.risk, mode="lines+markers", showlegend=False,
                                    line=dict(color=TC[tier[i]], width=3)), row=n // 3 + 1, col=n % 3 + 1)
            sm.add_hline(y=HIGH, line_dash="dot", line_color=AMBER, row=n // 3 + 1, col=n % 3 + 1)
        sm.update_xaxes(autorange="reversed")
        sm.update_layout(title="Top 6 events at a glance (risk vs days before closest approach)")
        st.plotly_chart(sty(sm, 480), width="stretch")

    with tEv:
        st.dataframe(out, width="stretch", height=430, column_config={"Chance of high risk": st.column_config.ProgressColumn(
            format="%.1f%%", min_value=0, max_value=100)})
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("All results", out.to_csv(), "scored_events.csv", type="primary", width="stretch")
        d2.download_button("Alerts only", out[out.Status != "OK"].to_csv(), "alerts.csv", width="stretch")
        if known.any():
            st.subheader("Checked against the real outcomes in this file")
            hi, al = act[known] >= HIGH, alert[known]
            v = st.columns(3)
            v[0].markdown(card("Caught", f"{int((al & hi).sum())}", f"of {int(hi.sum())} high-risk events"), unsafe_allow_html=True)
            v[1].markdown(card("False alarms", f"{int((al & ~hi).sum())}"), unsafe_allow_html=True)
            v[2].markdown(card("Missed", f"{int((~al & hi).sum())}"), unsafe_allow_html=True)
            st.caption("If this file is part of ESA's training data, the model has already seen it and results will "
                       "look better than in real use.")

    with tDive:
        ev = st.selectbox("Event", list(out.index), format_func=lambda i: f"Event {i}  ·  {pr[i]:.0%}")
        st.markdown(verdict(bool(alert[ev]), float(pr[ev])), unsafe_allow_html=True)
        k_, n_, lo_, hi_ = similar(float(pr[ev]))
        if n_:
            st.caption(f"Evidence: among {n_} ESA events with a similar score, {k_} ({k_ / n_:.0%}) really were high-risk "
                       f"(95% range {lo_:.0%} to {hi_:.0%}).")
        if cov < 0.6 or F.loc[ev, "n_messages"] < 3:
            st.warning("Low confidence: this file has few of the model's inputs or this event has few warnings.")
        h = raw[raw.event_id == ev].sort_values("time_to_tca", ascending=False)
        used, unused = h[h.time_to_tca >= 2], h[h.time_to_tca < 2]
        tf = go.Figure(go.Scatter(x=used.time_to_tca, y=used.risk, mode="lines+markers", name="Used by the model",
                                  line=dict(color=ACCENT, width=3)))
        if len(unused):
            tf.add_trace(go.Scatter(x=unused.time_to_tca, y=unused.risk, mode="markers", name="Too late (not used)",
                                    marker=dict(color="gray", size=9, symbol="circle-open")))
        tf.add_vline(x=2, line_dash="dot", annotation_text="Decision point: 2 days")
        tf.add_hline(y=HIGH, line_dash="dash", line_color=AMBER, annotation_text="High-risk line")
        tf.update_xaxes(autorange="reversed", title="Days before closest approach")
        tf.update_yaxes(title="Risk (log10)")
        tf.update_layout(title="Warnings for this event")
        t1, t2 = st.columns(2)
        t1.plotly_chart(sty(tf), width="stretch")
        t2.plotly_chart(sty(drivers(model, F.loc[[ev]].reindex(columns=COLS)), 340), width="stretch")

    with tQ:
        q = st.columns(4)
        q[0].markdown(card("Events in file", f"{raw.event_id.nunique():,}"), unsafe_allow_html=True)
        q[1].markdown(card("Events scored", f"{len(pr):,}", "had messages 2+ days out"), unsafe_allow_html=True)
        q[2].markdown(card("Messages used", f"{int((raw.time_to_tca >= 2).sum()):,}", f"{int((raw.time_to_tca < 2).sum()):,} too late"), unsafe_allow_html=True)
        q[3].markdown(card("Model inputs found", f"{len(present)} / {len(COLS)}"), unsafe_allow_html=True)
        lack = [c for c in D["importance"].sort_values(ascending=False).index if c not in present][:10]
        st.write("")
        if lack:
            st.markdown("**Most important inputs missing from your file** (treated as unknown): " + ", ".join(f"`{c}`" for c in lack))
        else:
            st.success("Your file contains every input the model uses.")

# ------------------------------------------------------------------ EXPLORE
elif page == PAGES[3]:
    head("🔎", "Explore real events")
    st.caption("Every score here comes from a model that never saw that event (cross-validation).")
    view = st.radio("Show", ["All", "Alerts only", "Missed by the model"], horizontal=True)
    ids = P.sort_values(ascending=False).index
    if view == "Alerts only":
        ids = [i for i in ids if FLAG[i]]
    elif view == "Missed by the model":
        ids = [i for i in ids if y[i] >= HIGH and not FLAG[i]]
    if len(ids) == 0:
        st.info("No events in this view.")
    else:
        ev = st.selectbox("Event", ids, format_func=lambda i: f"Event {i}  ·  {P[i]:.0%} chance of high risk")
        st.markdown(verdict(bool(FLAG[ev]), float(P[ev])), unsafe_allow_html=True)
        c = st.columns(3)
        c[0].markdown(card("Chance of high risk", f"{P[ev]:.1%}"), unsafe_allow_html=True)
        c[1].markdown(card("Risk 2+ days before", f"{base[ev]:.2f}", "log10 probability"), unsafe_allow_html=True)
        c[2].markdown(card("Actual final risk", f"{y[ev]:.2f}", "high" if y[ev] >= HIGH else "low"), unsafe_allow_html=True)
        h = D["history"][D["history"].event_id == ev].sort_values("time_to_tca", ascending=False)
        f = go.Figure(go.Scatter(x=h.time_to_tca, y=h.risk, mode="lines+markers", name="Warnings",
                                 line=dict(color=ACCENT, width=3)))
        f.add_trace(go.Scatter(x=[0], y=[y[ev]], mode="markers", name="Actual final",
                               marker=dict(size=13, symbol="x", color=RED)))
        f.add_hline(y=HIGH, line_dash="dash", line_color=AMBER, annotation_text="High-risk line")
        f.update_xaxes(autorange="reversed", title="Days before closest approach")
        f.update_yaxes(title="Risk (log10)")
        f.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), title="How the warnings changed")
        a, b = st.columns(2)
        a.plotly_chart(f, width="stretch")
        b.plotly_chart(drivers(model, X.loc[[ev]]), width="stretch")

# ------------------------------------------------------------------ PERFORMANCE
elif page == PAGES[4]:
    head("📊", "How good is the model?")
    st.caption(f"{meta['folds']}-fold cross-validation on all {meta['events']:,} events. Baseline = flag an event "
               "if its latest risk is already high.")
    c = st.columns(4)
    c[0].markdown(card("Ranking (avg precision)", f"{XG['ap']:.2f}", f"baseline {B['ap']:.2f}"), unsafe_allow_html=True)
    c[1].markdown(card("Precision", f"{XG['precision']:.0%}", f"baseline {B['precision']:.0%}"), unsafe_allow_html=True)
    c[2].markdown(card("Recall", f"{XG['recall']:.0%}", f"baseline {B['recall']:.0%}"), unsafe_allow_html=True)
    c[3].markdown(card("F2 score", f"{XG['f2']:.2f}", f"baseline {B['f2']:.2f}"), unsafe_allow_html=True)
    st.write("")
    st.subheader("In plain English")
    st.markdown(
        f"- **Ranking:** the model ranks dangerous events {'better than' if XG['ap'] > B['ap'] else 'no better than'} the baseline "
        f"({XG['ap']:.2f} vs {B['ap']:.2f}).\n"
        f"- **False alarms:** {XG['precision']:.0%} of its alerts were truly high-risk, versus {B['precision']:.0%} for the baseline.\n"
        f"- **Coverage:** it caught {XG['recall']:.0%} of the truly high-risk events, versus {B['recall']:.0%} for the baseline.\n"
        f"- **Overall (F2):** {XG['f2']:.2f} vs {B['f2']:.2f}. With only {meta['high']} high-risk events, "
        "small differences are noisy.")
    names = {"baseline": "Baseline (latest risk)", "xgboost": "XGBoost (full model)", "compact": "XGBoost (quick mode)"}
    tbl = pd.DataFrame(M).T[["precision", "recall", "f2", "ap"]]
    tbl.index = tbl.index.map(names)
    tbl.columns = ["Precision", "Recall", "F2", "Avg precision"]
    st.dataframe(tbl.round(3), width="stretch")
    a, b = st.columns(2)
    cmx = pd.DataFrame([[XG["tn"], XG["fp"]], [XG["fn"], XG["tp"]]], index=["Actually low", "Actually high"],
                       columns=["Predicted low", "Predicted high"])
    a.plotly_chart(px.imshow(cmx, text_auto=True, title="Confusion matrix (full model)",
                             color_continuous_scale="Blues").update_layout(height=340), width="stretch")
    sc = pd.DataFrame({"Chance": P, "Actual": (y >= HIGH).map({True: "High", False: "Low"})})
    hf = px.histogram(sc, x="Chance", color="Actual", nbins=30, barmode="overlay", opacity=.75, log_y=True,
                      color_discrete_map={"High": RED, "Low": ACCENT}, title="Scores by real outcome")
    hf.add_vline(x=THR, line_dash="dash", line_color=AMBER)
    b.plotly_chart(hf.update_layout(height=340), width="stretch")
    imp = D["importance"].sort_values().tail(10)
    st.plotly_chart(px.bar(imp, orientation="h", title="Most influential inputs", color_discrete_sequence=[ACCENT],
                           labels={"value": "Importance", "index": ""}).update_layout(showlegend=False, height=380),
                    width="stretch")
    with st.expander("Results per fold (shows how stable the score is)"):
        st.dataframe(D["per_fold"].round(3), width="stretch", hide_index=True)

# ------------------------------------------------------------------ LAB
elif page == PAGES[5]:
    head("🧪", "Operator Lab")
    st.caption("Judge the model on your own terms: set your costs, see honest probabilities, and test it on your own data.")
    tPl, tCal, tVal, tRep = st.tabs(["Cost planner", "Calibration", "Validate on your data", "Replay"])

    with tPl:
        st.info("The ESA data over-represents dangerous events, so results here describe that data. Set the share below "
                "to match your own operations; the planner then re-weights the results for you.")
        c1, c2 = st.columns(2)
        ratio = c1.number_input("A missed high-risk event costs this many times more than one manoeuvre", 1.0, 5000.0, 20.0, 1.0)
        prior = c2.slider("Share of high-risk events in your operations", 0.1, 5.0, round(PI_DATA * 100, 1), 0.1, format="%.1f%%") / 100
        p_op = calibrate(p_arr, prior)
        flag = p_op >= 1 / ratio
        rec, fpr = rates(flag)
        brec, bfpr = rates((base >= HIGH).to_numpy())

        def cost(r, f_):
            return 1000 * (prior * (r * 1 + (1 - r) * ratio) + (1 - prior) * f_ * 1)

        alerts = 1000 * (prior * rec + (1 - prior) * fpr)
        catches = 1000 * prior * rec
        k = st.columns(4)
        k[0].markdown(card("Alerts per 1,000", f"{alerts:.0f}", "events to review"), unsafe_allow_html=True)
        k[1].markdown(card("Caught", f"{rec:.0%}", "of high-risk events"), unsafe_allow_html=True)
        k[2].markdown(card("False alarms per catch", f"{(alerts - catches) / max(catches, 1e-9):.1f}"), unsafe_allow_html=True)
        k[3].markdown(card("Cost vs doing nothing", f"{cost(rec, fpr) / cost(0, 0) - 1:+.0%}", "negative = cheaper"), unsafe_allow_html=True)
        st.write("")
        strat = pd.DataFrame({"Strategy": ["Alert on nothing", "Alert on everything", "Baseline rule (latest risk)", "OrbitGuard"],
                              "Caught": [0, 1, brec, rec], "False-alarm rate": [0, 1, bfpr, fpr]})
        strat["Cost per 1,000 events"] = [cost(r_, f_) for r_, f_ in zip(strat["Caught"], strat["False-alarm rate"])]
        g1, g2 = st.columns(2)
        bf = px.bar(strat, x="Strategy", y="Cost per 1,000 events", color="Strategy", title="Expected cost (in manoeuvres)",
                    color_discrete_sequence=["#64748b", "#64748b", AMBER, ACCENT])
        g1.plotly_chart(sty(bf.update_layout(showlegend=False)), width="stretch")
        order = np.argsort(-p_arr)
        gx = np.arange(1, len(order) + 1) / len(order)
        gy = np.cumsum(yb[order]) / yb.sum()
        gf = go.Figure(go.Scatter(x=gx * 100, y=gy * 100, fill="tozeroy", name="OrbitGuard", line=dict(color=ACCENT, width=3),
                                  fillcolor="rgba(56,189,248,.15)"))
        gf.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random", line=dict(color="#64748b", dash="dash")))
        gf.add_trace(go.Scatter(x=[(base >= HIGH).mean() * 100], y=[brec * 100], mode="markers", name="Baseline rule",
                                marker=dict(size=13, color=AMBER)))
        gf.update_layout(title="Review the top events first", xaxis_title="% of events reviewed", yaxis_title="% of high-risk events caught")
        g2.plotly_chart(sty(gf), width="stretch")
        st.subheader("If you only review the top of the list")
        bt = boot_topk(len(p_arr))
        st.dataframe(pd.DataFrame([{"Review the top": f"{f:.0%}", "High-risk events caught": f"{v[0]:.0%}",
                                    "95% range": f"{v[1]:.0%} to {v[2]:.0%}"} for f, v in bt.items()]), width="stretch", hide_index=True)
        st.caption("Ranges come from resampling the events, so they show how uncertain the result is with so few high-risk cases.")

    with tCal:
        st.write("A score of 30% should mean that about 30 in 100 such events are really high-risk. The raw model score does not "
                 "mean that, because the model is trained to over-weight dangerous events. Calibration fixes this.")
        bins = np.unique(np.quantile(p_arr, np.linspace(0, 1, 9)))
        rows = []
        for i in range(len(bins) - 1):
            m = (p_arr >= bins[i]) & ((p_arr < bins[i + 1]) if i < len(bins) - 2 else (p_arr <= bins[i + 1]))
            if m.sum():
                k_, n_ = int(yb[m].sum()), int(m.sum())
                lo, hi = wilson(k_, n_)
                rows.append(dict(raw=p_arr[m].mean(), cal=calibrate(p_arr[m]).mean(), obs=k_ / n_, lo=lo, hi=hi, n=n_, k=k_))
        R = pd.DataFrame(rows)
        rf = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect", line=dict(color="#64748b", dash="dash")))
        rf.add_trace(go.Scatter(x=R.raw, y=R.obs, mode="markers+lines", name="Raw model score", marker=dict(size=10, color=RED),
                                error_y=dict(type="data", symmetric=False, array=R.hi - R.obs, arrayminus=R.obs - R.lo)))
        rf.add_trace(go.Scatter(x=R.cal, y=R.obs, mode="markers+lines", name="After calibration", marker=dict(size=10, color=GREEN)))
        rf.update_layout(title="Reliability: what the score says vs what really happened", xaxis_title="Predicted chance",
                         yaxis_title="Share that really were high-risk")
        st.plotly_chart(sty(rf, 400), width="stretch")
        brier_raw, brier_cal = np.mean((p_arr - yb) ** 2), np.mean((calibrate(p_arr) - yb) ** 2)
        c = st.columns(3)
        c[0].markdown(card("Brier score, raw", f"{brier_raw:.4f}", "lower is better"), unsafe_allow_html=True)
        c[1].markdown(card("Brier score, calibrated", f"{brier_cal:.4f}", "lower is better"), unsafe_allow_html=True)
        c[2].markdown(card("Events per bin", f"{int(R.n.min())} to {int(R.n.max())}"), unsafe_allow_html=True)
        R["95% range"] = [f"{a_:.1%} to {b_:.1%}" for a_, b_ in zip(R.lo, R.hi)]
        st.dataframe(R[["raw", "cal", "obs", "k", "n", "95% range"]].rename(columns={"raw": "Raw score", "cal": "Calibrated",
                     "obs": "Observed rate", "k": "High-risk", "n": "Events"}).round(4), width="stretch", hide_index=True)
        st.caption("Fitted on cross-validated predictions with only a few dozen high-risk events, so treat it as a first estimate.")

    with tVal:
        st.write("Upload your own past conjunction messages (with their final outcome). The model is scored on **your** data "
                 "and every number comes with a range.")
        u1, u2, _ = st.columns([1, 1, 3])
        u2.button("Try the example", key="lab_ex_btn", on_click=lambda: st.session_state.update(lab_ex=True), width="stretch")
        upl = st.file_uploader("Upload CSV or ZIP", type=["csv", "zip"], key="lab_up", label_visibility="collapsed")
        lraw, lsrc = None, None
        try:
            if upl is not None:
                lraw, lsrc = read_any(upl), upl.name
            elif st.session_state.get("lab_ex"):
                lraw, lsrc = EXAMPLE_FIN.copy(), "built-in example"
        except Exception as ex:
            st.error(f"Could not read this file: {ex}")
        if lraw is not None and {"event_id", "time_to_tca", "risk"} - set(lraw.columns):
            st.error("The file needs the columns event_id, time_to_tca and risk.")
            lraw = None
        L = prep(lraw) if lraw is not None else None
        if L is None:
            st.info("Upload a file to see how the model performs on your data.")
        else:
            LF, Lpr, Lact = L
            kn = Lact.notna()
            if kn.sum() == 0:
                st.warning("This file has no finished events (a last message within 1 day of closest approach), so there is "
                           "nothing to compare against. Use the Replay tab to explore it instead.")
            else:
                tt = (Lact[kn] >= HIGH).to_numpy()
                thr_l = st.slider("Alert when the chance is above", 1, 95, int(round(THR * 100)), format="%d%%") / 100
                sc, fl = Lpr[kn].to_numpy(), Lpr[kn].to_numpy() >= thr_l
                st.markdown(f'<span class="chip">{lsrc}</span><span class="chip">{int(kn.sum())} finished events</span>'
                            f'<span class="chip">{int(tt.sum())} high-risk</span>', unsafe_allow_html=True)
                if tt.sum() < 20:
                    st.warning(f"Only {int(tt.sum())} high-risk events: the ranges below are very wide. Do not draw firm conclusions.")
                pm, plo, phi = boot_metrics(tt, fl, sc)
                bm, blo, bhi = boot_metrics(tt, (LF.loc[kn.index[kn], "risk"] >= HIGH).to_numpy(), LF.loc[kn.index[kn], "risk"].to_numpy())
                names = ["Precision", "Recall", "F2", "Avg precision"]
                k = st.columns(4)
                for i, n_ in enumerate(names):
                    k[i].markdown(card(n_, f"{pm[i]:.2f}", f"95% range {plo[i]:.2f} to {phi[i]:.2f}"), unsafe_allow_html=True)
                st.dataframe(pd.DataFrame({"Metric": names, "OrbitGuard": [f"{pm[i]:.2f} ({plo[i]:.2f} to {phi[i]:.2f})" for i in range(4)],
                                           "Baseline rule": [f"{bm[i]:.2f} ({blo[i]:.2f} to {bhi[i]:.2f})" for i in range(4)]}),
                             width="stretch", hide_index=True)
                best_t, best_f = max(((t_, metr(tt, sc >= t_, sc)[2]) for t_ in np.linspace(0.02, 0.95, 48)), key=lambda z: z[1])
                st.caption(f"On this file the best F2 would be at about {best_t:.0%}. Picking a threshold on the same data it is "
                           "tested on looks better than it will be in real use, so confirm it on newer data.")
                if "example" in str(lsrc):
                    st.caption("The built-in example comes from the ESA data the model was trained on, so it looks better than real use.")

    with tRep:
        st.write("See how the score would have changed as the closest approach got nearer, using only the warnings available "
                 "at each moment. This is indicative: the model was trained on data from 2+ days before the approach.")
        src_raw = st.session_state.get("sc_raw") if st.session_state.get("sc_raw") is not None else EXAMPLE
        rF = build_features(src_raw)
        if rF.empty:
            st.info("No events to replay.")
        else:
            rid = st.selectbox("Event", list(rF.index[:500]), key="rp_ev")
            ev_raw = src_raw[src_raw.event_id == rid]
            pts = []
            for d_ in [9, 8, 7, 6, 5, 4, 3, 2]:
                sub = ev_raw[ev_raw.time_to_tca >= d_]
                if len(sub):
                    ff = build_features(sub)
                    if not ff.empty:
                        pts.append((d_, float(model.predict_proba(ff.reindex(columns=COLS))[0, 1])))
            if len(pts) < 2:
                st.info("This event has too few warnings to replay.")
            else:
                pdf = pd.DataFrame(pts, columns=["Days before closest approach", "Chance"])
                rpf = go.Figure(go.Scatter(x=pdf.iloc[:, 0], y=pdf.Chance * 100, mode="lines+markers", line=dict(color=ACCENT, width=3)))
                rpf.add_hline(y=THR * 100, line_dash="dash", line_color=AMBER, annotation_text="Alert threshold")
                rpf.update_xaxes(autorange="reversed", title="Days before closest approach (what you knew then)")
                rpf.update_yaxes(title="Chance of high risk (%)")
                rpf.update_layout(title=f"Event {rid}: how the score evolved")
                st.plotly_chart(sty(rpf, 380), width="stretch")
                first = pdf[pdf.Chance >= THR]
                if len(first):
                    st.success(f"The alert would first have fired {int(first.iloc[0, 0])} days before the closest approach.")
                else:
                    st.info("This event never crossed the alert threshold.")

# ------------------------------------------------------------------ GUIDE
else:
    head("📘", "Guide")
    st.markdown(f"""
**The problem.** Thousands of debris pieces orbit Earth. When one passes close to a satellite, the operator must decide
days ahead whether to burn fuel to dodge it. Too many alarms waste fuel; a missed one can destroy a satellite.

**The data.** ESA's Collision Avoidance Challenge dataset: real warning messages for {meta['events']:,} close approaches.
Only {meta['high']} ended up high-risk (collision probability of 1 in 1,000,000 or more).

**The method.** One row per event from messages received 2+ days before closest approach. An XGBoost model estimates the
chance of a high-risk outcome. An alert is raised above a threshold tuned for F2 on validation data. Everything is tested
with {meta['folds']}-fold cross-validation.

### Words used in this app
| Term | Meaning |
|---|---|
| **Chance of high risk** | The model's estimate that the event ends up high-risk |
| **Alert** | Chance is above the threshold, so the event needs attention |
| **Precision** | Of the alerts raised, how many were really high-risk |
| **Recall** | Of the really high-risk events, how many were caught |
| **F2 score** | One number combining both, weighting recall more |
| **Avg precision** | How well the model ranks risky events above safe ones |
| **Baseline** | Simple rule: flag the event if its latest risk is already high |

### Limits
Only {meta['high']} high-risk events exist, so scores are noisy. Quick mode uses 8 inputs and is less accurate than scoring
a file. This is a research prototype and must not drive real manoeuvre decisions.
""")
    st.caption("Photos: Hubble Space Telescope and International Space Station (NASA) and a satellite illustration. Check each image's licence and credit before publishing.")
