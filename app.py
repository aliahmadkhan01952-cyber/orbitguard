import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from plotly.subplots import make_subplots

from train import build_features

HIGH = -6.0
ACCENT, RED, GREEN, AMBER = "#6366f1", "#ef4444", "#10b981", "#f59e0b"
st.set_page_config(page_title="OrbitGuard", page_icon="🛰️", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,.stApp,.stMarkdown,p,label,h1,h2,h3,h4,button,input,textarea{font-family:'Inter',system-ui,sans-serif}
.stApp{background:radial-gradient(1100px 480px at 8% -8%,rgba(99,102,241,.17),transparent),
 radial-gradient(900px 420px at 100% 0%,rgba(16,185,129,.10),transparent)}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.block-container{padding-top:1.3rem;max-width:1200px;animation:fade .4s ease}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes flow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.35)}50%{box-shadow:0 0 0 12px rgba(239,68,68,0)}}
/* hero */
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#0f172a,#312e81,#6366f1,#7c3aed);
 background-size:240% 240%;animation:flow 14s ease infinite;border-radius:24px;padding:40px 44px;margin-bottom:24px;
 box-shadow:0 20px 50px rgba(79,70,229,.28)}
.hero:after{content:"";position:absolute;right:-70px;top:-70px;width:280px;height:280px;border-radius:50%;
 border:2px solid rgba(255,255,255,.18);box-shadow:0 0 0 38px rgba(255,255,255,.05),0 0 0 78px rgba(255,255,255,.04)}
.hero .t{font-size:2.3rem;font-weight:800;color:#fff;line-height:1.15;letter-spacing:-.02em;position:relative}
.hero .s{margin-top:12px;color:#c7d2fe;font-size:1.05rem;max-width:720px;position:relative}
/* page header */
.ph{display:flex;align-items:center;gap:14px;margin:4px 0 10px}
.ph .pi{width:50px;height:50px;border-radius:15px;display:flex;align-items:center;justify-content:center;font-size:25px;
 background:linear-gradient(135deg,#6366f1,#8b5cf6);box-shadow:0 8px 20px rgba(99,102,241,.35)}
.ph .pt{font-size:1.75rem;font-weight:800;letter-spacing:-.02em}
/* cards */
.card{position:relative;border:1px solid rgba(127,127,127,.25);background:rgba(127,127,127,.07);backdrop-filter:blur(6px);
 border-radius:18px;padding:18px 20px;height:100%;border-top:3px solid var(--tone,#6366f1);transition:transform .18s,box-shadow .18s}
.card:hover{transform:translateY(-4px);box-shadow:0 14px 30px rgba(99,102,241,.2)}
.card .ic{position:absolute;right:16px;top:14px;font-size:1.5rem;opacity:.9}
.card .lbl{font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;opacity:.7;font-weight:600}
.card .val{font-size:1.9rem;font-weight:800;margin-top:6px;letter-spacing:-.02em}
.card .sub{font-size:.85rem;opacity:.7;margin-top:2px}
.step .n{display:inline-flex;width:34px;height:34px;align-items:center;justify-content:center;border-radius:11px;
 background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;font-weight:800;margin-bottom:10px}
.verdict{border-radius:18px;padding:18px 22px;margin:6px 0 14px}
.verdict.hi{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.55);animation:pulse 2.4s infinite}
.verdict.lo{background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.55)}
.verdict .h{font-size:1.25rem;font-weight:800}
.chip{display:inline-block;padding:6px 14px;border-radius:999px;background:rgba(99,102,241,.14);
 border:1px solid rgba(99,102,241,.4);font-size:.84rem;margin:0 8px 10px 0;font-weight:500}
.muted{opacity:.7;font-size:.88rem}
/* buttons */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:13px;padding:.55rem 1.1rem;
 font-weight:600;border:1px solid rgba(99,102,241,.5);transition:all .18s}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{
 transform:translateY(-2px);border-color:#6366f1;box-shadow:0 8px 20px rgba(99,102,241,.25)}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid^="stBaseButton-primary"]{
 background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:#fff!important;border:none!important;
 box-shadow:0 8px 20px rgba(99,102,241,.35)}
/* tabs */
button[data-baseweb="tab"]{font-weight:700;font-size:.98rem;border-radius:12px 12px 0 0;padding:10px 18px}
[data-baseweb="tab-highlight"]{background:#6366f1;height:3px;border-radius:3px}
[data-baseweb="tab-border"]{background:rgba(127,127,127,.2)}
/* inputs */
[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:12px!important}
[data-testid="stSlider"] [role="slider"]{background:#6366f1;border-color:#6366f1}
[data-testid="stFileUploaderDropzone"]{border:2px dashed rgba(99,102,241,.55);border-radius:20px;padding:30px;
 background:rgba(99,102,241,.06);transition:all .2s}
[data-testid="stFileUploaderDropzone"]:hover{background:rgba(99,102,241,.13);border-color:#6366f1}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{border:1px solid rgba(127,127,127,.2);border-radius:18px;
 padding:6px;background:rgba(127,127,127,.04);overflow:hidden}
[data-testid="stExpander"]{border-radius:14px}
/* main radio = pills */
[data-testid="stMain"] div[role="radiogroup"]{gap:8px;flex-wrap:wrap}
[data-testid="stMain"] div[role="radiogroup"] label{border:1px solid rgba(127,127,127,.3);border-radius:999px;padding:7px 16px;
 background:rgba(127,127,127,.07);transition:all .15s}
[data-testid="stMain"] div[role="radiogroup"] label>div:first-child{display:none}
[data-testid="stMain"] div[role="radiogroup"] label:hover{border-color:#6366f1}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#6366f1,#8b5cf6);
 border-color:transparent}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked) *{color:#fff!important}
/* sidebar */
[data-testid="stSidebar"]{background:linear-gradient(185deg,#0b1020 0%,#1e1b4b 100%)}
[data-testid="stSidebar"] *{color:#e0e7ff}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12)}
.brand{display:flex;align-items:center;gap:12px;margin:4px 0 4px}
.brand .lg{width:44px;height:44px;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:23px;
 background:linear-gradient(135deg,#6366f1,#a78bfa);box-shadow:0 8px 22px rgba(99,102,241,.5)}
.brand .nm{font-size:1.3rem;font-weight:800;color:#fff!important}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:4px}
[data-testid="stSidebar"] div[role="radiogroup"] label{width:100%;padding:11px 14px;border-radius:13px;transition:all .15s;margin:0}
[data-testid="stSidebar"] div[role="radiogroup"] label>div:first-child{display:none}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.09);transform:translateX(3px)}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,#6366f1,#8b5cf6);
 box-shadow:0 8px 20px rgba(99,102,241,.45)}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) *{color:#fff!important;font-weight:700}
.sb-card{border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.06);border-radius:16px;padding:14px;font-size:.84rem}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#34d399;margin-right:7px;box-shadow:0 0 10px #34d399}
</style>""", unsafe_allow_html=True)


ICONS = [("Events", "🛰️"), ("High-risk", "⚠️"), ("Ranking", "📈"), ("precision", "🎯"), ("Precision", "🎯"),
         ("Recall", "📡"), ("F2", "🏆"), ("Alert", "🚨"), ("Critical", "🔥"), ("Highest", "📍"), ("Typical", "📊"),
         ("Caught", "✅"), ("False", "⚠️"), ("Missed", "❌"), ("Messages", "✉️"), ("inputs", "🧩"), ("Chance", "🎲"),
         ("Risk", "☄️"), ("Actual", "🔎"), ("threshold", "🎚️")]
TONES = [("Critical", RED), ("Missed", RED), ("False", AMBER), ("Alert", AMBER), ("Caught", GREEN)]


def card(label, value, sub=""):
    ic = next((i for k, i in ICONS if k.lower() in label.lower()), "✨")
    tone = next((c for k, c in TONES if k.lower() in label.lower()), ACCENT)
    return (f'<div class="card" style="--tone:{tone}"><div class="ic">{ic}</div><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def head(icon, title):
    st.markdown(f'<div class="ph"><div class="pi">{icon}</div><div class="pt">{title}</div></div>', unsafe_allow_html=True)


def verdict(alert, p=None):
    extra = f" ({p:.0%} estimated chance)" if p is not None else ""
    if alert:
        return ('<div class="verdict hi"><div class="h">🚨 High risk' + extra + '</div>'
                'Recommended: prioritise this event for analyst review and prepare a manoeuvre plan.</div>')
    return ('<div class="verdict lo"><div class="h">✅ Low risk' + extra + '</div>'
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

PAGES = ["🏠 Home", "🔮 Assess an event", "📂 Score a file", "🔎 Explore events", "📊 Performance", "📘 Guide"]
st.session_state.setdefault("nav", PAGES[0])


def go_to(page):
    st.session_state["nav"] = page


with st.sidebar:
    st.markdown('<div class="brand"><div class="lg">🛰️</div><div><div class="nm">OrbitGuard</div>'
                '<div class="muted">Collision risk assistant</div></div></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Menu", PAGES, key="nav", label_visibility="collapsed")
    st.write("")
    st.markdown(f'<div class="sb-card"><span class="dot"></span><b>Model ready</b><br><br>'
                f'{meta["events"]:,} real close approaches<br>{meta["high"]} high-risk events<br>'
                f'{meta["folds"]}-fold cross-validated<br><br><span class="muted">ESA Kelvins dataset.<br>'
                f'Research prototype, not for operational decisions.</span></div>', unsafe_allow_html=True)


def sty(f, h=340):
    f.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", title_font=dict(size=15), legend=dict(orientation="h", y=-0.18))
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
    st.markdown('<div class="hero"><div class="t">Spot dangerous satellite close approaches early</div>'
                '<div class="s">OrbitGuard estimates the chance that a debris encounter ends up high-risk, using only '
                'warnings received 2+ days before the closest approach, so operators can focus on what matters.</div></div>',
                unsafe_allow_html=True)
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
    b[0].button("🔮 Assess one event", on_click=go_to, args=(PAGES[1],), width="stretch", type="primary")
    b[1].button("📂 Score a whole file", on_click=go_to, args=(PAGES[2],), width="stretch")
    b[2].button("🔎 Explore real events", on_click=go_to, args=(PAGES[3],), width="stretch")
    st.write("")
    st.subheader("Highest-risk events in the data")
    top = pd.DataFrame({"Chance of high risk": P * 100, "Latest risk": base, "Actual final risk": y}) \
        .sort_values("Chance of high risk", ascending=False).head(10)
    top["Status"] = np.where(FLAG[top.index], "🚨 Alert", "OK")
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
    if "example" in D:
        c1.download_button("⬇️ Example file", D["example"].to_csv(index=False), "example_upload.csv", width="stretch")
        c2.button("▶ Try the example", on_click=lambda: st.session_state.update(use_ex=True), width="stretch", type="primary")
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
        elif st.session_state.get("use_ex") and "example" in D:
            raw, src = D["example"].copy(), "built-in example"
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
    st.markdown(f'<span class="chip">📄 {src}</span><span class="chip">{len(raw):,} messages</span>'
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
    out = pd.DataFrame({"Chance of high risk": (pr * 100).round(1), "Tier": tier, "Status": np.where(alert, "🚨 Alert", "OK"),
                        "Latest risk": F["risk"].round(2), "Messages": F["n_messages"].astype(int)})
    known = act.notna()
    if known.any():
        hi = act >= HIGH
        out["Actual final risk"] = act.round(2)
        out["Outcome"] = np.select([known & alert & hi, known & alert & ~hi, known & ~alert & hi, known & ~alert & ~hi],
                                   ["✅ Caught", "⚠️ False alarm", "❌ Missed", "✅ Correctly safe"], "")
    out = out.sort_values("Chance of high risk", ascending=False)
    TC = {"Critical": RED, "Alert": AMBER, "Watch": ACCENT, "Low": GREEN}
    tOv, tEv, tDive, tQ = st.tabs(["📈 Overview", "🎯 Events", "🔬 Deep dive", "🧪 Data quality"])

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
        d1.download_button("⬇️ All results", out.to_csv(), "scored_events.csv", type="primary", width="stretch")
        d2.download_button("⬇️ Alerts only", out[out.Status != "OK"].to_csv(), "alerts.csv", width="stretch")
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
                             color_continuous_scale="Purples").update_layout(height=340), width="stretch")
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
