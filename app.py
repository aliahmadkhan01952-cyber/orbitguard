import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from train import build_features

HIGH = -6.0
ACCENT, RED, GREEN, AMBER = "#6366f1", "#ef4444", "#10b981", "#f59e0b"
st.set_page_config(page_title="OrbitGuard", page_icon="🛰️", layout="wide")

st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1180px}
.hero{background:linear-gradient(135deg,#0f172a 0%,#312e81 55%,#6366f1 100%);border-radius:22px;
 padding:34px 40px;margin-bottom:22px}
.hero .t{font-size:2.2rem;font-weight:800;color:#fff;line-height:1.15}
.hero .s{margin-top:10px;color:#c7d2fe;font-size:1.05rem;max-width:760px}
.card{border:1px solid rgba(127,127,127,.28);background:rgba(127,127,127,.07);border-radius:16px;
 padding:18px 20px;height:100%}
.card .lbl{font-size:.74rem;text-transform:uppercase;letter-spacing:.07em;opacity:.7}
.card .val{font-size:1.85rem;font-weight:800;margin-top:4px}
.card .sub{font-size:.85rem;opacity:.7;margin-top:2px}
.step .n{display:inline-block;width:30px;height:30px;line-height:30px;text-align:center;border-radius:50%;
 background:#6366f1;color:#fff;font-weight:700;margin-bottom:8px}
.verdict{border-radius:16px;padding:18px 22px;margin:6px 0 14px}
.verdict.hi{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.55)}
.verdict.lo{background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.55)}
.verdict .h{font-size:1.25rem;font-weight:800}
.brand{font-size:1.35rem;font-weight:800;margin-bottom:2px}
.muted{opacity:.7;font-size:.88rem}
h2,h3{letter-spacing:-.01em}
</style>""", unsafe_allow_html=True)


def card(label, value, sub=""):
    return (f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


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
    st.markdown('<div class="brand">🛰️ OrbitGuard</div><div class="muted">Satellite collision risk assistant</div>',
                unsafe_allow_html=True)
    st.write("")
    page = st.radio("Menu", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.markdown(f'<div class="muted">Trained on <b>{meta["events"]:,}</b> real close approaches '
                f'({meta["high"]} high-risk). ESA Kelvins dataset.<br><br>Research prototype, '
                f'not for operational decisions.</div>', unsafe_allow_html=True)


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
    st.header("Assess one close approach")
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
    st.header("Score a file")
    st.caption("Upload conjunction messages in the ESA format (CSV or ZIP). Only messages received 2+ days before the "
               "closest approach are used. Scoring uses the full model.")
    s = st.columns(3)
    for col, n, t, d in zip(s, "123", ["Add a file", "Check the data", "Read the ranking"],
            ["Upload your own, or try the built-in real example.", "See how many model inputs your file covers.",
             "Adjust sensitivity, open any event, download results."]):
        col.markdown(f'<div class="card step"><div class="n">{n}</div><b>{t}</b><div class="muted">{d}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns([1, 1, 3])
    if "example" in D:
        c1.download_button("⬇️ Example file", D["example"].to_csv(index=False), "example_upload.csv", width="stretch")
        c2.button("▶ Try the example", on_click=lambda: st.session_state.update(use_ex=True), width="stretch")
    up = st.file_uploader("Upload CSV or ZIP", type=["csv", "zip"])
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
    if raw is not None:
        miss = {"event_id", "time_to_tca", "risk"} - set(raw.columns)
        if miss:
            st.error(f"Your file is missing required columns: {sorted(miss)}")
            st.stop()
        key = (src, len(raw))
        if st.session_state.get("sc_key") != key:
            with st.status("Scoring your file...", expanded=False) as stt:
                stt.update(label="Building features...")
                F = build_features(raw)
                if not F.empty:
                    stt.update(label="Scoring events...")
                    pr = pd.Series(model.predict_proba(F.reindex(columns=COLS))[:, 1], index=F.index)
                    srt = raw.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
                    fin = srt.groupby("event_id").tail(1).set_index("event_id")
                    fin = fin[(fin.time_to_tca < 1) & np.isfinite(fin["risk"])]
                    st.session_state.update(sc_key=key, sc_F=F, sc_pr=pr, sc_act=fin["risk"].reindex(F.index), sc_raw=raw)
                stt.update(label="Done", state="complete")
        if st.session_state.get("sc_key") != key:
            st.warning("No messages found that are 2+ days before the closest approach, so nothing can be scored.")
            st.stop()
        F, pr, act, raw = (st.session_state[k] for k in ("sc_F", "sc_pr", "sc_act", "sc_raw"))
        present = sum(1 for c in COLS if c in F.columns and F[c].notna().any())
        cov = present / len(COLS)
        thr_u = st.slider("Alert sensitivity: alert when the chance is above", 1, 95, int(round(THR * 100)),
                          format="%d%%", help="Lower = more alerts (fewer misses, more false alarms).") / 100
        alert = pr >= thr_u
        k = st.columns(4)
        k[0].markdown(card("Events scored", f"{len(pr):,}", f"from {len(raw):,} messages"), unsafe_allow_html=True)
        k[1].markdown(card("Alerts", f"{int(alert.sum())}", f"at {thr_u:.0%} sensitivity"), unsafe_allow_html=True)
        k[2].markdown(card("Highest chance", f"{pr.max():.0%}"), unsafe_allow_html=True)
        k[3].markdown(card("Data coverage", f"{cov:.0%}", f"{present} of {len(COLS)} model inputs"), unsafe_allow_html=True)
        if cov < 0.6:
            st.warning("Your file has only some of the inputs the model was trained on. Missing inputs are treated as "
                       "unknown, so these scores are less reliable than scores for full ESA data.")
        out = pd.DataFrame({"Chance of high risk": (pr * 100).round(1), "Status": np.where(alert, "🚨 Alert", "OK"),
                            "Latest risk": F["risk"].round(2), "Messages": F["n_messages"].astype(int)})
        known = act.notna()
        if known.any():
            hi = act >= HIGH
            out["Actual final risk"] = act.round(2)
            out["Outcome"] = np.select([known & alert & hi, known & alert & ~hi, known & ~alert & hi, known & ~alert & ~hi],
                                       ["✅ Caught", "⚠️ False alarm", "❌ Missed", "✅ Correctly safe"], "")
        out = out.sort_values("Chance of high risk", ascending=False)
        st.write("")
        st.dataframe(out, width="stretch", column_config={"Chance of high risk": st.column_config.ProgressColumn(
            format="%.1f%%", min_value=0, max_value=100)})
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("⬇️ All results", out.to_csv(), "scored_events.csv", type="primary", width="stretch")
        d2.download_button("⬇️ Alerts only", out[out.Status != "OK"].to_csv(), "alerts.csv", width="stretch")
        if known.any():
            st.subheader("Check against the real outcomes in this file")
            hi = act[known] >= HIGH
            al = alert[known]
            v = st.columns(3)
            v[0].markdown(card("Caught", f"{int((al & hi).sum())}", f"of {int(hi.sum())} high-risk events"), unsafe_allow_html=True)
            v[1].markdown(card("False alarms", f"{int((al & ~hi).sum())}"), unsafe_allow_html=True)
            v[2].markdown(card("Missed", f"{int((~al & hi).sum())}"), unsafe_allow_html=True)
            st.caption("This file contains finished events, so the model can be checked. If the file is part of ESA's "
                       "training data, the model has already seen it and results will look better than in real use.")
        g1, g2 = st.columns(2)
        hf = px.histogram(pr * 100, nbins=20, log_y=True, title="Spread of scores", color_discrete_sequence=[ACCENT],
                          labels={"value": "Chance of high risk (%)"})
        hf.add_vline(x=thr_u * 100, line_dash="dash", line_color=AMBER)
        g1.plotly_chart(hf.update_layout(showlegend=False, height=330), width="stretch")
        t10 = (pr * 100).sort_values(ascending=False).head(10)
        bf = px.bar(x=t10.index.astype(str), y=t10.values, title="Top 10 events",
                    color=np.where(t10.values >= thr_u * 100, "Alert", "OK"),
                    color_discrete_map={"Alert": RED, "OK": ACCENT}, labels={"x": "Event", "y": "Chance (%)", "color": ""})
        g2.plotly_chart(bf.update_layout(height=330), width="stretch")
        st.subheader("Open one event")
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
        tf.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), title="Warnings for this event")
        t1, t2 = st.columns(2)
        t1.plotly_chart(tf, width="stretch")
        t2.plotly_chart(drivers(model, F.loc[[ev]].reindex(columns=COLS)), width="stretch")

# ------------------------------------------------------------------ EXPLORE
elif page == PAGES[3]:
    st.header("Explore real events")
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
    st.header("How good is the model?")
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
    st.header("Guide")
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
