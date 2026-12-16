import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from train import build_features

HIGH = -6.0
st.set_page_config(page_title="OrbitGuard", page_icon="🛰️", layout="wide")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


try:
    D = load()
except FileNotFoundError:
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

X, y, P, base, M, meta, THR = D["X"], D["y"], D["proba"], D["baseline"], D["metrics"], D["meta"], D["thr"]
FLAG = D["flag"]

st.title("🛰️ OrbitGuard: Satellite Collision Risk")
st.caption("Estimates the probability that a close approach ends up high-risk, using only data "
           "available 2+ days before the closest approach (ESA Kelvins dataset).")

tab1, tabP, tabB, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Predict new event", "Batch scoring", "Event explorer", "Model performance", "About"])

with tab1:
    c = st.columns(4)
    c[0].metric("Events in dataset", f"{meta['events']:,}")
    c[1].metric("High-risk events", f"{meta['high']:,}")
    c[2].metric("Recall (XGBoost)", f"{M['xgboost']['recall']:.0%}",
                f"{M['xgboost']['recall'] - M['baseline']['recall']:+.0%} vs baseline")
    c[3].metric("F2 score (XGBoost)", f"{M['xgboost']['f2']:.2f}",
                f"{M['xgboost']['f2'] - M['baseline']['f2']:+.2f} vs baseline")
    st.subheader("Highest-risk events (cross-validated predictions)")
    top = pd.DataFrame({"P(high risk)": P, "Risk 2 days before": base,
                        "Actual final risk": y}).sort_values("P(high risk)", ascending=False)
    top["Flagged"] = FLAG
    st.dataframe(top.head(15).round(2), width="stretch")
    st.subheader("Risk distribution")
    fig = px.histogram(y, nbins=40, labels={"value": "Final risk (log10)"})
    fig.add_vline(x=HIGH, line_dash="dash", line_color="red", annotation_text="High-risk threshold")
    fig.update_layout(showlegend=False, yaxis_title="Events")
    st.plotly_chart(fig, width="stretch")

with tabP:
    st.subheader("Score a new close approach")
    st.caption("Enter the latest values from 2+ days before closest approach. This uses the compact model "
               "(the 8 most informative inputs), so it is less accurate than batch scoring with the full model.")
    feats, dfl, bnd = D["feats"], D["defaults"], D["bounds"]
    with st.form("single"):
        cols = st.columns(2)
        vals = {f: cols[i % 2].number_input(f, value=float(dfl[f]), format="%.6g",
                help=f"Typical range: {bnd[f].iloc[0]:.3g} to {bnd[f].iloc[1]:.3g}")
                for i, f in enumerate(feats)}
        go_btn = st.form_submit_button("Predict risk", type="primary")
    if go_btn:
        row = pd.DataFrame([vals])[feats]
        p = float(D["compact"].predict_proba(row)[0, 1])
        alert = p >= D["thr_c"]
        if alert:
            st.error("HIGH RISK: prioritise this event and consider planning a manoeuvre.")
        else:
            st.success("Low risk: keep monitoring.")
        a1, b1 = st.columns(2)
        a1.metric("P(high risk)", f"{p:.1%}")
        b1.metric("Alert threshold", f"{D['thr_c']:.0%}")
        st.progress(min(p, 1.0))
        cb = D["compact"].get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
        cs = pd.Series(cb, index=feats).sort_values()
        st.plotly_chart(px.bar(cs, orientation="h", title="What drove this prediction",
                        labels={"value": "Effect on high-risk score", "index": ""}).update_layout(
                        showlegend=False), width="stretch")
        st.session_state.setdefault("log", []).append(
            {"P(high risk)": round(p, 4), "Alert": alert, **vals})
    if st.session_state.get("log"):
        st.subheader("Predictions this session")
        lg = pd.DataFrame(st.session_state["log"])
        st.dataframe(lg, width="stretch")
        st.download_button("Download log (CSV)", lg.to_csv(index=False), "predictions_log.csv")

with tabB:
    st.subheader("Batch scoring from a CSV file")
    st.caption("Upload conjunction messages in the ESA format (columns such as event_id, time_to_tca, risk, ...). "
               "Only messages received 2+ days before closest approach are used. Uses the full model.")
    st.download_button("Download an example file", D["example"].to_csv(index=False), "example_upload.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            missing = {"event_id", "time_to_tca", "risk"} - set(raw.columns)
            if missing:
                st.error(f"Missing required columns: {sorted(missing)}")
            else:
                F = build_features(raw)
                if F.empty:
                    st.warning("No messages found that are 2+ days before closest approach.")
                else:
                    pr = pd.Series(D["model"].predict_proba(F.reindex(columns=D["columns"]))[:, 1], index=F.index)
                    out = pd.DataFrame({"P(high risk)": pr.round(4), "Alert": pr >= THR,
                                        "Latest risk": F["risk"], "Messages": F["n_messages"]})
                    out = out.sort_values("P(high risk)", ascending=False)
                    c1, c2 = st.columns(2)
                    c1.metric("Events scored", f"{len(out):,}")
                    c2.metric("Alerts raised", f"{int(out['Alert'].sum()):,}")
                    st.dataframe(out, width="stretch")
                    st.download_button("Download results (CSV)", out.to_csv(), "scored_events.csv")
        except Exception as e:
            st.error(f"Could not process this file: {e}")

with tab2:
    view = st.radio("Show", ["All", "Predicted high risk", "Missed by model"], horizontal=True)
    ids = P.sort_values(ascending=False).index
    if view == "Predicted high risk":
        ids = [i for i in ids if FLAG[i]]
    elif view == "Missed by model":
        ids = [i for i in ids if y[i] >= HIGH and not FLAG[i]]
    if len(ids) == 0:
        st.info("No events in this view.")
    else:
        ev = st.selectbox("Event", ids, format_func=lambda i: f"Event {i}  (P(high) {P[i]:.0%})")
        if FLAG[ev]:
            st.error("HIGH RISK: consider planning an avoidance manoeuvre.")
        else:
            st.success("Low risk: keep monitoring.")
        a, b, c = st.columns(3)
        a.metric("P(high risk)", f"{P[ev]:.1%}", f"typical alert threshold {THR:.0%}", delta_color="off")
        b.metric("Risk 2+ days before", f"{base[ev]:.2f}")
        c.metric("Actual final risk", f"{y[ev]:.2f}")
        h = D["history"][D["history"].event_id == ev].sort_values("time_to_tca", ascending=False)
        f = go.Figure(go.Scatter(x=h.time_to_tca, y=h.risk, mode="lines+markers", name="Observed risk"))
        f.add_trace(go.Scatter(x=[0], y=[y[ev]], mode="markers", name="Actual final",
                               marker=dict(size=12, symbol="x")))
        f.add_hline(y=HIGH, line_dash="dash", line_color="red", annotation_text="High-risk threshold")
        f.update_xaxes(autorange="reversed", title="Days to closest approach")
        f.update_yaxes(title="Risk (log10 probability)")
        st.plotly_chart(f, width="stretch")
        st.subheader("What drove this prediction")
        contrib = D["model"].get_booster().predict(xgb.DMatrix(X.loc[[ev]]), pred_contribs=True)[0][:-1]
        s = pd.Series(contrib, index=X.columns)
        s = s[s.abs().sort_values(ascending=False).head(8).index].sort_values()
        st.plotly_chart(px.bar(s, orientation="h", labels={"value": "Effect on high-risk score (log-odds)",
                        "index": ""}).update_layout(showlegend=False), width="stretch")

with tab3:
    st.subheader(f"Baseline vs XGBoost ({meta['folds']}-fold cross-validation, all events)")
    tbl = pd.DataFrame(M).T[["precision", "recall", "f2", "ap"]]
    tbl.index = tbl.index.map({"baseline": "Baseline (last known risk)", "xgboost": "XGBoost (full model)",
                               "compact": "XGBoost (compact, 8 inputs)"})
    tbl.columns = ["Precision", "Recall", "F2", "Avg precision (PR-AUC)"]
    st.dataframe(tbl.round(3), width="stretch")
    st.caption("Per-fold results show how stable the score is: fewer than 20 high-risk events per fold.")
    st.dataframe(D["per_fold"].round(3), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        m = M["xgboost"]
        cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                          index=["Actual low", "Actual high"], columns=["Pred low", "Pred high"])
        st.plotly_chart(px.imshow(cm, text_auto=True, title="Confusion matrix (XGBoost)",
                                  color_continuous_scale="Blues"), width="stretch")
    with c2:
        sc = pd.DataFrame({"P(high risk)": P, "Actual": (y >= HIGH).map({True: "High", False: "Low"})})
        fg = px.histogram(sc, x="P(high risk)", color="Actual", nbins=30, barmode="overlay",
                          opacity=0.7, log_y=True, title="Model score by actual outcome")
        fg.add_vline(x=THR, line_dash="dash", annotation_text="alert threshold")
        st.plotly_chart(fg, width="stretch")
    imp = D["importance"].sort_values().tail(10)
    st.plotly_chart(px.bar(imp, orientation="h", title="Top feature importances",
                           labels={"value": "Importance", "index": ""}).update_layout(showlegend=False),
                    width="stretch")

with tab4:
    st.markdown(f"""
**Problem.** Satellite operators must decide days in advance whether to manoeuvre away from debris.
**Data.** ESA Collision Avoidance Challenge (Zenodo 4463683): time series of Conjunction Data Messages per event.
**Method.** One row per event from messages received at least 2 days before closest approach. Target is the final risk.
High risk means log10 probability >= {HIGH:.0f}. XGBoost classifies whether the final risk is high; the alert threshold is tuned for F2 on a validation slice.
**Validation.** {meta['folds']}-fold stratified cross-validation: every event is scored by a model that never saw it, so all {meta['high']} high-risk events count in the test. Threshold is tuned inside each fold on training data only.
**Metrics.** High-risk events are rare, so accuracy is misleading; precision, recall and F2 (recall-weighted) are used.
**Limitations.** Single split, no hyperparameter search; research prototype, not for operational decisions.
""")
