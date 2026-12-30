"""Views for capacity, replay, anomaly review and a single transaction."""
import numpy as np
import pandas as pd
import streamlit as st
from fraud_design import go

BLUE, GREEN = "#2559a5", "#00856a"

def sync_capacity(source, target):
    st.session_state[target] = int(st.session_state[source])

def queue_view(q, facts):
    st.title("Review queue")
    st.caption("Each transaction is ranked by calibrated Logistic Regression probability × Amount. Cost and Amount use the same units.")
    left, exact, right = st.columns([2, 1, 1])
    cap = left.slider("Maximum reviews", 0, len(q), min(500, len(q)), key="cap",
                      on_change=sync_capacity, args=("cap", "cap_exact"))
    exact.number_input("Exact capacity", min_value=0, max_value=len(q), value=min(500, len(q)),
                       step=1, key="cap_exact", on_change=sync_capacity, args=("cap_exact", "cap"))
    fee = right.number_input("Cost per review", min_value=0., value=0., step=1., key="fee")
    # Sorted marginal value is decreasing. Stop at the first non-positive return.
    k = min(cap, int((q.expected_loss > fee).sum()))
    chosen = q.iloc[:k]
    fraud_total = float(q.loc[q.Class == 1, "Amount"].sum())
    caught = int(chosen.Class.sum())
    amount = float(chosen.loc[chosen.Class == 1, "Amount"].sum())
    metrics = st.columns(4)
    metrics[0].metric("Best alert limit", str(k))
    metrics[1].metric("Missed fraud amount", f"{max(0., fraud_total-amount):,.2f}")
    metrics[2].metric("False alarms", str(k-caught))
    metrics[3].metric("Frauds in review", f"{caught} / {facts['test_frauds']}")
    st.caption(f"Review spend {k*fee:,.2f}  ·  Estimated net benefit {chosen.expected_loss.sum()-k*fee:,.2f}  ·  Observed net benefit {amount-k*fee:,.2f}")
    if cap:
        pool = q.head(cap)
        curves = pd.DataFrame({"Expected": np.r_[0., (pool.expected_loss-fee).cumsum()],
                               "Observed": np.r_[0., (pool.Amount*pool.Class-fee).cumsum()]})
        curves.index.name = "Reviews"
        pts = np.unique(np.r_[np.linspace(0,cap,min(cap+1,600),dtype=int), k])
        st.line_chart(curves.iloc[pts], color=[BLUE,GREEN], height=235, x_label="Number reviewed", y_label="Net value")
    else:
        st.info("With zero capacity every fraud is missed and review spend is zero.")
    st.caption("Best means highest estimated net value under the cap. Ties favour fewer alerts. Only the observed outcomes use labels. Both curves assume full prevention of reviewed fraud.")
    with st.expander("How reliable are the loss estimates?"):
        st.write(f"Brier score on the test period (lower is better) was {facts['raw_brier']:.6f} before calibration and {facts['cal_brier']:.6f} after. A high-value false alarm can substantially overstate the expected benefit.")
        st.write("The queue is a retrospective batch ranked across the test period. It does not simulate an online decision at arrival.")
    view = chosen.drop(columns="Class").copy()
    view.insert(0,"rank",np.arange(1,k+1))
    decisions = st.session_state.setdefault("decisions",{})
    view["status"] = view.row_id.map(decisions).fillna("Pending")
    if k:
        st.subheader("Selected transactions")
        st.caption(f"{int(view.status.ne('Pending').sum())} of {k} reviewed in this session. Status changes never alter the benchmark labels.")
        a,b = st.columns(2)
        rank = a.number_input("Queue rank",1,k,1,step=1,key=f"rank_{k}")
        record = view.iloc[rank-1]
        ident = int(record.row_id)
        phases = ["Pending", "Escalated", "Cleared"]
        def change_status(ident, key):
            st.session_state.decisions[ident] = st.session_state[key]
        tag = f"status_{ident}"
        b.selectbox("Review status",phases,index=phases.index(record.status),key=tag,on_change=change_status,args=(ident,tag))
        st.caption(f"Row {ident} · Amount {record.Amount:,.2f} · Probability {record.probability:.3%} · Expected loss {record.expected_loss:,.2f}")
        st.button("Inspect in testing lab", key="inspect", icon=":material/biotech:",on_click=go,args=("Testing lab",ident))
        st.dataframe(view.head(100), hide_index=True, column_config={"probability":st.column_config.NumberColumn(format="%.6f"), "expected_loss":st.column_config.NumberColumn(format="%.2f")})
        st.download_button(f"Export all {k:,} selected rows", view.to_csv(index=False), "selected_reviews.csv", "text/csv")
        st.caption("Up to 100 rows shown. The export includes all selected rows and your session decisions.")

def replay_view(t):
    st.title("Time replay")
    st.caption("Compare a fixed model with expanding-history retraining over six windows.")
    n = int(t.frauds.sum())
    a, b, c = st.columns(3)
    for col, strategy in [(a,"static"), (b,"adaptive")]:
        tp, fp = int(t[strategy+"_tp"].sum()), int(t[strategy+"_fp"].sum())
        col.metric(strategy.title()+" recall", f"{tp/n:.1%}")
        col.caption(f"{tp}/{n} caught · {fp} false alarms")
    c.metric("Retraining events", int(t.retrained_after.sum()))
    c.caption("After windows " + ", ".join(t.loc[t.retrained_after, "window"].astype(str)))
    data = t.set_index("window")
    st.line_chart(data[["static_recall", "adaptive_recall"]].rename(columns={"static_recall":"Static LR", "adaptive_recall":"Adaptive LR"}), height=240, x_label="Window", y_label="Recall", color=[BLUE, GREEN])
    st.write("Both models use the same validation threshold. An update can only affect later windows. The totals above pool fraud counts so a small window cannot dominate the result.")
    st.markdown("**What prompted an update?**")
    which = st.select_slider("Inspect window", options=t.window.astype(int).tolist(), value=6, key="window")
    selected = data.loc[which]
    st.info(f"Window {which} · {selected.frauds} frauds · Static {selected.static_tp} caught vs adaptive {selected.adaptive_tp} · Trigger: {selected.trigger}. " + ("Retrained for the next window." if selected.retrained_after else "No subsequent update."))
    st.caption(f"Shift means the largest absolute feature mean change exceeded 0.5 reference SD. A drop requires at least five frauds and recall more than 10 percentage points below validation ({t.validation_recall.iloc[0]:.1%}). Labels arrive at each window end. The last window has no future batch to retrain for.")
    st.dataframe(t[["window","frauds","static_tp","adaptive_tp","feature","max_mean_shift","trigger","retrained_after"]].round(3), hide_index=True)
    st.download_button("Export complete timeline", t.to_csv(index=False), "timeline.csv", "text/csv")

def robustness_view(r, reviews, trials):
    st.title("Robustness")
    st.caption("Synthetic stress on known test frauds. Other rows stay unchanged. V1–V28 move by at most 0.1 training SD each and Amount by at most 5%. PCA coordinates have no direct real-world interpretation.")
    choice = st.selectbox("Stress scenario", ["Directed", "Random joint", "Amount only", "V only", "Clean"], key="scenario")
    s = r.loc[choice]
    a,b,c,d = st.columns(4)
    a.metric("LR recall", f"{s.lr_recall:.1%}")
    b.metric("Defended recall", f"{s.defended_recall:.1%}")
    c.metric("Evasion success", f"{s.success:.1%}")
    d.metric("After defence", f"{s.success_after:.1%}")
    st.write(f"Across all test rows, adding the anomaly flag changes false alarms from **{s.lr_fp:.0f} to {s.defended_fp:.0f}**. Either flag sends a row for inspection.")
    if s.repeats > 1:
        samples = trials[trials.scenario == choice]
        st.caption(f"Mean over {len(samples)} seeded draws. LR recall ranged from {samples.lr_recall.min():.1%} to {samples.lr_recall.max():.1%}. These repeat the same fraud cases.")
    elif choice == "Directed":
        recovered = s.lost - s.still_lost
        st.write(f"Of {s.eligible:.0f} initially detected frauds, {s.lost:.0f} slipped past LR. The anomaly check recovered {recovered:.0f} of those and flagged {s.defended_tp-s.lr_tp-recovered:.0f} others that clean LR had already missed.")
    st.caption("Evasion success uses the same initially detected LR frauds before and after defence. Recall uses all test frauds. Directed changes follow the fitted LR coefficients. Random changes are uniform within the stated bounds.")
    st.dataframe(r[["repeats","lr_recall","defended_recall","success","success_after","lr_fp","defended_fp"]].round(4))
    st.markdown("**Review queue · directed scenario only**")
    st.caption(f"{len(reviews)} transactions received exactly one flag. The Isolation Forest was trained on legitimate past rows. Its cutoff uses the bottom 1% of legitimate validation scores. This queue is separate from the capacity simulation.")
    visible = reviews.drop(columns="Class")
    source = st.radio("Flag source",["All", "LR only", "Anomaly only"],horizontal=True,key="filter_flags")
    if source != "All": visible = visible[visible.source == source]
    st.caption(f"{len(visible)} matching disagreements · first 100 shown")
    st.dataframe(visible.head(100), hide_index=True)
    st.download_button("Export matching disagreements", visible.to_csv(index=False), "directed_disagreements.csv", "text/csv")
    st.download_button("Export stress trials", trials.to_csv(index=False), "stress_trials.csv", "text/csv")
