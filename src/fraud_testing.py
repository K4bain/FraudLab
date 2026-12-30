"""Interactive benchmark and synthetic testing. History is private to the current session."""
import numpy as np
import pandas as pd
import streamlit as st
from fraud_scoring import score, read_batch, examples_for_demo, demo_batch


def remember(record):
    log = st.session_state.setdefault("history", [])
    record["Run"] = st.session_state.get("run_no", 0) + 1
    st.session_state["run_no"] = record["Run"]
    log.insert(0, record)
    del log[50:]


def show_result(row, models, actual=None):
    kind = "positive" if row.action == "No flags" else "attention"
    st.html(f'<div class="result {kind}"><strong>{row.action}</strong><span>Isolation Forest · {"Flagged" if row.anomaly_flag else "No flag"}</span></div>')
    for name, code in [("Logistic regression", "lr"), ("Random forest", "rf")]:
        s, cut = row[code+"_score"], models["t_" + code]
        flag = "Flagged" if row[code+"_flag"] else "Below cutoff"
        st.html(f'<div class="scoreline"><b>{name}</b><b>{s:.2%}</b></div><div class="track"><div style="width:{s*100:.5f}%"></div><i style="left:{cut*100}%"></i></div><div class="small">{flag} · cutoff {cut:.2%}</div>')
    a, b = st.columns(2)
    a.metric("Calibrated LR", f"{row.probability:.3%}")
    b.metric("Expected loss", f"{row.expected_loss:,.2f}")
    if row.disagreement:
        st.caption("LR and the anomaly layer disagree. The benchmark defence sends this case to review.")
    if actual is None:
        st.caption("Modified transaction • no ground truth is available for this scenario.")
    else:
        with st.expander("Reveal recorded outcome"):
            st.write("Recorded outcome • " + ("Fraud" if actual else "Legitimate"))
            st.caption("This label was looked up after scoring. It was never provided to the estimators.")


def single(examples, audit, models):
    choices = examples_for_demo(audit)
    if "picked_id" in st.session_state:
        st.session_state["case"] = "Choose row ID"
        st.session_state["row_id"] = int(st.session_state.pop("picked_id"))
    left, right = st.columns([1,1], gap="medium")
    with left, st.container(key="inputs"):
        st.markdown("### Transaction inputs")
        case = st.selectbox("Benchmark example", [*choices,"Choose row ID"], key="case")
        if case == "Choose row ID":
            idx = st.number_input("Test row ID", min_value=int(examples.index.min()), max_value=int(examples.index.max()), step=1, key="row_id")
        else:
            idx = choices[case]
        original = examples.loc[[idx]].copy()
        v = models["features"][:-1]
        st.caption(f"Row {idx}   ·   Original amount {original.Amount.iloc[0]:,.2f}")
        amount = st.number_input("Amount", min_value=0., value=float(original.Amount.iloc[0]), step=1., format="%.2f", key=f"amount_{idx}")
        with st.expander("Edit anonymized features · V1–V28"):
            st.caption("Enter exactly 28 comma-separated numbers in V1–V28 order. These are transformed coordinates.")
            values = st.text_area("Feature values", value=",".join(map(str, original[v].iloc[0].tolist())), height=145, key=f"values_{idx}")
        c1,c2 = st.columns([3,2])
        run = c1.button("Run prediction", type="primary", key="predict", icon=":material/play_arrow:", width="stretch")
        def reset():
            st.session_state[f"amount_{idx}"] = float(original.Amount.iloc[0])
            st.session_state[f"values_{idx}"] = ",".join(map(str,original[v].iloc[0].tolist()))
            st.session_state.pop("prediction",None)
        c2.button("Reset", on_click=reset, key="reset_single", width="stretch")
    signature = (idx,amount,values)
    with right, st.container(key="results"):
        st.markdown("### Prediction results")
        if run:
            try:
                vals = [float(s) for s in values.split(",")]
                if len(vals)!=28: raise ValueError()
                x = original.copy()
                x.loc[:,v] = vals
                x["Amount"] = float(amount)
                result = score(x, models).iloc[0]
            except (ValueError, OverflowError):
                st.error("Check Amount and V1–V28. Use exactly 28 finite, comma-separated features within the model's numeric range.")
                return
            unchanged = np.array_equal(x.to_numpy(),original.to_numpy())
            actual = int(audit.loc[idx, "Class"]) if unchanged else None
            st.session_state.prediction = signature,result,actual
            remember({"Type":"Single", "Rows":1, "Row ID":str(idx), "Amount":amount, "Outcome":result.action,
                      "LR":result.lr_score,"RF":result.rf_score,"Anomaly":str(bool(result.anomaly_flag)),"Expected loss":result.expected_loss})
        cached = st.session_state.get("prediction")
        if cached and cached[0] == signature:
            show_result(cached[1],models,cached[2])
        else:
            st.html('<div class="empty"><b>Ready to score</b><p>Choose an example, then run both classifiers. Each score will appear beside its validation cutoff.</p></div>')
    st.caption("For these tests, either classifier or the anomaly layer can prompt review. The robustness experiment uses LR and the anomaly layer only. No flags does not establish legitimacy.")


def batch(examples, audit, models):
    demo = demo_batch(examples, audit)
    source = st.radio("Input source", ["Built-in sample", "Upload CSV"], horizontal=True, key="source")
    raw = demo.to_csv(index=False).encode()
    if source == "Upload CSV":
        upload = st.file_uploader("Anonymized CSV · up to 1,000 rows and 2 MB", type="csv", key="upload")
        raw = upload.getvalue() if upload is not None else None
    else:
        st.caption("25 demonstration rows include deliberately selected edge cases. Their flag rate does not estimate prevalence.")
    st.download_button("Download example CSV", demo.to_csv(index=False), "fraudlab_examples.csv", "text/csv", icon=":material/download:")
    st.caption("Use only public or synthetic data with V1–V28 and Amount. Leave out names, card numbers, Time, row IDs and Class.")
    if raw is None: return
    try:
        x = read_batch(raw, models["features"])
    except ValueError as err:
        st.error(str(err))
        return
    st.success(f"{len(x):,} rows passed the input checks. All 29 features are present.")
    with st.expander("Preview inputs"):
        st.dataframe(x.head(10), hide_index=True)
    if st.button("Score batch", type="primary", key="score_batch", icon=":material/playlist_play:"):
        y = score(x,models)
        y.insert(0, "input_row", np.arange(1, len(y)+1))
        st.session_state.batch_result = raw,y
        flagged = int((y.action != "No flags").sum())
        remember({"Type":"Batch", "Rows":len(y), "Row ID":"—", "Amount":float(y.Amount.sum()),
                  "Outcome":f"{flagged} flagged", "Expected loss":y.expected_loss.sum()})
    current = st.session_state.get("batch_result")
    if current and current[0] == raw:
        y = current[1]
        a,b,c = st.columns(3)
        a.metric("Rows scored",len(y))
        b.metric("At least one flag",int(y.action.ne("No flags").sum()))
        c.metric("Model disagreements", int((y.lr_flag != y.rf_flag).sum()))
        view = y.sort_values("expected_loss", ascending=False, kind="stable")
        if st.checkbox("Show only flagged rows", key="flag_only"): view = view[view.action != "No flags"]
        st.dataframe(view[["input_row","Amount","action","lr_score","rf_score","anomaly_flag","expected_loss"]].round(5),hide_index=True)
        st.download_button("Export results",view.to_csv(index=False),"fraudlab_predictions.csv","text/csv")
        st.caption("input_row uses the original file order, starting at 1. Expected loss uses calibrated LR × Amount.")


def testing(examples, audit, models):
    if "picked_id" in st.session_state: st.session_state["test_mode"] = "Single case"
    mode = st.radio("Test mode", ["Single case", "Batch CSV", "Run history"], horizontal=True, label_visibility="collapsed", key="test_mode")
    if mode == "Single case": single(examples, audit, models)
    elif mode == "Batch CSV": batch(examples, audit, models)
    else:
        st.caption("The last 50 runs in this browser session. Uploaded files and individual feature values are excluded from the history export.")
        history = st.session_state.get("history",[])
        if not history:
            st.info("Run a single prediction or score a CSV to begin a history.")
            return
        data = pd.DataFrame(history).set_index("Run")
        st.dataframe(data.round(5))
        def clear():
            for name in ["history","prediction","batch_result","run_no"]: st.session_state.pop(name,None)
        a,b = st.columns(2)
        a.download_button("Download run history",data.to_csv(),"fraudlab_history.csv","text/csv")
        b.button("Clear run history",on_click=clear,key="clear_history")
