from pathlib import Path
import json
import joblib
import numpy as np
from fraud_design import navigation, overview, comparison, tiles, go
from fraud_testing import testing
from fraud_scoring import score, demo_batch
import pandas as pd
import streamlit as st
from fraud_views import queue_view, replay_view, robustness_view

st.set_page_config(page_title="FraudLab · Credit card fraud", page_icon=":material/shield:", layout="wide", initial_sidebar_state="auto")
ROOT = Path(__file__).resolve().parent

@st.cache_resource(show_spinner=False)
def load_study(stamp):
    frames = {n: pd.read_csv(ROOT / (n + ".csv"), float_precision="round_trip")
              for n in ["review_queue", "baselines", "timeline", "robustness", "disagreements", "stress_trials", "review_scenarios"]}
    return (frames, json.loads((ROOT / "study.json").read_text()),
            joblib.load(ROOT / "fraud_models.joblib"), pd.read_parquet(ROOT / "examples.parquet"),
            pd.read_parquet(ROOT / "outcomes.parquet"))

frames, facts, models, examples, audit = load_study((ROOT / "study.json").stat().st_mtime_ns)
q, scores = frames["review_queue"], frames["baselines"]


def quality():
    st.title("Quality checks")
    st.caption("Check the loaded data, confirm predictions against saved benchmark scores and inspect the automated test run.")
    timeline = frames["timeline"]
    r = frames["stress_trials"]
    checks = [
        ("Data", "Test records align by unique row ID", examples.index.is_unique and examples.index.equals(audit.index) and len(examples) == facts["test_rows"]),
        ("Inputs", "29 finite features, with labels and time excluded", len(examples.columns)==29 and examples.columns.tolist()==models["features"] and not {"Class", "Time"}.intersection(examples.columns) and np.isfinite(examples.to_numpy()).all()),
        ("Outcomes", "Both confusion matrices account for every test row", (scores[["TN","FP","FN","TP"]].sum(axis=1)==len(audit)).all() and ((scores.TP+scores.FN)==audit.Class.sum()).all()),
        ("Queue", "Each row appears once in descending expected loss", q.row_id.is_unique and q.expected_loss.is_monotonic_decreasing and np.array_equal(np.sort(q.row_id),examples.index) and np.allclose(q.probability*q.Amount,q.expected_loss)),
        ("Replay", "Window totals and time order match the test period", timeline.rows.sum()==len(audit) and timeline.frauds.sum()==audit.Class.sum() and (timeline.time_start.to_numpy()[1:]>=timeline.time_end.to_numpy()[:-1]).all()),
        ("Defence", "Same eligible frauds across all stress conditions", r.eligible.eq(scores.TP.iloc[0]).all() and (r.still_lost<=r.lost).all() and r.lr_fp.nunique()==1)]
    results = pd.DataFrame([(a,b,"Pass" if ok else "Fail") for a,b,ok in checks], columns=["Area","Invariant","Result"])
    st.subheader(f"{int(results.Result.eq('Pass').sum())} of {len(checks)} data checks passed")
    st.dataframe(results,hide_index=True)
    if st.button("Recheck 100 predictions",key="audit_models",icon=":material/play_arrow:",type="primary"):
        sample = examples.loc[audit.Class.eq(1)].head(50)
        probe = pd.concat([sample,examples.loc[audit.Class.eq(0)].sample(100-len(sample),random_state=42)])
        measured = score(probe,models)
        actual = audit.loc[probe.index]
        verified = np.allclose(measured.lr_score,actual.lr_score) and np.allclose(measured.rf_score,actual.rf_score) and np.allclose(measured.expected_loss,q.set_index("row_id").loc[probe.index,"expected_loss"])
        if verified: st.success("100 of 100 cases reproduced both classifier scores and expected loss.")
        else: st.error("Score mismatch. Re-run the notebook from the first cell.")
    st.subheader("Automated application tests")
    report = ROOT / "checks.json"
    sources = [ROOT / f"fraud_{unit}.py" for unit in ("app","scoring","design","testing","views")] + [ROOT / "study.json"]
    if report.exists() and report.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in sources):
        proof = json.loads(report.read_text())
        st.caption("Latest completed run in this Colab session · " + proof["time"])
        st.dataframe(pd.DataFrame(proof["tests"]),hide_index=True)
        st.download_button("Export verification report",report.read_bytes(),"fraudlab_checks.json","application/json")
    else:
        st.info("Run the automated checks cell in Colab to generate a current report.")


def methodology():
    st.title("Methodology")
    st.write("The project asks how well two classifiers detect rare fraud on later transactions, and how review budgets, model drift and synthetic changes affect their decisions.")
    st.markdown("[MLG–ULB credit card fraud dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    st.subheader("Chronological split")
    table = pd.DataFrame([{"Period":label,"Rows":facts[key+"_rows"],"Frauds":facts[key+"_frauds"],"Purpose":why} for key,label,why in [("train","First 60%","Fit the classifiers and training statistics"),("val","Next 20%","Choose F1 thresholds, calibration and anomaly cutoff"),("test","Last 20%","Report the benchmark and simulate later decisions")]])
    st.dataframe(table, hide_index=True)
    st.write(f"Time orders the events. Only Amount and V1–V28 enter the classifiers. We kept {facts['train_duplicates']} exact duplicate training rows because no unique event identifier is available. Class imbalance is preserved.")
    content = [
        ("Training and model comparison", "Logistic Regression uses a scaler fitted on training data. Random Forest fits 50 trees with a minimum of two samples per leaf. Each model has its own validation-selected F1 cutoff. The test split is held out for evaluation. A higher recall catches more fraud, while a higher precision reduces unnecessary reviews."),
        ("Review economics", "The queue orders calibrated LR probability × Amount, then takes positive expected gains up to the review limit. This assumes full prevention and a fixed cost per review. Labels measure the observed result after selection. In this run a legitimate transaction worth 25,691.16 pushed the estimate well above the observed benefit."),
        ("Drift and label timing", "We score six ordered windows before revealing their labels. A maximum standardized feature mean shift above 0.5 or a validation recall drop above ten percentage points with at least five frauds can trigger an expanding-history refit. The threshold stays fixed. Equal overall recall can conceal opposite changes across individual windows."),
        ("Stress testing and review", "The lab compares the existing LR-directed check with 20 random seeds for each of three controls. An Isolation Forest uses 30,000 legitimate training rows. Its cutoff is the first percentile of legitimate validation scores. The defence is the union of the LR and anomaly flags. Disagreements require review. More flags can recover frauds at a substantial false-alarm cost."),
        ("Scope and limitations", "This retrospective, anonymized benchmark cannot establish live performance. The synthetic coordinates are hard to interpret, the same fraud cases recur in the trials, and the replay assumes prompt labels. Do not enter personal payment data. This demo does not process payments or contact a bank.")]
    for name,text in content:
        with st.expander(name): st.write(text)
    st.caption("Tested runtime · " + "   /   ".join(f"{k} {v}" for k,v in facts["versions"].items()))
    st.download_button("Download benchmark summary", json.dumps(dict(dataset=facts,models=scores.to_dict("records"),scenarios=frames["review_scenarios"].round(3).to_dict("records"),replay=frames["timeline"].to_dict("records"),robustness=frames["robustness"].to_dict("records")),indent=2),"fraudlab_summary.json","application/json")


page = navigation()
if page == "Overview": overview(scores,facts)
elif page == "Testing lab":
    st.title("Testing lab")
    st.caption("Use anonymized examples or synthetic inputs. Predictions are review signals, never proof of fraud.")
    testing(examples, audit, models)
elif page == "Model results": comparison(scores,audit)
elif page == "Review queue": queue_view(q,facts)
elif page == "Time replay": replay_view(frames["timeline"])
elif page == "Robustness": robustness_view(frames["robustness"].set_index("scenario"),frames["disagreements"],frames["stress_trials"])
elif page == "Quality checks": quality()
elif page == "Methodology": methodology()
st.divider()
st.caption("FraudLab   /   Academic demonstration   ·   Public, anonymized transactions   ·   Review decisions stay in this session")
