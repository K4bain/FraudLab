# @title 5 · Automated verification | Scoring, invalid CSVs, page navigation and experiments
import importlib, logging
from datetime import datetime, timezone
from streamlit.testing.v1 import AppTest
import fraud_scoring, fraud_design, fraud_testing, fraud_views
for module in [fraud_scoring, fraud_design, fraud_testing, fraud_views]:
    importlib.reload(module)
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)

report = base / "checks.json"
report.unlink(missing_ok=True)
passed = []
def record(area, description):
    passed.append({"Section": area, "Check": description, "Result":"Pass"})
    print(f"PASS  {area} • {description}")

def checked(app):
    assert not app.exception, [item.message for item in app.exception]
    return {m.label: m.value for m in app.metric}

def press(key):
    at.button(key=key).click()
    return checked(at.run())

def open_page(n):
    m = press(f"nav_{n}")
    assert at.session_state["page"] == fraud_design.PAGES[n][0]
    return m

# Test the same parser used by the uploader. Never supply target labels as predictors.
from fraud_scoring import read_batch, score, demo_batch
examples = pd.read_parquet(base / "examples.parquet")
validation_models = joblib.load(base / "fraud_models.joblib")
example_batch = demo_batch(examples, audit)
clean = read_batch(example_batch[features[::-1]].to_csv(index=False).encode(),features)
assert clean.columns.tolist() == features and np.allclose(clean,example_batch)
record("CSV", "25 rows accepted and shuffled columns restored")
invalid = [b"", b"not,a,csv", example_batch.assign(Class=0), example_batch.drop(columns="V3"),
           example_batch.assign(Amount=-1), example_batch.assign(V1=np.nan),
           example_batch.assign(V4=np.inf), example_batch.assign(V6="abc"),
           pd.concat([example_batch]*41), example_batch.rename(columns={"V2":"V1"}),b"x"*(2*1024**2+1)]
for sample in invalid:
    try: read_batch(sample if isinstance(sample,bytes) else sample.to_csv(index=False).encode(),features)
    except ValueError: continue
    raise AssertionError("Invalid batch was accepted")
record("CSV", f"{len(invalid)} malformed, unsafe or oversized inputs rejected")

at = AppTest.from_file("/content/fraud_app.py", default_timeout=60).run()
checked(at)
assert len(fraud_design.PAGES) == 8 and at.session_state["page"] == "Overview"
press("start")
assert at.session_state["page"] == "Testing lab"
press("predict")
sig, assessed, actual = at.session_state["prediction"]
assert actual == 1 and assessed.lr_flag and assessed.rf_flag
assert np.isclose(assessed.lr_score,audit.loc[sig[0],"lr_score"])
assert np.isclose(assessed.rf_score,audit.loc[sig[0],"rf_score"])
record("Single case", "Both model scores reproduced on a known fraud")
at.number_input(key=f"amount_{sig[0]}").set_value(0.)
press("predict")
_, edited, label = at.session_state["prediction"]
assert edited.expected_loss == 0. and label is None
press("reset_single")
assert at.number_input(key=f"amount_{sig[0]}").value == float(examples.loc[sig[0],"Amount"])
record("Single case", "Modified amount, label suppression and reset")
at.radio(key="test_mode").set_value("Batch CSV")
checked(at.run())
m = press("score_batch")
assert int(m["Rows scored"]) == 25
scored = at.session_state["batch_result"][1]
assert np.allclose(scored.rf_score,rf.predict_proba(example_batch)[:,1])
assert np.allclose(scored.expected_loss,example_batch.Amount * cal.predict_proba(example_batch)[:,1])
record("Batch", "25 scores and expected losses match independent inference")
at.radio(key="test_mode").set_value("Run history")
checked(at.run())
assert len(at.session_state["history"])==3
press("clear_history")
assert "history" not in at.session_state
record("History", "Three test runs recorded and cleared")
open_page(2)
at.radio(key="compare_model").set_value(scores_name := results.model.iloc[0])
checked(at.run())
assert at.radio(key="compare_model").value==scores_name
record("Comparison", "Classifier switch and confusion matrices rendered")
open_page(3)
# Against a cumulative-utility search, including zero and unaffordable reviews.
for cap, fee in [(0,0.), (100,10.), (500,0.), (500,100000.)]:
    at.slider(key="cap").set_value(cap)
    at.number_input(key="fee").set_value(fee)
    m = checked(at.run())
    ref = review_summary(cap, fee)
    assert int(m["Best alert limit"]) == ref["best_k"] <= cap
    assert m["Missed fraud amount"] == f"{ref['missed_amount']:,.2f}"
    assert int(m["False alarms"]) == ref["false_alarms"]
    print(f"Capacity {cap:3} • cost {fee:9,.2f} • best k {ref['best_k']:3} • {ref['caught']:2} frauds • {ref['false_alarms']:3} false alarms")

at.number_input(key="cap_exact").set_value(23)
at.number_input(key="fee").set_value(0.)
assert checked(at.run())["Best alert limit"] == "23" and at.slider(key="cap").value == 23
print("Exact capacity and slider synchronised at 23 reviews.")

record("Queue", "Five capacity policies match cumulative net value")
first = int(queue.row_id.iloc[0])
at.selectbox(key=f"status_{first}").set_value("Escalated")
checked(at.run())
assert at.session_state["decisions"][first] == "Escalated"
press("inspect")
assert at.number_input(key="row_id").value == first
press("predict")
assert np.isclose(at.session_state["prediction"][1].expected_loss, queue.expected_loss.iloc[0])
record("Queue", "Escalated review opens the same row in testing")
m = open_page(4)
for model in ["static", "adaptive"]:
    assert m[model.title()+" recall"] == f"{timeline[model+'_tp'].sum()/test.Class.sum():.1%}"
assert int(m["Retraining events"])==timeline.retrained_after.sum()
record("Replay", "Both pooled recalls and update count verified")
open_page(5)
for scenario in robustness.index:
    at.selectbox(key="scenario").set_value(scenario)
    m = checked(at.run())
    r = robustness.loc[scenario]
    assert m["LR recall"] == f"{r.lr_recall:.1%}" and m["Defended recall"] == f"{r.defended_recall:.1%}"
    assert m["Evasion success"] == f"{r.success:.1%}" and m["After defence"] == f"{r.success_after:.1%}"
at.radio(key="filter_flags").set_value("Anomaly only")
checked(at.run())
assert len(at.dataframe[-1].value) == min(100, int((review.source == "Anomaly only").sum()))
record("Robustness", "All five stress conditions and the disagreement filter")
open_page(6)
assert at.dataframe[0].value.Result.eq("Pass").all()
press("audit_models")
assert len(at.success)==1
record("Audit", "Six invariants and 100 rescored cases")
open_page(7)
open_page(0)
record("Navigation", "All eight pages opened without an exception")
report.write_text(json.dumps({"time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "tests":passed},indent=2))
open_page(6)
assert len(at.dataframe[-1].value) == len(passed)
print(f"PASS • {len(passed)} test groups • 8 pages • zero Streamlit exceptions. Report published in Quality checks.")
