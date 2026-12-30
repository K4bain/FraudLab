"""Common validation and scoring for single cases, queues and uploaded batches."""
import csv, io
import numpy as np
import pandas as pd

LIMIT = 1000
MAX_BYTES = 2 * 1024 * 1024

def validate(frame, features):
    if not 1 <= len(frame) <= LIMIT:
        raise ValueError(f"Supply between 1 and {LIMIT:,} rows.")
    if frame.columns.has_duplicates or set(frame.columns) != set(features):
        raise ValueError("Use exactly V1 through V28 and Amount. Remove IDs, Class, Time and any other columns.")
    x = frame.loc[:, features].apply(pd.to_numeric, errors="coerce").astype(float)
    bad = ~np.isfinite(x.to_numpy())
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ValueError(f"Check data row {i+1}, {features[j]}. Every value must be a finite number.")
    if x.Amount.lt(0).any():
        raise ValueError("Amount must be zero or more.")
    if (x.abs() > np.finfo(np.float32).max).any().any():
        raise ValueError("An input exceeds the numerical range of the forest.")
    return x

def read_batch(raw, features):
    if len(raw) > MAX_BYTES:
        raise ValueError("Choose a CSV of 2 MB or less.")
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        header = [h.strip() for h in next(rows, [])]
        if len(header) != len(features) or set(header) != set(features):
            raise ValueError("Expected exactly V1 through V28 and Amount, once each. Download the template below.")
        data = []
        for line in rows:
            if not line: continue
            if len(line) != len(header):
                raise ValueError(f"Data row {len(data)+1} has the wrong number of fields.")
            data.append(line)
            if len(data) > LIMIT: raise ValueError("Split the CSV into batches of at most 1,000 rows.")
    except (UnicodeDecodeError, csv.Error) as err:
        raise ValueError("Choose a valid UTF-8, comma-separated file.") from err
    return validate(pd.DataFrame(data, columns=header), features)

def score(frame, m):
    x = validate(frame, m["features"])
    lr, rf, prob = (m[key].predict_proba(x)[:,1] for key in ["lr", "rf", "cal"])
    left, right = lr >= m["t_lr"], rf >= m["t_rf"]
    anomaly = m["anomaly"].score_samples(x) < m["cutoff"]
    # The interactive triage policy is intentionally separate from the LR-only experiments.
    action = np.select([left & right, left | right | anomaly],
                       ["Both models flagged", "Manual review"], default="No flags")
    return pd.DataFrame(dict(Amount=x.Amount, lr_score=lr, rf_score=rf, lr_flag=left,
                             rf_flag=right, anomaly_flag=anomaly, disagreement=left != anomaly,
                             probability=prob, expected_loss=prob*x.Amount.to_numpy(), action=action), index=x.index)

def examples_for_demo(audit):
    truth = audit.Class.eq(1)
    lr, rf = audit.lr_flag, audit.rf_flag
    groups = {"Both flagged": truth & lr & rf, "Routine payment": ~truth & ~lr & ~rf,
              "Model split": lr != rf, "False alarm": ~truth & (lr | rf),
              "Missed fraud": truth & ~lr & ~rf}
    return {label:int(audit.index[mask][0]) for label, mask in groups.items() if mask.any()}

def demo_batch(examples, audit):
    picked = list(examples_for_demo(audit).values())
    ids = pd.Index(picked + list(examples.sample(n=25, random_state=42).index)).unique()[:25]
    return examples.loc[ids].reset_index(drop=True)
