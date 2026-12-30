# Public Kaggle dataset; runs in the Colab cloud runtime, not on this computer.
import io, zipfile, requests
import numpy as np
import pandas as pd
url = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"
response = requests.get(url, timeout=180)
response.raise_for_status()
archive = zipfile.ZipFile(io.BytesIO(response.content))
print("Archive:", archive.namelist())
df = pd.read_csv(archive.open("creditcard.csv"))
print("Rows, columns:", df.shape, "| frauds:", int(df["Class"].sum()))
# Replay in time order. Keep Time for ordering, not as a predictor.
df = df.sort_values("Time", kind="stable").reset_index(drop=True)
features = [f"V{i}" for i in range(1, 29)] + ["Amount"]
assert set(features + ["Time", "Class"]).issubset(df.columns)
assert df[features + ["Time", "Class"]].notna().all().all()
n = len(df)
i, j = int(n * 0.6), int(n * 0.8)
train, val, test = df.iloc[:i].copy(), df.iloc[i:j].copy(), df.iloc[j:].copy()
print(pd.DataFrame({"rows": [len(train), len(val), len(test)], "frauds": [train.Class.sum(), val.Class.sum(), test.Class.sum()]}, index=["train", "validation", "test"]))
# Baselines: fit on past transactions only.
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
rf = RandomForestClassifier(n_estimators=50, min_samples_leaf=2, n_jobs=-1, random_state=42)
lr.fit(train[features], train.Class)
rf.fit(train[features], train.Class)
print("Both baseline models fitted.")
# @title Baselines | Thresholds, precision–recall curves and confusion matrices
# Select thresholds on validation, then evaluate once on the later test period.
def choose_threshold(y, p):
  pr, rec, thresholds = precision_recall_curve(y, p)
  f = 2 * pr[:-1] * rec[:-1] / (pr[:-1] + rec[:-1] + 1e-12)
  return float(thresholds[np.argmax(f)])
p_val_lr = lr.predict_proba(val[features])[:, 1]
p_val_rf = rf.predict_proba(val[features])[:, 1]
t_lr = choose_threshold(val.Class, p_val_lr)
t_rf = choose_threshold(val.Class, p_val_rf)

from sklearn.metrics import accuracy_score,log_loss
import json, sklearn
report_rows=[]
for label,group in [('Train',train),('Validation',val),('Test',test)]:
    X=group[features]; y=group.Class
    def logrow(model,n,p,t):
        report_rows.append(dict(split=label,model=model,trees=n,accuracy=accuracy_score(y,p>=t),log_loss=log_loss(y,p),f1=f1_score(y,p>=t)))
    logrow('LR',0,lr.predict_proba(X)[:,1],t_lr)
    arr=X.to_numpy(dtype=np.float32); cum=np.zeros(len(group))
    for n,tree in enumerate(rf.estimators_,1):
        cum+=tree.predict_proba(arr)[:,1]
        if n in [1,5,10,20,30,40,50]:logrow('RF',n,cum/n,t_rf)
print('RESULTS_JSON',json.dumps(report_rows))
print('DIAGNOSTIC_DONE',sklearn.__version__,t_lr,t_rf)