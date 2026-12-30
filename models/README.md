# Fitted models and replay checkpoints

The portable estimators.json includes the scaler, logistic coefficients, sigmoid parameters, two classification thresholds, 50 random forest trees, 80 isolation trees and the anomaly cutoff. src/quick.py uses only this export and the reference predictions.

For the original scikit-learn objects, run the notebook through the packaging cell. It saves /content/fraud_models.joblib with the two classifiers, the calibrated pipeline, Isolation Forest, features and cutoffs. The recommended unperturbed classifier is Random Forest with its validation-selected threshold.

To reproduce the checkpoints as well, run the following in a new Colab cell after the time replay and packaging cells. The loop follows the recorded retraining decisions. The history includes only data available after the window in the filename. A fresh Colab runtime clears generated files.

```python
from pathlib import Path
import joblib, copy, shutil
checkpoint_dir = Path("/content/checkpoints")
checkpoint_dir.mkdir(exist_ok=True)
shutil.copyfile("/content/fraud_models.joblib", checkpoint_dir / "fraud_models.joblib")
joblib.dump({"model":rf, "threshold":t_rf, "features":features}, checkpoint_dir / "final_rf.joblib")
replayed = copy.deepcopy(lr)
joblib.dump({"model":replayed, "threshold":t_lr}, checkpoint_dir / "lr_initial.joblib")
for event, block in zip(timeline.itertuples(), chunks):
    if event.retrained_after:
        past = df.iloc[:int(block.index[-1])+1]
        replayed.fit(past[features], past.Class)
        joblib.dump({"model":replayed, "threshold":t_lr}, checkpoint_dir / f"lr_after_{event.window}.joblib")
assert len(list(checkpoint_dir.glob("lr_after_*.joblib"))) == 4
shutil.make_archive("/content/checkpoints", "zip", checkpoint_dir)
```
