# Data dictionary

The public [MLG–ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 rows, 31 numeric columns and 492 fraud labels. Rows represent transactions. Keep the source order when Time ties.

| Field | Type or units | Meaning and use |
|---|---|---|
| Time | Seconds | Elapsed time from the first transaction. Orders the split and replay. Excluded from inference. |
| V1–V28 | 28 real-valued predictors | Anonymised principal components. Original business meanings are unavailable. Keep all 28, in numeric order. |
| Amount | Nonnegative number | Payment value in dataset units. Predictor and review exposure. |
| Class | Binary integer | 1 for recorded fraud, 0 for legitimate. Label only. |
| row_id | Integer | Zero-based row position after the stable sort. No customer identifier is available. |
| lr_score, rf_score | 0 to 1 | Raw positive-class scores for the logistic and forest classifiers. |
| probability | 0 to 1 | Logistic score after sigmoid calibration on the validation period. |
| expected_loss | Amount units | Calibrated probability multiplied by Amount. Sort descending. |
| capacity, cost, best_k | Counts and units per review | Maximum reviews, fee and best expected net prefix size. Equal gain favours fewer alerts. |
| caught, false_alarms | Counts | Selected frauds and selected legitimate payments. |
| missed_amount | Amount units | Sum of fraud amounts outside review. |
| observed_net, expected_net | Amount units | Selected fraud amount or summed expected losses, less total review fees. Full prevention is assumed. |
| TP, FP, FN, TN | Counts | Correct alerts, false alerts, missed frauds and correctly cleared payments. |
| precision, recall, F1 | Fractions | TP/(TP+FP), TP/(TP+FN) and 2TP/(2TP+FP+FN). |
| average_precision | Fraction | Precision averaged across recall increments. |
| window, max_mean_shift | Index, SD | Test window 1 through 6 and largest absolute standardised shift in feature means. |
| static_tp, adaptive_tp, static_fp, adaptive_fp | Counts | Correct and false alerts before updates, grouped by algorithm and window. |
| trigger, retrained_after | Text, Boolean | Reason for alert and whether a model refit followed this window. |
| lr_recall, defended_recall | Fractions | Share of 75 frauds flagged by LR or by either LR or the anomaly layer. |
| eligible, lost, still_lost | Counts | 54 initially detected cases, how many evade LR, and how many evade both. |
| success, success_after | Fractions | Lost divided by eligible, before and after anomaly screening. |
| tested_amount, source | Number, text | Amount under synthetic stress and the sole flagging detector in a disagreement. |

Batch input accepts exactly the 29 predictors, in any order, with no duplicate columns, missing values, extra fields or infinities. The 25 demo rows include deliberately selected cases. Their flag rate does not represent the population. Random scenarios average 20 seeded trials, so counts can be fractional.

In results/diagnostics.json, split names the chronological period. Trees are the number of forest estimators averaged, with zero denoting the logistic baseline. Accuracy is the fraction classified correctly at the original threshold. Log loss is the mean negative log probability of the true class. Lower loss is better.
