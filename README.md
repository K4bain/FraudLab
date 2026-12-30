# FraudLab · Credit card fraud detection

**Live demo on Vercel → [fraudlab.vercel.app](https://fraudlab.vercel.app/)**

[Try a prediction](https://fraudlab.vercel.app/#test) · [Compare models](https://fraudlab.vercel.app/#models) · [Open in Colab](https://colab.research.google.com/github/K4bain/FraudLab/blob/main/notebooks/FraudLab.ipynb) · [View the evidence PDF](evidence/Project_Evidence.pdf)

FraudLab asks two questions. **Which payments look fraudulent?** And **which ones should a team investigate first if it can only review 100?** It compares Logistic Regression and Random Forest, ranks payments by the amount at risk, and tests what happens when transaction patterns or inputs change.

On 56,962 later transactions, **Random Forest caught 55 of 75 frauds with 6 false alarms**. Logistic Regression caught 54 with 26 false alarms. The forest found one more fraud while sending 19 fewer payments to review.

[![FraudLab overview showing the dataset, fraud count and model results](evidence/originals/01_Overview.jpg)](https://fraudlab.vercel.app/)

## Quick mode

### Try the app without installing anything

1. Open the [Testing lab](https://fraudlab.vercel.app/#test). Choose **Both flagged**, click **Run prediction**, then **Reveal recorded outcome**. Both models flag the payment even though the amount is only 1.18.
2. Change **Amount** and run the prediction again. The scores update and the recorded label disappears because the edited transaction has no known outcome.
3. In the [Review queue](https://fraudlab.vercel.app/#queue), leave **Maximum reviews** at 100. Compare **Try free reviews** with **Set fee to 10**. The recommended limit changes from 100 to 37.
4. Open [Time replay](https://fraudlab.vercel.app/#time) to compare six windows, then [Robustness](https://fraudlab.vercel.app/#stress) to inspect cases where the detectors disagree.
5. In [Quality checks](https://fraudlab.vercel.app/#checks), click **Recheck predictions**. The expected result is **202/202 predictions** and **5/5 review policies** matching Colab.

### Verify the project from the command line

With Git and Python 3.10 or later, run the following commands. The check uses only the Python standard library and works offline after cloning.

```bash
git clone https://github.com/K4bain/FraudLab.git
cd FraudLab
python src/quick.py --quick
```

The check reproduces the reference scores, verifies the confusion matrices and checks the queue calculations, replay totals, stress results and model diagnostics. A successful run prints `202 reference predictions reproduced` and ends with `Model diagnostics agree with the held-out confusion matrices`.

You can also open [web/index.html](web/index.html) from the downloaded repository in a browser. It contains the fitted models, examples and recorded results in one file.

## Test your own CSV

Use **Score 25 examples** in the [Testing lab](https://fraudlab.vercel.app/#test) or download **Example CSV**. The same [25-row sample](results/demo.csv) is in the repository. These cases were chosen to illustrate different outcomes, so their fraud rate does not represent the full dataset.

| Input | Requirement |
|---|---|
| Format | UTF-8 CSV with a header, 1 to 1,000 data rows and a maximum size of 2 MiB |
| Columns | Exactly `V1` through `V28` and `Amount`, once each, in any order |
| Values | Finite numbers, no blanks, and an amount of zero or more |
| Exclude | `Time`, `Class`, row IDs, card numbers and personal information |

The V columns are anonymised principal components. A card number and an amount alone cannot supply these features. Use public benchmark examples or synthetic inputs. See the [data dictionary](data_dictionary.md) for input and output definitions.

## Reproduce the full study in Google Colab

The [executed notebook](notebooks/FraudLab.ipynb) contains training, evaluation, all three experiments, Streamlit app generation and automated tests.

1. [Open the repository notebook in Colab](https://colab.research.google.com/github/K4bain/FraudLab/blob/main/notebooks/FraudLab.ipynb) and connect to a hosted CPU runtime. A GPU is unnecessary.
2. For a fresh Python 3.13 runtime, upload [requirements.txt](requirements.txt) to the Colab Files panel and run `%pip install -r /content/requirements.txt` in a setup cell. Restart the runtime if an imported library changed version.
3. Choose **Runtime → Run all**. The notebook downloads the public [MLG–ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), checks the schema and fits the models. The full raw CSV is excluded from this repository.
4. Check the split counts and model scores below. The automated verification cell should report **13 test groups, 8 pages and zero Streamlit exceptions**.
5. Select **Open FraudLab** in the last code output. The Streamlit preview lasts for the current Colab session. Rerun the notebook after a runtime reset.

<details>
<summary>If the Kaggle download returns a sign-in page or an invalid ZIP</summary>

Download the dataset from Kaggle, unzip it and upload `creditcard.csv` to the Colab runtime. Replace the first download cell with the following code, then run the remaining cells in order.

```python
import numpy as np
import pandas as pd
import requests

df = pd.read_csv("/content/creditcard.csv")
assert df.shape == (284807, 31)
assert int(df["Class"].sum()) == 492
```

</details>

### Models and checkpoints

The notebook writes `/content/fraud_models.joblib`, the example and outcome tables, experiment files and five Streamlit modules into the runtime. Run the [checkpoint commands](models/README.md) after the replay and packaging cells to save the final forest, initial logistic model and four adaptive checkpoints. Download the resulting ZIP before disconnecting.

The [portable model export](models/estimators.json) supports the quick check. Running [src/fraud_app.py](src/fraud_app.py) alone in a fresh checkout will fail without the generated runtime files.

## Dataset and evaluation

The dataset has **284,807 transactions, 31 columns and 492 frauds**. Approving every payment would achieve 99.83% accuracy while catching zero frauds. FraudLab therefore reports precision, recall, F1 and confusion counts.

The notebook sorts by `Time` and preserves the original order for ties. Both classifiers use 29 predictors. `Class` supplies the target, and `Time` controls ordering. The notebook checks for missing values and retains 640 exact repeats in training because the dataset has no transaction identifier.

| Period | Transactions | Frauds | Purpose |
|---|---:|---:|---|
| First 60% | 170,884 | 360 | Fit both models |
| Next 20% | 56,961 | 57 | Select thresholds and calibrate the queue |
| Last 20% | 56,962 | 75 | Evaluate on later payments |

Logistic Regression uses a training-fitted standard scaler and up to 1,000 solver iterations. Random Forest uses 50 trees and a minimum of two samples per leaf. Both use seed 42. The study preserves the original class balance and selects each threshold by maximising validation F1.

### Results on the final 20%

| Classifier | Threshold | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.111299 | 0.675 | 0.720 | 0.697 | 0.696 |
| Random Forest | 0.417000 | **0.902** | **0.733** | **0.809** | **0.804** |

| Classifier | Fraud caught | Fraud missed | False alarms | Legitimate payments cleared |
|---|---:|---:|---:|---:|
| Logistic Regression | 54 | 21 | 26 | 56,861 |
| Random Forest | 55 | 20 | 6 | 56,881 |

Precision measures how many alerts were correct. Recall measures how many actual frauds the model caught. F1 is their harmonic mean. The [model results](https://fraudlab.vercel.app/#models) show both confusion matrices. The [saved figure](results/figure_1.png) also shows how precision changes with recall across thresholds.

## Three experiments

The experiments use Logistic Regression as a common baseline. The Random Forest result above is a separate comparison.

### 1. Which alerts justify the review cost?

The [review queue](https://fraudlab.vercel.app/#queue) ranks payments by **calibrated fraud probability × Amount**. For each possible review count up to capacity, it sums the selected scores and subtracts the total review fee. It chooses the smallest count with the highest estimated net value, including zero. Only then does it use recorded labels to evaluate the choice.

| Capacity | Cost per review | Best alert limit | Frauds selected | False alarms | Missed fraud amount |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 7,729.26 |
| 100 | 0 | 100 | 24 | 76 | 2,556.81 |
| 100 | 10 | 37 | 17 | 20 | 2,875.07 |
| 500 | 0 | 500 | 48 | 452 | 2,401.58 |
| 500 | 10 | 37 | 17 | 20 | 2,875.07 |

At a fee of 10, the next payment after the first 37 no longer justifies its review cost. If a reviewer could prevent every selected fraud, the recorded net would be **7,729.26 − 2,875.07 − 370 = 4,484.19** in dataset units.

The estimate was much higher at 28,709.92, partly because of a large legitimate payment. Sigmoid calibration also increased test Brier error from 0.000656 to 0.000669. Treat the limit as a model recommendation. Actual savings depend on probability quality and how often reviewers prevent a loss.

[Review scenarios](results/review_scenarios.csv) · [Queue chart](results/figure_2.png)

### 2. Does retraining help as payments change?

[Time replay](https://fraudlab.vercel.app/#time) splits the test period into six consecutive windows. Both models score each window before its labels become available. The adaptive model refits on completed history when either condition holds and another window remains.

- The largest change in a feature mean exceeds 0.5 reference standard deviations.
- Adaptive recall falls more than 10 percentage points below validation recall, with at least five frauds in the window.

V3 triggered updates after windows 1 through 4. The adaptive model lost one detection in window 2 and gained one in window 6. **Both caught 54 of 75 frauds (72% recall)**. False alarms fell from 26 to 22. The simulation assumes labels arrive after each window. Real investigations can take longer.

[Timeline data](results/timeline.csv) · [Recall and drift chart](results/figure_3.png)

### 3. What does anomaly screening recover?

[Robustness](https://fraudlab.vercel.app/#stress) compares a directed sensitivity test with three random controls, each repeated across 20 seeds. Only the 75 known frauds change. Amount varies by at most 5% and each V feature by at most 0.1 training standard deviations.

An Isolation Forest with 80 trees learns from 30,000 legitimate training payments. It flags scores below the first percentile of legitimate validation scores. The combined policy flags a case if either detector flags it. A case enters the disagreement list if exactly one detector flags it.

| Under directed changes | Logistic Regression | With anomaly screening |
|---|---:|---:|
| Frauds detected | 49 of 75 | 53 of 75 |
| Recall | 65.3% | 70.7% |
| Evasion success | 5 of 54 (9.3%) | 4 of 54 (7.4%) |
| False alarms | 26 | 375 |

Evasion success uses the 54 frauds caught before any changes. The anomaly detector recovered one lost case and found three previously missed frauds. It also added 349 false alarms. The **418 disagreements** would exceed a 100-review budget. These synthetic changes measure model sensitivity in anonymised feature space.

[Stress results](results/robustness.csv) · [Disagreements](results/disagreements.csv) · [Recall chart](results/figure_4.png)

## Application and deployment

- **Vercel** serves [fraudlab.vercel.app](https://fraudlab.vercel.app/) from the standalone [web](web/) directory. The browser scores examples using embedded fitted models and recalculates the queue when the controls change. The replay and robustness pages display saved Colab experiments.
- **Google Colab** runs the Python training pipeline and generates the Streamlit application. The [recorded test output](results/run.txt) covers CSV validation, scoring, navigation and all three experiments.
- **To host another copy**, use `web/` as the static site root with `index.html` as the entry point. No Python server, build step or API key is needed. Rerunning Colab does not automatically refresh the embedded browser data or redeploy the site.

FraudLab is an academic demonstration. It does not connect to a bank, process payments or block transactions. A flag is a reason to investigate.

## Repository guide

| Path | Contents |
|---|---|
| [notebooks/FraudLab.ipynb](notebooks/FraudLab.ipynb) | Full Colab workflow with saved outputs |
| [src/](src/) | Scoring, input validation, Streamlit pages, tests and diagnostics |
| [web/](web/) | Self-contained browser application |
| [models/](models/) | Portable estimators and checkpoint instructions |
| [results/](results/) | Metrics, plots, example data, reference predictions and [test records](results/verification.json) |
| [evidence/](evidence/) | [Evidence PDF](evidence/Project_Evidence.pdf), [16 original screenshots](evidence/originals/) and [checksum index](evidence/index.csv) |
| [experiment_log.csv](experiment_log.csv) | Two baselines, five queue policies, six replay windows and five stress summaries |
| [data_dictionary.md](data_dictionary.md) | Field definitions, units and metric formulas |
| [requirements.txt](requirements.txt) | Python dependencies for the full workflow |

For the additional accuracy and log-loss analysis, run [src/diagnostics.py](src/diagnostics.py) in a separate Colab session with the same dependencies. It prints 24 rows covering the logistic baseline and seven forest sizes on each split. Compare them with the [saved diagnostics](results/diagnostics.json) and [tree-count curves](results/forest_diagnostics.png).

**Hamza Noor** · BS Artificial Intelligence, Group B · Machine Learning Lab · IMSciences, Peshawar
