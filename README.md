# Credit card fraud detection

Hamza Noor · BS AI, Group B · Machine Learning Lab · IMSciences

[Live demonstration](https://fraudlab.vercel.app/) · [Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The two classifiers score payments. A separate queue ranks the expected fraud amount, a time replay tests retraining, and a stress experiment measures how anomaly screening affects detections and false alarms.

## Quick mode

Open the live demonstration or open `web/index.html` in a browser. No package installation, secrets, network calls for scoring or model training are needed. Under Testing lab choose Both flagged, run a prediction and reveal the label. Use Review queue with capacity 100 and fees 0 and 10. Time replay and Robustness show the recorded Colab experiments. Quality checks compares the browser against Colab on 202 cases and five review policies.

To verify exported models and results in seconds, run the following from the project root with Python 3.10 or later. The quick check uses the standard library.

```bash
python src/quick.py --quick
```

## Full run in Google Colab

1. Open `notebooks/FraudLab.ipynb` in Colab and connect to a hosted CPU runtime. The notebook uses the standard scientific stack and installs Streamlit. The recorded versions are in `requirements.txt`. For a clean compatible Python 3.13 runtime, upload requirements.txt and run `%pip install -r /content/requirements.txt` before running the project. Restart the runtime if the imported package versions change.
2. Select Runtime → Run all. The first code cell reads the public Kaggle archive over HTTPS. If the service returns an access screen, obtain creditcard.csv from the dataset page, place it in the Colab runtime and use `import pandas as pd, numpy as np, requests` followed by `df = pd.read_csv('/content/creditcard.csv')` in place of the download cell.
3. Check the split, figures, model results and 13 test groups. Select Open FraudLab in the last code output. The Streamlit server runs only during the Colab session. A new session needs a fresh run. Do not commit preview links.
4. See `models/README.md` for checkpoint commands. The notebook writes the five Streamlit modules into the same runtime directory as the generated data. Their copies under src are for source review. The AppTest cell provides the setup for src/check_app.py, which uses the notebook namespace.

## Study design and outcomes

Keep the original order within tied times. Fit on 170,884 rows, select F1 thresholds on 56,961 validation rows and test on the last 56,962. Exclude Time and Class from inputs. Random Forest detected 55 of 75 frauds with 6 false alarms. Logistic Regression found 54 with 26. The three experiments use the logistic baseline. The alert limit is based on estimated loss, with actual labels used for retrospective evaluation. The stress test is synthetic. The application has no bank connection.

## Files

- `experiment_log.csv` contains two baselines, five review settings, six replay windows and five stress summaries. Blank cells are inapplicable. Run time is the UTC verification timestamp.
- `results/` contains reported tables, figures, Colab test output, benchmark example CSV and scored reference cases.
- `evidence/` contains the screenshot index, original images and evidence PDF.
- `notebooks/` contains the executable analysis and app generation. Only temporary launch output and runtime metadata have been omitted from the exported notebook.
- `web/` contains the standalone browser edition. Only this directory is used for the website. No repository files or student records are needed for the public page.

Use only public or synthetic data. The original dataset is not included as a full raw CSV. Its terms apply to benchmark examples and results.

## Extra report diagnostics

For the curves in Chapter 5 use a separate Colab session and run `src/diagnostics.py` with the same dependencies. This reruns the public download, split and baseline fits. It prints `RESULTS_JSON` with 24 rows, saved in `results/diagnostics.json`. For each data split, compare the logistic model with the first 1, 5, 10, 20, 30, 40 and 50 trees using the original threshold. These retrospective curves do not change the selected model. The test rows are for reporting only.
