# Concrete compressive strength prediction — BeyondDimension
Machine Learning (AIT 511), IIIT Bangalore, Project 4.4.

Rajat Aswani (MT2026077), Rishabh Maurya (MT2026079), Sanjiv Mishra (MT2026086).

Dataset: [UCI Concrete Compressive Strength, ID 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength). No additional dataset is used.

Run `pip install -r requirements.txt`, then `python -m src.run_project` and `python -m src.additional_experiments` from this directory. The notebook provides the same workflow and packages results. The baseline model is selected by group-aware five-fold CV. The follow-up feature engineering and ablation experiments use fixed model specifications and training folds only; the held-out set is not used to select these extensions. The strength-band analysis is descriptive. Learning curves use grouped subsamples. See CSV outputs for numerical evidence.

Repository: https://github.com/rajataswani/concrete_strength_prediction

## Streamlit dashboard (no retraining required)

Use Python 3.11–3.13 in a fresh virtual environment. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows activate with `.venv\Scripts\activate` instead. Open http://localhost:8501 if the browser does not open automatically. Stop with Ctrl+C. The UI reads the bundled results and trained model files; internet is only needed to install dependencies (or if you choose to rerun the original training scripts). Keep scikit-learn at 1.6.1 to match the serialized estimators. The original code and evidence are unchanged. The dashboard includes the submitted report, all 19 saved figures, live prediction, and experimental tables. Do not delete the results directory.
