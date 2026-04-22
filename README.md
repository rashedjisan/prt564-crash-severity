# PRT564 Assessment 2 — Road Crash Severity Prediction

**Group ECP (G13)** · Charles Darwin University

| Team Member | Student ID |
|---|---|
| Mashruk Bhuiyan | s390782 |
| MD Khaled Hussain | s395118 |
| Rashedul Islam Jisan | s386804 |
| Tahmid Khan | s391744 |

## What this project does

Predicts the severity score of road crashes in South Australia using regression models trained on 5 years of data from [data.gov.au](https://data.gov.au/dataset/road-crash-data). Built for the SA Department for Infrastructure & Transport (DIT).

## Key results

- **Dataset:** 63,239 crashes → 19,471 injury crashes (filtered from property-damage-only)
- **Best model:** Gradient Boosting (RMSE 2.155, R² 0.137)
- **Statistical validation:** Paired t-tests on 10-fold CV show Gradient Boosting significantly beats Linear (p=0.044) and Ridge (p=0.049)
- **Top predictor:** Posted speed limit (27% feature importance)
- **Deployed** via Streamlit dashboard

## Repository structure

```
├── PRT564_Assessment2_FINAL_HD.ipynb   # Main analysis notebook (Google Colab)
├── streamlit_app.py                    # Deployment dashboard
├── best_model.joblib                   # Trained Gradient Boosting pipeline
├── requirements.txt                    # Python dependencies
├── outputs/                            # Generated charts and CSVs
└── README.md                           # This file
```

## How to run

### Run the analysis notebook
Upload `PRT564_Assessment2_FINAL_HD.ipynb` to Google Colab, upload the 3 raw CSVs (Crash, Units, Casualty) from data.gov.au to `/MyDrive/Data_analytics/PRT564_A2/`, run all cells.

### Run the Streamlit app locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Opens at `localhost:8501`.

## Plan changes from Assessment 1

Approved by unit coordinator Mr. Yakub Sebastian via Teams:

- Merge 3 files on REPORT_ID (originally said "no common key" — we were wrong)
- Continuous severity score instead of binary classification
- 4 regressors (Linear, Ridge, RF, GB) instead of Logistic + Decision Trees
- Streamlit deployment layer added

## Responsible AI declaration

We used Claude for brainstorming pipeline design and pair-reviewing Python code. Every AI-assisted code block was re-implemented by a team member and peer-reviewed. Research questions, modelling choices, results interpretation, and presentation narrative are entirely our own.
