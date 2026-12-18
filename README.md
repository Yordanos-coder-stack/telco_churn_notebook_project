# Customer Churn Prediction — Notebook + Streamlit

## Project structure

```text
telco_churn_notebook_project/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── 01_customer_churn_analysis.ipynb
├── artifacts/
└── reports/
```

## Setup (Windows PowerShell)

Use Python 3.12 if available, especially if your installed Python version is newer and some packages do not yet provide compatible wheels.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `py -3.12` is not available, check installed versions with `py -0p`.

## Step 1 — Run the notebook

```powershell
python -m jupyter lab
```

Open `notebooks/01_customer_churn_analysis.ipynb` and run cells from top to bottom. The notebook cleans `TotalCharges`, performs EDA, builds preprocessing pipelines, trains Logistic Regression, Random Forest and XGBoost (if installed), evaluates them, and saves the selected model and metrics under `artifacts/`.

## Step 2 — Run Streamlit

After completing the notebook's save-model section:

```powershell
python -m streamlit run app.py
```

## Notes

- `customerID` is excluded from model features because it is an identifier.
- The target is `Churn`, encoded as No=0 and Yes=1.
- The selected model is chosen by ROC-AUC; review recall and precision before using a threshold for business decisions.
- This is a learning/portfolio project, not a production retention system.
- Before publishing the repository, check the dataset's license/redistribution terms.
