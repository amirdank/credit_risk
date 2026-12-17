# LendingClub credit risk

Group 7 | Programming for Data Science | Topic 9

[Read the PDF](report.pdf) or open [the notebook](report.ipynb). We compare logistic regression and XGBoost on accepted loans issued in 2014. The question is how well the models rank risk once the loan terms are known.

## Run from the project root in PowerShell

Use Python 3.12. The first command should show Python 3.12.x.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe export_pdf.py
```

Close report.pdf before rebuilding it. The last command starts a fresh Jupyter kernel, executes all cells, saves report.ipynb and exports report.pdf. In VS Code, you can also select the .venv kernel and use Restart and Run All in report.ipynb.

The first run downloads the [source CSV](data/SOURCE.md) if it is missing. For offline use, copy the original 240 MB CSV to data/loan_data_2007_2014.csv. A Git LFS pointer or an HTML page will fail the checksum. The raw CSV and generated database are excluded from Git.

## Analysis

1. src/download.py checks the SHA-256 hash. src/database.py loads 27 columns into borrowers and loans. Each run replaces these tables in database/lendingclub.sqlite and reads the joined rows back into pandas.
2. src/features.py converts dates, terms and employment lengths. It computes the length of credit history and the ratio of loan amount to annual income. The label includes charge-offs, defaults and loans 31 to 120 days late. Fully paid loans form the other class.
3. src/models.py fits two independent pipelines on pre-2014 loans. The test year is 2014. Both models use class weights. The test scores rank loans but overestimate the observed bad share.
4. metrics.csv contains results at a 0.5 cutoff plus ROC AUC, Gini, average precision and Brier loss. importance.csv lists the ten highest XGBoost gain scores after encoding.

The comparison uses observed statuses at the dataset snapshot. It cannot recreate the information known on 1 January 2014. Some loans were still active and some earlier outcomes may have become known later. The report explains how this affects interpretation.
