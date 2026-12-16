## LendingClub Final Project
The newer LendingClub analysis uses `loan_data_2007_2014.csv`.
Available at: https://github.com/shawn-y-sun/Credit_Risk_Model_LoanDefaults/blob/main/loan_data_2007_2014.csv
 Run the analysis from the repository root:
```powershell
.\.venv\Scripts\python.exe run_lendingclub_analysis.py
```
This creates `thenewest_project/lendingclub_report.html`, a SQLite database, model metrics and XGBoost feature importance. The target uses `loan_status` outcomes; The test period is 2014.
`thenewest_project/data_preparation.ipynb` runs and exports CSVs
For an XGBoost-only walkthrough, open `thenewest_project/xgboost_model.ipynb` and run its cells from top to bottom. It uses the same leakage-safe raw-data helper and 2014 out-of-time test, then saves the fitted pipeline, metrics and test predictions.
