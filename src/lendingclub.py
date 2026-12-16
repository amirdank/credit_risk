"""Leakage-aware analysis tools for the LendingClub 2007-2014 dataset."""
from __future__ import annotations
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
RAW_COLUMNS = [
    "id",
    "member_id",
    "loan_status",
    "loan_amnt",
    "funded_amnt",
    "funded_amnt_inv",
    "term",
    "int_rate",
    "installment",
    "grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
]
NUMERIC_FEATURES = [
    "loan_amnt",
    "funded_amnt",
    "funded_amnt_inv",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "credit_history_months",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
]
CATEGORICAL_FEATURES = [
    "grade",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "initial_list_status",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
BAD_STATUSES = {
    "Charged Off",
    "Default",
    "Late (31-120 days)",
    "Does not meet the credit policy. Status:Charged Off",
}
GOOD_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}
def load_lendingclub_csv(path: str | Path) -> pd.DataFrame:
    """Read only application-time fields and the observed repayment status."""
    try:
        raw = pd.read_csv(path, usecols=RAW_COLUMNS, low_memory=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"LendingClub CSV not found: {path}") from error
    except ValueError as error:
        raise ValueError(f"LendingClub CSV is missing required columns: {error}") from error
    if raw.empty:
        raise ValueError("LendingClub CSV must contain at least one row")
    return prepare_lendingclub_data(raw)
def prepare_lendingclub_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Create a clean binary target and origination-only features.
    Unresolved statuses are excluded. Post-origination payment, recovery,
    collection, and loan-status fields are never returned as model features.
    """
    missing_columns = set(RAW_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if raw.empty:
        raise ValueError("raw data must not be empty")
    if raw["id"].isna().any() or raw["id"].duplicated().any():
        raise ValueError("Loan IDs must be present and unique")
    status_mask = raw["loan_status"].isin(BAD_STATUSES | GOOD_STATUSES)
    data = raw.loc[status_mask].copy()
    if data.empty:
        raise ValueError("No fully resolved loan statuses were found")
    data["default"] = data["loan_status"].isin(BAD_STATUSES).astype("int8")
    data["issue_date"] = pd.to_datetime(data["issue_d"], format="%b-%y", errors="coerce")
    data["term_months"] = pd.to_numeric(
        data["term"].astype("string").str.extract(r"(\d+)", expand=False), errors="coerce"
    )
    employment_years = data["emp_length"].astype("string").str.extract(
        r"(\d+)", expand=False
    )
    data["emp_length_years"] = pd.to_numeric(employment_years, errors="coerce")
    data.loc[data["emp_length"].eq("< 1 year"), "emp_length_years"] = 0
    numeric_columns = [
        "loan_amnt",
        "funded_amnt",
        "funded_amnt_inv",
        "int_rate",
        "installment",
        "annual_inc",
        "dti",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    issue_dates = data["issue_date"]
    credit_dates = pd.to_datetime(
        data["earliest_cr_line"], format="%b-%y", errors="coerce"
    )
    is_future_credit_date = credit_dates > issue_dates
    credit_dates.loc[is_future_credit_date] = (
        credit_dates.loc[is_future_credit_date] - pd.DateOffset(years=100)
    )
    history_months = (issue_dates - credit_dates).dt.days / 30.4375
    data["credit_history_months"] = history_months.where(history_months >= 0)
    data["credit_history_months"] = data["credit_history_months"].replace(
        [np.inf, -np.inf], np.nan
    )
    categorical = CATEGORICAL_FEATURES
    for column in categorical:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)
    result_columns = [
        "id",
        "member_id",
        "loan_status",
        "issue_date",
        "default",
        *FEATURES,
    ]
    result = data[result_columns].copy()
    result = result.dropna(subset=["issue_date", "default"])
    if result["default"].nunique() != 2:
        raise ValueError("Both fully paid and defaulted loans are required")
    assert not result["id"].duplicated().any(), "Prepared loan IDs must remain unique"
    assert set(FEATURES).isdisjoint({"loan_status", "default", "id", "member_id"})
    return result.reset_index(drop=True)
def temporal_train_test_split(data: pd.DataFrame, test_year: int = 2014):
    """Split chronologically so test loans are from a later origination year."""
    if data.empty:
        raise ValueError("data must not be empty")
    if "issue_date" not in data or "default" not in data:
        raise ValueError("data must include issue_date and default columns")
    train = data.loc[data["issue_date"].dt.year < test_year].copy()
    test = data.loc[data["issue_date"].dt.year == test_year].copy()
    if train.empty or test.empty:
        raise ValueError(f"Both pre-{test_year} and {test_year} loans are required")
    if train["default"].nunique() != 2 or test["default"].nunique() != 2:
        raise ValueError("Both classes must be represented in train and test sets")
    assert train["issue_date"].max() < test["issue_date"].min()
    assert set(train["id"]).isdisjoint(test["id"])
    return train, test
class LendingClubModelComparison:
    """Fit Logistic Regression and XGBoost with origination-safe preprocessing."""
    def __init__(self, test_year: int = 2014, n_estimators: int = 300):
        """Configure the chronological holdout and XGBoost tree count."""
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        self.test_year = test_year
        self.n_estimators = n_estimators
        self.models_: dict[str, Pipeline] = {}
        self.metrics_: pd.DataFrame | None = None
        self.train_ids_: set = set()
        self.test_ids_: set = set()
        self.test_target_: pd.Series | None = None
        self.test_probabilities_: dict[str, np.ndarray] = {}
        self.test_predictions_: dict[str, np.ndarray] = {}
    def fit_compare(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit both pipelines on earlier vintages and evaluate on test_year."""
        train, test = temporal_train_test_split(data, self.test_year)
        X_train = train[FEATURES]
        X_test = test[FEATURES]
        y_train = train["default"].astype(int)
        y_test = test["default"].astype(int)
        self.train_ids_ = set(train["id"])
        self.test_ids_ = set(test["id"])
        self.test_target_ = y_test.reset_index(drop=True)
        assert self.train_ids_.isdisjoint(self.test_ids_), "Train/test loan IDs overlap"
        preprocess = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    NUMERIC_FEATURES,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )
        negative_count = int((y_train == 0).sum())
        positive_count = int((y_train == 1).sum())
        estimators = {
            "Logistic Regression": LogisticRegression(
                class_weight="balanced", max_iter=2000, solver="liblinear", random_state=42
            ),
            "XGBoost": XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=negative_count / positive_count,
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                n_jobs=-1,
                random_state=42,
            ),
        }
        rows = []
        self.models_ = {}
        self.test_probabilities_ = {}
        self.test_predictions_ = {}
        for name, estimator in estimators.items():
            pipeline = Pipeline(
                [("preprocess", preprocess), ("model", estimator)]
            )
            pipeline.fit(X_train, y_train)
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= 0.5).astype("int8")
            self.models_[name] = pipeline
            self.test_probabilities_[name] = probabilities
            self.test_predictions_[name] = predictions
            rows.append(
                {
                    "Model": name,
                    "ROC_AUC": roc_auc_score(y_test, probabilities),
                    "PR_AUC": average_precision_score(y_test, probabilities),
                    "Precision_at_0.5": precision_score(
                        y_test, predictions, zero_division=0
                    ),
                    "Recall_at_0.5": recall_score(y_test, predictions, zero_division=0),
                    "F1_at_0.5": f1_score(y_test, predictions, zero_division=0),
                    "Accuracy_at_0.5": accuracy_score(y_test, predictions),
                    "Brier": brier_score_loss(y_test, probabilities),
                }
            )
        self.metrics_ = pd.DataFrame(rows).sort_values(
            "ROC_AUC", ascending=False
        ).reset_index(drop=True)
        return self.metrics_.copy()
    def xgboost_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return the leading transformed XGBoost feature importances."""
        if "XGBoost" not in self.models_:
            raise RuntimeError("Call fit_compare before requesting feature importance")
        if top_n < 1:
            raise ValueError("top_n must be positive")
        pipeline = self.models_["XGBoost"]
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        values = pipeline.named_steps["model"].feature_importances_
        return (
            pd.DataFrame({"feature": names, "importance": values})
            .sort_values("importance", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
def build_lendingclub_database(data: pd.DataFrame, database_path: str | Path):
    """Create related borrower and loan tables and return a grouped SQL result."""
    if data.empty:
        raise ValueError("data must not be empty")
    required = {"id", "member_id", "addr_state", "annual_inc", "emp_length_years",
                "loan_amnt", "term_months", "grade", "loan_status", "default", "issue_date"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns for database load: {sorted(missing)}")
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    borrowers = data[["member_id", "addr_state", "annual_inc", "emp_length_years"]]
    borrowers = borrowers.drop_duplicates(subset="member_id")
    loans = data[["id", "member_id", "loan_amnt", "term_months", "grade",
                  "loan_status", "default", "issue_date"]].copy()
    loans = loans.rename(columns={"id": "loan_id", "default": "defaulted"})
    loans["issue_date"] = loans["issue_date"].dt.strftime("%Y-%m-%d")
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            DROP TABLE IF EXISTS loans;
            DROP TABLE IF EXISTS borrowers;
            CREATE TABLE borrowers (
                member_id INTEGER PRIMARY KEY,
                addr_state TEXT,
                annual_inc REAL,
                emp_length_years REAL
            );
            CREATE TABLE loans (
                loan_id INTEGER PRIMARY KEY,
                member_id INTEGER NOT NULL REFERENCES borrowers(member_id),
                loan_amnt REAL NOT NULL,
                term_months INTEGER NOT NULL,
                grade TEXT NOT NULL,
                loan_status TEXT NOT NULL,
                defaulted INTEGER NOT NULL CHECK (defaulted IN (0, 1)),
                issue_date TEXT NOT NULL
            );
            """
        )
        borrowers.to_sql("borrowers", connection, if_exists="append", index=False)
        loans.to_sql("loans", connection, if_exists="append", index=False)
        query = """
            SELECT l.grade, COUNT(*) AS loan_count,
                   AVG(l.defaulted) AS default_rate,
                   AVG(l.loan_amnt) AS mean_loan_amount
            FROM loans AS l
            JOIN borrowers AS b ON b.member_id = l.member_id
            WHERE l.issue_date >= '2012-01-01'
            GROUP BY l.grade
            ORDER BY l.grade
        """
        summary = pd.read_sql_query(query, connection)
    finally:
        connection.close()
    return summary
