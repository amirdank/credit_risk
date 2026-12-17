import numpy as np
import pandas as pd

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
    "loan_income_ratio",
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


def prepare_lendingclub_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Build a bad-loan label and features available at issue
    Current, grace and early late accounts are excluded. Payment, recovery,
    collection, and loan-status fields are never returned as model features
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
        raise ValueError("No eligible loan statuses were found")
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
    data.loc[data["annual_inc"] <= 0, "annual_inc"] = np.nan
    data["loan_income_ratio"] = data["loan_amnt"] / data["annual_inc"]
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
