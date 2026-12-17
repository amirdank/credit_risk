import pandas as pd
import pytest
from src.features import FEATURES, RAW_COLUMNS, prepare_lendingclub_data
from src.database import build_database
from src.models import LendingClubModelComparison, temporal_train_test_split


def raw_loans():
    """Build a resolved, mixed-type LendingClub sample across two vintages"""
    rows = []
    for index in range(80):
        year = 13 if index < 60 else 14
        status = "Charged Off" if index % 2 else "Fully Paid"
        row = {column: None for column in RAW_COLUMNS}
        row.update(
            {
                "id": index + 1,
                "member_id": index + 1001,
                "loan_status": status,
                "loan_amnt": 5000 + index * 100,
                "funded_amnt": 5000 + index * 100,
                "funded_amnt_inv": 4900 + index * 100,
                "term": "36 months" if index % 3 else "60 months",
                "int_rate": 8.0 + index % 15,
                "installment": 120.0 + index,
                "grade": "A" if index % 3 == 0 else "B",
                "emp_length": "5 years" if index % 4 else "< 1 year",
                "home_ownership": "RENT" if index % 2 else "MORTGAGE",
                "annual_inc": 40000 + index * 1000,
                "verification_status": "Verified" if index % 2 else "Not Verified",
                "issue_d": f"Jan-{year}",
                "purpose": "debt_consolidation" if index % 2 else "credit_card",
                "addr_state": "CA" if index % 2 else "NY",
                "dti": 5.0 + index % 25,
                "delinq_2yrs": index % 3,
                "earliest_cr_line": "Jan-00",
                "inq_last_6mths": index % 4,
                "open_acc": 3 + index % 12,
                "pub_rec": index % 2,
                "revol_bal": 1000 + index * 50,
                "revol_util": 10.0 + index % 80,
                "total_acc": 8 + index % 20,
                "initial_list_status": "f" if index % 2 else "w",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_target_filter_excludes_unresolved_statuses_and_leakage_fields():
    """Keep resolved outcomes and never expose post-origination columns as features"""
    raw = raw_loans().iloc[:4].copy()
    raw.loc[raw.index[2], "loan_status"] = "Current"
    raw.loc[raw.index[3], "loan_status"] = "In Grace Period"
    prepared = prepare_lendingclub_data(raw)
    assert prepared["default"].tolist() == [0, 1]
    assert set(FEATURES).isdisjoint(
        {"loan_status", "default", "id", "member_id", "total_pymnt", "recoveries"}
    )


def test_feature_engineering_parses_term_and_credit_history():
    """Parse term and compute credit history relative to origination date"""
    prepared = prepare_lendingclub_data(raw_loans())
    assert prepared["term_months"].isin([36, 60]).all()
    assert prepared["credit_history_months"].notna().all()
    assert prepared.columns.tolist().count("annual_inc") == 1


def test_temporal_split_keeps_2014_out_of_training():
    """Use earlier vintages for training and 2014 loans only for testing"""
    prepared = prepare_lendingclub_data(raw_loans())
    train, test = temporal_train_test_split(prepared, test_year=2014)
    assert train["issue_date"].dt.year.max() == 2013
    assert test["issue_date"].dt.year.unique().tolist() == [2014]
    assert set(train["id"]).isdisjoint(test["id"])


def test_duplicate_loan_ids_are_rejected():
    """Fail early if duplicated loan IDs could contaminate the split"""
    raw = raw_loans()
    raw.loc[1, "id"] = raw.loc[0, "id"]
    with pytest.raises(ValueError, match="unique"):
        prepare_lendingclub_data(raw)


def test_database_join(tmp_path):
    """Check that SQLite preserves profiles and counts after a second import"""
    path = tmp_path / "loans.csv"
    sample = raw_loans()
    sample.to_csv(path, index=False)
    db = tmp_path / "loans.sqlite"
    build_database(path, db)
    joined, counts = build_database(path, db)
    assert counts.loans.sum() == len(joined) == 80
    assert joined.loc[joined.id == 2, "annual_inc"].item() == 41000




def test_income_ratio():
    """Avoid division by zero and check a known ratio"""
    raw = raw_loans()
    raw.loc[1, "annual_inc"] = 0
    prepared = prepare_lendingclub_data(raw)
    assert prepared.loan_income_ratio.iloc[0] == 0.125
    assert pd.isna(prepared.loan_income_ratio.iloc[1])




def test_model_comparison_uses_both_pipeline_models():
    """Fit Logistic regression and XGBoost with the same chronological holdout"""
    prepared = prepare_lendingclub_data(raw_loans())
    comparison = LendingClubModelComparison(test_year=2014, n_estimators=5)
    metrics = comparison.fit_compare(prepared)
    assert set(metrics["Model"]) == {"Logistic regression", "XGBoost"}
    assert metrics["ROC_AUC"].between(0, 1).all()
    assert comparison.train_ids_.isdisjoint(comparison.test_ids_)
    assert set(comparison.models_["XGBoost"].named_steps) == {"preprocess", "model"}
