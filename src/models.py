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
from sklearn.base import clone
from src.features import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES


def temporal_train_test_split(data: pd.DataFrame, test_year: int = 2014):
    """Split chronologically so test loans are from a later origination year"""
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
    """Fit Logistic regression and XGBoost with origination-safe preprocessing"""
    def __init__(self, test_year: int = 2014, n_estimators: int = 300):
        """Configure the chronological holdout and XGBoost tree count"""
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
        """Fit both pipelines on earlier vintages and evaluate on test_year"""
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
            "Logistic regression": LogisticRegression(
                class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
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
                [("preprocess", clone(preprocess)), ("model", estimator)]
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
                    "AP": average_precision_score(y_test, probabilities),
                    "Precision": precision_score(
                        y_test, predictions, zero_division=0
                    ),
                    "Recall": recall_score(y_test, predictions, zero_division=0),
                    "F1": f1_score(y_test, predictions, zero_division=0),
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Brier": brier_score_loss(y_test, probabilities),
                }
            )
        self.metrics_ = pd.DataFrame(rows).sort_values(
            "ROC_AUC", ascending=False
        ).reset_index(drop=True)
        return self.metrics_.copy()
    def xgboost_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return the leading transformed XGBoost feature importances"""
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
