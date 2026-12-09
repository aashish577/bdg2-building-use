"""The four classifiers compared in the study.

Hyperparameters are fixed in advance (not tuned on the test folds) so that the
random-CV and leave-one-site-out comparisons use exactly the same models.
nested_cv.py then tunes them with nested cross-validation as a check.
Imputation and scaling sit inside each scikit-learn Pipeline, so they are
re-fit on the training folds only (no preprocessing leakage).
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config

MODEL_NAMES = ["Majority baseline", "Logistic regression", "Decision tree", "Random forest"]


def make_model(name: str, random_state: int = config.RANDOM_STATE,
               n_estimators: int = None) -> Pipeline:
    imputer = ("impute", SimpleImputer(strategy="median"))
    if name == "Majority baseline":
        return Pipeline([imputer, ("model", DummyClassifier(strategy="most_frequent"))])
    if name == "Logistic regression":
        return Pipeline([
            imputer,
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, class_weight="balanced",
                                         max_iter=5000, random_state=random_state)),
        ])
    if name == "Decision tree":
        return Pipeline([imputer, ("model", DecisionTreeClassifier(
            max_depth=config.TREE_MAX_DEPTH, min_samples_leaf=10,
            class_weight="balanced", random_state=random_state))])
    if name == "Random forest":
        return Pipeline([imputer, ("model", RandomForestClassifier(
            n_estimators=n_estimators or config.RF_N_ESTIMATORS, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=random_state))])
    raise ValueError(f"Unknown model: {name}")
