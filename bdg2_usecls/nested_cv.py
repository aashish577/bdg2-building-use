"""Nested cross-validation: hyperparameter tuning without touching the test fold.

The main analysis uses fixed hyperparameters. Nested CV checks whether tuning
changes the conclusions. Two nested schemes are run on the same features:

  (a) nested leave-one-site-out: the OUTER loop holds out one site at a time;
      the INNER loop tunes the model with GroupKFold over the remaining sites,
      so every inner validation fold is also made of unseen sites and the
      held-out site never influences tuning;
  (b) nested random CV: the OUTER loop is stratified 5-fold CV over buildings;
      the INNER loop is stratified 5-fold CV inside the outer training set
      (the conventional nested CV that ignores sites).

In both cases the inner search picks the setting with the best inner macro-F1,
refits it on the whole outer training set, and predicts the outer test fold.
Outer-fold predictions are pooled before computing metrics, exactly as in the
main (non-nested) analysis, so the numbers are directly comparable.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import (GridSearchCV, GroupKFold, LeaveOneGroupOut,
                                     StratifiedKFold)

from . import config
from .models import make_model

# Small grids keep the nested runs affordable (outer x inner x grid fits).
PARAM_GRIDS = {
    "Logistic regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "Decision tree": {"model__max_depth": [3, 4, 6, 8],
                      "model__min_samples_leaf": [5, 10, 20]},
    "Random forest": {"model__max_features": ["sqrt", 0.3],
                      "model__min_samples_leaf": [1, 2, 5],
                      "model__max_depth": [None, 10]},
}
NESTED_MODELS = list(PARAM_GRIDS)


def _search(model_name, inner_cv, n_estimators):
    model = make_model(model_name, n_estimators=n_estimators)
    if model_name == "Random forest":          # parallelise the grid, not the trees
        model.set_params(model__n_jobs=1)
    return GridSearchCV(model, PARAM_GRIDS[model_name], scoring="f1_macro",
                        cv=inner_cv, n_jobs=-1, refit=True, error_score="raise")


def _clean(params):
    return {k.replace("model__", ""): ("None" if v is None else v) for k, v in params.items()}


def nested_loso(model_name, X, y, sites, n_estimators=None):
    """Outer: leave-one-site-out. Inner: GroupKFold over the training sites."""
    predictions = pd.Series(index=X.index, dtype=object)
    chosen = []
    for train, test in LeaveOneGroupOut().split(X, y, groups=sites):
        inner = GroupKFold(n_splits=config.NESTED_INNER_FOLDS)
        search = _search(model_name, inner, n_estimators)
        search.fit(X.iloc[train], y.iloc[train], groups=sites.iloc[train])
        predictions.iloc[test] = search.predict(X.iloc[test])
        chosen.append({"scheme": "Nested leave-one-site-out", "model": model_name,
                       "outer_fold": sites.iloc[test[0]],
                       "inner_macro_f1": search.best_score_,
                       **_clean(search.best_params_)})
    return predictions, chosen


def nested_random(model_name, X, y, n_estimators=None, repeat=0):
    """Outer: stratified 5-fold over buildings. Inner: stratified 5-fold."""
    outer = StratifiedKFold(config.N_RANDOM_CV_FOLDS, shuffle=True,
                            random_state=config.RANDOM_STATE + repeat)
    predictions = pd.Series(index=X.index, dtype=object)
    chosen = []
    for fold, (train, test) in enumerate(outer.split(X, y), start=1):
        inner = StratifiedKFold(config.NESTED_INNER_FOLDS, shuffle=True,
                                random_state=config.RANDOM_STATE)
        search = _search(model_name, inner, n_estimators)
        search.fit(X.iloc[train], y.iloc[train])
        predictions.iloc[test] = search.predict(X.iloc[test])
        chosen.append({"scheme": "Nested random 5-fold CV", "model": model_name,
                       "outer_fold": f"fold {fold}",
                       "inner_macro_f1": search.best_score_,
                       **_clean(search.best_params_)})
    return predictions, chosen


def most_common_setting(chosen: pd.DataFrame, model_name: str, scheme: str) -> str:
    """The hyperparameter setting picked in the most outer folds, as text."""
    rows = chosen[(chosen.model == model_name) & (chosen.scheme == scheme)]
    keys = [k.replace("model__", "") for k in PARAM_GRIDS[model_name]]
    def text(value):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    settings = rows[keys].apply(lambda r: ", ".join(f"{k}={text(r[k])}" for k in keys),
                                axis=1)
    top = settings.value_counts()
    return f"{top.index[0]} ({top.iloc[0]}/{len(rows)} folds)"
