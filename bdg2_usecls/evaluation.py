"""Validation schemes, metrics, site-level bootstrap, and permutation importance.

Two validation schemes are compared on identical models and features:
  (a) stratified 5-fold random cross-validation, repeated 5 times: buildings
      from the same site appear in both training and test folds;
  (b) leave-one-site-out (LOSO): each of the 16 sites is held out once, so
      every test building comes from a site the model has never seen.
Predictions from all folds are pooled before computing a metric.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from . import config
from .models import make_model


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


# ---------------------------------------------------------------------------
# Out-of-fold predictions
# ---------------------------------------------------------------------------
def predict_random_cv(model_name, X, y, repeat: int):
    folds = StratifiedKFold(config.N_RANDOM_CV_FOLDS, shuffle=True,
                            random_state=config.RANDOM_STATE + repeat)
    predictions = pd.Series(index=X.index, dtype=object)
    for train, test in folds.split(X, y):
        model = make_model(model_name).fit(X.iloc[train], y.iloc[train])
        predictions.iloc[test] = model.predict(X.iloc[test])
    return predictions


def predict_loso(model_name, X, y, sites, return_models=False):
    predictions = pd.Series(index=X.index, dtype=object)
    fitted = {}
    for train, test in LeaveOneGroupOut().split(X, y, groups=sites):
        model = make_model(model_name).fit(X.iloc[train], y.iloc[train])
        predictions.iloc[test] = model.predict(X.iloc[test])
        fitted[sites.iloc[test[0]]] = model
    return (predictions, fitted) if return_models else predictions


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summary_metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
    }


def per_class_table(y_true, y_pred, classes) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": n},
                        index=classes)


def per_site_table(y_true, y_pred, sites) -> pd.DataFrame:
    rows = []
    for site, idx in y_true.groupby(sites).groups.items():
        rows.append({"site": site, "buildings": len(idx),
                     "classes_present": y_true[idx].nunique(),
                     "accuracy": float((y_true[idx] == y_pred[idx]).mean()),
                     "macro_f1_present_classes": f1_score(
                         y_true[idx], y_pred[idx], average="macro",
                         labels=sorted(y_true[idx].unique()), zero_division=0)})
    return pd.DataFrame(rows).set_index("site").sort_values("buildings", ascending=False)


# ---------------------------------------------------------------------------
# Site-level (cluster) bootstrap
# ---------------------------------------------------------------------------
def site_bootstrap(y_true, sites, prediction_sets: dict, n_boot=None,
                   seed=config.RANDOM_STATE) -> pd.DataFrame:
    """Resample whole sites with replacement and recompute macro-F1.

    ``prediction_sets`` maps a name to either one prediction Series or a list
    of Series (repeated random CV; their macro-F1 values are averaged). Every
    bootstrap replicate uses the same resampled sites for all names, so
    differences between names are paired.
    """
    n_boot = n_boot or config.N_BOOTSTRAP
    rng = np.random.default_rng(seed)
    site_ids = np.array(sorted(sites.unique()))
    positions = {s: np.flatnonzero(sites.to_numpy() == s) for s in site_ids}
    y = y_true.to_numpy()
    as_arrays = {k: [p.to_numpy() for p in (v if isinstance(v, list) else [v])]
                 for k, v in prediction_sets.items()}
    records = []
    for _ in range(n_boot):
        drawn = rng.choice(site_ids, size=len(site_ids), replace=True)
        rows = np.concatenate([positions[s] for s in drawn])
        records.append({k: np.mean([macro_f1(y[rows], p[rows]) for p in preds])
                        for k, preds in as_arrays.items()})
    return pd.DataFrame(records)


def interval(samples: pd.Series, level=0.95):
    lower, upper = np.percentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lower), float(upper)


# ---------------------------------------------------------------------------
# Permutation importance under leave-one-site-out
# ---------------------------------------------------------------------------
def loso_permutation_importance(fitted_models: dict, X, y, sites, feature_groups: dict,
                                n_repeats=None,
                                seed=config.RANDOM_STATE) -> pd.DataFrame:
    """Drop in pooled LOSO macro-F1 when a feature (or group) is shuffled.

    Shuffling happens within each held-out site, using the model that never
    saw that site, so importance measures what transfers to new sites.
    Groups of correlated features (e.g. the 24 hourly values) are shuffled
    together with one shared row permutation.
    """
    n_repeats = n_repeats or config.N_PERMUTATION_REPEATS
    rng = np.random.default_rng(seed)
    site_rows = {s: np.flatnonzero(sites.to_numpy() == s) for s in fitted_models}
    for model in fitted_models.values():          # many tiny predictions: avoid
        if "n_jobs" in model[-1].get_params():    # thread start-up overhead
            model[-1].set_params(n_jobs=1)
    baseline = pd.Series(index=X.index, dtype=object)
    for site, model in fitted_models.items():
        baseline.iloc[site_rows[site]] = model.predict(X.iloc[site_rows[site]])
    base_score = macro_f1(y, baseline)

    results = []
    for name, columns in feature_groups.items():
        drops = []
        for _ in range(n_repeats):
            permuted = pd.Series(index=X.index, dtype=object)
            for site, model in fitted_models.items():
                rows = site_rows[site]
                X_site = X.iloc[rows].copy()
                order = rng.permutation(len(rows))
                X_site[columns] = X_site[columns].to_numpy()[order]
                permuted.iloc[rows] = model.predict(X_site)
            drops.append(base_score - macro_f1(y, permuted))
        results.append({"feature": name, "importance_mean": np.mean(drops),
                        "importance_std": np.std(drops)})
    return pd.DataFrame(results).set_index("feature").sort_values(
        "importance_mean", ascending=False)


# ---------------------------------------------------------------------------
# Does transfer improve with more training sites?
# ---------------------------------------------------------------------------
def site_count_curve(model_name, X, y, sites, site_counts, n_repeats, n_estimators=None,
                     seed=config.RANDOM_STATE):
    """Pooled held-out-site macro-F1 when training on k randomly chosen other sites.

    For each held-out site and each repeat, k training sites are drawn from the
    remaining sites; predictions for all held-out sites are pooled per (k, repeat).
    """
    rng = np.random.default_rng(seed)
    site_ids = sorted(sites.unique())
    records = []
    for k in site_counts:
        for repeat in range(n_repeats):
            predictions = pd.Series(index=X.index, dtype=object)
            for held_out in site_ids:
                others = [s for s in site_ids if s != held_out]
                chosen = rng.choice(others, size=min(k, len(others)), replace=False)
                train = sites.isin(chosen).to_numpy()
                test = (sites == held_out).to_numpy()
                model = make_model(model_name, n_estimators=n_estimators).fit(X[train], y[train])
                predictions[test] = model.predict(X[test])
            records.append({"training_sites": k, "repeat": repeat,
                            "macro_f1": macro_f1(y, predictions)})
    return pd.DataFrame(records)
