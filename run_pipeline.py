"""Run the full project pipeline end to end.

    python run_pipeline.py            # full run (about 10-20 minutes on a laptop)
    python run_pipeline.py --quick    # fewer trees/repeats/bootstraps for a fast check

Stages: download -> select -> clean -> features -> exploration -> models under
two validation schemes -> bootstrap -> interpretation -> clustering ->
sensitivity analysis -> nested cross-validation. Every figure goes to results/figures, every table to
results/tables, and headline numbers to results/metrics.json.
"""
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import export_text

from bdg2_usecls import cleaning, clustering, config, data, evaluation, features, plots
from bdg2_usecls.download import ensure_data
from bdg2_usecls.models import MODEL_NAMES, make_model

SCHEMES = ["Random 5-fold CV", "Leave-one-site-out"]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_table(frame: pd.DataFrame, name: str, index=True):
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.TABLES_DIR / f"{name}.csv", index=index, float_format="%.4f")


def prepare(metadata, raw, cleaned, min_coverage):
    """Selection + features for one coverage threshold."""
    selection = data.select_buildings(metadata, raw, min_coverage)
    X = features.build_feature_matrix(cleaned, selection.buildings)
    y = selection.labels.map(config.CLASS_SHORT_NAMES).rename("label")
    return selection, X, y, selection.sites.rename("site")


def evaluate_models(X, y, sites, model_names, n_repeats):
    """Out-of-fold predictions for every model under both schemes."""
    random_preds, loso_preds, loso_models = {}, {}, {}
    for name in model_names:
        log(f"  {name}: random CV x{n_repeats}, then leave-one-site-out")
        random_preds[name] = [evaluation.predict_random_cv(name, X, y, r)
                              for r in range(n_repeats)]
        loso_preds[name], loso_models[name] = evaluation.predict_loso(
            name, X, y, sites, return_models=True)
    return random_preds, loso_preds, loso_models


def main(quick=False):
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    if quick:
        config.RF_N_ESTIMATORS, config.N_RANDOM_CV_REPEATS = 100, 2
        config.N_BOOTSTRAP, config.N_PERMUTATION_REPEATS = 200, 2
        config.N_SITE_COUNT_REPEATS = 1
    np.random.seed(config.RANDOM_STATE)
    metrics = {}

    # 1. Data ---------------------------------------------------------------
    log("1/10 Download and load BDG2")
    ensure_data()
    metadata, raw = data.load_metadata(), data.load_electricity()
    metrics["raw"] = {
        "buildings_metadata": len(metadata), "sites_metadata": int(metadata.site_id.nunique()),
        "buildings_electricity": raw.shape[1], "hours": raw.shape[0],
        "building_hours": int(raw.size), "non_missing_share": float(raw.notna().mean().mean()),
        "first_timestamp": str(raw.index[0]), "last_timestamp": str(raw.index[-1]),
    }

    # 2. Cleaning (all labelled buildings, so sensitivity runs reuse it) -------
    log("2/10 Clean hourly series")
    labelled = raw.columns[metadata[config.LABEL_COLUMN].reindex(raw.columns).notna()]
    cleaned, _ = cleaning.clean_electricity(raw[labelled], metadata["timezone"])

    # 3. Selection and features (main threshold) -----------------------------
    log("3/10 Select buildings and build features")
    selection, X, y, sites = prepare(metadata, raw, cleaned, config.MIN_POSITIVE_COVERAGE)
    _, audit = cleaning.clean_electricity(raw[selection.buildings], metadata["timezone"])
    save_table(selection.funnel, "selection_funnel", index=False)
    save_table(selection.class_table, "class_table")
    save_table(audit, "cleaning_audit")
    pd.concat([X, y, sites], axis=1).to_csv(config.RESULTS_DIR / "features.csv",
                                            float_format="%.6f")
    classes = list(plots.CLASS_COLORS)
    metrics["selection"] = {"buildings": len(X), "sites": int(sites.nunique()),
                            "features": X.shape[1],
                            "class_counts": y.value_counts().to_dict(),
                            "missing_feature_values": int(X.isna().sum().sum())}
    save_table(pd.crosstab(sites, y)[classes], "class_by_site")

    # 4. Exploration --------------------------------------------------------
    log("4/10 Exploratory figures")
    plots.class_by_site(y, sites)
    affected = (cleaned[selection.buildings].isna() & raw[selection.buildings].notna()).sum()
    example = affected.idxmax()
    plots.cleaning_example(raw[example], cleaned[example], example)
    profiles = features.weekday_weekend_profiles(cleaned, selection.buildings)
    plots.class_profiles(profiles, y)
    plots.monthly_profiles(X, y)
    pca = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_components=10))
    coords = pca.fit_transform(X)
    explained = pca.named_steps["pca"].explained_variance_ratio_
    plots.pca_small_multiples(coords, y, explained)
    metrics["pca_explained_variance_first2"] = explained[:2].tolist()
    metrics["pca_explained_variance_first10_total"] = float(explained.sum())
    save_table(X.groupby(y).median().T[classes], "feature_medians_by_class")

    # Site identifiability: can load shape alone reveal which site a building is at?
    site_rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS, class_weight="balanced_subsample",
        n_jobs=-1, random_state=config.RANDOM_STATE))
    multi = sites.map(sites.value_counts()) >= 5          # sites with >= 5 buildings
    site_pred = cross_val_predict(site_rf, X[multi], sites[multi], cv=StratifiedKFold(
        5, shuffle=True, random_state=config.RANDOM_STATE))
    metrics["site_identifiability"] = {
        "balanced_accuracy": balanced_accuracy_score(sites[multi], site_pred),
        "sites": int(sites[multi].nunique()), "chance": 1 / sites[multi].nunique()}

    # 5. Classification under both schemes ------------------------------------
    log("5/10 Train and evaluate classifiers")
    random_preds, loso_preds, loso_models = evaluate_models(
        X, y, sites, MODEL_NAMES, config.N_RANDOM_CV_REPEATS)

    log("6/10 Site-level bootstrap")
    boot_sets = {}
    for name in MODEL_NAMES:
        boot_sets[(name, SCHEMES[0])] = random_preds[name]
        boot_sets[(name, SCHEMES[1])] = loso_preds[name]
    boot = evaluation.site_bootstrap(y, sites, boot_sets)

    rows, gaps = [], {}
    for name in MODEL_NAMES:
        repeat_scores = [evaluation.summary_metrics(y, p) for p in random_preds[name]]
        random_summary = pd.DataFrame(repeat_scores).mean().to_dict()
        random_sd = pd.DataFrame(repeat_scores)["macro_f1"].std()
        loso_summary = evaluation.summary_metrics(y, loso_preds[name])
        for scheme, summary, sd in [(SCHEMES[0], random_summary, random_sd),
                                    (SCHEMES[1], loso_summary, np.nan)]:
            low, high = evaluation.interval(boot[(name, scheme)])
            rows.append({"model": name, "scheme": scheme, **summary,
                         "macro_f1_sd_over_repeats": sd, "ci_low": low, "ci_high": high})
        gap_samples = boot[(name, SCHEMES[0])] - boot[(name, SCHEMES[1])]
        observed = random_summary["macro_f1"] - loso_summary["macro_f1"]
        gaps[name] = {"observed": observed, "ci": evaluation.interval(gap_samples),
                      "p_gap_le_0": float((gap_samples <= 0).mean())}
        if name == "Random forest":
            plots.gap_bootstrap(gap_samples, observed, gaps[name]["ci"])
    results = pd.DataFrame(rows).set_index(["model", "scheme"])
    save_table(results, "main_results")
    save_table(pd.DataFrame({k: {"gap": v["observed"], "ci_low": v["ci"][0],
                                 "ci_high": v["ci"][1], "p_gap_le_0": v["p_gap_le_0"]}
                             for k, v in gaps.items()}).T, "gap_random_minus_loso")
    plots.scheme_comparison(results)
    metrics["main_results"] = {f"{m} | {s}": results.loc[(m, s)].to_dict()
                               for m, s in results.index}
    metrics["gaps"] = gaps

    # Per-class and per-site detail
    per_class = {}
    for name in MODEL_NAMES[1:]:
        loso_table = evaluation.per_class_table(y, loso_preds[name], classes)
        random_table = evaluation.per_class_table(y, random_preds[name][0], classes)
        per_class[name] = pd.concat({SCHEMES[0]: random_table, SCHEMES[1]: loso_table}, axis=1)
        save_table(per_class[name], f"per_class_{name.lower().replace(' ', '_')}")
    rf_f1 = pd.DataFrame({s: per_class["Random forest"][(s, "f1")] for s in SCHEMES})
    plots.per_class_f1(rf_f1)
    plots.confusion_pair({
        "Random 5-fold CV (repeat 1)": confusion_matrix(y, random_preds["Random forest"][0],
                                                        labels=classes),
        "Leave-one-site-out": confusion_matrix(y, loso_preds["Random forest"], labels=classes),
    }, classes)
    site_loso = evaluation.per_site_table(y, loso_preds["Random forest"], sites)
    site_random = evaluation.per_site_table(y, random_preds["Random forest"][0], sites)
    save_table(site_loso.join(site_random[["accuracy"]], rsuffix="_random_cv"), "per_site_rf")
    plots.per_site_accuracy(site_loso, site_random)
    # Public services at its dominant site: the confound highlighted in the proposal
    ps_site = selection.class_table.loc["Public services", "largest_site"]
    ps_rows = (y == "Public services") & (sites == ps_site)
    metrics["public_services_dominant_site"] = {
        "site": ps_site, "buildings": int(ps_rows.sum()),
        "recall_loso": float((loso_preds["Random forest"][ps_rows] == "Public services").mean()),
        "recall_random": float((random_preds["Random forest"][0][ps_rows]
                                == "Public services").mean())}

    # 7. Interpretation -----------------------------------------------------
    log("7/10 Permutation importance and model interpretation")
    rf_models = loso_models["Random forest"]
    group_importance = evaluation.loso_permutation_importance(
        rf_models, X, y, sites, features.FEATURE_GROUPS)
    single_importance = evaluation.loso_permutation_importance(
        rf_models, X, y, sites, {f: [f] for f in features.ALL_FEATURES})
    save_table(group_importance, "permutation_importance_groups")
    save_table(single_importance, "permutation_importance_features")
    plots.permutation_importance(group_importance, single_importance)

    logistic = make_model("Logistic regression").fit(X, y)
    coefficients = pd.DataFrame(logistic.named_steps["model"].coef_.T, index=X.columns,
                                columns=logistic.named_steps["model"].classes_)
    save_table(coefficients[classes], "logistic_coefficients")
    top_coefficients = {cls: coefficients[cls].sort_values(ascending=False).head(4).round(2).to_dict()
                        for cls in classes}
    metrics["logistic_top_positive_coefficients"] = top_coefficients

    tree = make_model("Decision tree").fit(X, y)
    tree_model = tree.named_steps["model"]
    rules = export_text(tree_model, feature_names=list(X.columns), decimals=2)
    (config.TABLES_DIR / "decision_tree_rules.txt").write_text(rules)
    plots.decision_tree(tree_model, list(X.columns), list(tree_model.classes_))

    # 8. Clustering ---------------------------------------------------------
    log("8/10 k-means clustering of weekday profiles")
    selection_k, clusters, centroids, contingency, cluster_summary = \
        clustering.cluster_weekday_profiles(X, y, sites)
    save_table(selection_k, "kmeans_selection")
    save_table(contingency, "kmeans_contingency")
    plots.clustering(centroids, contingency.loc[classes], selection_k)
    metrics["clustering"] = cluster_summary

    # 9. Sensitivity to the coverage threshold ------------------------------
    log("9/10 Robustness: coverage threshold, site standardisation, number of sites")
    sensitivity = []
    for threshold in config.COVERAGE_SENSITIVITY:
        sel_t, X_t, y_t, sites_t = prepare(metadata, raw, cleaned, threshold)
        random_t = [evaluation.predict_random_cv("Random forest", X_t, y_t, r)
                    for r in range(config.N_RANDOM_CV_REPEATS)]
        loso_t = evaluation.predict_loso("Random forest", X_t, y_t, sites_t)
        random_f1 = np.mean([evaluation.macro_f1(y_t, p) for p in random_t])
        loso_f1 = evaluation.macro_f1(y_t, loso_t)
        sensitivity.append({"min_coverage": threshold, "buildings": len(X_t),
                            "sites": sites_t.nunique(), "classes": y_t.nunique(),
                            "random_cv_macro_f1": random_f1, "loso_macro_f1": loso_f1,
                            "gap": random_f1 - loso_f1})
    save_table(pd.DataFrame(sensitivity), "sensitivity_coverage", index=False)
    metrics["sensitivity_coverage"] = sensitivity

    # Mitigation attempt: express every feature relative to its own site
    # (robust z-score within site). Uses no labels, so it is valid at a new site.
    def site_standardise(frame):
        def robust_z(column):
            iqr = column.quantile(0.75) - column.quantile(0.25)
            return (column - column.median()) / (iqr if iqr > 0 else 1.0)
        return frame.groupby(sites).transform(robust_z)
    X_site = site_standardise(X)
    standardised = {}
    for label, frame in [("original features", X), ("site-standardised features", X_site)]:
        random_s = np.mean([evaluation.macro_f1(y, evaluation.predict_random_cv(
            "Random forest", frame, y, r)) for r in range(config.N_RANDOM_CV_REPEATS)])
        loso_s = evaluation.macro_f1(y, evaluation.predict_loso("Random forest", frame, y, sites))
        standardised[label] = {"random_cv_macro_f1": random_s, "loso_macro_f1": loso_s}
    save_table(pd.DataFrame(standardised).T, "site_standardisation")
    metrics["site_standardisation"] = standardised

    curve = evaluation.site_count_curve("Random forest", X, y, sites, config.SITE_COUNTS,
                                        n_repeats=config.N_SITE_COUNT_REPEATS,
                                        n_estimators=config.SITE_COUNT_RF_TREES)
    save_table(curve, "site_count_curve", index=False)
    plots.site_count_curve(curve, results.loc[("Random forest", SCHEMES[0]), "macro_f1"])
    metrics["site_count_curve"] = curve.groupby("training_sites")["macro_f1"].mean().to_dict()

    def to_json_safe(value):              # NaN is not valid JSON: write null instead
        if isinstance(value, dict):
            return {str(k): to_json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [to_json_safe(v) for v in value]
        if isinstance(value, (float, np.floating)):
            return None if np.isnan(value) else float(value)
        if isinstance(value, np.integer):
            return int(value)
        return value
    with open(config.RESULTS_DIR / "metrics.json", "w") as handle:
        json.dump(to_json_safe(metrics), handle, indent=2)

    # 10. Nested cross-validation (tuning inside each outer fold) -------------
    log("10/10 Nested cross-validation (hyperparameters tuned in inner folds)")
    import run_nested_cv
    run_nested_cv.main(quick)
    log("Done. See results/figures, results/tables and results/metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="smaller forests and fewer repeats for a fast smoke test")
    main(parser.parse_args().quick)
