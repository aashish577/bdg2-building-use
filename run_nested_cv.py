"""Nested cross-validation (hyperparameter tuning inside each outer fold).

    python run_nested_cv.py            # uses results/features.csv (about 10 minutes)
    python run_nested_cv.py --quick    # small forests, one repeat: fast check

run_pipeline.py calls this as its last stage, so a full run produces it too.
It reads the feature matrix written by the main pipeline, so it can also be run
on its own without downloading BDG2 again.

Outputs:
  results/tables/nested_cv_results.csv          fixed vs nested macro-F1, both schemes
  results/tables/nested_cv_selected_params.csv  setting chosen in every outer fold
  results/figures/fig15_nested_cv.{png,pdf}
  results/metrics.json                          key "nested_cv"
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from bdg2_usecls import config, evaluation, nested_cv, plots

FIXED_SCHEMES = {"random": "Random 5-fold CV", "loso": "Leave-one-site-out"}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(X, y, sites, n_repeats=None, n_estimators=None):
    n_repeats = n_repeats or config.N_RANDOM_CV_REPEATS
    n_estimators = n_estimators or config.NESTED_RF_TREES
    fixed = pd.read_csv(config.TABLES_DIR / "main_results.csv", index_col=[0, 1])

    loso_preds, random_preds, chosen = {}, {}, []
    for name in nested_cv.NESTED_MODELS:
        log(f"  {name}: nested leave-one-site-out (inner GroupKFold over sites)")
        loso_preds[name], picks = nested_cv.nested_loso(name, X, y, sites, n_estimators)
        chosen += picks
        log(f"  {name}: nested random CV x{n_repeats} (inner stratified 5-fold)")
        random_preds[name] = []
        for r in range(n_repeats):
            preds, picks = nested_cv.nested_random(name, X, y, n_estimators, repeat=r)
            random_preds[name].append(preds)
            chosen += [dict(p, repeat=r + 1) for p in picks]
    chosen = pd.DataFrame(chosen)

    log("  Site-level bootstrap of the nested results")
    boot = evaluation.site_bootstrap(
        y, sites, {**{(n, "loso"): loso_preds[n] for n in loso_preds},
                   **{(n, "random"): random_preds[n] for n in random_preds}})

    rows, metrics = [], {}
    for name in nested_cv.NESTED_MODELS:
        random_scores = pd.DataFrame([evaluation.summary_metrics(y, p)
                                      for p in random_preds[name]])
        loso = evaluation.summary_metrics(y, loso_preds[name])
        gap_samples = boot[(name, "random")] - boot[(name, "loso")]
        row = {
            "model": name,
            "random_fixed": fixed.loc[(name, FIXED_SCHEMES["random"]), "macro_f1"],
            "random_nested": random_scores["macro_f1"].mean(),
            "random_nested_sd": random_scores["macro_f1"].std(),
            "loso_fixed": fixed.loc[(name, FIXED_SCHEMES["loso"]), "macro_f1"],
            "loso_nested": loso["macro_f1"],
            "loso_nested_balanced_accuracy": loso["balanced_accuracy"],
            "loso_nested_accuracy": loso["accuracy"],
        }
        row["ci_low"], row["ci_high"] = evaluation.interval(boot[(name, "loso")])
        row["gap_fixed"] = row["random_fixed"] - row["loso_fixed"]
        row["gap_nested"] = row["random_nested"] - row["loso_nested"]
        row["gap_nested_ci_low"], row["gap_nested_ci_high"] = evaluation.interval(gap_samples)
        row["gap_nested_p_le_0"] = float((gap_samples <= 0).mean())
        row["typical_setting_loso"] = nested_cv.most_common_setting(
            chosen, name, "Nested leave-one-site-out")
        row["typical_setting_random"] = nested_cv.most_common_setting(
            chosen, name, "Nested random 5-fold CV")
        rows.append(row)
        metrics[name] = row
    table = pd.DataFrame(rows).set_index("model")
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / "nested_cv_results.csv", float_format="%.4f")
    chosen.to_csv(config.TABLES_DIR / "nested_cv_selected_params.csv", index=False,
                  float_format="%.4f")
    plots.nested_comparison(table)
    return {"inner_folds": config.NESTED_INNER_FOLDS, "rf_trees": n_estimators,
            "random_repeats": n_repeats,
            "grids": {k: {p.replace("model__", ""): [str(v) for v in vals]
                          for p, vals in g.items()}
                      for k, g in nested_cv.PARAM_GRIDS.items()},
            "results": metrics}


def update_metrics(nested):
    path = config.RESULTS_DIR / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}

    def safe(value):
        if isinstance(value, dict):
            return {str(k): safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(v) for v in value]
        if isinstance(value, (float, np.floating)):
            return None if np.isnan(value) else float(value)
        if isinstance(value, np.integer):
            return int(value)
        return value
    metrics["nested_cv"] = safe(nested)
    path.write_text(json.dumps(metrics, indent=2))


def main(quick=False):
    data = pd.read_csv(config.RESULTS_DIR / "features.csv", index_col=0)
    y, sites = data.pop("label"), data.pop("site")
    log(f"Nested CV on {len(data)} buildings, {sites.nunique()} sites, {data.shape[1]} features")
    nested = run(data, y, sites, n_repeats=1 if quick else None,
                 n_estimators=100 if quick else None)
    update_metrics(nested)
    log("Done. See results/tables/nested_cv_results.csv and fig15_nested_cv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
