"""All figures for the report and slides (matplotlib, one function per figure)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

CLASS_COLORS = {            # fixed order, colour-blind-checked categorical palette
    "Education": "#2a78d6",
    "Office": "#eb6834",
    "Entertainment": "#1baf7a",
    "Public services": "#eda100",
    "Lodging": "#e87ba4",
}
SCHEME_COLORS = {"Random 5-fold CV": "#2a78d6", "Leave-one-site-out": "#eb6834"}
MUTED = "#8a8985"
INK = "#1f1f1e"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "legend.frameon": False, "font.family": "DejaVu Sans",
})


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")
    fig.savefig(config.FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)


def class_by_site(labels_short: pd.Series, sites: pd.Series):
    table = pd.crosstab(sites, labels_short)[list(CLASS_COLORS)]
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    bottom = np.zeros(len(table))
    for cls in table.columns:
        ax.bar(table.index, table[cls], bottom=bottom, color=CLASS_COLORS[cls],
               label=cls, edgecolor="white", linewidth=0.8, width=0.75)
        bottom += table[cls].to_numpy()
    ax.set_ylabel("Buildings")
    ax.set_xlabel("Site (anonymised BDG2 site name)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=1, loc="upper right", fontsize=7.5)
    ax.set_title(f"Class composition of the {int(table.to_numpy().sum()):,} modelled buildings "
                 f"at {len(table)} sites", loc="left")
    _save(fig, "fig01_class_by_site")


def cleaning_example(raw: pd.Series, cleaned: pd.Series, building: str):
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    axes[0].plot(raw.index, raw, color=MUTED, linewidth=0.4)
    axes[0].set_title(f"Raw readings: {building}", loc="left")
    removed = raw.where(cleaned.isna() & raw.notna())
    axes[0].plot(removed.index, removed, color="#e34948", linewidth=0.8,
                 label="set to missing by cleaning rules")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(cleaned.index, cleaned, color="#2a78d6", linewidth=0.4)
    axes[1].set_title("After cleaning (gaps > 3 h stay missing)", loc="left")
    for ax in axes:
        ax.set_ylabel("kWh")
    _save(fig, "fig02_cleaning_example")


def class_profiles(profiles: pd.DataFrame, labels_short: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, day_type in zip(axes, ["weekday", "weekend"]):
        frame = profiles.loc[day_type]
        for cls, color in CLASS_COLORS.items():
            members = labels_short.index[labels_short == cls]
            values = frame[members]
            median = values.median(axis=1)
            ax.fill_between(frame.index, values.quantile(0.25, axis=1),
                            values.quantile(0.75, axis=1), color=color, alpha=0.12,
                            linewidth=0)
            ax.plot(frame.index, median, color=color, linewidth=2, label=cls)
        ax.set_title(f"{day_type.capitalize()} profile", loc="left")
        ax.set_xlabel("Hour of day (local time)")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("Load / building mean")
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.1, "Line: class median; band: interquartile range across buildings.",
             fontsize=7.5, color=MUTED)
    _save(fig, "fig03_class_profiles")


def monthly_profiles(features: pd.DataFrame, labels_short: pd.Series):
    months = [f"month_{m:02d}" for m in range(1, 13)]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for cls, color in CLASS_COLORS.items():
        values = features.loc[labels_short == cls, months].median()
        ax.plot(range(1, 13), values, color=color, linewidth=2, marker="o",
                markersize=3.5, label=cls)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_ylabel("Monthly mean / annual mean")
    ax.set_title("Median monthly profile by class", loc="left")
    ax.legend(fontsize=6.5, ncol=2, loc="lower left")
    _save(fig, "fig04_monthly_profiles")


def pca_small_multiples(coords: np.ndarray, labels_short: pd.Series, explained):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9), sharex=True, sharey=True)
    for ax, (cls, color) in zip(axes, CLASS_COLORS.items()):
        is_cls = (labels_short == cls).to_numpy()
        ax.scatter(coords[~is_cls, 0], coords[~is_cls, 1], s=3, color="#d9d8d3",
                   linewidth=0)
        ax.scatter(coords[is_cls, 0], coords[is_cls, 1], s=5, color=color, linewidth=0)
        ax.set_title(cls, fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(f"PC2 ({explained[1]:.0%})")
    axes[2].set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
    _save(fig, "fig05_pca")


def scheme_comparison(summary: pd.DataFrame):
    """summary: rows model x scheme with columns macro_f1, ci_low, ci_high."""
    models = summary.index.get_level_values(0).unique()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    width = 0.38
    for i, (scheme, color) in enumerate(SCHEME_COLORS.items()):
        part = summary.xs(scheme, level=1).reindex(models)
        x = np.arange(len(models)) + (i - 0.5) * width
        ax.bar(x, part["macro_f1"], width=width - 0.03, color=color, label=scheme)
        ax.errorbar(x, part["macro_f1"],
                    yerr=[part["macro_f1"] - part["ci_low"], part["ci_high"] - part["macro_f1"]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for xi, v in zip(x, part["macro_f1"]):
            ax.text(xi, 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5,
                    color="white", fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.replace(" ", "\n", 1) for m in models], fontsize=7.5)
    ax.set_ylabel("Macro-F1 (95% site-bootstrap CI)")
    ax.set_ylim(0, 0.9)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, "fig06_scheme_comparison")


def confusion_pair(matrices: dict, classes):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, (title, matrix) in zip(axes, matrices.items()):
        normalised = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                share = normalised[i, j]
                ax.text(j, i, f"{share:.2f}\n({matrix[i, j]})", ha="center", va="center",
                        fontsize=6.5, color="white" if share > 0.55 else INK)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes if ax is axes[0] else [], fontsize=7)
        ax.set_xlabel("Predicted")
        ax.grid(False)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("True (row-normalised recall)")
    _save(fig, "fig07_confusion_rf")


def per_class_f1(table: pd.DataFrame):
    """table: index classes, columns = schemes, values F1."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    y = np.arange(len(table))
    for scheme, color in SCHEME_COLORS.items():
        ax.scatter(table[scheme], y, color=color, s=40, zorder=3, label=scheme)
    for i, (_, row) in enumerate(table.iterrows()):
        ax.plot(row[list(SCHEME_COLORS)], [i, i], color=MUTED, linewidth=1, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(table.index, fontsize=8)
    ax.set_xlabel("F1 (random forest)")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, "fig08_per_class_f1")


def per_site_accuracy(site_table: pd.DataFrame, random_site_table: pd.DataFrame):
    order = site_table.sort_values("accuracy").index
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    y = np.arange(len(order))
    ax.barh(y, site_table.loc[order, "accuracy"], color=SCHEME_COLORS["Leave-one-site-out"],
            height=0.7, label="Leave-one-site-out")
    ax.scatter(random_site_table.loc[order, "accuracy"], y, color=SCHEME_COLORS["Random 5-fold CV"],
               s=14, zorder=3, label="Random 5-fold CV")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} (n={site_table.loc[s, 'buildings']})" for s in order], fontsize=7)
    ax.set_xlabel("Accuracy on the site's buildings (RF)")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, "fig09_per_site_accuracy")


def permutation_importance(groups: pd.DataFrame, singles: pd.DataFrame, top=12):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.95})
    for ax, frame, title in [(axes[0], groups, "Feature groups"),
                             (axes[1], singles.head(top), f"Top {top} single features")]:
        frame = frame.iloc[::-1]
        ax.barh(range(len(frame)), frame["importance_mean"], xerr=frame["importance_std"],
                color="#2a78d6", height=0.65, error_kw={"elinewidth": 0.8, "ecolor": INK})
        ax.set_yticks(range(len(frame)))
        ax.set_yticklabels(frame.index, fontsize=7)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Drop in LOSO macro-F1 when shuffled")
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, linewidth=0.8)
    _save(fig, "fig10_permutation_importance")


def decision_tree(model, feature_names, class_names):
    from sklearn.tree import plot_tree
    fig, ax = plt.subplots(figsize=(11, 4.2))
    plot_tree(model, feature_names=feature_names, class_names=class_names, filled=False,
              impurity=False, proportion=True, rounded=True, fontsize=8, ax=ax,
              max_depth=2, precision=2)
    ax.set_title("Top three levels of the depth-4 tree (value = class-weighted shares in the "
                 "order " + ", ".join(class_names) + ")", fontsize=8, loc="left", color=MUTED)
    _save(fig, "fig11_decision_tree")


def clustering(centroids: pd.DataFrame, contingency: pd.DataFrame, selection: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [0.8, 1.1, 1.2], "wspace": 0.6})
    axes[0].plot(selection.index, selection["silhouette"], color="#2a78d6", marker="o",
                 markersize=4, linewidth=2)
    axes[0].set_xlabel("k")
    axes[0].set_xticks(list(selection.index))
    axes[0].set_ylabel("Silhouette")
    axes[0].set_title("Choosing k", loc="left")
    # cluster colours deliberately differ from the class colours (clusters are not classes)
    cluster_colors = ["#1f1f1e", "#6250d6", "#008300", "#e34948", "#8a8985", "#52514e"]
    for c in centroids.index:
        axes[1].plot(centroids.columns, centroids.loc[c], linewidth=2,
                     color=cluster_colors[c % len(cluster_colors)], label=f"C{c}")
    axes[1].set_xticks(range(0, 24, 6))
    axes[1].set_xlabel("Hour")
    axes[1].set_title("Cluster centroids", loc="left")
    axes[1].legend(fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.28),
                   handlelength=1.0, columnspacing=0.8)
    share = contingency.div(contingency.sum(axis=1), axis=0)
    axes[2].imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            axes[2].text(j, i, f"{share.iat[i, j]:.2f}", ha="center", va="center",
                         fontsize=6.5, color="white" if share.iat[i, j] > 0.55 else INK)
    axes[2].set_xticks(range(share.shape[1]))
    axes[2].set_xticklabels([f"C{c}" for c in share.columns], fontsize=7)
    axes[2].set_yticks(range(share.shape[0]))
    axes[2].set_yticklabels(share.index, fontsize=7)
    axes[2].grid(False)
    axes[2].set_title("Class share per cluster", loc="left")
    _save(fig, "fig12_clustering")


def gap_bootstrap(gap_samples: pd.Series, observed: float, ci):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.hist(gap_samples, bins=40, color="#2a78d6", alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axvline(observed, color=INK, linewidth=1.5, label=f"observed gap {observed:.3f}")
    for bound in ci:
        ax.axvline(bound, color="#eb6834", linestyle="--", linewidth=1.2)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("Random-CV minus LOSO macro-F1 (RF)")
    ax.set_ylabel("Bootstrap replicates")
    ax.legend(fontsize=7, title=f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]", title_fontsize=7)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig13_gap_bootstrap")


def site_count_curve(curve: pd.DataFrame, random_cv_f1: float):
    summary = curve.groupby("training_sites")["macro_f1"].agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.fill_between(summary.index, summary["min"], summary["max"], color="#eb6834",
                    alpha=0.15, linewidth=0)
    ax.plot(summary.index, summary["mean"], color="#eb6834", marker="o", markersize=4,
            linewidth=2, label="Unseen site (mean, min-max of repeats)")
    ax.axhline(random_cv_f1, color="#2a78d6", linestyle="--", linewidth=1.5,
               label="Random 5-fold CV (all sites)")
    ax.set_xlabel("Number of training sites")
    ax.set_xticks(list(summary.index))
    ax.set_ylabel("Macro-F1 (RF)")
    ax.set_ylim(0, 0.8)
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, "fig14_site_count_curve")


def nested_comparison(table: pd.DataFrame):
    """table: index model, columns for fixed / nested under both schemes (macro-F1),
    plus nested LOSO CI columns 'ci_low', 'ci_high'."""
    models = list(table.index)
    series = [("Random CV, fixed", "random_fixed", SCHEME_COLORS["Random 5-fold CV"], 0.45),
              ("Random CV, nested", "random_nested", SCHEME_COLORS["Random 5-fold CV"], 1.0),
              ("LOSO, fixed", "loso_fixed", SCHEME_COLORS["Leave-one-site-out"], 0.45),
              ("LOSO, nested", "loso_nested", SCHEME_COLORS["Leave-one-site-out"], 1.0)]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    width = 0.2
    for i, (label, column, color, alpha) in enumerate(series):
        x = np.arange(len(models)) + (i - 1.5) * width
        ax.bar(x, table[column], width=width - 0.02, color=color, alpha=alpha, label=label)
        for xi, v in zip(x, table[column]):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5,
                    color=INK, rotation=90)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.replace(" ", "\n", 1) for m in models], fontsize=7.5)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 0.9)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    _save(fig, "fig15_nested_cv")
