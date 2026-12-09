"""Unsupervised check: do k-means clusters of weekday profiles match use labels?"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from . import config
from .features import WEEKDAY_PROFILE


def cluster_weekday_profiles(features: pd.DataFrame, labels: pd.Series, sites: pd.Series):
    """Choose k by silhouette, then compare clusters with labels and with sites."""
    profiles = SimpleImputer(strategy="median").fit_transform(features[WEEKDAY_PROFILE])
    scores = []
    for k in config.KMEANS_K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(profiles)
        scores.append({"k": k, "silhouette": silhouette_score(profiles, km.labels_),
                       "inertia": km.inertia_,
                       "ari_vs_use": adjusted_rand_score(labels, km.labels_),
                       "ari_vs_site": adjusted_rand_score(sites, km.labels_)})
    selection = pd.DataFrame(scores).set_index("k")

    # Main comparison uses k = number of classes so clusters and labels align 1:1.
    k_main = labels.nunique()
    km = KMeans(n_clusters=k_main, n_init=20, random_state=config.RANDOM_STATE).fit(profiles)
    clusters = pd.Series(km.labels_, index=features.index, name="cluster")
    centroids = pd.DataFrame(km.cluster_centers_, columns=range(24))
    summary = {
        "k_best_silhouette": int(selection["silhouette"].idxmax()),
        "k_main": k_main,
        "ari_vs_use": adjusted_rand_score(labels, clusters),
        "nmi_vs_use": normalized_mutual_info_score(labels, clusters),
        "ari_vs_site": adjusted_rand_score(sites, clusters),
        "nmi_vs_site": normalized_mutual_info_score(sites, clusters),
    }
    contingency = pd.crosstab(labels, clusters)
    return selection, clusters, centroids, contingency, summary
