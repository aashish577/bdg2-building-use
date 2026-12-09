"""Load BDG2 and apply the building- and class-selection rules."""
from dataclasses import dataclass

import pandas as pd

from . import config


def load_metadata() -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / "metadata.csv").set_index("building_id")


def load_electricity() -> pd.DataFrame:
    """Hourly electricity, local time, one column per building (kWh)."""
    return pd.read_csv(
        config.DATA_DIR / "electricity.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )


@dataclass
class Selection:
    """Result of the selection funnel; every count is reported in the paper."""
    buildings: pd.Index           # buildings kept for modelling
    labels: pd.Series             # primary use (long name) per kept building
    sites: pd.Series              # site id per kept building
    funnel: pd.DataFrame          # step-by-step counts
    class_table: pd.DataFrame     # per-class site statistics


def constant_day_share(electricity: pd.DataFrame) -> pd.Series:
    """Share of well-covered days on which all hourly readings are identical.

    A value near 1 means the meter stores daily totals spread evenly over 24
    hours, so the series has no real intra-day (hourly) shape.
    """
    positive = electricity.where(electricity > 0).resample("D")
    distinct, count = positive.nunique(), positive.count()
    covered = count >= 20
    return ((distinct == 1) & covered).sum() / covered.sum().clip(lower=1)


def select_buildings(
    metadata: pd.DataFrame,
    electricity: pd.DataFrame,
    min_coverage: float = config.MIN_POSITIVE_COVERAGE,
) -> Selection:
    """Apply the coverage rule and the >=5 buildings at >=5 sites class rule."""
    labels = metadata[config.LABEL_COLUMN].reindex(electricity.columns)
    sites = metadata["site_id"].reindex(electricity.columns)
    positive_share = (electricity > 0).mean()

    funnel = [("Buildings in metadata", len(metadata), metadata["site_id"].nunique()),
              ("With electricity meter", electricity.shape[1], sites.nunique())]

    has_label = labels.notna()
    funnel.append(("... and a use label", int(has_label.sum()),
                   sites[has_label].nunique()))

    usable = has_label & (positive_share >= min_coverage)
    funnel.append((f"... and >= {min_coverage:.0%} positive hours",
                   int(usable.sum()), sites[usable].nunique()))

    has_hourly_shape = constant_day_share(electricity) <= config.MAX_CONSTANT_DAY_SHARE
    usable &= has_hourly_shape
    funnel.append(("... and real hourly resolution", int(usable.sum()),
                   sites[usable].nunique()))

    usable_labels, usable_sites = labels[usable], sites[usable]
    per_site = pd.crosstab(usable_labels, usable_sites)
    qualifying_sites = (per_site >= config.MIN_BUILDINGS_PER_SITE).sum(axis=1)
    kept_classes = qualifying_sites[
        qualifying_sites >= config.MIN_SITES_PER_CLASS].index
    kept = usable & labels.isin(kept_classes)
    funnel.append((f"... and class at >= {config.MIN_SITES_PER_CLASS} sites "
                   f"with >= {config.MIN_BUILDINGS_PER_SITE} buildings",
                   int(kept.sum()), sites[kept].nunique()))

    class_table = pd.DataFrame({
        "buildings": usable_labels.value_counts(),
        "sites": per_site.gt(0).sum(axis=1),
        "sites_with_5plus": qualifying_sites,
        "largest_site": per_site.idxmax(axis=1),
        "largest_site_share": per_site.max(axis=1) / per_site.sum(axis=1),
    }).sort_values("buildings", ascending=False)
    class_table["kept"] = class_table.index.isin(kept_classes)

    return Selection(
        buildings=electricity.columns[kept],
        labels=labels[kept],
        sites=sites[kept],
        funnel=pd.DataFrame(funnel, columns=["step", "buildings", "sites"]),
        class_table=class_table,
    )
