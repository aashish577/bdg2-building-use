"""Documented cleaning rules for hourly electricity series.

Each rule turns suspicious readings into missing values (NaN) instead of
deleting or overwriting them, and the number of readings each rule affects is
recorded so the report can show the effect of every decision.

Rules, applied in this order:
 1. Daylight-saving transition hours are set to missing (some sites leave the
    spring hour empty, others store two hours summed in the autumn hour).
 2. Runs of zeros lasting >= 24 h are set to missing (a full day at zero is a
    meter or data outage for an occupied, otherwise-metered building). Shorter
    zero runs are kept because they can be genuine off-hours.
 3. Runs of an identical non-zero value lasting >= 24 h are set to missing
    (a stuck meter or a forward-filled gap).
 4. Spikes above 10 x the building's median positive reading are set to
    missing (physically implausible jumps, often accumulated readings).
 5. Gaps of at most 3 h are filled by linear interpolation; longer gaps stay
    missing and are ignored by the NaN-aware feature calculations.
"""
import numpy as np
import pandas as pd

from . import config


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """For each position, the length of the run of True values containing it."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, ends = edges[::2], edges[1::2]
    lengths = np.zeros(mask.shape[0], dtype=np.int64)
    for start, end in zip(starts, ends):
        lengths[start:end] = end - start
    return lengths


def _dst_mask(index: pd.DatetimeIndex, timezones: pd.Series) -> pd.DataFrame:
    mask = pd.DataFrame(False, index=index, columns=timezones.index)
    for region, hours in config.DST_TRANSITION_HOURS.items():
        in_region = timezones.str.startswith("Europe") == (region == "EU")
        mask.loc[pd.to_datetime(hours), in_region[in_region].index] = True
    return mask


def clean_electricity(electricity: pd.DataFrame, timezones: pd.Series):
    """Return (cleaned frame, per-rule audit table)."""
    values = electricity.to_numpy(dtype=float, copy=True)
    n_hours, n_buildings = values.shape
    audit = {"missing in raw file": int(np.isnan(values).sum())}

    dst = _dst_mask(electricity.index, timezones.reindex(electricity.columns))
    dst_values = dst.to_numpy() & ~np.isnan(values)
    audit["DST transition hours"] = int(dst_values.sum())
    values[dst.to_numpy()] = np.nan

    zero_hits = flat_hits = 0
    for j in range(n_buildings):
        column = values[:, j]
        is_zero = column == 0
        long_zero = is_zero & (_run_lengths(is_zero) >= config.ZERO_RUN_MIN_HOURS)
        zero_hits += int(long_zero.sum())
        column[long_zero] = np.nan

        same_as_previous = np.zeros(n_hours, dtype=bool)
        same_as_previous[1:] = (column[1:] == column[:-1]) & (column[1:] > 0)
        # a flat run of L hours has L-1 "same as previous" flags; include its first hour
        run = _run_lengths(same_as_previous) + 1
        flat = same_as_previous & (run >= config.FLATLINE_MIN_HOURS)
        flat[:-1] |= flat[1:] & ~same_as_previous[:-1]
        flat_hits += int(flat.sum())
        column[flat] = np.nan
    audit["zero runs >= 24 h"] = zero_hits
    audit["flat-lines >= 24 h"] = flat_hits

    median_positive = np.nanmedian(np.where(values > 0, values, np.nan), axis=0)
    spikes = values > config.SPIKE_MEDIAN_MULTIPLE * median_positive
    audit["spikes > 10 x median"] = int(spikes.sum())
    values[spikes] = np.nan

    cleaned = pd.DataFrame(values, index=electricity.index, columns=electricity.columns)
    before = int(cleaned.isna().sum().sum())
    cleaned = cleaned.interpolate(limit=config.INTERPOLATE_MAX_GAP_HOURS,
                                  limit_area="inside")
    audit["filled by interpolation (gaps <= 3 h)"] = before - int(cleaned.isna().sum().sum())
    audit["missing after cleaning"] = int(cleaned.isna().sum().sum())

    total = n_hours * n_buildings
    audit_table = pd.DataFrame(
        {"readings": pd.Series(audit), "share_of_all_hours": pd.Series(audit) / total})
    return cleaned, audit_table
