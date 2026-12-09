"""Turn each building's two-year hourly series into one row of shape features.

Every series is first divided by its own mean, so the features describe the
*shape* of consumption (when and how it varies) and not the building's size.
No identifier, site attribute, or metadata field is ever used as a feature.
"""
import numpy as np
import pandas as pd

from . import config

WEEKDAY_PROFILE = [f"wd_h{h:02d}" for h in range(24)]
MONTH_PROFILE = [f"month_{m:02d}" for m in range(1, 13)]
SCALAR_FEATURES = [
    "night_to_day", "weekend_to_weekday", "load_factor", "base_to_peak",
    "peak_hour_sin", "peak_hour_cos", "autocorr_24h", "autocorr_168h",
    "summer_to_winter", "holiday_ratio", "hourly_cv", "daily_total_cv",
    "morning_ramp", "evening_ramp",
]
FEATURE_GROUPS = {
    "Weekday hourly profile (24)": WEEKDAY_PROFILE,
    "Monthly profile (12)": MONTH_PROFILE,
    "Weekly ratios (weekend, night/day)": ["weekend_to_weekday", "night_to_day"],
    "Peak/base shape": ["load_factor", "base_to_peak", "peak_hour_sin",
                        "peak_hour_cos", "morning_ramp", "evening_ramp"],
    "Variability & autocorrelation": ["hourly_cv", "daily_total_cv",
                                      "autocorr_24h", "autocorr_168h"],
    "Seasonal & holiday ratios": ["summer_to_winter", "holiday_ratio"],
}
ALL_FEATURES = WEEKDAY_PROFILE + MONTH_PROFILE + SCALAR_FEATURES


def _autocorrelation(x: np.ndarray, lag: int) -> float:
    a, b = x[:-lag], x[lag:]
    valid = ~(np.isnan(a) | np.isnan(b))
    if valid.sum() < 100:
        return np.nan
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else np.nan


def building_features(series: pd.Series) -> dict:
    """All features for one building (series indexed by local timestamp)."""
    scaled = series / series.mean()
    index = scaled.index
    hour, month = index.hour, index.month
    is_weekend = index.dayofweek >= 5
    is_holiday = ((index.month == 12) & (index.day >= 24)) | (
        (index.month == 1) & (index.day == 1))

    weekday = scaled[~is_weekend & ~is_holiday]
    weekday_profile = weekday.groupby(weekday.index.hour).mean().reindex(range(24))
    features = {f"wd_h{h:02d}": weekday_profile[h] for h in range(24)}

    month_profile = scaled.groupby(month).mean().reindex(range(1, 13))
    features.update({f"month_{m:02d}": month_profile[m] for m in range(1, 13)})

    weekday_mean = weekday.mean()
    weekend_mean = scaled[is_weekend & ~is_holiday].mean()
    features["weekend_to_weekday"] = _safe_ratio(weekend_mean, weekday_mean)
    features["night_to_day"] = _safe_ratio(
        weekday_profile[list(config.NIGHT_HOURS)].mean(),
        weekday_profile[list(config.DAY_HOURS)].mean())

    p05, p95, p99 = np.nanpercentile(scaled, [5, 95, 99])
    features["load_factor"] = _safe_ratio(1.0, p99)          # mean / robust peak
    features["base_to_peak"] = _safe_ratio(p05, p95)
    peak_hour = int(weekday_profile.idxmax())
    features["peak_hour_sin"] = np.sin(2 * np.pi * peak_hour / 24)
    features["peak_hour_cos"] = np.cos(2 * np.pi * peak_hour / 24)
    features["morning_ramp"] = weekday_profile[9] - weekday_profile[5]
    features["evening_ramp"] = weekday_profile[16] - weekday_profile[21]

    values = scaled.to_numpy()
    features["autocorr_24h"] = _autocorrelation(values, 24)
    features["autocorr_168h"] = _autocorrelation(values, 168)
    features["hourly_cv"] = float(np.nanstd(values))         # mean is 1 after scaling
    daily_total = scaled.resample("D").mean()
    features["daily_total_cv"] = float(daily_total.std())

    features["summer_to_winter"] = _safe_ratio(
        scaled[np.isin(month, config.SUMMER_MONTHS)].mean(),
        scaled[np.isin(month, config.WINTER_MONTHS)].mean())
    december_other = scaled[(month == 12) & (index.day >= 3) & (index.day <= 16)
                            & ~is_weekend]
    features["holiday_ratio"] = _safe_ratio(scaled[is_holiday].mean(),
                                            december_other.mean())
    return features


def build_feature_matrix(cleaned: pd.DataFrame, buildings) -> pd.DataFrame:
    rows = {b: building_features(cleaned[b]) for b in buildings}
    frame = pd.DataFrame.from_dict(rows, orient="index")[ALL_FEATURES]
    frame.index.name = "building_id"
    return frame


def weekday_weekend_profiles(cleaned: pd.DataFrame, buildings) -> pd.DataFrame:
    """Mean-scaled 24-h weekday and weekend profiles per building (for plots)."""
    scaled = cleaned[buildings] / cleaned[buildings].mean()
    is_weekend = scaled.index.dayofweek >= 5
    weekday = scaled[~is_weekend].groupby(scaled.index[~is_weekend].hour).mean()
    weekend = scaled[is_weekend].groupby(scaled.index[is_weekend].hour).mean()
    return pd.concat({"weekday": weekday, "weekend": weekend})
