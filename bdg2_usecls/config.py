"""Central configuration: paths, data sources, and every analysis constant.

All thresholds used in the pipeline are defined here so that the report can
cite one place for each decision and a reader can change them without
searching the code.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Data source: official BDG2 repository (files are stored with Git LFS, so the
# media.githubusercontent.com URL returns the real file, not the LFS pointer).
# SHA-256 values are the LFS object ids of the files at repository HEAD.
# ---------------------------------------------------------------------------
BDG2_BASE_URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/master/data"
)
DATA_FILES = {
    "metadata.csv": {
        "url": f"{BDG2_BASE_URL}/metadata/metadata.csv",
        "sha256": "992d0b29f24f96ad4332bc4dbb534b7bdd7dd2689aad093f94e93068ecddca02",
    },
    "electricity.csv": {
        "url": f"{BDG2_BASE_URL}/meters/raw/electricity.csv",
        "sha256": "039d909d8981e2d69eaeb366144e6ab7e84fa5e7e216aee42bddd95384a66418",
    },
}

# ---------------------------------------------------------------------------
# Building and class selection (proposal, "Dataset" paragraph)
# ---------------------------------------------------------------------------
MIN_POSITIVE_COVERAGE = 0.80      # share of hours with a positive reading
COVERAGE_SENSITIVITY = (0.50, 0.80, 0.90)
MAX_CONSTANT_DAY_SHARE = 0.50    # > 50% of days with one repeated value = daily data
MIN_BUILDINGS_PER_SITE = 5        # a class must have >= 5 buildings ...
MIN_SITES_PER_CLASS = 5           # ... at >= 5 different sites
LABEL_COLUMN = "primaryspaceusage"

CLASS_SHORT_NAMES = {
    "Education": "Education",
    "Office": "Office",
    "Entertainment/public assembly": "Entertainment",
    "Public services": "Public services",
    "Lodging/residential": "Lodging",
}

# ---------------------------------------------------------------------------
# Cleaning rules (documented in the report, Section III-B)
# ---------------------------------------------------------------------------
ZERO_RUN_MIN_HOURS = 24           # zero runs at least this long -> missing
FLATLINE_MIN_HOURS = 24           # identical non-zero value repeated -> missing
SPIKE_MEDIAN_MULTIPLE = 10.0      # reading > 10 x building median -> missing
INTERPOLATE_MAX_GAP_HOURS = 3     # fill only short gaps after cleaning

# Daylight-saving transition hours in local time. Spring: the skipped hour.
# Autumn: the repeated hour (some sites record both hours summed into one).
DST_TRANSITION_HOURS = {
    "US": ["2016-03-13 02:00", "2017-03-12 02:00",
           "2016-11-06 01:00", "2017-11-05 01:00"],
    "EU": ["2016-03-27 01:00", "2017-03-26 01:00",
           "2016-10-30 01:00", "2017-10-29 01:00"],
}

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
NIGHT_HOURS = range(0, 5)         # 00:00-04:59
DAY_HOURS = range(9, 17)          # 09:00-16:59
SUMMER_MONTHS = (6, 7, 8)
WINTER_MONTHS = (12, 1, 2)
HOLIDAY_WINDOW = ("12-24", "01-01")   # winter-break window (inclusive)

# ---------------------------------------------------------------------------
# Models and evaluation
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_RANDOM_CV_FOLDS = 5
N_RANDOM_CV_REPEATS = 5
N_BOOTSTRAP = 2000
N_PERMUTATION_REPEATS = 10
RF_N_ESTIMATORS = 500
TREE_MAX_DEPTH = 4
KMEANS_K_RANGE = range(2, 9)
SITE_COUNTS = (1, 2, 4, 8, 12, 15)   # training-site counts for the transfer curve
N_SITE_COUNT_REPEATS = 3
SITE_COUNT_RF_TREES = 200            # smaller forests keep the 288 extra fits fast
NESTED_INNER_FOLDS = 5               # inner folds of nested CV (site-grouped for LOSO)
NESTED_RF_TREES = 300                # forest size inside nested CV (grid x folds fits)
