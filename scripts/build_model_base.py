# MODEL BASE
#
# Reduces the enriched feature selection base to the window sizes chosen
# with the advisor for the experiments, as short, medium and long term:
# - performance: 3, 5 and 7
# - disciplinary: 3, 6 and 15
#
# Only the window size is filtered. For the chosen sizes, everything else
# is kept: all the statistics, the general and venue windows (ashome and
# asaway), and the averages and standard deviations. The season
# percentages (<statistic>_season) and season_matches have no window size
# and are all kept.
#
# Only columns are selected: no row is dropped and no value is computed.
# The base is read and written as text, so every value kept is an exact
# copy of the enriched base.
#
# Input:
# data/processed/enriched_feature_selection_base.csv
# results/tables/enriched_feature_selection_column_categorization.json
#   (both from scripts/build_enriched_feature_selection_base.py)
#
# Output:
# data/processed/model_base.csv
# results/tables/model_column_categorization.json
#   (same keys as the enriched categorization, with only the columns and
#   the window sizes kept)
#
# Run from the project root:
#   python scripts/build_model_base.py
import json
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py and prepare/ are found also when
# this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    ENRICHED_FEATURE_SELECTION_BASE_FILE,
    ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT,
    MODEL_BASE_FILE,
    MODEL_CATEGORIZATION_FILE
)
from prepare.rolling_windows import (
    IDENTIFICATION_COLUMNS,
    WINDOW_SUFFIX_PATTERN,
    save_column_categorization
)

logger = logging.getLogger(__name__)


# SETTINGS
PERFORMANCE_WINDOW_SIZES = [3, 5, 7]
DISCIPLINARY_WINDOW_SIZES = [3, 6, 15]

# Categorization group of windows -> window sizes kept
WINDOW_GROUPS = {
    'performance_style_windows': PERFORMANCE_WINDOW_SIZES,
    'disciplinary_windows': DISCIPLINARY_WINDOW_SIZES
}

# Categorization groups with no window size, kept whole
SEASON_GROUPS = [
    'performance_season_totals',
    'disciplinary_season_totals',
    'season_matches'
]

# window_sizes key of the categorization (the venue windows have the same
# sizes as the general ones)
KEPT_WINDOW_SIZES = {
    'performance': PERFORMANCE_WINDOW_SIZES,
    'disciplinary': DISCIPLINARY_WINDOW_SIZES,
    'venue_performance': PERFORMANCE_WINDOW_SIZES,
    'venue_disciplinary': DISCIPLINARY_WINDOW_SIZES
}


def load_enriched_base():
    """Loads the enriched base as text, with the empty cells as empty
    strings, and its categorization."""

    for file in (
        ENRICHED_FEATURE_SELECTION_BASE_FILE,
        ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE
    ):
        if not file.exists():
            raise FileNotFoundError(
                f'Input file not found: {file}. Run '
                "'python scripts/build_enriched_feature_selection_base.py' "
                'first.'
            )

    base = pd.read_csv(
        ENRICHED_FEATURE_SELECTION_BASE_FILE,
        encoding='utf-8-sig',
        dtype=str,
        keep_default_na=False
    )

    with open(
        ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE, encoding='utf-8'
    ) as file:
        categorization = json.load(file)

    return base, categorization


def window_size(column):
    """Returns the window size of a window column
    (home_fouls_pct_ashome_std_last6 -> 6)."""

    return int(WINDOW_SUFFIX_PATTERN.search(column).group(2))


def filter_window_columns(columns, sizes):
    """Returns the window columns of the given sizes, in the same
    order. Every size must exist in the enriched base."""

    missing = set(sizes) - {window_size(column) for column in columns}

    if missing:
        raise ValueError(
            f'Window sizes not found in the enriched base: {sorted(missing)}'
        )

    return [column for column in columns if window_size(column) in sizes]


def reduce_categorization(categorization):
    """Returns the categorization with only the window columns and the
    window sizes kept; the other groups do not change."""

    reduced = dict(categorization)

    for group, sizes in WINDOW_GROUPS.items():
        reduced[group] = filter_window_columns(categorization[group], sizes)

    reduced['window_sizes'] = {
        **categorization['window_sizes'],
        **KEPT_WINDOW_SIZES
    }

    return reduced


def select_model_columns(base, categorization):
    """Returns the base with the identification columns and the columns
    of the reduced categorization, in the order of the enriched base."""

    kept = set(IDENTIFICATION_COLUMNS)

    for group in [*WINDOW_GROUPS, *SEASON_GROUPS]:
        kept.update(categorization[group])

    return base[[column for column in base.columns if column in kept]]


def report_columns(base, categorization):
    """Logs the shape of the base and the column count per group."""

    logger.info(
        f'Final shape: {base.shape[0]} rows x {base.shape[1]} columns'
    )
    logger.info(f'identification: {len(IDENTIFICATION_COLUMNS)} columns')

    for group, sizes in WINDOW_GROUPS.items():
        counts = pd.Series(
            [window_size(column) for column in categorization[group]]
        ).value_counts()

        logger.info(
            f'{group}: {len(categorization[group])} columns ('
            + ', '.join(f'size {size}: {counts[size]}' for size in sizes)
            + ')'
        )

    for group in SEASON_GROUPS:
        logger.info(f'{group}: {len(categorization[group])} columns')


# MAIN FUNCTION
def build_model_base():
    """Builds, saves and returns the model base (as text)."""

    logger.info('MODEL BASE')

    base, categorization = load_enriched_base()

    logger.info(
        f'Enriched base: {base.shape[0]} rows x {base.shape[1]} columns'
    )

    categorization = reduce_categorization(categorization)
    model_base = select_model_columns(base, categorization)

    model_base.to_csv(MODEL_BASE_FILE, index=False, encoding='utf-8-sig')
    logger.info(f'Model base saved to: {MODEL_BASE_FILE}')

    save_column_categorization(categorization, MODEL_CATEGORIZATION_FILE)
    logger.info(f'Categorization saved to: {MODEL_CATEGORIZATION_FILE}')

    report_columns(model_base, categorization)

    return model_base


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    build_model_base()
