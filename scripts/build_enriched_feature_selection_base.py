# ENRICHED FEATURE SELECTION BASE
#
# Builds the feature selection base with the optional attributes of
# prepare/rolling_windows.py turned on, on percentages instead of raw
# counts. Each match is converted to percentages first, and every window
# runs on those values:
# - points_pct: points won / 3 points possible
# - goals_pct, shots_pct, shots_on_target_pct, corners_pct, fouls_pct,
#   yellow_cards_pct, red_cards_pct: the team's share of the match total,
#   team / (team + opponent); 50 when the total is zero (equal
#   contribution of the two teams, see ZERO_TOTAL_PERCENTAGE)
# goals_pct replaces goals scored and conceded (exact complements), and
# the indiscipline index has no window.
#
# Attributes, for the 8 statistics (5 performance, 3 disciplinary):
# - general windows (team's previous N matches, home and away mixed) and
#   venue windows (the home side's previous matches as home team,
#   home_<statistic>_ashome_..., and the away side's previous matches as
#   away team, away_<statistic>_asaway_...): performance 3 to 7,
#   disciplinary 1 to 15, the same sizes for both
# - average and standard deviation of every window; the standard
#   deviation only from size 2 (undefined for a single match)
# - season percentages (<statistic>_season): ratio of the sums accumulated
#   over the team's earlier matches of the season (not the average of the
#   match percentages), NaN before the first one; and the number of those
#   matches (season_matches)
#
# A script of its own, not a change to build_feature_selection_base.py, on
# purpose: the feature selection base and the rankings and correlations
# already computed on it stay reproducible, and the enriched base gets its
# own output files. Uses the same Step 4, 5 and 6 functions as the factor
# pipeline.
#
# Input:
# data/processed/clean_base.csv (Step 3 output)
#
# Output:
# data/processed/enriched_feature_selection_base.csv
# results/tables/enriched_feature_selection_column_categorization.json
#   (with a 'window_sizes' key listing the sizes used, and the window
#   columns sorted by size as a number)
#
# Run from the project root:
#   python scripts/build_enriched_feature_selection_base.py
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py and prepare/ are found also when
# this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    CLEAN_BASE_FILE,
    ENRICHED_FEATURE_SELECTION_BASE_FILE,
    ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT
)
from prepare.derived_attributes import calculate_derived_attributes
from prepare.rolling_windows import (
    IDENTIFICATION_COLUMNS,
    WINDOW_SUFFIX_PATTERN,
    build_column_categorization,
    calculate_rolling_windows,
    select_final_columns
)

logger = logging.getLogger(__name__)


# SETTINGS
PERFORMANCE_WINDOW_SIZES = [3, 4, 5, 6, 7]
DISCIPLINARY_WINDOW_SIZES = list(range(1, 16))

# Same sizes as the general windows
VENUE_WINDOW_SIZES = {
    'performance': PERFORMANCE_WINDOW_SIZES,
    'disciplinary': DISCIPLINARY_WINDOW_SIZES
}

# Categorization groups of the model input columns
INPUT_GROUPS = [
    'performance_style_windows',
    'disciplinary_windows',
    'performance_season_totals',
    'disciplinary_season_totals',
    'season_matches'
]


def column_block(column):
    """
    Returns the block of a model input column: perspective and metric of a
    window (e.g. 'ashome std'), or 'season' / 'season_matches'.
    """

    suffix = WINDOW_SUFFIX_PATTERN.search(column)

    if suffix is None:
        if column.endswith('_season'):
            return 'season'
        return 'season_matches'

    perspective = 'general'

    for venue in ('ashome', 'asaway'):
        if f'_{venue}_' in column:
            perspective = venue

    return f'{perspective} {suffix.group(1)}'


def report_columns(base):
    """Logs the column count per block and the rows with no NaN in any
    model input column."""

    categorization = build_column_categorization(base)

    input_columns = [
        column
        for group in INPUT_GROUPS
        for column in categorization.get(group, [])
    ]

    logger.info(
        f'Final shape: {base.shape[0]} rows x {base.shape[1]} columns '
        f'({len(IDENTIFICATION_COLUMNS)} identification + '
        f'{len(input_columns)} model input)'
    )

    for group in INPUT_GROUPS:

        columns = categorization.get(group, [])
        blocks = pd.Series([column_block(column) for column in columns])

        logger.info(
            f'{group}: {len(columns)} columns ('
            + ', '.join(
                f'{block} {count}'
                for block, count in blocks.value_counts(sort=False).items()
            )
            + ')'
        )

    complete_rows = len(base.dropna(subset=input_columns))

    logger.info(
        'Rows with no NaN in any model input column: '
        f'{complete_rows} of {len(base)} '
        f'(removed by a joint removal: {len(base) - complete_rows})'
    )


# MAIN FUNCTION
def build_enriched_feature_selection_base():
    """Builds, saves and returns the enriched feature selection base."""

    logger.info('ENRICHED FEATURE SELECTION BASE')

    if not CLEAN_BASE_FILE.exists():
        raise FileNotFoundError(
            f'Input file not found: {CLEAN_BASE_FILE}. '
            "Run 'python main.py availability' first."
        )

    clean_base = pd.read_csv(CLEAN_BASE_FILE, encoding='utf-8-sig')

    # The CSV stores dates as text
    clean_base['date'] = pd.to_datetime(clean_base['date'], errors='coerce')

    base_with_attributes = calculate_derived_attributes(clean_base)

    optional_attributes = {
        'include_std': True,
        'venue_sizes': VENUE_WINDOW_SIZES,
        'include_season': True,
        'percentages': True
    }

    attributes_base = calculate_rolling_windows(
        base_with_attributes,
        performance_sizes=PERFORMANCE_WINDOW_SIZES,
        disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
        categorization_file=ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
        save_window_sizes=True,
        numeric_order=True,
        **optional_attributes
    )

    final_base = select_final_columns(
        attributes_base,
        performance_sizes=PERFORMANCE_WINDOW_SIZES,
        disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
        output_file=ENRICHED_FEATURE_SELECTION_BASE_FILE,
        **optional_attributes
    )

    report_columns(final_base)

    return final_base


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    build_enriched_feature_selection_base()
