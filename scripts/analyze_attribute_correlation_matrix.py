# ATTRIBUTE CORRELATION MATRIX
#
# Full Pearson correlation matrix of the enriched feature selection base
# attributes, with no grouping by statistic or window size (unlike
# scripts/analyze_window_correlation.py, which compares windows of the
# same statistic, or different statistics of the same size):
# - disciplinary: the 3 disciplinary statistics (windows of every
#   perspective and metric, plus the season percentages), 354 columns
# - performance: the 5 performance statistics (same composition), 210
#   columns
# - all: every model input attribute (disciplinary + performance +
#   season_matches), 566 columns
#
# Steps:
# 1. Drops the rows with NaN in any model input column, once (same joint
#    removal for the three matrices).
# 2. Orders the columns by statistic, perspective, metric, side and size,
#    and computes each matrix.
# 3. Lists every pair (upper triangle) and keeps the pairs with
#    |r| >= HIGH_CORRELATION (sign kept); a second list leaves out the
#    pairs of the same statistic and same side.
# 4. Summarizes the pairs per pair of statistics, and per pair of blocks
#    (statistic + perspective + metric): mean |r|, max |r| and share of
#    pairs with |r| >= HIGH_CORRELATION.
# 5. Draws a heatmap of each ordered matrix, with lines between the
#    statistics.
#
# Attribute description:
# - windows: <side>_<statistic>[_ashome|_asaway]_<avg|std>_last<N>
#   (perspective general, ashome or asaway; metric avg or std)
# - season percentages: <side>_<statistic>_season (perspective season,
#   metric pct, no size)
# - <side>_season_matches: statistic season_matches (perspective season,
#   metric count, no size)
#
# Input:
# data/processed/enriched_feature_selection_base.csv
# results/tables/enriched_feature_selection_column_categorization.json
#
# Output (for each scope: disciplinary, performance and all):
# results/tables/attribute_correlation_matrix_<scope>.csv
# results/tables/attribute_correlation_high_pairs_<scope>.csv
# results/tables/attribute_correlation_cross_statistic_<scope>.csv
# results/tables/attribute_correlation_by_statistic_<scope>.csv
# results/tables/attribute_correlation_by_block_<scope>.csv
# results/figures/attribute_correlation_heatmap_<scope>.png
#
# Run from the project root:
#   python scripts/analyze_attribute_correlation_matrix.py
import json
import logging
import re
import sys
import time
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from pathlib import Path

# Project root on sys.path, so names.py and prepare/ are found also when
# this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    ATTRIBUTE_CORRELATION_BY_BLOCK_ALL_FILE,
    ATTRIBUTE_CORRELATION_BY_BLOCK_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_BY_BLOCK_PERFORMANCE_FILE,
    ATTRIBUTE_CORRELATION_BY_STATISTIC_ALL_FILE,
    ATTRIBUTE_CORRELATION_BY_STATISTIC_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_BY_STATISTIC_PERFORMANCE_FILE,
    ATTRIBUTE_CORRELATION_CROSS_STATISTIC_ALL_FILE,
    ATTRIBUTE_CORRELATION_CROSS_STATISTIC_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_CROSS_STATISTIC_PERFORMANCE_FILE,
    ATTRIBUTE_CORRELATION_HEATMAP_ALL_FILE,
    ATTRIBUTE_CORRELATION_HEATMAP_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_HEATMAP_PERFORMANCE_FILE,
    ATTRIBUTE_CORRELATION_HIGH_PAIRS_ALL_FILE,
    ATTRIBUTE_CORRELATION_HIGH_PAIRS_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_HIGH_PAIRS_PERFORMANCE_FILE,
    ATTRIBUTE_CORRELATION_MATRIX_ALL_FILE,
    ATTRIBUTE_CORRELATION_MATRIX_DISCIPLINARY_FILE,
    ATTRIBUTE_CORRELATION_MATRIX_PERFORMANCE_FILE,
    ENRICHED_FEATURE_SELECTION_BASE_FILE,
    ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT
)
from prepare.rolling_windows import (
    DISCIPLINARY_PERCENTAGES,
    PERFORMANCE_PERCENTAGES,
    SEASON_MATCHES_COLUMN
)

logger = logging.getLogger(__name__)


# SETTINGS
HIGH_CORRELATION = 0.8

# Scope -> categorization keys of its columns and output files
SCOPES = {
    'disciplinary': {
        'keys': ['disciplinary_windows', 'disciplinary_season_totals'],
        'matrix': ATTRIBUTE_CORRELATION_MATRIX_DISCIPLINARY_FILE,
        'high_pairs': ATTRIBUTE_CORRELATION_HIGH_PAIRS_DISCIPLINARY_FILE,
        'cross_statistic':
            ATTRIBUTE_CORRELATION_CROSS_STATISTIC_DISCIPLINARY_FILE,
        'by_statistic': ATTRIBUTE_CORRELATION_BY_STATISTIC_DISCIPLINARY_FILE,
        'by_block': ATTRIBUTE_CORRELATION_BY_BLOCK_DISCIPLINARY_FILE,
        'heatmap': ATTRIBUTE_CORRELATION_HEATMAP_DISCIPLINARY_FILE
    },
    'performance': {
        'keys': ['performance_style_windows', 'performance_season_totals'],
        'matrix': ATTRIBUTE_CORRELATION_MATRIX_PERFORMANCE_FILE,
        'high_pairs': ATTRIBUTE_CORRELATION_HIGH_PAIRS_PERFORMANCE_FILE,
        'cross_statistic':
            ATTRIBUTE_CORRELATION_CROSS_STATISTIC_PERFORMANCE_FILE,
        'by_statistic': ATTRIBUTE_CORRELATION_BY_STATISTIC_PERFORMANCE_FILE,
        'by_block': ATTRIBUTE_CORRELATION_BY_BLOCK_PERFORMANCE_FILE,
        'heatmap': ATTRIBUTE_CORRELATION_HEATMAP_PERFORMANCE_FILE
    },
    'all': {
        'keys': [
            'disciplinary_windows',
            'disciplinary_season_totals',
            'performance_style_windows',
            'performance_season_totals',
            'season_matches'
        ],
        'matrix': ATTRIBUTE_CORRELATION_MATRIX_ALL_FILE,
        'high_pairs': ATTRIBUTE_CORRELATION_HIGH_PAIRS_ALL_FILE,
        'cross_statistic': ATTRIBUTE_CORRELATION_CROSS_STATISTIC_ALL_FILE,
        'by_statistic': ATTRIBUTE_CORRELATION_BY_STATISTIC_ALL_FILE,
        'by_block': ATTRIBUTE_CORRELATION_BY_BLOCK_ALL_FILE,
        'heatmap': ATTRIBUTE_CORRELATION_HEATMAP_ALL_FILE
    }
}

# Column order: statistic, perspective, metric, side, size
STATISTIC_ORDER = (
    DISCIPLINARY_PERCENTAGES
    + PERFORMANCE_PERCENTAGES
    + [SEASON_MATCHES_COLUMN]
)
PERSPECTIVE_ORDER = ['general', 'ashome', 'asaway', 'season']
METRIC_ORDER = ['avg', 'std', 'pct', 'count']
SIDE_ORDER = ['home', 'away']

WINDOW_PATTERN = re.compile(
    r'^(home|away)_(.+?)_(?:(ashome|asaway)_)?(avg|std)_last(\d+)$'
)
SEASON_PERCENTAGE_PATTERN = re.compile(r'^(home|away)_(.+_pct)_season$')
SEASON_MATCHES_PATTERN = re.compile(
    rf'^(home|away)_{SEASON_MATCHES_COLUMN}$'
)

DESCRIPTION_COLUMNS = ['statistic', 'perspective', 'metric', 'side', 'size']


def describe_column(column):
    """Returns the statistic, perspective, metric, side and size of an
    attribute (size 0 for the season attributes)."""

    window = WINDOW_PATTERN.match(column)

    if window:
        side, statistic, perspective, metric, size = window.groups()
        return {
            'statistic': statistic,
            'perspective': perspective or 'general',
            'metric': metric,
            'side': side,
            'size': int(size)
        }

    season_percentage = SEASON_PERCENTAGE_PATTERN.match(column)

    if season_percentage:
        side, statistic = season_percentage.groups()
        return {
            'statistic': statistic,
            'perspective': 'season',
            'metric': 'pct',
            'side': side,
            'size': 0
        }

    season_matches = SEASON_MATCHES_PATTERN.match(column)

    if season_matches:
        return {
            'statistic': SEASON_MATCHES_COLUMN,
            'perspective': 'season',
            'metric': 'count',
            'side': season_matches.group(1),
            'size': 0
        }

    raise ValueError(f'Unknown attribute name: {column}')


def describe_columns(columns):
    """
    Returns a table describing the columns, sorted by statistic,
    perspective, metric, side and size.
    """

    description = pd.DataFrame(
        [describe_column(column) for column in columns],
        index=pd.Index(columns, name='feature')
    )

    orders = {
        'statistic': STATISTIC_ORDER,
        'perspective': PERSPECTIVE_ORDER,
        'metric': METRIC_ORDER,
        'side': SIDE_ORDER
    }

    sort_keys = description.assign(**{
        name: description[name].map(order.index)
        for name, order in orders.items()
    })

    return description.loc[
        sort_keys.sort_values(DESCRIPTION_COLUMNS).index
    ]


def load_data():
    """
    Loads the enriched base and its categorization and returns the model
    input columns of the rows with no NaN in any of them, plus the
    categorization.
    """

    with open(
        ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE, encoding='utf-8'
    ) as file:
        categorization = json.load(file)

    input_columns = [
        column for key in SCOPES['all']['keys']
        for column in categorization[key]
    ]

    base = pd.read_csv(
        ENRICHED_FEATURE_SELECTION_BASE_FILE,
        encoding='utf-8-sig',
        usecols=input_columns
    )

    rows_before = len(base)
    base = base.dropna().reset_index(drop=True)

    logger.info(
        f'Removal of rows with incomplete history - before: {rows_before} | '
        f'removed: {rows_before - len(base)} | after: {len(base)}'
    )

    return base, categorization


def correlation_matrix(data, description):
    """Returns the Pearson correlation matrix of the described columns,
    in their order."""

    columns = list(description.index)
    matrix = np.corrcoef(data[columns].to_numpy(dtype=float), rowvar=False)

    undefined = int(np.isnan(matrix).sum())

    if undefined:
        logger.warning(
            f'{undefined} undefined correlation(s) (constant column)'
        )

    return pd.DataFrame(matrix, index=columns, columns=columns)


def matrix_pairs(matrix, description):
    """Returns every pair of the upper triangle, described, with its
    correlation."""

    rows, columns = np.triu_indices(len(matrix), k=1)

    pairs = {}

    for suffix, index in (('a', rows), ('b', columns)):

        side_description = description.iloc[index].reset_index()

        for name in ['feature'] + DESCRIPTION_COLUMNS:
            pairs[f'{name}_{suffix}'] = side_description[name].to_numpy()

    pairs = pd.DataFrame(pairs)
    pairs['correlation'] = matrix.to_numpy()[rows, columns]

    return pairs


def high_pairs(pairs):
    """Returns the pairs with |r| >= HIGH_CORRELATION, highest |r|
    first."""

    return (
        pairs[pairs['correlation'].abs() >= HIGH_CORRELATION]
        .sort_values(
            'correlation', key=lambda series: series.abs(), ascending=False
        )
        .reset_index(drop=True)
    )


def summarize_pairs(pairs, key_columns):
    """
    Summarizes the pairs per unordered pair of keys (e.g. statistic, or
    statistic + perspective + metric): number of pairs, mean |r|, max |r|
    and share of pairs with |r| >= HIGH_CORRELATION.
    """

    def block_names(suffix):
        names = pairs[f'{key_columns[0]}_{suffix}'].astype(str)
        for name in key_columns[1:]:
            names = names + ' ' + pairs[f'{name}_{suffix}'].astype(str)
        return names

    block_a = block_names('a')
    block_b = block_names('b')

    # Unordered pair: the block that comes first in the column order
    # becomes block_a
    order = {
        block: position
        for position, block in enumerate(
            pd.concat([block_a, block_b]).drop_duplicates()
        )
    }
    swap = block_a.map(order) > block_b.map(order)

    absolute = pairs['correlation'].abs()

    summary = (
        pd.DataFrame({
            'block_a': block_a.where(~swap, block_b),
            'block_b': block_b.where(~swap, block_a),
            'abs_correlation': absolute,
            'high': absolute >= HIGH_CORRELATION
        })
        .groupby(['block_a', 'block_b'], sort=False)
        .agg(
            n_pairs=('abs_correlation', 'size'),
            mean_abs_r=('abs_correlation', 'mean'),
            max_abs_r=('abs_correlation', 'max'),
            share_high=('high', 'mean')
        )
        .reset_index()
    )

    summary = summary.rename(columns={
        'share_high': f'share_abs_r_ge_{HIGH_CORRELATION}'
    })

    return summary


def save_heatmap(scope, matrix, description, rows, file):
    """
    Draws the ordered correlation matrix (red positive, blue negative),
    with lines between the statistics and their names on the axes, and
    saves it as PNG.
    """

    statistics = description['statistic'].to_numpy()
    starts = [0] + [
        position
        for position in range(1, len(statistics))
        if statistics[position] != statistics[position - 1]
    ]
    ends = starts[1:] + [len(statistics)]
    centers = [(start + end - 1) / 2 for start, end in zip(starts, ends)]
    names = [statistics[start] for start in starts]

    figure = Figure(figsize=(12, 10.5))
    axes = figure.subplots()

    image = axes.imshow(
        matrix.to_numpy(),
        cmap='RdBu_r',
        vmin=-1,
        vmax=1,
        interpolation='nearest'
    )

    for boundary in starts[1:]:
        axes.axhline(boundary - 0.5, color='black', linewidth=0.6)
        axes.axvline(boundary - 0.5, color='black', linewidth=0.6)

    axes.set_xticks(centers, names, rotation=90, fontsize=8)
    axes.set_yticks(centers, names, fontsize=8)
    axes.set_title(
        f'Pearson correlation - {scope} attributes '
        f'({len(matrix)} columns, {rows} rows)\n'
        'ordered by statistic, perspective, metric, side and size'
    )

    figure.colorbar(image, ax=axes, fraction=0.04, label='r')
    figure.tight_layout()

    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150)


def print_statistic_summary(scope, by_statistic):
    """Prints the per statistic summary as square tables."""

    statistics = list(dict.fromkeys(
        list(by_statistic['block_a']) + list(by_statistic['block_b'])
    ))

    value_columns = [
        'mean_abs_r', 'max_abs_r', f'share_abs_r_ge_{HIGH_CORRELATION}'
    ]

    for value in value_columns:

        table = by_statistic.pivot(
            index='block_a', columns='block_b', values=value
        )
        table = table.combine_first(table.T).loc[statistics, statistics]

        print('\n' + '=' * 79)
        print(f'{scope.upper()} - {value} per pair of statistics')
        print('=' * 79)
        print(table.to_string(float_format='{:.3f}'.format))


def analyze_scope(scope, data, categorization):
    """Builds, saves and prints the outputs of one scope."""

    settings = SCOPES[scope]

    columns = [
        column for key in settings['keys'] for column in categorization[key]
    ]
    description = describe_columns(columns)

    matrix = correlation_matrix(data, description)
    pairs = matrix_pairs(matrix, description)

    high = high_pairs(pairs)
    cross = high[
        (high['statistic_a'] != high['statistic_b'])
        | (high['side_a'] != high['side_b'])
    ].reset_index(drop=True)

    by_statistic = summarize_pairs(pairs, ['statistic'])
    by_block = summarize_pairs(pairs, ['statistic', 'perspective', 'metric'])

    logger.info(
        f'{scope}: {len(columns)} columns, {len(pairs)} pairs | '
        f'|r| >= {HIGH_CORRELATION}: {len(high)} pairs, '
        f'{len(cross)} without same statistic and side'
    )

    outputs = [
        (matrix, settings['matrix'], True),
        (high, settings['high_pairs'], False),
        (cross, settings['cross_statistic'], False),
        (by_statistic, settings['by_statistic'], False),
        (by_block, settings['by_block'], False)
    ]

    for table, file, with_index in outputs:
        table.to_csv(
            file,
            index=with_index,
            encoding='utf-8-sig',
            float_format='%.6f'
        )
        logger.info(
            f'{scope}: {table.shape[0]} rows x {table.shape[1]} columns '
            f'saved to: {file}'
        )

    save_heatmap(
        scope, matrix, description, len(data), settings['heatmap']
    )
    logger.info(f"{scope}: heatmap saved to: {settings['heatmap']}")

    print_statistic_summary(scope, by_statistic)

    return matrix, high, cross, by_statistic, by_block


# MAIN FUNCTION
def analyze_attribute_correlation_matrix():
    """Builds, saves and prints the outputs of every scope."""

    logger.info('ATTRIBUTE CORRELATION MATRIX')

    start = time.time()

    data, categorization = load_data()

    results = {
        scope: analyze_scope(scope, data, categorization)
        for scope in SCOPES
    }

    logger.info(f'Total time: {time.time() - start:.1f} s')

    return results


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    analyze_attribute_correlation_matrix()
