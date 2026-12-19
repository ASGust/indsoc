# WINDOW CORRELATION ANALYSIS
#
# Measures how similar the rolling window attributes of the feature
# selection base are to each other, to explain why a single window gets
# little permutation importance on its own (neighbor windows carry
# almost the same information and dilute each other).
#
# Steps:
# 1. Drops the rows with NaN in any of the 364 window columns, once
#    (same joint removal as scripts/rank_attributes.py).
# 2. For each statistic (6 performance, 4 disciplinary), side (home,
#    away), perspective (general, ashome, asaway) and metric (avg, std),
#    takes its window columns ordered by size and computes the Pearson
#    correlation of every pair of windows. The feature selection base has
#    only general averages; the enriched base has all of them. Season
#    totals have no window size and are left out.
# 3. Summarizes the pairs by gap (|size_a - size_b|) and keeps the pairs
#    with correlation >= HIGH_CORRELATION.
# 4. Extra (informative only): correlation between different statistics
#    with the same window size, side, perspective and metric, keeping the
#    pairs with correlation >= CROSS_CORRELATION.
#
# Input:
# data/processed/feature_selection_base.csv
# results/tables/feature_selection_column_categorization.json
#
# Output:
# results/tables/window_correlation_by_gap.csv
#   (group, statistic, side, perspective, metric, gap, correlation_mean,
#    n_pairs)
# results/tables/window_correlation_high_pairs.csv
#   (group, statistic, side, perspective, metric, window_a, window_b, gap,
#    correlation)
# results/tables/window_correlation_cross_statistic.csv
#   (side, perspective, metric, window_size, feature_a, feature_b,
#    correlation)
#
# Run from the project root:
#   python scripts/analyze_window_correlation.py
import json
import logging
import re
import sys
from itertools import combinations
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file
# runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    FEATURE_SELECTION_BASE_FILE,
    FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT,
    WINDOW_CORRELATION_BY_GAP_FILE,
    WINDOW_CORRELATION_CROSS_STATISTIC_FILE,
    WINDOW_CORRELATION_HIGH_PAIRS_FILE
)

logger = logging.getLogger(__name__)


# SETTINGS
HIGH_CORRELATION = 0.95
CROSS_CORRELATION = 0.8
SUMMARY_THRESHOLD = 0.9
SIDES = ['home', 'away']

# Group -> categorization key
GROUPS = {
    'performance': 'performance_style_windows',
    'disciplinary': 'disciplinary_windows'
}

# side_statistic[_perspective]_metric_lastN (e.g. home_fouls_avg_last5,
# away_shots_asaway_std_last3); the statistic is matched lazily, so the
# optional perspective is not taken as part of it
WINDOW_PATTERN = re.compile(
    r'^(home|away)_(.+?)_(?:(ashome|asaway)_)?(avg|std)_last(\d+)$'
)

# Pairs are computed within each of these groups of columns
BLOCK_KEYS = ['group', 'statistic', 'side', 'perspective', 'metric']


def load_data():
    """
    Loads the base and the categorization and returns the window columns
    of the rows with no NaN in any window, plus a table describing each
    window column (group, side, statistic, perspective, metric, size).
    """

    base = pd.read_csv(FEATURE_SELECTION_BASE_FILE, encoding='utf-8-sig')

    with open(FEATURE_SELECTION_CATEGORIZATION_FILE, encoding='utf-8') as file:
        categorization = json.load(file)

    records = []

    for group, key in GROUPS.items():
        for feature in categorization[key]:
            side, statistic, perspective, metric, size = (
                WINDOW_PATTERN.match(feature).groups()
            )
            records.append({
                'feature': feature,
                'group': group,
                'side': side,
                'statistic': statistic,
                'perspective': perspective or 'general',
                'metric': metric,
                'size': int(size)
            })

    columns = pd.DataFrame(records)

    rows_before = len(base)
    windows = base[columns['feature']].dropna().reset_index(drop=True)

    logger.info(
        f'Removal of rows with incomplete history - before: {rows_before} | '
        f'removed: {rows_before - len(windows)} | after: {len(windows)}'
    )
    logger.info(
        f'Window columns: {len(columns)} ('
        + ', '.join(
            f'{group} {count}'
            for group, count in columns['group'].value_counts(sort=False)
            .items()
        )
        + ')'
    )

    return windows, columns


def window_pairs(windows, columns):
    """
    Returns every pair of windows of the same statistic, side,
    perspective and metric, with its gap and Pearson correlation.
    """

    pairs = []

    for keys, block in columns.groupby(BLOCK_KEYS, sort=False):

        group, statistic, side, perspective, metric = keys
        block = block.sort_values('size')
        correlation = windows[block['feature']].corr(method='pearson')
        sizes = dict(zip(block['feature'], block['size']))

        for feature_a, feature_b in combinations(block['feature'], 2):
            pairs.append({
                'group': group,
                'statistic': statistic,
                'side': side,
                'perspective': perspective,
                'metric': metric,
                'window_a': feature_a,
                'window_b': feature_b,
                'gap': abs(sizes[feature_a] - sizes[feature_b]),
                'correlation': correlation.loc[feature_a, feature_b]
            })

        logger.info(
            f'{group} {side}_{statistic} {perspective} {metric}: '
            f'{len(block)} windows '
            f"(sizes {block['size'].min()} to {block['size'].max()})"
        )

    return pd.DataFrame(pairs)


def correlation_by_gap(pairs):
    """Returns the mean correlation and number of pairs per gap."""

    return (
        pairs.groupby(BLOCK_KEYS + ['gap'], sort=False)
        .agg(
            correlation_mean=('correlation', 'mean'),
            n_pairs=('correlation', 'size')
        )
        .reset_index()
    )


def high_pairs(pairs):
    """Returns the pairs with correlation >= HIGH_CORRELATION, highest
    first."""

    return (
        pairs[pairs['correlation'] >= HIGH_CORRELATION]
        .sort_values('correlation', ascending=False)
        .reset_index(drop=True)
    )


def cross_statistic_pairs(windows, columns):
    """
    Returns the pairs of different statistics with the same window size,
    side, perspective and metric whose correlation is >=
    CROSS_CORRELATION, highest first.
    """

    pairs = []

    for (side, perspective, metric, size), block in columns.groupby(
        ['side', 'perspective', 'metric', 'size']
    ):

        if len(block) < 2:
            continue

        correlation = windows[block['feature']].corr(method='pearson')

        for feature_a, feature_b in combinations(block['feature'], 2):
            pairs.append({
                'side': side,
                'perspective': perspective,
                'metric': metric,
                'window_size': size,
                'feature_a': feature_a,
                'feature_b': feature_b,
                'correlation': correlation.loc[feature_a, feature_b]
            })

    pairs = pd.DataFrame(pairs)

    logger.info(
        f'Cross statistic pairs: {len(pairs)} computed, '
        f"{(pairs['correlation'] >= CROSS_CORRELATION).sum()} with "
        f'correlation >= {CROSS_CORRELATION}'
    )

    return (
        pairs[pairs['correlation'] >= CROSS_CORRELATION]
        .sort_values('correlation', ascending=False)
        .reset_index(drop=True)
    )


def summarize(by_gap):
    """
    Returns, per statistic, side, perspective and metric, the mean
    correlation of neighbor windows (gap 1) and the first gap whose mean
    correlation is below SUMMARY_THRESHOLD (None if it never falls below
    it).
    """

    rows = []

    for keys, block in by_gap.groupby(BLOCK_KEYS, sort=False):

        below = block.loc[
            block['correlation_mean'] < SUMMARY_THRESHOLD, 'gap'
        ]

        rows.append({
            **dict(zip(BLOCK_KEYS, keys)),
            'max_gap': block['gap'].max(),
            'correlation_gap1': block.loc[
                block['gap'] == 1, 'correlation_mean'
            ].iloc[0],
            'correlation_max_gap': block['correlation_mean'].iloc[-1],
            f'first_gap_below_{SUMMARY_THRESHOLD}': (
                int(below.min()) if len(below) else None
            )
        })

    return pd.DataFrame(rows)


# MAIN FUNCTION
def analyze_window_correlation():
    """Builds, saves and prints the window correlation tables."""

    logger.info('WINDOW CORRELATION ANALYSIS')

    windows, columns = load_data()

    pairs = window_pairs(windows, columns)
    logger.info(f'Window pairs: {len(pairs)}')

    by_gap = correlation_by_gap(pairs)
    high = high_pairs(pairs)
    cross = cross_statistic_pairs(windows, columns)

    outputs = [
        (by_gap, WINDOW_CORRELATION_BY_GAP_FILE),
        (high, WINDOW_CORRELATION_HIGH_PAIRS_FILE),
        (cross, WINDOW_CORRELATION_CROSS_STATISTIC_FILE)
    ]

    for table, file in outputs:
        table.to_csv(file, index=False, encoding='utf-8-sig')
        logger.info(f'{len(table)} rows saved to: {file}')

    summary = summarize(by_gap)

    print('\n' + '=' * 79)
    print('NEIGHBOR WINDOWS (gap 1) AND FIRST GAP WITH MEAN CORRELATION '
          f'BELOW {SUMMARY_THRESHOLD}')
    print('=' * 79)
    print(summary.to_string(index=False, float_format='{:.3f}'.format))

    print('\n' + '=' * 79)
    print(f'PAIRS WITH CORRELATION >= {HIGH_CORRELATION} PER STATISTIC '
          'AND SIDE')
    print('=' * 79)
    print(
        pairs.assign(high=pairs['correlation'] >= HIGH_CORRELATION)
        .groupby(BLOCK_KEYS, sort=False)
        .agg(n_pairs=('high', 'size'), n_high=('high', 'sum'))
        .reset_index()
        .to_string(index=False)
    )

    print('\n' + '=' * 79)
    print(f'CROSS STATISTIC PAIRS WITH CORRELATION >= {CROSS_CORRELATION}')
    print('=' * 79)
    print(cross.to_string(index=False, float_format='{:.3f}'.format))

    return by_gap, high, cross


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    analyze_window_correlation()
