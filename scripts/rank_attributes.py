# ATTRIBUTE RANKING
#
# Ranks the performance and the disciplinary window attributes of the
# feature selection base by permutation importance on held-out rows,
# each group on its own, with pure noise columns as a relevance cutoff.
#
# Steps:
# 1. Drops the rows with NaN in any of the ranked columns (364 windows in
#    the feature selection base), once (same joint removal as the factor
#    pipeline).
# 2. X = ranked columns + league and weekday one-hot + N_NOISE columns of
#    pure Gaussian noise; y = result, with the TARGET_ENCODING of
#    experiments/data_preparation.py.
# 3. For each of 5 stratified folds, fits a RandomForestClassifier on the
#    training rows and measures, on the validation rows only, the drop in
#    f1_macro when:
#    a) one column is permuted at a time (sklearn permutation_importance)
#    b) all the columns of one statistic are permuted together (block)
#    Each permutation is repeated N_REPEATS times and averaged.
# 4. Averages each importance over the 5 folds and ranks each group from
#    most to least important.
#
# Noise cutoff:
# - per attribute: the largest mean importance among the noise columns;
#   an attribute is relevant only if its mean importance is above it
# - per statistic: the mean importance of the block with all the noise
#   columns permuted together
#
# Block of a statistic: all its ranked columns of BOTH sides (home and
# away) permuted together, with the same row permutation for every
# column. The permutation breaks the link with the result but keeps the
# relation between the columns and between the sides. Blocks of the same
# group have the same size; across groups they do not. Block sizes:
# - feature selection base (general averages only): fouls =
#   home/away_fouls_avg_last1..38, 76 columns; shots =
#   home/away_shots_avg_last3..7, 10 columns
# - enriched base (match percentages: general and venue averages and
#   standard deviations, plus the season percentages): 118 columns per
#   disciplinary statistic, 42 per performance statistic, and 2 in
#   season_context
#
# Ranked columns: the windows of every metric and perspective (_avg_last,
# _std_last; general, ashome, asaway) and, if the base has them, the
# season percentages (_season), all in the block of their statistic
# (home_fouls_pct_season in the block fouls_pct), and
# home/away_season_matches, ranked in a group and a block of their own
# (season_context). A group with no column in the base is skipped.
#
# The context columns (league and weekday) enter the model but not the
# ranking.
#
# Bases (--base, default feature_selection):
# - feature_selection: data/processed/feature_selection_base.csv and
#   results/tables/feature_selection_column_categorization.json; outputs
#   below
# - enriched: data/processed/enriched_feature_selection_base.csv and
#   results/tables/enriched_feature_selection_column_categorization.json;
#   same outputs with the _enriched suffix (attribute_ranking_enriched.csv,
#   attribute_ranking_by_statistic_enriched.csv), so the feature
#   selection results are not overwritten
#
# Grouping (--group-by, default statistic):
# - statistic: everything described above
# - window_size (enriched base only): one block per window size, with all
#   the statistics of that size together (averages and standard
#   deviations; general, ashome and asaway; both sides), in three
#   variants: all the windowed columns, disciplinary only and performance
#   only. Performance has sizes 3 to 7 and disciplinary 1 to 15, so in
#   the variant all the sizes 8 to 15 have disciplinary columns only.
#   Rows, X, folds, model and permutation are the same as in statistic:
#   the variants change only the columns that are permuted, not the
#   columns the model sees. The season percentages and season_matches
#   have no window size: they stay in X but are in no block. No ranking
#   per attribute is computed.
#
# Output:
# results/tables/attribute_ranking.csv
#   (group, feature, importance_mean, importance_std, rank,
#    above_noise_cutoff)
# results/tables/attribute_ranking_by_statistic.csv
#   (group, statistic, n_columns, importance_mean, importance_std, rank,
#    above_noise_cutoff)
# with --group-by window_size, only
# results/tables/attribute_ranking_by_window_size_{all,disciplinary,
# performance}_enriched.csv
#   (window_size, n_columns, importance_mean, importance_std, rank,
#    above_noise_cutoff), sorted by window size
#
# Run from the project root:
#   python scripts/rank_attributes.py
#   python scripts/rank_attributes.py --base enriched
#   python scripts/rank_attributes.py --base enriched --group-by window_size
import argparse
import json
import logging
import re
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedKFold

# Project root on sys.path, so names.py and experiments/ are found also
# when this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.data_preparation import (
    CONTEXT_COLUMNS,
    encode_context_features,
    encode_target
)
from names import (
    ATTRIBUTE_RANKING_BY_STATISTIC_ENRICHED_FILE,
    ATTRIBUTE_RANKING_BY_STATISTIC_FILE,
    ATTRIBUTE_RANKING_BY_WINDOW_SIZE_ALL_ENRICHED_FILE,
    ATTRIBUTE_RANKING_BY_WINDOW_SIZE_DISCIPLINARY_ENRICHED_FILE,
    ATTRIBUTE_RANKING_BY_WINDOW_SIZE_PERFORMANCE_ENRICHED_FILE,
    ATTRIBUTE_RANKING_ENRICHED_FILE,
    ATTRIBUTE_RANKING_FILE,
    ENRICHED_FEATURE_SELECTION_BASE_FILE,
    ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
    FEATURE_SELECTION_BASE_FILE,
    FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT
)

logger = logging.getLogger(__name__)


# SETTINGS
RANDOM_STATE = 42
N_FOLDS = 5
N_ESTIMATORS = 300
N_NOISE = 5
N_REPEATS = 5
SCORING = 'f1_macro'
TOP_N = 15

# Ranking group -> categorization keys (the season totals keys, which
# hold the season percentages, and season_matches exist only in the
# enriched base)
GROUPS = {
    'performance': ['performance_style_windows', 'performance_season_totals'],
    'disciplinary': ['disciplinary_windows', 'disciplinary_season_totals'],
    'season_context': ['season_matches']
}

# Group whose columns form one block of their own, not one per statistic
SEASON_CONTEXT_GROUP = 'season_context'

NOISE_BLOCK = 'noise'

# Window size variant (--group-by window_size) -> ranking groups whose
# windowed columns form the blocks
WINDOW_SIZE_VARIANTS = {
    'all': ['performance', 'disciplinary'],
    'disciplinary': ['disciplinary'],
    'performance': ['performance']
}

# Base name (--base) -> input and output files
BASES = {
    'feature_selection': {
        'base': FEATURE_SELECTION_BASE_FILE,
        'categorization': FEATURE_SELECTION_CATEGORIZATION_FILE,
        'ranking': ATTRIBUTE_RANKING_FILE,
        'ranking_by_statistic': ATTRIBUTE_RANKING_BY_STATISTIC_FILE
    },
    'enriched': {
        'base': ENRICHED_FEATURE_SELECTION_BASE_FILE,
        'categorization': ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
        'ranking': ATTRIBUTE_RANKING_ENRICHED_FILE,
        'ranking_by_statistic': ATTRIBUTE_RANKING_BY_STATISTIC_ENRICHED_FILE,
        'ranking_by_window_size': {
            'all': ATTRIBUTE_RANKING_BY_WINDOW_SIZE_ALL_ENRICHED_FILE,
            'disciplinary':
                ATTRIBUTE_RANKING_BY_WINDOW_SIZE_DISCIPLINARY_ENRICHED_FILE,
            'performance':
                ATTRIBUTE_RANKING_BY_WINDOW_SIZE_PERFORMANCE_ENRICHED_FILE
        }
    }
}

DEFAULT_BASE = 'feature_selection'

GROUPINGS = ['statistic', 'window_size']
DEFAULT_GROUPING = 'statistic'


def load_base(files=BASES[DEFAULT_BASE]):
    """Loads a base and its categorization (files: a BASES entry)."""

    base = pd.read_csv(files['base'], encoding='utf-8-sig')

    with open(files['categorization'], encoding='utf-8') as file:
        categorization = json.load(file)

    return base, categorization


def statistic_name(feature):
    """
    Returns the statistic of a ranked column (home_fouls_avg_last5 ->
    fouls; home_fouls_pct_ashome_std_last5, home_fouls_pct_season ->
    fouls_pct).
    """

    return re.sub(
        r'(_(ashome|asaway))?_(avg|std)_last\d+$|_season$',
        '',
        re.sub(r'^(home|away)_', '', feature)
    )


def block_name(feature, group):
    """Returns the block of a ranked column: its statistic, or the group
    itself for season_context."""

    if group == SEASON_CONTEXT_GROUP:
        return group

    return statistic_name(feature)


def window_size(feature):
    """
    Returns the window size of a ranked column (home_fouls_pct_avg_last5,
    home_fouls_pct_ashome_std_last5 -> 5), or None if it has no window
    (home_fouls_pct_season, home_season_matches).
    """

    match = re.search(r'_last(\d+)$', feature)

    return int(match.group(1)) if match else None


def group_columns(categorization, group):
    """Returns the ranked columns of a group."""

    return [
        column
        for key in GROUPS[group]
        for column in categorization.get(key, [])
    ]


def active_groups(categorization):
    """Returns the groups with at least one column in the base."""

    return [
        group for group in GROUPS if group_columns(categorization, group)
    ]


def ranked_columns(categorization):
    """Returns the ranked columns of all the groups in the base."""

    return [
        column
        for group in active_groups(categorization)
        for column in group_columns(categorization, group)
    ]


def build_model_data(base, window_columns):
    """
    Drops the rows with NaN in any ranked column and returns X (ranked
    columns + context one-hot + noise columns), y (result_encoded) and the
    names of the noise columns.
    """

    rows_before = len(base)
    base = base.dropna(subset=window_columns).reset_index(drop=True)

    logger.info(
        f'Removal of rows with incomplete history - before: {rows_before} | '
        f'removed: {rows_before - len(base)} | after: {len(base)}'
    )

    base = encode_context_features(encode_target(base))

    context_columns = [
        column
        for column in base.columns
        if column.startswith(tuple(f'{name}_' for name in CONTEXT_COLUMNS))
    ]

    X = base[window_columns + context_columns].copy()
    y = base['result_encoded']

    # Pure Gaussian noise, the reference of an attribute with no signal
    rng = np.random.default_rng(RANDOM_STATE)
    noise_columns = [f'noise_{index}' for index in range(1, N_NOISE + 1)]

    for column in noise_columns:
        X[column] = rng.normal(size=len(X))

    logger.info(
        f'X: {X.shape[0]} rows x {X.shape[1]} columns '
        f'({len(window_columns)} ranked + {len(context_columns)} context '
        f'+ {len(noise_columns)} noise)'
    )
    logger.info(
        f'Class counts in y: {y.value_counts().sort_index().to_dict()}'
    )

    return X, y, noise_columns


def build_blocks(categorization, noise_columns):
    """Returns block -> ranked columns of both sides, plus the noise
    block."""

    blocks = {}

    for group in active_groups(categorization):
        for feature in group_columns(categorization, group):
            blocks.setdefault(block_name(feature, group), []).append(feature)

    blocks[NOISE_BLOCK] = noise_columns

    for statistic, columns in blocks.items():
        logger.info(f'Block {statistic}: {len(columns)} columns')

    return blocks


def build_window_size_blocks(categorization, noise_columns, variant):
    """
    Returns window size -> columns of that size in the groups of the
    variant, by increasing size, plus the noise block. The columns with
    no window size are left out.
    """

    blocks = {}

    for group in WINDOW_SIZE_VARIANTS[variant]:
        for feature in group_columns(categorization, group):
            size = window_size(feature)

            if size is not None:
                blocks.setdefault(size, []).append(feature)

    blocks = dict(sorted(blocks.items()))

    logger.info(
        f'Variant {variant}: {len(blocks)} window sizes - columns per size: '
        + ', '.join(
            f'{size}: {len(columns)}' for size, columns in blocks.items()
        )
    )

    blocks[NOISE_BLOCK] = noise_columns

    return blocks


def block_importances(model, X_valid, y_valid, blocks, rng):
    """
    Returns the mean drop in the score when all the columns of each block
    are permuted together (same row permutation), N_REPEATS times.
    """

    scorer = get_scorer(SCORING)
    baseline = scorer(model, X_valid, y_valid)

    importances = {}

    for statistic, columns in blocks.items():

        drops = []

        for _ in range(N_REPEATS):
            X_permuted = X_valid.copy()
            order = rng.permutation(len(X_valid))
            X_permuted[columns] = X_valid[columns].to_numpy()[order]
            drops.append(baseline - scorer(model, X_permuted, y_valid))

        importances[statistic] = np.mean(drops)

    return pd.Series(importances)


def fitted_folds(X, y):
    """
    Fits a random forest on the training rows of each fold and yields the
    fold name, the model and the validation rows (X and y). Logs the
    validation score and the time of the fold when the caller is done
    with it.
    """

    folds = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold, (train_index, valid_index) in enumerate(
        folds.split(X, y), start=1
    ):

        start = time.time()

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(X.iloc[train_index], y.iloc[train_index])

        X_valid = X.iloc[valid_index]
        y_valid = y.iloc[valid_index]

        yield f'fold{fold}', model, X_valid, y_valid

        score = get_scorer(SCORING)(model, X_valid, y_valid)

        logger.info(
            f'Fold {fold}/{N_FOLDS} - {len(train_index)} training rows | '
            f'{len(valid_index)} validation rows - validation {SCORING}: '
            f'{score:.4f} - {time.time() - start:.1f} s'
        )


def fold_importances(X, y, blocks):
    """
    Returns the permutation importances on the validation rows, one
    column per fold: per attribute and per block.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    feature_importances = {}
    statistic_importances = {}

    for fold, model, X_valid, y_valid in fitted_folds(X, y):

        result = permutation_importance(
            model,
            X_valid,
            y_valid,
            scoring=SCORING,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        feature_importances[fold] = pd.Series(
            result.importances_mean, index=X.columns
        )
        statistic_importances[fold] = block_importances(
            model, X_valid, y_valid, blocks, rng
        )

    return (
        pd.DataFrame(feature_importances),
        pd.DataFrame(statistic_importances)
    )


def fold_block_importances(X, y, variant_blocks):
    """
    Returns variant -> permutation importances of its blocks on the
    validation rows, one column per fold. The variants share the model of
    each fold, and each one starts from the same seed, so a block with
    the same columns and position in two variants gets the same value.
    """

    rngs = {
        variant: np.random.default_rng(RANDOM_STATE)
        for variant in variant_blocks
    }
    importances = {variant: {} for variant in variant_blocks}

    for fold, model, X_valid, y_valid in fitted_folds(X, y):
        for variant, blocks in variant_blocks.items():
            importances[variant][fold] = block_importances(
                model, X_valid, y_valid, blocks, rngs[variant]
            )

    return {
        variant: pd.DataFrame(folds) for variant, folds in importances.items()
    }


def summarize(importances):
    """Returns the mean and std over the folds of each row."""

    return pd.DataFrame({
        'importance_mean': importances.mean(axis=1),
        'importance_std': importances.std(axis=1)
    })


def rank_table(summary, items, group, item_name, cutoff):
    """Ranks the given rows of the summary from most to least
    important."""

    table = (
        summary.loc[items]
        .sort_values('importance_mean', ascending=False)
        .rename_axis(item_name)
        .reset_index()
    )
    table.insert(0, 'group', group)
    table['rank'] = range(1, len(table) + 1)
    table['above_noise_cutoff'] = table['importance_mean'] > cutoff

    logger.info(
        f"{group} ({item_name}): {table['above_noise_cutoff'].sum()} of "
        f'{len(table)} above the noise cutoff'
    )

    return table


def rank_features(importances, categorization, noise_columns):
    """Returns the ranking per attribute, each group on its own."""

    summary = summarize(importances)
    cutoff = summary.loc[noise_columns, 'importance_mean'].max()

    logger.info(
        'Noise columns (mean importance): '
        + ', '.join(
            f'{column} {summary.loc[column, "importance_mean"]:.5f}'
            for column in noise_columns
        )
    )
    logger.info(f'Noise cutoff per attribute: {cutoff:.5f}')

    return pd.concat(
        [
            rank_table(
                summary,
                group_columns(categorization, group),
                group,
                'feature',
                cutoff
            )
            for group in active_groups(categorization)
        ],
        ignore_index=True
    )


def rank_statistics(importances, categorization, blocks):
    """Returns the ranking per statistic (block), each group on its
    own."""

    summary = summarize(importances)
    summary.insert(0, 'n_columns', pd.Series(
        {statistic: len(columns) for statistic, columns in blocks.items()}
    ))
    cutoff = summary.loc[NOISE_BLOCK, 'importance_mean']

    logger.info(f'Noise cutoff per statistic: {cutoff:.5f}')

    tables = []

    for group in active_groups(categorization):
        statistics = list(dict.fromkeys(
            block_name(feature, group)
            for feature in group_columns(categorization, group)
        ))
        tables.append(
            rank_table(summary, statistics, group, 'statistic', cutoff)
        )

    return pd.concat(tables, ignore_index=True)


def rank_window_sizes(importances, blocks, variant):
    """Returns the ranking of the window sizes of a variant, sorted by
    window size."""

    summary = summarize(importances)
    summary.insert(0, 'n_columns', pd.Series(
        {size: len(columns) for size, columns in blocks.items()}
    ))
    cutoff = summary.loc[NOISE_BLOCK, 'importance_mean']

    logger.info(f'Noise cutoff per window size ({variant}): {cutoff:.5f}')

    sizes = [size for size in blocks if size != NOISE_BLOCK]
    table = rank_table(summary, sizes, variant, 'window_size', cutoff)

    return (
        table.drop(columns='group')
        .sort_values('window_size')
        .reset_index(drop=True)
    )


def print_top(ranking, title):
    """Prints the top TOP_N rows of each group."""

    for group in ranking['group'].unique():
        print('\n' + '=' * 79)
        print(f'TOP {TOP_N} - {group} - {title} (mean and std over '
              f'{N_FOLDS} folds)')
        print('=' * 79)
        print(
            ranking[ranking['group'] == group]
            .head(TOP_N)
            .to_string(index=False, float_format='{:.5f}'.format)
        )


# MAIN FUNCTION
def rank_attributes(base_name=DEFAULT_BASE):
    """Builds, saves and prints the rankings per attribute and per
    statistic of the given base (a BASES key)."""

    files = BASES[base_name]

    logger.info(f'ATTRIBUTE RANKING - base: {base_name}')

    base, categorization = load_base(files)

    X, y, noise_columns = build_model_data(
        base, ranked_columns(categorization)
    )
    blocks = build_blocks(categorization, noise_columns)

    feature_importances, statistic_importances = fold_importances(
        X, y, blocks
    )

    ranking = rank_features(
        feature_importances, categorization, noise_columns
    )
    ranking_by_statistic = rank_statistics(
        statistic_importances, categorization, blocks
    )

    ranking.to_csv(files['ranking'], index=False, encoding='utf-8-sig')
    logger.info(f"Ranking per attribute saved to: {files['ranking']}")

    ranking_by_statistic.to_csv(
        files['ranking_by_statistic'],
        index=False,
        encoding='utf-8-sig'
    )
    logger.info(
        'Ranking per statistic saved to: '
        f"{files['ranking_by_statistic']}"
    )

    print_top(ranking, 'per attribute')
    print_top(ranking_by_statistic, 'per statistic')

    return ranking, ranking_by_statistic


def rank_by_window_size(base_name):
    """Builds, saves and prints the ranking of the window sizes of the
    given base, one table per variant."""

    files = BASES[base_name]

    logger.info(f'WINDOW SIZE RANKING - base: {base_name}')

    base, categorization = load_base(files)

    X, y, noise_columns = build_model_data(
        base, ranked_columns(categorization)
    )
    variant_blocks = {
        variant: build_window_size_blocks(
            categorization, noise_columns, variant
        )
        for variant in WINDOW_SIZE_VARIANTS
    }

    importances = fold_block_importances(X, y, variant_blocks)

    rankings = {}

    for variant, blocks in variant_blocks.items():

        ranking = rank_window_sizes(importances[variant], blocks, variant)
        output_file = files['ranking_by_window_size'][variant]

        ranking.to_csv(output_file, index=False, encoding='utf-8-sig')
        logger.info(f'Ranking per window size saved to: {output_file}')

        rankings[variant] = ranking

    for variant, ranking in rankings.items():
        print('\n' + '=' * 79)
        print(f'WINDOW SIZES - {variant} (mean and std over {N_FOLDS} folds)')
        print('=' * 79)
        print(ranking.to_string(index=False, float_format='{:.5f}'.format))

    return rankings


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Permutation importance ranking of a base.'
    )
    parser.add_argument(
        '--base',
        choices=list(BASES),
        default=DEFAULT_BASE,
        help=f'base to rank (default: {DEFAULT_BASE})'
    )
    parser.add_argument(
        '--group-by',
        choices=GROUPINGS,
        default=DEFAULT_GROUPING,
        help=f'columns permuted together (default: {DEFAULT_GROUPING})'
    )
    arguments = parser.parse_args()

    if (
        arguments.group_by == 'window_size'
        and 'ranking_by_window_size' not in BASES[arguments.base]
    ):
        parser.error('--group-by window_size needs --base enriched')

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    if arguments.group_by == 'window_size':
        rank_by_window_size(arguments.base)
    else:
        rank_attributes(arguments.base)
