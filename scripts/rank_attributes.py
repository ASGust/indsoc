# ATTRIBUTE RANKING
#
# Ranks the performance and the disciplinary window attributes of the
# feature selection base by permutation importance on held-out rows,
# each group on its own, with pure noise columns as a relevance cutoff.
#
# Steps:
# 1. Drops the rows with NaN in any of the 364 window columns, once
#    (same joint removal as the factor pipeline).
# 2. X = window columns + league and weekday one-hot + N_NOISE columns of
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
# Block of a statistic: all its windows of BOTH sides (home and away)
# permuted together, with the same row permutation for every column
# (e.g. fouls = home_fouls_avg_last1..38 + away_fouls_avg_last1..38, 76
# columns; shots = home/away_shots_avg_last3..7, 10 columns). The
# permutation breaks the link with the result but keeps the relation
# between the windows and between the sides. Blocks of the same group
# have the same size; across groups they do not (76 vs 10 columns).
#
# The context columns enter the model but not the ranking.
#
# Input:
# data/processed/feature_selection_base.csv
# results/tables/feature_selection_column_categorization.json
#
# Output:
# results/tables/attribute_ranking.csv
#   (group, feature, importance_mean, importance_std, rank,
#    above_noise_cutoff)
# results/tables/attribute_ranking_by_statistic.csv
#   (group, statistic, n_columns, importance_mean, importance_std, rank,
#    above_noise_cutoff)
#
# Run from the project root:
#   python scripts/rank_attributes.py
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
    ATTRIBUTE_RANKING_BY_STATISTIC_FILE,
    ATTRIBUTE_RANKING_FILE,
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

# Ranking group -> categorization key
GROUPS = {
    'performance': 'performance_style_windows',
    'disciplinary': 'disciplinary_windows'
}

NOISE_BLOCK = 'noise'


def load_base():
    """Loads the feature selection base and its categorization."""

    base = pd.read_csv(FEATURE_SELECTION_BASE_FILE, encoding='utf-8-sig')

    with open(FEATURE_SELECTION_CATEGORIZATION_FILE, encoding='utf-8') as file:
        categorization = json.load(file)

    return base, categorization


def statistic_name(feature):
    """Returns the statistic of a window column (home_fouls_avg_last5 ->
    fouls)."""

    return re.sub(r'_avg_last\d+$', '', re.sub(r'^(home|away)_', '', feature))


def build_model_data(base, window_columns):
    """
    Drops the rows with NaN in any window column and returns X (window
    columns + context one-hot + noise columns), y (result_encoded) and
    the names of the noise columns.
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
        f'({len(window_columns)} windows + {len(context_columns)} context '
        f'+ {len(noise_columns)} noise)'
    )
    logger.info(
        f'Class counts in y: {y.value_counts().sort_index().to_dict()}'
    )

    return X, y, noise_columns


def build_blocks(categorization, noise_columns):
    """Returns statistic -> window columns of both sides, plus the noise
    block."""

    blocks = {}

    for key in GROUPS.values():
        for feature in categorization[key]:
            blocks.setdefault(statistic_name(feature), []).append(feature)

    blocks[NOISE_BLOCK] = noise_columns

    for statistic, columns in blocks.items():
        logger.info(f'Block {statistic}: {len(columns)} columns')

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


def fold_importances(X, y, blocks):
    """
    Fits a random forest on the training rows of each fold and returns
    the permutation importances on the validation rows, one column per
    fold: per attribute and per block.
    """

    folds = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    rng = np.random.default_rng(RANDOM_STATE)

    feature_importances = {}
    statistic_importances = {}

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

        result = permutation_importance(
            model,
            X_valid,
            y_valid,
            scoring=SCORING,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        feature_importances[f'fold{fold}'] = pd.Series(
            result.importances_mean, index=X.columns
        )
        statistic_importances[f'fold{fold}'] = block_importances(
            model, X_valid, y_valid, blocks, rng
        )

        score = get_scorer(SCORING)(model, X_valid, y_valid)

        logger.info(
            f'Fold {fold}/{N_FOLDS} - {len(train_index)} training rows | '
            f'{len(valid_index)} validation rows - validation {SCORING}: '
            f'{score:.4f} - {time.time() - start:.1f} s'
        )

    return (
        pd.DataFrame(feature_importances),
        pd.DataFrame(statistic_importances)
    )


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
            rank_table(summary, categorization[key], group, 'feature', cutoff)
            for group, key in GROUPS.items()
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

    for group, key in GROUPS.items():
        statistics = list(dict.fromkeys(
            statistic_name(feature) for feature in categorization[key]
        ))
        tables.append(
            rank_table(summary, statistics, group, 'statistic', cutoff)
        )

    return pd.concat(tables, ignore_index=True)


def print_top(ranking, title):
    """Prints the top TOP_N rows of each group."""

    for group in GROUPS:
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
def rank_attributes():
    """Builds, saves and prints the rankings per attribute and per
    statistic."""

    logger.info('ATTRIBUTE RANKING')

    base, categorization = load_base()

    window_columns = [
        column for key in GROUPS.values() for column in categorization[key]
    ]

    X, y, noise_columns = build_model_data(base, window_columns)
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

    ranking.to_csv(ATTRIBUTE_RANKING_FILE, index=False, encoding='utf-8-sig')
    logger.info(f'Ranking per attribute saved to: {ATTRIBUTE_RANKING_FILE}')

    ranking_by_statistic.to_csv(
        ATTRIBUTE_RANKING_BY_STATISTIC_FILE,
        index=False,
        encoding='utf-8-sig'
    )
    logger.info(
        'Ranking per statistic saved to: '
        f'{ATTRIBUTE_RANKING_BY_STATISTIC_FILE}'
    )

    print_top(ranking, 'per attribute')
    print_top(ranking_by_statistic, 'per statistic')

    return ranking, ranking_by_statistic


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    rank_attributes()
