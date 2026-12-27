# MODELING DATA PREPARATION
#
# Prepares the target and the feature matrices of the experiments from
# one of two input bases (--base, default final):
#
# - final: base of the factor pipeline. Both scenarios (completo and
#   sem_indisciplina: with and without indiscipline windows) are returned
#   together, using the same rows.
# - model: reduced base of scripts/build_model_base.py. One scenario is
#   chosen (--scenario):
#   - desempenho: performance windows, performance season percentages
#     and season_matches (132 attributes)
#   - desempenho_indisciplina: the same plus the disciplinary windows
#     and season percentages (210 attributes)
#   Whatever the scenario, the rows with NaN in any of the 210
#   attributes are dropped, so both scenarios have the same rows (paired
#   comparison) and differ only in the columns.
#
# League and weekday (one-hot) enter every scenario, on top of the
# attributes above.
#
# Input:
# - final: data/processed/final_base.csv and
#   results/tables/column_categorization.json
# - model: data/processed/model_base.csv and
#   results/tables/model_column_categorization.json
#
# Run from the project root:
#   python experiments/data_preparation.py
#   python experiments/data_preparation.py --base model --scenario desempenho
import argparse
import json
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python experiments/data_preparation.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    CATEGORIZATION_FILE,
    FINAL_BASE_FILE,
    LOG_FORMAT,
    MODEL_BASE_FILE,
    MODEL_CATEGORIZATION_FILE
)

logger = logging.getLogger(__name__)


# SETTINGS
# Target encoding, used later to read the confusion matrix:
# 0 = H (home win), 1 = D (draw), 2 = A (away win)
TARGET_ENCODING = {'H': 0, 'D': 1, 'A': 2}

CONTEXT_COLUMNS = ['league', 'weekday']

# Base name (--base) -> input files
BASES = {
    'final': {
        'base': FINAL_BASE_FILE,
        'categorization': CATEGORIZATION_FILE
    },
    'model': {
        'base': MODEL_BASE_FILE,
        'categorization': MODEL_CATEGORIZATION_FILE
    }
}

DEFAULT_BASE = 'final'

# Scenario of the model base (--scenario) -> categorization groups of its
# attributes
PERFORMANCE_GROUPS = [
    'performance_style_windows',
    'performance_season_totals',
    'season_matches'
]
DISCIPLINARY_GROUPS = [
    'disciplinary_windows',
    'disciplinary_season_totals'
]
MODEL_SCENARIOS = {
    'desempenho': PERFORMANCE_GROUPS,
    'desempenho_indisciplina': PERFORMANCE_GROUPS + DISCIPLINARY_GROUPS
}


def check_options(base_name, scenario):
    """Raises ValueError if the base is unknown or the scenario does not
    fit it: required by the model base, not accepted by the final one."""

    if base_name not in BASES:
        raise ValueError(
            f'Unknown base: {base_name}. Options: {list(BASES)}.'
        )

    if base_name == 'model' and scenario not in MODEL_SCENARIOS:
        raise ValueError(
            'The model base needs a scenario. '
            f'Options: {list(MODEL_SCENARIOS)}.'
        )

    if base_name != 'model' and scenario is not None:
        raise ValueError('A scenario can only be chosen for the model base.')


def load_base(base_name=DEFAULT_BASE):
    """Loads a base (a BASES key) and its column categorization."""

    files = BASES[base_name]

    base = pd.read_csv(files['base'], encoding='utf-8-sig')

    with open(files['categorization'], encoding='utf-8') as file:
        categorization = json.load(file)

    return base, categorization


def history_columns(categorization):
    """Returns the 100 window columns (disciplinary + performance)."""

    return (
        categorization['disciplinary_windows']
        + categorization['performance_style_windows']
    )


def scenario_attributes(categorization, base_name):
    """
    Returns scenario -> attribute columns, without the context columns,
    for the two scenarios of the base.
    """

    if base_name == 'model':
        return {
            scenario: [
                column for group in groups for column in categorization[group]
            ]
            for scenario, groups in MODEL_SCENARIOS.items()
        }

    # completo has all 100 windows; sem_indisciplina, performance only
    return {
        'completo': history_columns(categorization),
        'sem_indisciplina': categorization['performance_style_windows']
    }


def remove_incomplete_rows(base, attributes):
    """
    Drops the rows with NaN in any attribute of any scenario of the base
    (scenario -> columns), once, so both scenarios use the same rows.
    """

    rows_before = len(base)

    columns = list(dict.fromkeys(
        column
        for scenario_columns in attributes.values()
        for column in scenario_columns
    ))

    complete_base = base.dropna(subset=columns).reset_index(drop=True)

    logger.info(
        f'Removal of rows with incomplete history - before: {rows_before} | '
        f'removed: {rows_before - len(complete_base)} | '
        f'after: {len(complete_base)}'
    )

    return complete_base


def encode_target(base):
    """Creates result_encoded from result using TARGET_ENCODING."""

    base = base.copy()
    base['result_encoded'] = base['result'].map(TARGET_ENCODING)

    if base['result_encoded'].isna().any():
        raise ValueError('Unexpected value found in the result column.')

    base['result_encoded'] = base['result_encoded'].astype(int)

    return base


def encode_context_features(base):
    """One-hot encodes league and weekday (e.g. league_E0, weekday_Monday)."""

    return pd.get_dummies(
        base,
        columns=CONTEXT_COLUMNS,
        prefix=CONTEXT_COLUMNS,
        drop_first=False,
        dtype=int
    )


def build_scenario_features(base_encoded, attributes):
    """
    Returns the feature matrix of each scenario: its attributes
    (scenario -> columns) plus the league and weekday one-hot columns.
    """

    context_columns = [
        column
        for column in base_encoded.columns
        if column.startswith(tuple(f'{name}_' for name in CONTEXT_COLUMNS))
    ]

    return {
        scenario: base_encoded[columns + context_columns].copy()
        for scenario, columns in attributes.items()
    }


# MAIN FUNCTION
def prepare_modeling_data(base_name=DEFAULT_BASE, scenario=None):
    """
    Runs the preparation steps in order and returns y (result_encoded)
    and X_scenarios (scenario -> features), all with the same rows in the
    same order. The final base returns its two scenarios; the model base,
    only the given one (a MODEL_SCENARIOS key), with the same rows for
    either of them.
    """

    check_options(base_name, scenario)

    base, categorization = load_base(base_name)
    attributes = scenario_attributes(categorization, base_name)

    logger.info(
        'Class counts before removing incomplete rows: '
        f"{base['result'].value_counts().to_dict()}"
    )

    base = remove_incomplete_rows(base, attributes)
    base = encode_target(base)
    base = encode_context_features(base)

    # Only now, after the removal of rows over both scenarios
    if scenario is not None:
        attributes = {scenario: attributes[scenario]}

    X_scenarios = build_scenario_features(base, attributes)
    y = base['result_encoded']

    for name, features in X_scenarios.items():
        if not features.index.equals(y.index):
            raise ValueError(f'Row order of {name} differs from y.')

    return y, X_scenarios


# RUN ON ITS OWN
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Prepares the modeling data of a base.'
    )
    parser.add_argument(
        '--base',
        choices=list(BASES),
        default=DEFAULT_BASE,
        help=f'input base (default: {DEFAULT_BASE})'
    )
    parser.add_argument(
        '--scenario',
        choices=list(MODEL_SCENARIOS),
        help='attribute scenario (model base only, required there)'
    )
    arguments = parser.parse_args()

    try:
        check_options(arguments.base, arguments.scenario)
    except ValueError as error:
        parser.error(str(error))

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    y, X_scenarios = prepare_modeling_data(
        arguments.base, arguments.scenario
    )

    logger.info(f'MODELING DATA SUMMARY - final rows: {len(y)}')

    for scenario, features in X_scenarios.items():
        logger.info(f'Scenario {scenario}: {features.shape[1]} columns')

    logger.info(
        'Class counts in y: '
        + ' | '.join(
            f'{label} ({code}): {int((y == code).sum())}'
            for label, code in TARGET_ENCODING.items()
        )
    )
