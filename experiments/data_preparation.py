# MODELING DATA PREPARATION
#
# Builds the target and the feature matrices of the two experiment
# scenarios: with and without the indiscipline windows. Both scenarios
# share exactly the same rows.
#
# Input:
# data/processed/final_base.csv
# results/tables/column_categorization.json
import json
import pandas as pd
from pathlib import Path


# SETTINGS
FINAL_BASE_FILE = Path('data/processed/final_base.csv')
CATEGORIZATION_FILE = Path('results/tables/column_categorization.json')

# Target encoding, used later to read the confusion matrix:
# 0 = H (home win), 1 = D (draw), 2 = A (away win)
TARGET_ENCODING = {'H': 0, 'D': 1, 'A': 2}

CONTEXT_COLUMNS = ['league', 'weekday']


def load_final_base():
    """Loads the final base and the column categorization."""

    base = pd.read_csv(FINAL_BASE_FILE, encoding='utf-8-sig')

    with open(CATEGORIZATION_FILE, encoding='utf-8') as file:
        categorization = json.load(file)

    return base, categorization


def history_columns(categorization):
    """Returns the 100 window columns (disciplinary + performance)."""

    return (
        categorization['disciplinary_windows']
        + categorization['performance_style_windows']
    )


def remove_incomplete_rows(base, categorization):
    """
    Drops the rows with NaN in any window column, once, so both scenarios
    use the same rows.
    """

    rows_before = len(base)

    complete_base = base.dropna(
        subset=history_columns(categorization)
    ).reset_index(drop=True)

    print('\n' + '=' * 60)
    print('REMOVAL OF ROWS WITH INCOMPLETE HISTORY')
    print('=' * 60)
    print(f'Rows before : {rows_before}')
    print(f'Rows removed: {rows_before - len(complete_base)}')
    print(f'Rows after  : {len(complete_base)}')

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


def build_scenario_features(base_encoded, categorization):
    """
    Returns the feature matrix of each scenario: 'completo' (all 100
    windows) and 'sem_indisciplina' (performance windows only), both with
    the league and weekday one-hot columns.
    """

    context_columns = [
        column
        for column in base_encoded.columns
        if column.startswith(tuple(f'{name}_' for name in CONTEXT_COLUMNS))
    ]

    scenario_columns = {
        'completo': history_columns(categorization) + context_columns,
        'sem_indisciplina': (
            categorization['performance_style_windows'] + context_columns
        )
    }

    return {
        scenario: base_encoded[columns].copy()
        for scenario, columns in scenario_columns.items()
    }


# MAIN FUNCTION
def prepare_modeling_data():
    """
    Runs the preparation steps in order and returns y (result_encoded)
    and X_scenarios, all with the same rows in the same order.
    """

    base, categorization = load_final_base()

    print('\nClass counts before removing incomplete rows:')
    print(base['result'].value_counts().to_string())

    base = remove_incomplete_rows(base, categorization)
    base = encode_target(base)
    base = encode_context_features(base)

    X_scenarios = build_scenario_features(base, categorization)
    y = base['result_encoded']

    for scenario, features in X_scenarios.items():
        if not features.index.equals(y.index):
            raise ValueError(f'Row order of {scenario} differs from y.')

    return y, X_scenarios


# RUN ON ITS OWN
if __name__ == '__main__':

    y, X_scenarios = prepare_modeling_data()

    print('\n' + '=' * 60)
    print('MODELING DATA SUMMARY')
    print('=' * 60)

    print(f'Final rows: {len(y)}')

    for scenario, features in X_scenarios.items():
        print(f'Scenario {scenario}: {features.shape[1]} columns')

    print('\nClass counts in y:')

    for label, code in TARGET_ENCODING.items():
        print(f'{label} ({code}): {int((y == code).sum())}')
