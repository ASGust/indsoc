# RESULTS AGGREGATION
#
# Joins the per-fold results of every model run by nested_cv.py and
# summarizes each model and scenario by the mean and standard deviation
# of the metrics over the outer folds.
#
# Bases (--base, default final): the results of the two bases are never
# mixed, each one has its own input and output files.
#
# Input (found by glob, so new models are picked up automatically):
# - final: results/tables/experiment_results_*.csv
# - model: results/tables/model_base_experiment_results_*_*.csv
#   (<scenario>_<model_name>, checked against the content of the file)
#
# Output:
# - final: results/tables/all_folds_combined.csv
#   results/tables/final_summary.csv
# - model: results/tables/model_base_all_folds_combined.csv
#   results/tables/model_base_final_summary.csv
#
# Run from the project root:
#   python experiments/aggregate_results.py
#   python experiments/aggregate_results.py --base model
import argparse
import logging
import re
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python experiments/aggregate_results.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import LOG_FORMAT, METRICS, RESULTS_TABLES_DIR

logger = logging.getLogger(__name__)

# Works both as python experiments/aggregate_results.py and as a package
# import
try:
    from experiments.data_preparation import DEFAULT_BASE, MODEL_SCENARIOS
except ModuleNotFoundError:
    from data_preparation import DEFAULT_BASE, MODEL_SCENARIOS


# SETTINGS
# Base name (--base) -> pattern of the input files and output files
RESULTS_FILES = {
    'final': {
        'pattern': 'experiment_results_*.csv',
        'combined': RESULTS_TABLES_DIR / 'all_folds_combined.csv',
        'summary': RESULTS_TABLES_DIR / 'final_summary.csv'
    },
    'model': {
        'pattern': 'model_base_experiment_results_*_*.csv',
        'combined': RESULTS_TABLES_DIR / 'model_base_all_folds_combined.csv',
        'summary': RESULTS_TABLES_DIR / 'model_base_final_summary.csv'
    }
}

# Scenario and model name in a file name of the model base. The longest
# scenario comes first: desempenho is a prefix of desempenho_indisciplina
MODEL_FILE_PATTERN = re.compile(
    r'^model_base_experiment_results_('
    + '|'.join(sorted(MODEL_SCENARIOS, key=len, reverse=True))
    + r')_(.+)\.csv$'
)

EXPECTED_COLUMNS = (
    ['model', 'scenario', 'outer_fold'] + METRICS
    + ['best_params', 'fold_time_seconds']
)


def check_model_file(file, table):
    """
    Raises ValueError if the scenario and the model in the name of a
    results file of the model base are not the ones in its rows.
    """

    match = MODEL_FILE_PATTERN.match(file.name)

    if match is None:
        raise ValueError(
            f'{file.name} has no known scenario. '
            f'Options: {list(MODEL_SCENARIOS)}.'
        )

    scenario, model_name = match.groups()

    if (
        set(table['scenario']) != {scenario}
        or set(table['model']) != {model_name}
    ):
        raise ValueError(
            f'{file.name} does not match its content: expected only '
            f'scenario {scenario} and model {model_name}.'
        )


def load_all_results(base_name=DEFAULT_BASE):
    """Reads and concatenates every results CSV of a base."""

    pattern = RESULTS_FILES[base_name]['pattern']
    files = sorted(RESULTS_TABLES_DIR.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f'No file matching {RESULTS_TABLES_DIR / pattern} was found.'
        )

    tables = []

    for file in files:

        table = pd.read_csv(file, encoding='utf-8-sig')

        missing_columns = set(EXPECTED_COLUMNS) - set(table.columns)

        if missing_columns:
            raise ValueError(
                f'{file.name} is missing columns: {sorted(missing_columns)}'
            )

        if base_name == 'model':
            check_model_file(file, table)

        logger.info(f'Loaded {file.name}: {len(table)} rows')

        tables.append(table[EXPECTED_COLUMNS])

    return pd.concat(tables, ignore_index=True)


def summarize(all_folds):
    """
    Returns one row per model and scenario with <metric>_mean and
    <metric>_std, sorted by f1_macro_mean in descending order.
    """

    grouped = all_folds.groupby(['model', 'scenario'], sort=False)[METRICS]

    summary = grouped.agg(['mean', 'std'])

    # ('f1_macro', 'mean') -> 'f1_macro_mean'
    summary.columns = [
        f'{metric}_{statistic}' for metric, statistic in summary.columns
    ]

    return (
        summary
        .round(4)
        .sort_values('f1_macro_mean', ascending=False)
        .reset_index()
    )


# MAIN FUNCTION
def aggregate_results(base_name=DEFAULT_BASE):
    """Builds, saves and prints the combined and summary tables of a base
    (a RESULTS_FILES key)."""

    combined_file = RESULTS_FILES[base_name]['combined']
    summary_file = RESULTS_FILES[base_name]['summary']

    logger.info(f'RESULTS AGGREGATION - base: {base_name}')

    all_folds = load_all_results(base_name)
    summary = summarize(all_folds)

    all_folds.to_csv(combined_file, index=False, encoding='utf-8-sig')
    summary.to_csv(summary_file, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 70)
    print('FINAL SUMMARY (mean and std over the outer folds)')
    print('=' * 70)
    print(summary.to_string(index=False))

    logger.info(f'Combined folds saved to: {combined_file}')
    logger.info(f'Summary saved to: {summary_file}')

    return all_folds, summary


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Aggregates the experiment results of a base.'
    )
    parser.add_argument(
        '--base',
        choices=list(RESULTS_FILES),
        default=DEFAULT_BASE,
        help=f'base of the experiments (default: {DEFAULT_BASE})'
    )
    arguments = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    aggregate_results(arguments.base)
