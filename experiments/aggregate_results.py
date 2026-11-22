# RESULTS AGGREGATION
#
# Joins the per-fold results of every model run by nested_cv.py and
# summarizes each model and scenario by the mean and standard deviation
# of the metrics over the outer folds.
#
# Input (found by glob, so new models are picked up automatically):
# results/tables/experiment_results_*.csv
#
# Output:
# results/tables/all_folds_combined.csv
# results/tables/final_summary.csv
import pandas as pd
from pathlib import Path


# SETTINGS
TABLES_DIR = Path('results/tables')
RESULTS_PATTERN = 'experiment_results_*.csv'

COMBINED_FILE = TABLES_DIR / 'all_folds_combined.csv'
SUMMARY_FILE = TABLES_DIR / 'final_summary.csv'

METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'mcc']

EXPECTED_COLUMNS = (
    ['model', 'scenario', 'outer_fold'] + METRICS
    + ['best_params', 'fold_time_seconds']
)


def load_all_results():
    """Reads and concatenates every per-model results CSV."""

    files = sorted(TABLES_DIR.glob(RESULTS_PATTERN))

    if not files:
        raise FileNotFoundError(
            f'No file matching {TABLES_DIR / RESULTS_PATTERN} was found.'
        )

    tables = []

    for file in files:

        table = pd.read_csv(file, encoding='utf-8-sig')

        missing_columns = set(EXPECTED_COLUMNS) - set(table.columns)

        if missing_columns:
            raise ValueError(
                f'{file.name} is missing columns: {sorted(missing_columns)}'
            )

        print(f'Loaded {file.name}: {len(table)} rows')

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
def aggregate_results():
    """Builds, saves and prints the combined and summary tables."""

    print('=' * 70)
    print('RESULTS AGGREGATION')
    print('=' * 70)

    all_folds = load_all_results()
    summary = summarize(all_folds)

    all_folds.to_csv(COMBINED_FILE, index=False, encoding='utf-8-sig')
    summary.to_csv(SUMMARY_FILE, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 70)
    print('FINAL SUMMARY (mean and std over the outer folds)')
    print('=' * 70)
    print(summary.to_string(index=False))

    print(f'\nCombined folds saved to: {COMBINED_FILE}')
    print(f'Summary saved to: {SUMMARY_FILE}')

    return all_folds, summary


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':
    aggregate_results()
