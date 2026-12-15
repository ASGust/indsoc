# WINDOW RESULTS CONSOLIDATION
#
# Joins the final_summary.csv of every archived window baseline (short,
# factor 2, 3, 4 and 5) into one table, with a "window" column that
# names the window each row came from.
#
# Input:
# results/baseline_<window>_window/final_summary.csv
#
# Output:
# results/tables/all_windows_summary.csv
# results/tables/all_windows_summary.xlsx (needs openpyxl)
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python scripts/consolidate_window_results.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import LOG_FORMAT, RESULTS_TABLES_DIR

logger = logging.getLogger(__name__)


# SETTINGS
RESULTS_DIR = Path('results')

# (baseline folder, window label), in the order the windows were tested
WINDOW_SOURCES = [
    ('baseline_short_window', 'short (3-7)'),
    ('baseline_factor2_window', 'factor2 (6-14)'),
    ('baseline_factor3_window', 'factor3 (9-21)'),
    ('baseline_factor4_window', 'factor4 (12-28)'),
    ('baseline_factor5_window', 'factor5 (15-35)'),
]

WINDOW_ORDER = [label for _, label in WINDOW_SOURCES]

SUMMARY_NAME = 'final_summary.csv'
KEY_COLUMNS = ['model', 'scenario', 'window']

CSV_FILE = RESULTS_TABLES_DIR / 'all_windows_summary.csv'
XLSX_FILE = RESULTS_TABLES_DIR / 'all_windows_summary.xlsx'


def load_window_summaries():
    """Reads every baseline summary and tags it with its window."""

    tables = []

    for folder, label in WINDOW_SOURCES:

        file = RESULTS_DIR / folder / SUMMARY_NAME

        table = pd.read_csv(file, encoding='utf-8-sig')
        table.insert(0, 'window', label)

        logger.info(f'Loaded {file}: {len(table)} rows')

        tables.append(table)

    combined = pd.concat(tables, ignore_index=True)

    logger.info(f'Total rows: {len(combined)}')

    return combined


def sort_summary(combined):
    """
    Sorts by model, scenario and window, keeping the windows in test
    order (not alphabetical), and puts the key columns first.
    """

    combined['window'] = pd.Categorical(
        combined['window'], categories=WINDOW_ORDER, ordered=True
    )

    combined = combined.sort_values(KEY_COLUMNS).reset_index(drop=True)

    metric_columns = [
        column for column in combined.columns
        if column not in KEY_COLUMNS
    ]

    return combined[KEY_COLUMNS + metric_columns]


# MAIN FUNCTION
def consolidate_window_results():
    """Builds, saves and prints the all-windows summary table."""

    logger.info('WINDOW RESULTS CONSOLIDATION')

    summary = sort_summary(load_window_summaries())

    summary.to_csv(CSV_FILE, index=False, encoding='utf-8-sig')
    summary.to_excel(XLSX_FILE, index=False)

    logger.info(f'Saved to: {CSV_FILE}')
    logger.info(f'Saved to: {XLSX_FILE}')

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)

    print('\n' + '=' * 70)
    print('ALL WINDOWS SUMMARY (mean and std over the outer folds)')
    print('=' * 70)
    print(summary.to_string(index=False))

    return summary


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    consolidate_window_results()
