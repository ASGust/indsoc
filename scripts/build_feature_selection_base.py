# FEATURE SELECTION BASE
#
# Builds a separate base for feature selection, with every disciplinary
# window size from 1 to 38 (one per size, not five factors) and the
# usual performance sizes 3 to 7. Uses the same Step 4, 5 and 6
# functions as the factor pipeline, with other window sizes and its own
# output files, so nothing of the factor pipeline is overwritten.
#
# A script of its own, not a main.py step, on purpose: main.py runs the
# factor pipeline, and its steps keep writing only the factor files.
#
# Input:
# data/processed/clean_base.csv (Step 3 output)
#
# Output:
# data/processed/feature_selection_base.csv
# results/tables/feature_selection_column_categorization.json
#   (with a 'window_sizes' key listing the sizes used, and the window
#   columns sorted by size as a number: last1, last2, ..., last38)
#
# The intermediate attributes base is kept in memory only, so
# data/processed/attributes_base.csv (factor pipeline) is not touched.
#
# Run from the project root:
#   python scripts/build_feature_selection_base.py
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py and prepare/ are found also when
# this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    CLEAN_BASE_FILE,
    FEATURE_SELECTION_BASE_FILE,
    FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT
)
from prepare.derived_attributes import calculate_derived_attributes
from prepare.rolling_windows import (
    calculate_rolling_windows,
    select_final_columns
)

logger = logging.getLogger(__name__)


# SETTINGS
PERFORMANCE_WINDOW_SIZES = [3, 4, 5, 6, 7]
DISCIPLINARY_WINDOW_SIZES = list(range(1, 39))


# MAIN FUNCTION
def build_feature_selection_base():
    """Builds, saves and returns the feature selection base."""

    logger.info('FEATURE SELECTION BASE')

    if not CLEAN_BASE_FILE.exists():
        raise FileNotFoundError(
            f'Input file not found: {CLEAN_BASE_FILE}. '
            "Run 'python main.py availability' first."
        )

    clean_base = pd.read_csv(CLEAN_BASE_FILE, encoding='utf-8-sig')

    # The CSV stores dates as text
    clean_base['date'] = pd.to_datetime(clean_base['date'], errors='coerce')

    base_with_attributes = calculate_derived_attributes(clean_base)

    attributes_base = calculate_rolling_windows(
        base_with_attributes,
        performance_sizes=PERFORMANCE_WINDOW_SIZES,
        disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
        categorization_file=FEATURE_SELECTION_CATEGORIZATION_FILE,
        save_window_sizes=True,
        numeric_order=True
    )

    return select_final_columns(
        attributes_base,
        performance_sizes=PERFORMANCE_WINDOW_SIZES,
        disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
        output_file=FEATURE_SELECTION_BASE_FILE
    )


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    build_feature_selection_base()
