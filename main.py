# FULL PROJECT PIPELINE
# Chains Steps 1 to 6; each step only runs if the previous one succeeded.
# A single step can also be run on its own, reading its input from disk.
# Run from the project root:
#   python main.py               (all 6 steps, in sequence)
#   python main.py availability  (only Step 3)
import argparse
import logging
import sys

import pandas as pd

from names import (
    ATTRIBUTES_BASE_FILE,
    CATEGORIZATION_FILE,
    CLEAN_BASE_FILE,
    FINAL_BASE_FILE,
    LOG_FORMAT,
    UNIFIED_BASE_FILE
)
from prepare.download import download_all_files
from prepare.unification import unify_files
from prepare.availability import analyze_availability
from prepare.derived_attributes import calculate_derived_attributes
from prepare.rolling_windows import (
    calculate_rolling_windows,
    select_final_columns
)

logger = logging.getLogger(__name__)


def stop_pipeline(message):
    """Reports where the pipeline stopped and exits with an error code."""

    logger.error(message)
    logger.error('Pipeline stopped.')

    sys.exit(1)


def save_attributes_base(attributes_base):
    """
    Saves the Step 5 output. Step 5 does not save the attributes base
    itself, so it is saved here with the step's file name and encoding.
    """

    ATTRIBUTES_BASE_FILE.parent.mkdir(parents=True, exist_ok=True)

    attributes_base.to_csv(
        ATTRIBUTES_BASE_FILE,
        index=False,
        encoding='utf-8-sig'
    )


# ALL STEPS
def run_all_steps():
    """Runs Steps 1 to 6, passing each base to the next one in memory."""

    # STEP 1 - DOWNLOAD
    logger.info('Step 1/6: download...')

    download_summary = download_all_files()

    # Nothing to unify without downloaded or cached files
    if download_summary['downloaded'] + download_summary['cached'] == 0:
        stop_pipeline('No CSV file available (0 downloaded and 0 cached).')

    # STEP 2 - UNIFICATION
    logger.info('Step 2/6: unification...')

    unified_base = unify_files()

    if unified_base is None:
        stop_pipeline(
            'Unification produced no base (no CSV found '
            'or none could be processed).'
        )

    # STEP 3 - AVAILABILITY AND CLEANING
    logger.info('Step 3/6: availability and cleaning...')

    try:
        clean_base = analyze_availability(unified_base)

    except Exception as error:
        stop_pipeline(f'Step 3 failed: {error}')

    # STEP 4 - DERIVED ATTRIBUTES
    logger.info('Step 4/6: derived attributes...')

    try:
        base_with_attributes = calculate_derived_attributes(clean_base)

    except Exception as error:
        stop_pipeline(f'Step 4 failed: {error}')

    # STEP 5 - ROLLING WINDOWS
    logger.info('Step 5/6: rolling windows...')

    try:
        # Also saves the column categorization
        attributes_base = calculate_rolling_windows(base_with_attributes)

        save_attributes_base(attributes_base)

    except Exception as error:
        stop_pipeline(f'Step 5 failed: {error}')

    # STEP 6 - FINAL COLUMN SELECTION
    logger.info('Step 6/6: final column selection...')

    try:
        final_base = select_final_columns(attributes_base)

    except Exception as error:
        stop_pipeline(f'Step 6 failed: {error}')

    # FINAL SUMMARY
    logger.info(
        f'PIPELINE COMPLETED - final base dimensions: '
        f'{len(final_base)} rows x {len(final_base.columns)} columns'
    )

    logger.info(
        'Main files generated: '
        f'{ATTRIBUTES_BASE_FILE.as_posix()}, '
        f'{CATEGORIZATION_FILE.as_posix()}, '
        f'{FINAL_BASE_FILE.as_posix()}'
    )


# SINGLE STEPS
def load_input(path, previous_step, parse_dates=False):
    """
    Reads the input file of a single step, stopping with a clear message
    when it does not exist yet. parse_dates=True converts the date column,
    which the CSV stores as text.
    """

    if not path.exists():
        stop_pipeline(
            f'Input file not found: {path.as_posix()}. '
            f"Run the '{previous_step}' step first."
        )

    base = pd.read_csv(path, encoding='utf-8-sig')

    if parse_dates:
        base['date'] = pd.to_datetime(base['date'], errors='coerce')

    return base


def run_download():
    """Step 1: downloads the CSVs (no input file)."""

    download_summary = download_all_files()

    if download_summary['downloaded'] + download_summary['cached'] == 0:
        stop_pipeline('No CSV file available (0 downloaded and 0 cached).')


def run_unification():
    """Step 2: unifies the raw CSVs and saves the unified base."""

    if unify_files() is None:
        stop_pipeline(
            'Unification produced no base (no CSV found or none could be '
            "processed). Run the 'download' step first."
        )


def run_availability():
    """Step 3: reads the unified base, saves the clean base and report."""

    analyze_availability(load_input(UNIFIED_BASE_FILE, 'unification'))


def run_derived_attributes():
    """
    Step 4: reads the clean base and computes the derived attributes.
    Saves no file, like prepare/derived_attributes.py run on its own.
    """

    calculate_derived_attributes(
        load_input(CLEAN_BASE_FILE, 'availability', parse_dates=True)
    )


def run_rolling_windows():
    """
    Step 5: reads the clean base and saves the attributes base and the
    column categorization. Step 4 saves no file, so its attributes are
    recomputed in memory first, as prepare/rolling_windows.py does.
    """

    clean_base = load_input(CLEAN_BASE_FILE, 'availability', parse_dates=True)

    base_with_attributes = calculate_derived_attributes(clean_base)

    save_attributes_base(calculate_rolling_windows(base_with_attributes))


def run_final_selection():
    """Step 6: reads the attributes base and saves the final base."""

    select_final_columns(load_input(ATTRIBUTES_BASE_FILE, 'rolling_windows'))


# Pipeline order; the keys are also the command-line choices
SINGLE_STEPS = {
    'download': run_download,
    'unification': run_unification,
    'availability': run_availability,
    'derived_attributes': run_derived_attributes,
    'rolling_windows': run_rolling_windows,
    'final_selection': run_final_selection
}


def run_single_step(step):
    """Runs only the given step and stops, without the later steps."""

    logger.info(f'Running only the {step} step...')

    try:
        SINGLE_STEPS[step]()

    except Exception as error:
        stop_pipeline(f'Step {step} failed: {error}')

    logger.info(f'STEP {step} COMPLETED - later steps were not run.')


# MAIN PROGRAM
def main(step='all'):

    # The only logging configuration of the pipeline; the modules just
    # create their own logger
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    if step == 'all':
        run_all_steps()
    else:
        run_single_step(step)


# RUN THE PIPELINE (from the project root)
# e.g. python main.py rolling_windows
# argparse validates the step against SINGLE_STEPS and 'all' and lists
# the valid steps in --help and in the error message.
if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Runs the data preparation pipeline, or only one step.'
    )
    parser.add_argument(
        'step',
        nargs='?',
        default='all',
        choices=list(SINGLE_STEPS) + ['all'],
        help='step to run (default: all, the 6 steps in sequence)'
    )

    main(parser.parse_args().step)
