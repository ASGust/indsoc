# FULL PROJECT PIPELINE
# Chains Steps 1 to 6; each step only runs if the previous one succeeded.
# Run from the project root: python main.py
import logging
import sys

from names import (
    ATTRIBUTES_BASE_FILE,
    CATEGORIZATION_FILE,
    FINAL_BASE_FILE,
    LOG_FORMAT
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


# MAIN PROGRAM
def main():

    # The only logging configuration of the pipeline; the modules just
    # create their own logger
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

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

        # Step 5 does not save the attributes base itself, so it is
        # saved here with the step's file name and encoding
        ATTRIBUTES_BASE_FILE.parent.mkdir(parents=True, exist_ok=True)

        attributes_base.to_csv(
            ATTRIBUTES_BASE_FILE,
            index=False,
            encoding='utf-8-sig'
        )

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


# RUN THE PIPELINE
if __name__ == '__main__':
    main()
