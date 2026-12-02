# DATA DOWNLOAD
import logging
import sys
import requests
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python prepare/download.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import LOG_FORMAT, RAW_DATA_DIR

logger = logging.getLogger(__name__)


# SETTINGS
LEAGUES = [
    'E0',   # Premier League
    'SP1',  # La Liga
    'I1',   # Serie A
    'D1',   # Bundesliga
    'F1'    # Ligue 1
]

# Seasons 2015/2016 to 2024/2025
SEASONS = [
    '1516',
    '1617',
    '1718',
    '1819',
    '1920',
    '2021',
    '2122',
    '2223',
    '2324',
    '2425'
]

BASE_URL = 'https://www.football-data.co.uk/mmz4281'


# MAIN PROGRAM
def download_all_files():
    """
    Downloads the CSV of every league and season, skipping cached files.
    Returns the download counts so main.py can decide whether to go on.
    """

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_count = 0
    cached_count = 0
    failed_count = 0

    for season in SEASONS:

        for league in LEAGUES:

            file_name = f'{league}_{season}.csv'
            file_path = RAW_DATA_DIR / file_name

            if file_path.exists():
                logger.debug(f'[CACHE] {file_name} already exists.')
                cached_count += 1
                continue

            url = f'{BASE_URL}/{season}/{league}.csv'

            logger.info(f'[DOWNLOAD] Downloading {file_name}...')

            try:

                response = requests.get(url, timeout=30)

                # Raises on HTTP errors such as 404 or 500
                response.raise_for_status()

                if not response.content:
                    raise ValueError('The returned file is empty.')

                file_path.write_bytes(response.content)

                logger.info(f'{file_name} downloaded successfully.')
                downloaded_count += 1

            except requests.exceptions.RequestException as error:

                logger.error(f'Failed to download {file_name}: {error}')
                failed_count += 1

            except Exception as error:

                logger.error(f'Problem saving {file_name}: {error}')
                failed_count += 1

    # FINAL SUMMARY
    logger.info(
        f'DOWNLOAD SUMMARY - downloaded now: {downloaded_count} | '
        f'already cached: {cached_count} | failed: {failed_count}'
    )

    return {
        'downloaded': downloaded_count,
        'cached': cached_count,
        'failed': failed_count
    }


# RUN THE PROGRAM
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    download_all_files()
