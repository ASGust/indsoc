# ROLLING WINDOWS OF HISTORICAL PERFORMANCE AND FINAL COLUMN SELECTION
#
# Step 5: computes each team's averages over its previous matches: 3 to 7
# for the performance statistics and 15 to 35 (five times as many) for the
# disciplinary ones. The window sizes are parameters of the functions below;
# these are their defaults, used by the factor pipeline (main.py).
# scripts/build_feature_selection_base.py calls the same functions with
# other sizes and its own output files.
# Step 6: keeps the 108 modeling columns (identification, pre-match date
# attributes and the 100 rolling windows). No row is removed; the window
# NaN values are left for the experiments step.
#
# DATA LEAKAGE WARNING:
# Only earlier matches are used: shift(1) keeps the current match out of
# its own history. Only these averages are candidate model inputs; the
# Step 4 attributes stay available for exploratory analysis.
#
# Input:
# data/processed/clean_base.csv (through the Step 4 attributes)
#
# Output:
# data/processed/attributes_base.csv (Step 5)
# results/tables/column_categorization.json (Step 5)
# data/processed/final_base.csv (Step 6)
import json
import logging
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python prepare/rolling_windows.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    ATTRIBUTES_BASE_FILE,
    CATEGORIZATION_FILE,
    CLEAN_BASE_FILE,
    FINAL_BASE_FILE,
    LOG_FORMAT
)

logger = logging.getLogger(__name__)


# SETTINGS
# Step 6 identification columns. Includes the target (result) and
# weekday/month, known before the match
IDENTIFICATION_COLUMNS = [
    'league',
    'season',
    'date',
    'home_team',
    'away_team',
    'result',
    'weekday',
    'month'
]

# Default window sizes (factor 5: each disciplinary size is five times the
# performance size in the same position). Each group goes through its own
# list, so the two lists may have different lengths.
PERFORMANCE_WINDOW_SIZES = [3, 4, 5, 6, 7]
DISCIPLINARY_WINDOW_SIZES = [15, 20, 25, 30, 35]

DISCIPLINARY_STATISTICS = [
    'indiscipline',
    'yellow_cards',
    'red_cards',
    'fouls'
]

PERFORMANCE_STATISTICS = [
    'points',
    'goals_scored',
    'goals_conceded',
    'shots',
    'shots_on_target',
    'corners'
]

# Order used for the window columns
WINDOW_STATISTICS = [
    'points',
    'indiscipline',
    'yellow_cards',
    'red_cards',
    'fouls',
    'goals_scored',
    'goals_conceded',
    'shots',
    'shots_on_target',
    'corners'
]

# Source column of each history statistic, per side of the match
HISTORY_SOURCE_COLUMNS = {
    'home': {
        'team': 'home_team',
        'points': 'home_points',
        'indiscipline': 'home_indiscipline_index',
        'yellow_cards': 'home_yellow_cards',
        'red_cards': 'home_red_cards',
        'fouls': 'home_fouls',
        'goals_scored': 'home_goals',
        'goals_conceded': 'away_goals',
        'shots': 'home_shots',
        'shots_on_target': 'home_shots_on_target',
        'corners': 'home_corners'
    },
    'away': {
        'team': 'away_team',
        'points': 'away_points',
        'indiscipline': 'away_indiscipline_index',
        'yellow_cards': 'away_yellow_cards',
        'red_cards': 'away_red_cards',
        'fouls': 'away_fouls',
        'goals_scored': 'away_goals',
        'goals_conceded': 'home_goals',
        'shots': 'away_shots',
        'shots_on_target': 'away_shots_on_target',
        'corners': 'away_corners'
    }
}


def window_column(statistic, window_size):
    return f'{statistic}_avg_last{window_size}'


def window_groups(performance_sizes, disciplinary_sizes):
    """
    Returns (group name, statistics, window sizes) for the performance and
    the disciplinary statistics.
    """

    return [
        ('performance', PERFORMANCE_STATISTICS, performance_sizes),
        ('disciplinary', DISCIPLINARY_STATISTICS, disciplinary_sizes)
    ]


def window_sizes_for(statistic, performance_sizes, disciplinary_sizes):
    """Returns the window sizes of a disciplinary or performance statistic."""

    if statistic in DISCIPLINARY_STATISTICS:
        return disciplinary_sizes

    return performance_sizes


def describe_sizes(sizes):
    """Short description of a list of window sizes (e.g. '5 sizes, 3 to 7')."""

    return f'{len(sizes)} sizes, {min(sizes)} to {max(sizes)}'


def window_columns(
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Lists the window columns, each statistic with its own group's sizes.
    Order: position in the size list, then statistic (points_avg_last3,
    indiscipline_avg_last15, ..., corners_avg_last7). The position only
    sets the column order, it does not pair the sizes: with lists of the
    same length this is the order the factor bases always had, and past
    the end of the shorter list only the longer group's statistics remain.
    """

    columns = []

    positions = max(len(performance_sizes), len(disciplinary_sizes))

    for position in range(positions):

        for statistic in WINDOW_STATISTICS:

            sizes = window_sizes_for(
                statistic, performance_sizes, disciplinary_sizes
            )

            if position < len(sizes):
                columns.append(window_column(statistic, sizes[position]))

    return columns


def rows_with_nan_per_window(base, performance_sizes, disciplinary_sizes):
    """
    For each group and window size, flags the rows with NaN in any of that
    window's columns (both sides, all statistics of the group). Columns are
    picked by group and size, not by suffix: the same size can belong to
    both groups (e.g. last3), and a suffix alone would mix them.
    Returns a list of (label, rows_with_nan), e.g. label
    'disciplinary last15'.
    """

    windows = []

    for group, statistics, sizes in window_groups(
        performance_sizes, disciplinary_sizes
    ):

        for window_size in sizes:

            size_columns = [
                f'{side}_{window_column(statistic, window_size)}'
                for side in HISTORY_SOURCE_COLUMNS
                for statistic in statistics
            ]

            windows.append((
                f'{group} last{window_size}',
                base[size_columns].isna().any(axis=1)
            ))

    return windows


def build_team_history(base):
    """
    Reshapes the base into long format (one row per team and match, home
    or away), sorted by team and date.
    """

    side_histories = []

    for side, source_columns in HISTORY_SOURCE_COLUMNS.items():

        side_history = pd.DataFrame({
            'match_id': base.index,
            'date': base['date'],
            'league': base['league'],
            'season': base['season'],
            'side': side
        })

        for history_column, source_column in source_columns.items():
            side_history[history_column] = base[source_column].values

        side_histories.append(side_history)

    team_history = pd.concat(side_histories, ignore_index=True)

    team_history['date'] = pd.to_datetime(team_history['date'], errors='coerce')

    team_history = team_history.sort_values(
        ['team', 'date', 'match_id']
    ).reset_index(drop=True)

    return team_history[
        ['match_id', 'date', 'league', 'season', 'team', 'side']
        + WINDOW_STATISTICS
    ]


def calculate_rolling_averages(
    team_history,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Adds each team's averages of its previous N matches (shift(1) excludes
    the current one); NaN while the team has fewer than N matches. N comes
    from performance_sizes or disciplinary_sizes, each group with its own.
    """

    history_with_averages = team_history.sort_values(
        ['team', 'date', 'match_id']
    ).reset_index(drop=True)

    for _, statistics, window_sizes in window_groups(
        performance_sizes, disciplinary_sizes
    ):

        team_groups = history_with_averages.groupby('team')[statistics]

        for window_size in window_sizes:

            averages = team_groups.transform(
                lambda series: series.shift(1).rolling(
                    window=window_size,
                    min_periods=window_size
                ).mean()
            )

            averages.columns = [
                window_column(statistic, window_size)
                for statistic in averages.columns
            ]

            history_with_averages[averages.columns] = averages

    return history_with_averages


def merge_history_into_base(
    base,
    history_with_averages,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Adds the averages back to the match base, prefixed home_/away_ and
    joined by match id and side.
    """

    result_base = base.copy()
    result_base['_match_id'] = result_base.index

    average_columns = window_columns(performance_sizes, disciplinary_sizes)

    for side in HISTORY_SOURCE_COLUMNS:

        side_averages = history_with_averages.loc[
            history_with_averages['side'] == side,
            ['match_id'] + average_columns
        ].rename(
            columns={column: f'{side}_{column}' for column in average_columns}
        )

        result_base = result_base.merge(
            side_averages,
            left_on='_match_id',
            right_on='match_id',
            how='left'
        ).drop(columns='match_id')

    return result_base.drop(columns='_match_id')


def check_data_leakage(base, team_history, sample_size=3):
    """
    For a few sample matches, shows the home team's last 3 earlier matches
    and checks they all come before the current one.
    """

    # Fixed seed so the results can be reproduced
    test_matches = base.sample(n=min(sample_size, len(base)), random_state=42)

    for number, (_, match) in enumerate(test_matches.iterrows(), start=1):

        current_date = match['date']
        home_team = match['home_team']

        previous_matches = team_history[
            (team_history['team'] == home_team)
            & (team_history['date'] < current_date)
        ].sort_values(['date', 'match_id'], ascending=False).head(3)

        match_label = (
            f"Leakage check {number}: {current_date.strftime('%Y-%m-%d')} "
            f"{home_team} x {match['away_team']}"
        )

        if len(previous_matches) == 0:
            logger.info(f'{match_label} - no earlier match available.')
            continue

        history_dates = ', '.join(
            previous_matches['date'].dt.strftime('%Y-%m-%d')
        )

        if (previous_matches['date'] < current_date).all():
            logger.info(
                f'{match_label} - history dates ({history_dates}) are all '
                'strictly before the current match.'
            )
        else:
            logger.warning(
                f'{match_label} - a history date ({history_dates}) is not '
                'before the current match.'
            )


def build_missing_report(
    base,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Counts, per group and window size, the rows with NaN and the teams
    affected. Rows are neither removed nor filled.
    """

    report = {}

    for label, rows_with_nan in rows_with_nan_per_window(
        base, performance_sizes, disciplinary_sizes
    ):

        # Both home and away teams of the affected rows
        affected_teams = (
            set(base.loc[rows_with_nan, 'home_team'])
            | set(base.loc[rows_with_nan, 'away_team'])
        )

        report[label] = {
            'rows_with_nan': int(rows_with_nan.sum()),
            'distinct_teams_affected': len(affected_teams)
        }

        logger.info(
            f'Window {label}: '
            f'{int(rows_with_nan.sum())} row(s) with NaN | '
            f'{len(affected_teams)} distinct team(s) affected'
        )

    return report


def window_sort_key(column):
    """
    Sorts window columns by name, then by window size as a number, so
    last2 comes before last10 (a plain string sort would not). Only used
    with numeric_order=True: the factor bases keep the plain string sort,
    since the experiments take their column order from the categorization.
    """

    prefix, window_size = column.rsplit('_avg_last', 1)

    return prefix, int(window_size)


def build_column_categorization(base, window_sizes=None, numeric_order=False):
    """
    Splits the base columns into five groups:
    1. identification
    2. pre-match date attributes (weekday, month; usable in the model)
    3. current match attributes (do not use as model input: data leakage)
    4. disciplinary windows
    5. performance windows
    Used to build feature sets with and without indiscipline attributes.
    If window_sizes is given ({'performance': [...], 'disciplinary': [...]}),
    it is saved too, under the 'window_sizes' key. numeric_order=True
    sorts the window columns by size as a number (window_sort_key);
    otherwise by plain string, as the factor bases always were.
    """

    identification = [
        'league',
        'season',
        'date',
        'home_team',
        'away_team',
        'referee',
        'result'
    ]

    # Known before the match, so there is no leakage
    pre_match_date_attributes = [
        'weekday',
        'month'
    ]

    derived_attributes = [
        'home_points',
        'away_points',
        'home_indiscipline_index',
        'away_indiscipline_index',
        'total_indiscipline_index',
        'home_discipline_per_foul',
        'away_discipline_per_foul',
        'home_shot_efficiency',
        'away_shot_efficiency'
    ]

    raw_statistics = [
        'home_goals',
        'away_goals',
        'home_shots',
        'away_shots',
        'home_shots_on_target',
        'away_shots_on_target',
        'home_corners',
        'away_corners',
        'home_fouls',
        'away_fouls',
        'home_yellow_cards',
        'away_yellow_cards',
        'home_red_cards',
        'away_red_cards',
        'total_yellow_cards',
        'total_red_cards',
        'total_fouls',
        'total_goals'
    ]

    def has_statistic(column, statistics):
        return any(
            f'_{statistic}_avg_last' in column
            for statistic in statistics
        )

    disciplinary_windows = [
        column
        for column in base.columns
        if '_avg_last' in column
        and has_statistic(column, DISCIPLINARY_STATISTICS)
    ]

    performance_style_windows = [
        column
        for column in base.columns
        if '_avg_last' in column
        and not has_statistic(column, DISCIPLINARY_STATISTICS)
        and has_statistic(column, PERFORMANCE_STATISTICS)
    ]

    sort_key = window_sort_key if numeric_order else None

    categorization = {
        'identification': identification,
        'pre_match_date_attributes': pre_match_date_attributes,
        'current_match_attributes_DO_NOT_USE_IN_PREDICTIVE_MODEL':
            derived_attributes + raw_statistics,
        'disciplinary_windows': sorted(disciplinary_windows, key=sort_key),
        'performance_style_windows': sorted(
            performance_style_windows, key=sort_key
        )
    }

    if window_sizes is not None:
        categorization['window_sizes'] = window_sizes

    return categorization


def save_column_categorization(
    categorization,
    categorization_file=CATEGORIZATION_FILE
):
    """Saves the column categorization as JSON and returns its path."""

    categorization_file.parent.mkdir(parents=True, exist_ok=True)

    with open(categorization_file, 'w', encoding='utf-8') as file:
        json.dump(categorization, file, ensure_ascii=False, indent=4)

    return categorization_file


# MAIN FUNCTION
def calculate_rolling_windows(
    base_with_attributes,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
    categorization_file=CATEGORIZATION_FILE,
    save_window_sizes=False,
    numeric_order=False
):
    """
    Runs Step 5: adds the performance and disciplinary match windows
    (by default 3 to 7 and 15 to 35), checks for leakage and missing
    values, saves the column categorization to categorization_file and
    returns the base. save_window_sizes=True also saves the sizes used in
    the categorization ('window_sizes' key); numeric_order=True sorts its
    window columns by size as a number (see build_column_categorization).
    """

    logger.info('STEP 5 - ROLLING WINDOWS OF HISTORICAL PERFORMANCE')

    team_history = build_team_history(base_with_attributes)

    logger.info(f'Team history built: {len(team_history)} rows')

    if len(team_history) == len(base_with_attributes) * 2:
        logger.info('Each match produced two rows in the history.')
    else:
        logger.warning(
            'The history does not have exactly two rows per match.'
        )

    history_with_averages = calculate_rolling_averages(
        team_history, performance_sizes, disciplinary_sizes
    )

    logger.info(
        f'Historical averages computed: performance '
        f'({describe_sizes(performance_sizes)}) and disciplinary '
        f'({describe_sizes(disciplinary_sizes)}).'
    )

    final_base = merge_history_into_base(
        base_with_attributes,
        history_with_averages,
        performance_sizes,
        disciplinary_sizes
    )

    logger.info('Historical averages added to the original base.')

    check_data_leakage(base_with_attributes, team_history)

    build_missing_report(final_base, performance_sizes, disciplinary_sizes)

    window_sizes = None

    if save_window_sizes:
        window_sizes = {
            'performance': list(performance_sizes),
            'disciplinary': list(disciplinary_sizes)
        }

    categorization_path = save_column_categorization(
        build_column_categorization(final_base, window_sizes, numeric_order),
        categorization_file
    )

    logger.info(f'Column categorization saved to: {categorization_path}')

    return final_base


# STEP 6 - FINAL COLUMN SELECTION
def list_window_columns(
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Lists the window columns (100 with the default sizes) in the
    attributes base order: side, then the window_columns order.
    """

    return [
        f'{side}_{column}'
        for side in HISTORY_SOURCE_COLUMNS
        for column in window_columns(performance_sizes, disciplinary_sizes)
    ]


def check_columns_present(base, columns):
    """
    Raises an error if any expected column is missing, so an incomplete
    final base is never saved silently.
    """

    missing_columns = [
        column
        for column in columns
        if column not in base.columns
    ]

    if missing_columns:
        raise KeyError(
            f'Expected columns missing from the attributes base: '
            f'{missing_columns}'
        )


def report_window_nan(
    base,
    window_columns,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES
):
    """
    Logs the NaN count per window column and the rows with NaN per group
    and window size, and returns the per-column counts.
    """

    nan_per_column = base[window_columns].isna().sum()

    logger.info(
        'Missing values (NaN) per window column:\n'
        + '\n'.join(
            f'{column:<40} {count:>5}'
            for column, count in nan_per_column.items()
        )
    )

    for label, rows_with_nan in rows_with_nan_per_window(
        base, performance_sizes, disciplinary_sizes
    ):

        logger.info(
            f'Window {label}: {int(rows_with_nan.sum())} row(s) with NaN'
        )

    return nan_per_column


def select_final_columns(
    attributes_base,
    performance_sizes=PERFORMANCE_WINDOW_SIZES,
    disciplinary_sizes=DISCIPLINARY_WINDOW_SIZES,
    output_file=FINAL_BASE_FILE
):
    """
    Runs Step 6: selects the final columns, saves them to output_file and
    returns them. The window sizes must be the ones used in Step 5.
    """

    logger.info('STEP 6 - FINAL COLUMN SELECTION')

    window_columns = list_window_columns(performance_sizes, disciplinary_sizes)
    final_columns = IDENTIFICATION_COLUMNS + window_columns

    check_columns_present(attributes_base, final_columns)

    final_base = attributes_base[final_columns].copy()

    print(f'\nColumns kept ({len(final_columns)}):')

    for position, column in enumerate(final_columns, start=1):
        print(f'{position:>3}. {column}')

    report_window_nan(
        final_base, window_columns, performance_sizes, disciplinary_sizes
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    final_base.to_csv(output_file, index=False, encoding='utf-8-sig')

    logger.info(
        f'STEP 6 COMPLETED - final base shape: {len(final_base)} rows x '
        f'{len(final_base.columns)} columns'
    )

    logger.info(f'Final base saved to: {output_file}')

    return final_base


# RUN STEPS 4, 5 AND 6 ON THEIR OWN
if __name__ == '__main__':

    # Imported here so main.py can still import this module from the
    # prepare package
    from derived_attributes import calculate_derived_attributes

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    logger.info('Loading the clean base...')

    if not CLEAN_BASE_FILE.exists():
        raise FileNotFoundError(f'Input file not found: {CLEAN_BASE_FILE}')

    clean_base = pd.read_csv(CLEAN_BASE_FILE, encoding='utf-8-sig')

    # The CSV stores dates as text
    clean_base['date'] = pd.to_datetime(clean_base['date'], errors='coerce')

    base_with_attributes = calculate_derived_attributes(clean_base)

    attributes_base = calculate_rolling_windows(base_with_attributes)

    ATTRIBUTES_BASE_FILE.parent.mkdir(parents=True, exist_ok=True)

    attributes_base.to_csv(
        ATTRIBUTES_BASE_FILE, index=False, encoding='utf-8-sig'
    )

    new_window_columns = [
        column
        for column in attributes_base.columns
        if '_avg_last' in column
    ]

    print(f'\nNew window columns ({len(new_window_columns)}):')

    for column in new_window_columns:
        print(f' - {column}')

    logger.info(
        f'STEP 5 COMPLETED - attributes base shape: '
        f'{len(attributes_base)} rows x '
        f'{len(attributes_base.columns)} columns'
    )

    logger.info(f'Attributes base saved to: {ATTRIBUTES_BASE_FILE}')

    select_final_columns(attributes_base)
