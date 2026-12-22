# ATTRIBUTE CATALOG
#
# Exports the attributes of the enriched feature selection base to an
# Excel file, for review. Uses only the column categorization, not the
# base data.
#
# Steps:
# 1. Reads the model input columns of the categorization (disciplinary
#    and performance windows, season percentages and season_matches; the
#    identification, date and current match columns are left out).
# 2. Describes each column: group, statistic, perspective, metric, side
#    and window size.
# 3. Sheet "Resumo por categoria": one row per group, statistic,
#    perspective and metric, with the range of window sizes ("-" for the
#    season attributes, which have no window) and the number of columns
#    for the home side, the away side and in total.
# 4. Sheet "Lista completa": one row per column, with its name and
#    description.
#
# Labels (in Portuguese, as in the text of the thesis):
# - group: desempenho, indisciplina, contexto da temporada
#   (season_matches)
# - perspective: geral (general), mandante (ashome), visitante (asaway),
#   temporada (season percentages and season_matches)
# - metric: media (avg), desvio (std), percentual acumulado (season
#   percentage, a ratio of accumulated sums), contagem (count)
# The statistics are percentages (<statistic>_pct): points_pct is points
# won / points possible, the others are the team's share of the match
# total (see prepare/rolling_windows.py).
# The venue perspectives follow option B of the enriched base: the home
# side uses its home history (ashome), the away side its away history
# (asaway), so mandante has only home columns and visitante only away
# columns.
#
# Input:
# results/tables/enriched_feature_selection_column_categorization.json
#
# Output:
# results/tables/attribute_catalog.xlsx
#
# Run from the project root:
#   python scripts/export_attribute_catalog.py
import json
import logging
import re
import sys
import pandas as pd
from pathlib import Path

# Project root on sys.path, so names.py and prepare/ are found also when
# this file runs on its own
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import (
    ATTRIBUTE_CATALOG_FILE,
    ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE,
    LOG_FORMAT
)
from prepare.rolling_windows import (
    DISCIPLINARY_PERCENTAGES,
    PERFORMANCE_PERCENTAGES,
    SEASON_MATCHES_COLUMN
)

logger = logging.getLogger(__name__)


# SETTINGS
SUMMARY_SHEET = 'Resumo por categoria'
LIST_SHEET = 'Lista completa'

# Categorization key -> group label
GROUPS = {
    'performance_style_windows': 'desempenho',
    'performance_season_totals': 'desempenho',
    'disciplinary_windows': 'indisciplina',
    'disciplinary_season_totals': 'indisciplina',
    'season_matches': 'contexto da temporada'
}

PERSPECTIVES = {
    'general': 'geral',
    'ashome': 'mandante',
    'asaway': 'visitante',
    'season': 'temporada'
}

METRICS = {
    'avg': 'media',
    'std': 'desvio',
    'season_pct': 'percentual acumulado',
    'count': 'contagem'
}

SIDES = {
    'home': 'mandante',
    'away': 'visitante'
}

# Row order: group, statistic, perspective, metric, side, size
GROUP_ORDER = ['desempenho', 'indisciplina', 'contexto da temporada']
STATISTIC_ORDER = (
    PERFORMANCE_PERCENTAGES
    + DISCIPLINARY_PERCENTAGES
    + [SEASON_MATCHES_COLUMN]
)
PERSPECTIVE_ORDER = list(PERSPECTIVES.values())
METRIC_ORDER = list(METRICS.values())
SIDE_ORDER = list(SIDES.values())

WINDOW_PATTERN = re.compile(
    r'^(home|away)_(.+?)_(?:(ashome|asaway)_)?(avg|std)_last(\d+)$'
)
SEASON_PERCENTAGE_PATTERN = re.compile(r'^(home|away)_(.+_pct)_season$')
SEASON_MATCHES_PATTERN = re.compile(
    rf'^(home|away)_{SEASON_MATCHES_COLUMN}$'
)

# Header of each sheet
SUMMARY_COLUMNS = {
    'group': 'grupo',
    'statistic': 'estatistica',
    'perspective': 'perspectiva',
    'metric': 'metrica',
    'sizes': 'tamanhos_de_janela',
    'n_home': 'colunas_mandante',
    'n_away': 'colunas_visitante',
    'n_total': 'colunas_total'
}
LIST_COLUMNS = {
    'feature': 'coluna',
    'group': 'grupo',
    'statistic': 'estatistica',
    'perspective': 'perspectiva',
    'metric': 'metrica',
    'side': 'lado',
    'size': 'tamanho_de_janela'
}


def describe_column(column, group):
    """Returns the description of an attribute (size None for the
    season attributes)."""

    window = WINDOW_PATTERN.match(column)

    if window:
        side, statistic, perspective, metric, size = window.groups()
        return {
            'feature': column,
            'group': group,
            'statistic': statistic,
            'perspective': PERSPECTIVES[perspective or 'general'],
            'metric': METRICS[metric],
            'side': SIDES[side],
            'size': int(size)
        }

    season_percentage = SEASON_PERCENTAGE_PATTERN.match(column)

    if season_percentage:
        side, statistic = season_percentage.groups()
        return {
            'feature': column,
            'group': group,
            'statistic': statistic,
            'perspective': PERSPECTIVES['season'],
            'metric': METRICS['season_pct'],
            'side': SIDES[side],
            'size': None
        }

    season_matches = SEASON_MATCHES_PATTERN.match(column)

    if season_matches:
        return {
            'feature': column,
            'group': group,
            'statistic': SEASON_MATCHES_COLUMN,
            'perspective': PERSPECTIVES['season'],
            'metric': METRICS['count'],
            'side': SIDES[season_matches.group(1)],
            'size': None
        }

    raise ValueError(f'Unknown attribute name: {column}')


def load_columns():
    """
    Reads the categorization and returns a table describing each model
    input column, sorted by group, statistic, perspective, metric, side
    and size.
    """

    with open(
        ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE, encoding='utf-8'
    ) as file:
        categorization = json.load(file)

    columns = pd.DataFrame([
        describe_column(column, group)
        for key, group in GROUPS.items()
        for column in categorization[key]
    ])

    if columns['feature'].duplicated().any():
        raise ValueError('Duplicated columns in the categorization')

    orders = {
        'group': GROUP_ORDER,
        'statistic': STATISTIC_ORDER,
        'perspective': PERSPECTIVE_ORDER,
        'metric': METRIC_ORDER,
        'side': SIDE_ORDER
    }

    sort_keys = columns.assign(**{
        name: columns[name].map(order.index)
        for name, order in orders.items()
    })
    order = sort_keys.sort_values(
        list(orders) + ['size'], na_position='first'
    ).index

    columns = columns.loc[order].reset_index(drop=True)
    columns['size'] = columns['size'].astype('Int64')

    logger.info(
        f'Attribute columns: {len(columns)} '
        f"({columns['group'].value_counts().to_dict()})"
    )

    return columns


def size_range(sizes):
    """
    Returns the window sizes as text: "a a b" when they are contiguous,
    the sizes separated by commas otherwise, and "-" when there is no
    window.
    """

    sizes = sorted(set(sizes.dropna().astype(int)))

    if not sizes:
        return '-'

    if len(sizes) == 1:
        return str(sizes[0])

    if sizes == list(range(sizes[0], sizes[-1] + 1)):
        return f'{sizes[0]} a {sizes[-1]}'

    return ', '.join(str(size) for size in sizes)


def summarize(columns):
    """Returns one row per group, statistic, perspective and metric."""

    keys = ['group', 'statistic', 'perspective', 'metric']

    summary = (
        columns.groupby(keys, sort=False)
        .agg(
            sizes=('size', size_range),
            n_home=('side', lambda side: (side == SIDES['home']).sum()),
            n_away=('side', lambda side: (side == SIDES['away']).sum()),
            n_total=('feature', 'size')
        )
        .reset_index()
    )

    if summary['n_total'].sum() != len(columns):
        raise ValueError('The summary does not cover every column')

    return summary


def save_catalog(summary, columns):
    """Saves both sheets, with a frozen header and fitted widths."""

    ATTRIBUTE_CATALOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    sheets = {
        SUMMARY_SHEET: summary.rename(columns=SUMMARY_COLUMNS),
        LIST_SHEET: columns.rename(columns=LIST_COLUMNS)
    }

    with pd.ExcelWriter(ATTRIBUTE_CATALOG_FILE, engine='openpyxl') as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)

            sheet = writer.sheets[name]
            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions

            for cells in sheet.columns:
                width = max(len(str(cell.value or '')) for cell in cells)
                sheet.column_dimensions[cells[0].column_letter].width = (
                    width + 2
                )

    logger.info(f'Catalog saved to: {ATTRIBUTE_CATALOG_FILE}')


# MAIN FUNCTION
def export_attribute_catalog():
    """Builds, saves and prints the attribute catalog."""

    logger.info('ATTRIBUTE CATALOG')

    columns = load_columns()
    summary = summarize(columns)

    logger.info(
        f'{SUMMARY_SHEET}: {len(summary)} rows | '
        f'{LIST_SHEET}: {len(columns)} rows'
    )

    save_catalog(summary, columns)

    print('\n' + '=' * 79)
    print(SUMMARY_SHEET.upper())
    print('=' * 79)
    print(summary.rename(columns=SUMMARY_COLUMNS).to_string(index=False))

    return summary, columns


# RUN ON ITS OWN (from the project root)
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    export_attribute_catalog()
