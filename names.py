from pathlib import Path

# Data directories
RAW_DATA_DIR = Path('data/raw')
PROCESSED_DATA_DIR = Path('data/processed')

# Processed data files (pipeline stages)
UNIFIED_BASE_FILE = PROCESSED_DATA_DIR / 'unified_base.csv'
CLEAN_BASE_FILE = PROCESSED_DATA_DIR / 'clean_base.csv'
ATTRIBUTES_BASE_FILE = PROCESSED_DATA_DIR / 'attributes_base.csv'
FINAL_BASE_FILE = PROCESSED_DATA_DIR / 'final_base.csv'

# Feature selection base (scripts/build_feature_selection_base.py), kept
# apart from the factor pipeline files above
FEATURE_SELECTION_BASE_FILE = PROCESSED_DATA_DIR / 'feature_selection_base.csv'

# Enriched feature selection base
# (scripts/build_enriched_feature_selection_base.py): standard deviations,
# venue windows and season totals on top of the feature selection base
ENRICHED_FEATURE_SELECTION_BASE_FILE = (
    PROCESSED_DATA_DIR / 'enriched_feature_selection_base.csv'
)

# Model base (scripts/build_model_base.py): the enriched base with only the
# window sizes chosen for the experiments
MODEL_BASE_FILE = PROCESSED_DATA_DIR / 'model_base.csv'

# Results directories and files
RESULTS_TABLES_DIR = Path('results/tables')
RESULTS_FIGURES_DIR = Path('results/figures')
AVAILABILITY_REPORT_FILE = RESULTS_TABLES_DIR / 'availability_report.txt'
CATEGORIZATION_FILE = RESULTS_TABLES_DIR / 'column_categorization.json'
FEATURE_SELECTION_CATEGORIZATION_FILE = (
    RESULTS_TABLES_DIR / 'feature_selection_column_categorization.json'
)
ENRICHED_FEATURE_SELECTION_CATEGORIZATION_FILE = (
    RESULTS_TABLES_DIR
    / 'enriched_feature_selection_column_categorization.json'
)
MODEL_CATEGORIZATION_FILE = (
    RESULTS_TABLES_DIR / 'model_column_categorization.json'
)
ATTRIBUTE_RANKING_FILE = RESULTS_TABLES_DIR / 'attribute_ranking.csv'
# Catalog of the enriched base attributes, for review
# (scripts/export_attribute_catalog.py)
ATTRIBUTE_CATALOG_FILE = RESULTS_TABLES_DIR / 'attribute_catalog.xlsx'
ATTRIBUTE_RANKING_BY_STATISTIC_FILE = (
    RESULTS_TABLES_DIR / 'attribute_ranking_by_statistic.csv'
)
ATTRIBUTE_RANKING_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'attribute_ranking_enriched.csv'
)
ATTRIBUTE_RANKING_BY_STATISTIC_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'attribute_ranking_by_statistic_enriched.csv'
)

# Ranking of the window sizes (rank_attributes.py --group-by window_size):
# all the windowed attributes, disciplinary only and performance only
ATTRIBUTE_RANKING_BY_WINDOW_SIZE_ALL_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'attribute_ranking_by_window_size_all_enriched.csv'
)
ATTRIBUTE_RANKING_BY_WINDOW_SIZE_DISCIPLINARY_ENRICHED_FILE = (
    RESULTS_TABLES_DIR
    / 'attribute_ranking_by_window_size_disciplinary_enriched.csv'
)
ATTRIBUTE_RANKING_BY_WINDOW_SIZE_PERFORMANCE_ENRICHED_FILE = (
    RESULTS_TABLES_DIR
    / 'attribute_ranking_by_window_size_performance_enriched.csv'
)
WINDOW_CORRELATION_BY_GAP_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_by_gap.csv'
)
WINDOW_CORRELATION_HIGH_PAIRS_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_high_pairs.csv'
)
WINDOW_CORRELATION_CROSS_STATISTIC_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_cross_statistic.csv'
)
WINDOW_CORRELATION_BY_GAP_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_by_gap_enriched.csv'
)
WINDOW_CORRELATION_HIGH_PAIRS_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_high_pairs_enriched.csv'
)
WINDOW_CORRELATION_CROSS_STATISTIC_ENRICHED_FILE = (
    RESULTS_TABLES_DIR / 'window_correlation_cross_statistic_enriched.csv'
)

# Correlation matrix of the enriched base attributes
# (scripts/analyze_attribute_correlation_matrix.py): disciplinary
# attributes only, performance attributes only, and all together
ATTRIBUTE_CORRELATION_MATRIX_DISCIPLINARY_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_matrix_disciplinary.csv'
)
ATTRIBUTE_CORRELATION_HIGH_PAIRS_DISCIPLINARY_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_high_pairs_disciplinary.csv'
)
ATTRIBUTE_CORRELATION_CROSS_STATISTIC_DISCIPLINARY_FILE = (
    RESULTS_TABLES_DIR
    / 'attribute_correlation_cross_statistic_disciplinary.csv'
)
ATTRIBUTE_CORRELATION_BY_STATISTIC_DISCIPLINARY_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_statistic_disciplinary.csv'
)
ATTRIBUTE_CORRELATION_BY_BLOCK_DISCIPLINARY_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_block_disciplinary.csv'
)
ATTRIBUTE_CORRELATION_MATRIX_PERFORMANCE_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_matrix_performance.csv'
)
ATTRIBUTE_CORRELATION_HIGH_PAIRS_PERFORMANCE_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_high_pairs_performance.csv'
)
ATTRIBUTE_CORRELATION_CROSS_STATISTIC_PERFORMANCE_FILE = (
    RESULTS_TABLES_DIR
    / 'attribute_correlation_cross_statistic_performance.csv'
)
ATTRIBUTE_CORRELATION_BY_STATISTIC_PERFORMANCE_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_statistic_performance.csv'
)
ATTRIBUTE_CORRELATION_BY_BLOCK_PERFORMANCE_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_block_performance.csv'
)
ATTRIBUTE_CORRELATION_MATRIX_ALL_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_matrix_all.csv'
)
ATTRIBUTE_CORRELATION_HIGH_PAIRS_ALL_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_high_pairs_all.csv'
)
ATTRIBUTE_CORRELATION_CROSS_STATISTIC_ALL_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_cross_statistic_all.csv'
)
ATTRIBUTE_CORRELATION_BY_STATISTIC_ALL_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_statistic_all.csv'
)
ATTRIBUTE_CORRELATION_BY_BLOCK_ALL_FILE = (
    RESULTS_TABLES_DIR / 'attribute_correlation_by_block_all.csv'
)
ATTRIBUTE_CORRELATION_HEATMAP_DISCIPLINARY_FILE = (
    RESULTS_FIGURES_DIR / 'attribute_correlation_heatmap_disciplinary.png'
)
ATTRIBUTE_CORRELATION_HEATMAP_PERFORMANCE_FILE = (
    RESULTS_FIGURES_DIR / 'attribute_correlation_heatmap_performance.png'
)
ATTRIBUTE_CORRELATION_HEATMAP_ALL_FILE = (
    RESULTS_FIGURES_DIR / 'attribute_correlation_heatmap_all.png'
)

# Evaluation metrics shared by the experiments scripts
METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'mcc']

# Log line format used by every logging.basicConfig call
LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
