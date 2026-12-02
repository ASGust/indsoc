from pathlib import Path

# Data directories
RAW_DATA_DIR = Path('data/raw')
PROCESSED_DATA_DIR = Path('data/processed')

# Processed data files (pipeline stages)
UNIFIED_BASE_FILE = PROCESSED_DATA_DIR / 'unified_base.csv'
CLEAN_BASE_FILE = PROCESSED_DATA_DIR / 'clean_base.csv'
ATTRIBUTES_BASE_FILE = PROCESSED_DATA_DIR / 'attributes_base.csv'
FINAL_BASE_FILE = PROCESSED_DATA_DIR / 'final_base.csv'

# Results directories and files
RESULTS_TABLES_DIR = Path('results/tables')
AVAILABILITY_REPORT_FILE = RESULTS_TABLES_DIR / 'availability_report.txt'
CATEGORIZATION_FILE = RESULTS_TABLES_DIR / 'column_categorization.json'

# Evaluation metrics shared by the experiments scripts
METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'mcc']

# Log line format used by every logging.basicConfig call
LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
