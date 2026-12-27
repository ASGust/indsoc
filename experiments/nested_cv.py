# NESTED CROSS-VALIDATION WITH OPTUNA
#
# Outer loop: 10 stratified folds to estimate performance on unseen data.
# Inner loop: 10 stratified folds over each outer training set, where
# Optuna tunes the hyperparameters by macro F1. Both scenarios of a base
# use the same outer folds, since they share the same y.
#
# Bases (--base, default final; see experiments/data_preparation.py):
# - final: runs its two scenarios (completo and sem_indisciplina), one
#   after the other, in the same execution
# - model: runs only the scenario given by --scenario (desempenho or
#   desempenho_indisciplina)
#
# Input (through prepare_modeling_data):
# - final: data/processed/final_base.csv
# - model: data/processed/model_base.csv
#
# Output:
# - final: results/tables/experiment_results_<model_name>.csv (one file
#   per model, with both scenarios)
# - model: results/tables/
#   model_base_experiment_results_<scenario>_<model_name>.csv (one file
#   per scenario and model). The name does not start with
#   experiment_results_, so aggregate_results.py does not mix it with the
#   final base
# - results/optuna_studies/optuna_studies.db (all Optuna studies; the
#   ones of the model base start with model_base__)
#
# Run from the project root:
#   python experiments/nested_cv.py random_forest
#   python experiments/nested_cv.py random_forest --base model
#       --scenario desempenho
import argparse
import json
import logging
import sys
import time
import optuna
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Project root on sys.path, so names.py is found also when this file runs
# on its own (python experiments/nested_cv.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from names import LOG_FORMAT, METRICS, RESULTS_TABLES_DIR

logger = logging.getLogger(__name__)

# Works both as python experiments/nested_cv.py and as a package import
try:
    from experiments.data_preparation import (
        BASES,
        DEFAULT_BASE,
        MODEL_SCENARIOS,
        check_options,
        prepare_modeling_data
    )
except ModuleNotFoundError:
    from data_preparation import (
        BASES,
        DEFAULT_BASE,
        MODEL_SCENARIOS,
        check_options,
        prepare_modeling_data
    )


# SETTINGS
# One SQLite file for the whole project, one study per base, model,
# scenario and outer fold (see build_study_name)
STUDIES_DB = Path('results/optuna_studies/optuna_studies.db')

RANDOM_STATE = 42
OUTER_FOLDS = 10
INNER_FOLDS = 10
N_TRIALS = 50


# MODELS
# Each model defines its hyperparameters and pipeline.
# StandardScaler is used only for scale-sensitive models (Logistic
# Regression, KNN and SVM). Tree models require no scaling.
# Models may override n_trials and inner_folds; otherwise,
# N_TRIALS and INNER_FOLDS are used. Outer folds remain the same.
def suggest_max_depth(trial, low, high):
    """Suggests either no depth limit or a max_depth between low and high."""

    params = {
        'limit_max_depth': trial.suggest_categorical(
            'limit_max_depth', [True, False]
        )
    }

    if params['limit_max_depth']:
        params['max_depth'] = trial.suggest_int('max_depth', low, high)

    return params


def max_depth_from(params):
    """Returns the max_depth value of the params (None = no limit)."""

    return params['max_depth'] if params['limit_max_depth'] else None


# Logistic regression
def suggest_logistic_regression(trial):
    return {
        'C': trial.suggest_float('C', 1e-3, 1e2, log=True),
        'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
        'class_weight': trial.suggest_categorical(
            'class_weight', [None, 'balanced']
        )
    }


def build_logistic_regression(params):
    # scikit-learn 1.8+ replaces penalty with l1_ratio (1 = L1, 0 = L2)
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(
            C=params['C'],
            l1_ratio=1.0 if params['penalty'] == 'l1' else 0.0,
            class_weight=params['class_weight'],
            solver='saga',
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ])


# Decision tree
def suggest_decision_tree(trial):
    return {
        **suggest_max_depth(trial, 2, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 50),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 50),
        'criterion': trial.suggest_categorical(
            'criterion', ['gini', 'entropy']
        ),
        'class_weight': trial.suggest_categorical(
            'class_weight', [None, 'balanced']
        )
    }


def build_decision_tree(params):
    return Pipeline([
        ('model', DecisionTreeClassifier(
            max_depth=max_depth_from(params),
            min_samples_split=params['min_samples_split'],
            min_samples_leaf=params['min_samples_leaf'],
            criterion=params['criterion'],
            class_weight=params['class_weight'],
            random_state=RANDOM_STATE
        ))
    ])


# Random forest
def suggest_random_forest(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        **suggest_max_depth(trial, 3, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 50),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 50),
        'max_features': trial.suggest_categorical(
            'max_features', ['sqrt', 'log2']
        ),
        'class_weight': trial.suggest_categorical(
            'class_weight', [None, 'balanced']
        )
    }


def build_random_forest(params):
    return Pipeline([
        ('model', RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=max_depth_from(params),
            min_samples_split=params['min_samples_split'],
            min_samples_leaf=params['min_samples_leaf'],
            max_features=params['max_features'],
            class_weight=params['class_weight'],
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])


# XGBoost (y is already encoded as 0/1/2)
def suggest_xgboost(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 100, 600, step=50),
        'max_depth': trial.suggest_int('max_depth', 2, 10),
        'learning_rate': trial.suggest_float(
            'learning_rate', 0.01, 0.3, log=True
        ),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True)
    }


def build_xgboost(params):
    return Pipeline([
        ('model', XGBClassifier(
            **params,
            objective='multi:softprob',
            eval_metric='mlogloss',
            tree_method='hist',
            random_state=RANDOM_STATE
        ))
    ])


# KNN (has no random_state: it is deterministic)
def suggest_knn(trial):
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, 150),
        'weights': trial.suggest_categorical(
            'weights', ['uniform', 'distance']
        ),
        'p': trial.suggest_categorical('p', [1, 2])
    }


def build_knn(params):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsClassifier(
            n_neighbors=params['n_neighbors'],
            weights=params['weights'],
            p=params['p']
        ))
    ])


# SVM
def suggest_svm(trial):
    params = {
        'C': trial.suggest_float('C', 1e-3, 1e1, log=True),
        'kernel': trial.suggest_categorical('kernel', ['rbf', 'linear']),
        'class_weight': trial.suggest_categorical(
            'class_weight', [None, 'balanced']
        )
    }

    # gamma is only used with the RBF kernel. After StandardScaler, 'scale'
    # and 'auto' are equivalent, so a numeric range is used.
    if params['kernel'] == 'rbf':
        params['gamma'] = trial.suggest_float('gamma', 1e-4, 1.0, log=True)

    return params


def build_svm(params):
    # probability is left at its default (False): it is deprecated in
    # scikit-learn 1.9 and predict_proba is not used
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVC(
            C=params['C'],
            kernel=params['kernel'],
            gamma=params.get('gamma', 'scale'),
            class_weight=params['class_weight'],
            cache_size=1000,
            random_state=RANDOM_STATE
        ))
    ])


MODELS = {
    'logistic_regression': {
        'suggest_params': suggest_logistic_regression,
        'build_pipeline': build_logistic_regression
    },
    'decision_tree': {
        'suggest_params': suggest_decision_tree,
        'build_pipeline': build_decision_tree
    },
    'random_forest': {
        'suggest_params': suggest_random_forest,
        'build_pipeline': build_random_forest
    },
    'xgboost': {
        'suggest_params': suggest_xgboost,
        'build_pipeline': build_xgboost
    },
    'knn': {
        'suggest_params': suggest_knn,
        'build_pipeline': build_knn
    },
    # SVM temporarily disabled by advisor's decision (17/11/2026) due to
    # high computational cost (~40–44 hours).
    # Implementation retained for future use.
    # 'svm': {
    #     'suggest_params': suggest_svm,
    #     'build_pipeline': build_svm,
    #     'n_trials': 20,
    #     'inner_folds': 5
    # }
}


def build_study_name(base_name, model_name, scenario, fold):
    """
    Returns the Optuna study name: knn__completo__fold3 for the final
    base (no base name, as in the studies already saved) and
    model_base__knn__desempenho__fold3 for the model base.
    """

    study_name = f'{model_name}__{scenario}__fold{fold}'

    if base_name == DEFAULT_BASE:
        return study_name

    return f'{base_name}_base__{study_name}'


def build_output_file(base_name, model_name, scenario):
    """
    Returns the results CSV of an execution: one per model for the final
    base (both scenarios together, scenario is None) and one per scenario
    and model for the model base.
    """

    if base_name == DEFAULT_BASE:
        return RESULTS_TABLES_DIR / f'experiment_results_{model_name}.csv'

    return RESULTS_TABLES_DIR / (
        f'{base_name}_base_experiment_results_{scenario}_{model_name}.csv'
    )


def compute_metrics(y_true, y_pred):
    """Computes the 5 evaluation metrics on the outer test fold."""

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(
            y_true, y_pred, average='macro', zero_division=0
        ),
        'recall_macro': recall_score(
            y_true, y_pred, average='macro', zero_division=0
        ),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'mcc': matthews_corrcoef(y_true, y_pred)
    }


def tune_hyperparameters(model, X_train, y_train, n_trials, study_name):
    """
    Runs the Optuna search on the outer training set, scoring each trial
    by the mean macro F1 of the inner folds. Returns the best params.
    """

    inner_cv = StratifiedKFold(
        n_splits=model.get('inner_folds', INNER_FOLDS),
        shuffle=True,
        random_state=RANDOM_STATE
    )

    def objective(trial):
        pipeline = model['build_pipeline'](model['suggest_params'](trial))

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=inner_cv,
            scoring='f1_macro',
            n_jobs=-1
        )

        return scores.mean()

    STUDIES_DB.parent.mkdir(parents=True, exist_ok=True)

    # load_if_exists=True: an interrupted fold resumes saved trials and runs
    # only the remaining ones up to n_trials.
    # To restart a fold, delete its study first:
    # optuna.delete_study(study_name=..., storage=f'sqlite:///{STUDIES_DB}')
    study = optuna.create_study(
        study_name=study_name,
        storage=f'sqlite:///{STUDIES_DB}',
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        load_if_exists=True
    )

    completed_trials = len(study.get_trials(
        deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]
    ))

    # On resume, the same seed would repeat the first trials, so the seed is
    # shifted.
    # A resumed study is valid but not identical to an uninterrupted one; a
    # new study keeps seed RANDOM_STATE.
    if completed_trials:
        study.sampler = optuna.samplers.TPESampler(
            seed=RANDOM_STATE + completed_trials
        )

    study.optimize(objective, n_trials=max(n_trials - completed_trials, 0))

    return study.best_params


def run_nested_cv(
    model_name,
    scenario,
    X,
    y,
    outer_splits,
    n_trials=None,
    base_name=DEFAULT_BASE
):
    """
    Runs the nested cross-validation of one model on one scenario and
    returns one result row per outer fold. n_trials=None uses the model's.
    base_name only enters the name of the Optuna studies.
    """

    model = MODELS[model_name]
    n_trials = n_trials or model.get('n_trials', N_TRIALS)
    fold_results = []

    for fold, (train_index, test_index) in enumerate(outer_splits, start=1):

        fold_start = time.perf_counter()

        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        best_params = tune_hyperparameters(
            model, X_train, y_train, n_trials,
            study_name=build_study_name(
                base_name, model_name, scenario, fold
            )
        )

        # Refit on the whole outer training set, then test on unseen data
        pipeline = model['build_pipeline'](best_params)
        pipeline.fit(X_train, y_train)

        metrics = compute_metrics(y_test, pipeline.predict(X_test))

        fold_time = time.perf_counter() - fold_start

        fold_results.append({
            'model': model_name,
            'scenario': scenario,
            'outer_fold': fold,
            **metrics,
            'best_params': json.dumps(best_params),
            'fold_time_seconds': round(fold_time, 1)
        })

        logger.info(
            f'[{scenario}] Outer fold {fold}/{len(outer_splits)} '
            f'- {fold_time:.1f} s | '
            + ' | '.join(f'{name}: {metrics[name]:.4f}' for name in METRICS)
        )
        logger.info(f'[{scenario}] Best params: {best_params}')

    return fold_results


def summarize_results(results):
    """Prints the mean and standard deviation of each metric per scenario."""

    print('\n' + '=' * 70)
    print('SUMMARY (mean +- std over the outer folds)')
    print('=' * 70)

    for scenario, scenario_results in results.groupby('scenario', sort=False):

        print(f'\n{scenario}:')

        for metric in METRICS:
            print(
                f'  {metric:<16} {scenario_results[metric].mean():.4f} '
                f'+- {scenario_results[metric].std():.4f}'
            )


# MAIN FUNCTION
def run_experiments(
    model_name='logistic_regression',
    n_trials=None,
    base_name=DEFAULT_BASE,
    scenario=None
):
    """
    Runs the nested cross-validation of one model, saves the per-fold
    results and returns them. The final base runs its two scenarios; the
    model base, only the given one.
    """

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Tuning budget of this model (n_trials=None uses the model's own)
    n_trials = n_trials or MODELS[model_name].get('n_trials', N_TRIALS)
    inner_folds = MODELS[model_name].get('inner_folds', INNER_FOLDS)

    y, X_scenarios = prepare_modeling_data(base_name, scenario)

    # Same outer folds for every scenario of the base: the split depends
    # only on y and on the number of rows, so any scenario will do
    first_scenario = next(iter(X_scenarios.values()))
    outer_cv = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    outer_splits = list(outer_cv.split(first_scenario, y))

    all_results = []

    for name, X in X_scenarios.items():

        logger.info(
            f'MODEL {model_name} - SCENARIO {name} '
            f'({X.shape[1]} features) | trials: {n_trials} | '
            f'inner folds: {inner_folds}'
        )

        scenario_start = time.perf_counter()

        all_results += run_nested_cv(
            model_name, name, X, y, outer_splits, n_trials, base_name
        )

        scenario_time = time.perf_counter() - scenario_start

        logger.info(
            f'[{name}] Total time: {scenario_time:.1f} s '
            f'({scenario_time / 60:.1f} min)'
        )

    results = pd.DataFrame(all_results)

    output_file = build_output_file(base_name, model_name, scenario)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results[
        ['model', 'scenario', 'outer_fold'] + METRICS
        + ['best_params', 'fold_time_seconds']
    ].to_csv(output_file, index=False, encoding='utf-8-sig')

    summarize_results(results)

    logger.info(f'Results saved to: {output_file}')

    return results


# RUN ON ITS OWN (from the project root)
# argparse validates model names against MODELS and lists available models
# in --help and error messages.
if __name__ == '__main__':

    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT
    )

    parser = argparse.ArgumentParser(
        description='Runs the nested cross-validation of one model.'
    )
    parser.add_argument(
        'model_name',
        nargs='?',
        default='logistic_regression',
        choices=list(MODELS),
        help='model to run (default: logistic_regression)'
    )
    parser.add_argument(
        '--base',
        choices=list(BASES),
        default=DEFAULT_BASE,
        help=f'input base (default: {DEFAULT_BASE})'
    )
    parser.add_argument(
        '--scenario',
        choices=list(MODEL_SCENARIOS),
        help='attribute scenario (model base only, required there)'
    )
    arguments = parser.parse_args()

    try:
        check_options(arguments.base, arguments.scenario)
    except ValueError as error:
        parser.error(str(error))

    run_experiments(
        arguments.model_name,
        base_name=arguments.base,
        scenario=arguments.scenario
    )
