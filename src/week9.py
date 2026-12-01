"""Week 9 controlled gradient-boosting experiment."""
from importlib import import_module
from importlib.metadata import version
import json
from time import perf_counter
from urllib.parse import quote

import geopandas as gpd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from src import avm, experiments
from src.evaluation import METRICS, metric_rows, regression_metrics, training_price_bands
from src.features import DISTRICTS, engineer, spatial_join
from src.week8 import load_model, sha256

SEED = 42
WORKERS = 2
BASELINE = 'Week 7 Random Forest'
BASELINE_PATH = 'outputs/week07/selected_model_private.joblib'
SPLITS = ('train', 'validation')
TRIALS = 8
RANGES = {
    'HistGradientBoosting': dict(
        max_iter=[250, 450, 700], max_depth=[6, 10, None],
        max_leaf_nodes=[31, 63, 127], learning_rate=[.025, .05, .09],
        min_samples_leaf=[10, 20, 40], max_features=[.75, 1.0],
        l2_regularization=[0., 1., 10.]),
    'XGBoost': dict(
        n_estimators=[350, 650, 950], max_depth=[4, 6, 9],
        learning_rate=[.025, .05, .09], min_child_weight=[3, 10, 25],
        subsample=[.8, 1.], colsample_bytree=[.75, 1.],
        reg_alpha=[0., 10.], reg_lambda=[1., 10., 40.]),
    'LightGBM': dict(
        n_estimators=[350, 650, 950], max_depth=[6, 10, -1],
        num_leaves=[31, 63, 127], learning_rate=[.025, .05, .09],
        min_child_samples=[10, 20, 40], subsample=[.8, 1.],
        colsample_bytree=[.75, 1.], reg_alpha=[0., 10.],
        reg_lambda=[0., 10., 40.]),
}


def estimators():
    available = {'HistGradientBoosting': HistGradientBoostingRegressor(
        random_state=SEED, early_stopping=False)}
    unavailable = {}
    options = [
        ('XGBoost', 'xgboost', 'XGBRegressor',
         dict(tree_method='hist', objective='reg:squarederror')),
        ('LightGBM', 'lightgbm', 'LGBMRegressor',
         dict(deterministic=True, force_col_wise=True, subsample_freq=1, verbosity=-1)),
    ]
    for name, module, cls, settings in options:
        try:
            library = import_module(module)
        except (ImportError, OSError) as error:
            unavailable[name] = str(error)
            continue
        available[name] = getattr(library, cls)(
            random_state=SEED, n_jobs=WORKERS, **settings)
    return available, unavailable


def prepare(frame, numeric, categorical):
    return experiments.inputs(frame, numeric, categorical), frame[avm.TARGET].to_numpy(dtype=float)


def feature_name(transformer, feature):
    return f'{transformer}__{quote(feature, safe="")}'


def boosting_pipeline(name, model, numeric, categorical):
    pipeline = avm.build_pipeline(numeric, categorical).set_params(
        model=model, preprocess__verbose_feature_names_out=feature_name)
    if name == 'HistGradientBoosting':
        pipeline.set_params(
            preprocess__categorical__encode=OrdinalEncoder(
                handle_unknown='use_encoded_value', unknown_value=np.nan,
                max_categories=100, min_frequency=25),
            model__categorical_features=[feature_name('categorical', key) for key in categorical])
    else:
        pipeline.set_params(preprocess__categorical__encode__sparse_output=False)
    pipeline['preprocess'].set_output(transform='pandas')
    return pipeline


def rolling_folds(train, numeric, categorical):
    months = train[avm.DATE_COL].dt.to_period('M')
    periods = sorted(months.unique())
    assert list(map(str, periods)) == ['2025-12', '2026-01', '2026-02', '2026-03']
    for period in periods[1:]:
        chunks, bounds = avm.price_outlier_filter({
            'train': train.loc[months < period],
            'validation': train.loc[months == period],
        })
        assert chunks['train'][avm.DATE_COL].max() < chunks['validation'][avm.DATE_COL].min()
        yield str(period), bounds, *(prepare(chunks[split], numeric, categorical) for split in SPLITS)


def search(name, pipeline, folds):
    rows = []
    candidates = list(ParameterSampler(RANGES[name], n_iter=TRIALS, random_state=SEED))
    for trial, params in enumerate(candidates, start=1):
        for period, bounds, (x_train, y_train), (x_valid, y_valid) in folds:
            model = clone(pipeline).set_params(**{f'model__{k}': v for k, v in params.items()})
            print(f'{name}: trial {trial}/{TRIALS}, validating {period} '
                  f'(fitting on {len(y_train):,} earlier sales)', flush=True)
            start = perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            predicted = model.predict(x_valid)
            predict_seconds = perf_counter() - start
            rows.append(dict(model=name, trial=trial, validation_month=period,
                             parameters=json.dumps(params, sort_keys=True),
                             training_rows=len(y_train), fit_seconds=fit_seconds,
                             prediction_seconds=predict_seconds,
                             price_min=bounds['train_price_min'],
                             price_max=bounds['train_price_max'],
                             **regression_metrics(y_valid, predicted)))
        print(f'{name}: completed trial {trial}/{TRIALS}', flush=True)
    results = pd.DataFrame(rows)
    averages = results.groupby('trial')[METRICS].mean().add_prefix('cv_mean_').reset_index()
    winner = averages.sort_values(['cv_mean_MAE_USD', 'cv_mean_MdAPE_pct', 'trial']).iloc[0]
    trial = int(winner.trial)
    results['selected'] = results.trial.eq(trial)
    return results.merge(averages, on='trial'), candidates[trial - 1]


def large_errors(actual, predicted):
    error = np.abs(predicted - actual)
    return dict(P90_absolute_error_USD=np.quantile(error, .90),
                P95_absolute_error_USD=np.quantile(error, .95),
                over_25_pct_error_pct=100 * np.mean(error / actual > .25))


def add_deltas(table, keys):
    metrics = list(METRICS) + ['bias_USD']
    if 'P90_absolute_error_USD' in table:
        metrics += list(large_errors(np.array([1.]), np.array([1.])))
    reference = table.loc[table.model == BASELINE, keys + metrics]
    comparison = table.merge(reference, on=keys, suffixes=('', '_rf'), validate='many_to_one')
    for metric in metrics:
        comparison[f'delta_vs_rf_{metric}'] = comparison[metric] - comparison.pop(f'{metric}_rf')
    return comparison


def evaluate(model, name, frames, prepared, audit, bands, fit_seconds):
    rows, band_rows, group_rows, predictions = [], [], [], {}
    for split, (features, actual) in prepared.items():
        start = perf_counter()
        predicted = model.predict(features)
        predict_seconds = perf_counter() - start
        bounds = audit['bounds']
        bounded = (actual >= bounds['train_price_min']) & (actual <= bounds['train_price_max'])
        assert bounded.sum() == bounds['rows_after_outlier_filter'][split]
        predictions[split] = {'actual': actual, 'predicted': predicted, 'bounded': bounded}
        for population, mask in [('bounded', bounded), ('all_cleaned', np.ones(len(actual), bool))]:
            identity = dict(model=name, split=split, population=population)
            by_band = metric_rows(actual[mask], predicted[mask], bands)
            band_rows.extend(dict(**identity, **row) for row in by_band[1:])
            rows.append(dict(**identity, **{k: v for k, v in by_band[0].items() if k != 'price_band'},
                             **large_errors(actual[mask], predicted[mask]),
                             fit_seconds=fit_seconds, prediction_seconds_all_rows=predict_seconds,
                             rows_timed=len(actual)))
            if split == 'validation':
                for geography in ['CountyOrParish', *DISTRICTS]:
                    groups = frames[split].loc[mask, geography].fillna('(missing)').to_numpy()
                    for label, n in pd.Series(groups).value_counts().items():
                        if n >= 50:
                            members = groups == label
                            group_rows.append(dict(**identity, geography=geography, region=label,
                                                   **regression_metrics(actual[mask][members],
                                                                        predicted[mask][members])))
    return rows, band_rows, group_rows, predictions


def selection(comparison, bands, geography):
    bounded = comparison.loc[(comparison.split == 'validation') &
                             (comparison.population == 'bounded')].copy()
    baseline = bounded.set_index('model').loc[BASELINE]
    candidates = bounded.loc[bounded.model != BASELINE].copy()
    for metric in ['MAE_USD', 'MdAPE_pct', 'RMSE_USD', 'P90_absolute_error_USD']:
        candidates[f'{metric}_improvement_pct'] = -100 * candidates[f'delta_vs_rf_{metric}'] / baseline[metric]
    candidates['passes_accuracy_gate'] = (
        candidates.MAE_USD_improvement_pct.ge(1) & candidates.MdAPE_pct_improvement_pct.ge(1) &
        candidates.RMSE_USD_improvement_pct.ge(-1) & candidates.P90_absolute_error_USD_improvement_pct.ge(-1))
    april_bands = bands.loc[(bands.split == 'validation') & (bands.population == 'bounded')]
    county = geography.loc[(geography.population == 'bounded') & (geography.geography == 'CountyOrParish')]
    for key, rows in [('price_bands', april_bands), ('county_groups', county)]:
        wins = rows.assign(win=rows.delta_vs_rf_MAE_USD.lt(0)).groupby('model').win.agg(['sum', 'size'])
        candidates[f'{key}_MAE_wins'] = candidates.model.map(wins['sum'])
        candidates[f'{key}_reported'] = candidates.model.map(wins['size'])
    candidates['passes_stability_gate'] = (
        candidates.price_bands_MAE_wins.ge(2) &
        (2 * candidates.county_groups_MAE_wins).ge(candidates.county_groups_reported))
    candidates['passes_both_gates'] = candidates.passes_accuracy_gate & candidates.passes_stability_gate
    rank_metrics = ['MAE_USD', 'MdAPE_pct', 'RMSE_USD']
    candidates['balanced_rank'] = candidates[rank_metrics].rank().mean(axis=1)
    candidates = candidates.sort_values(
        ['passes_both_gates', 'balanced_rank', 'prediction_seconds_all_rows', 'model'],
        ascending=[False, True, True, True])
    best = candidates.iloc[0]
    return candidates, dict(best_booster=best.model,
                            recommended=best.model if best.passes_both_gates else BASELINE)


def plot_results(out, comparison, bands, predictions):
    april = comparison.loc[(comparison.split == 'validation') &
                           (comparison.population == 'bounded')].set_index('model')
    figure, axes = plt.subplots(1, 3, figsize=(13, 5), layout='constrained')
    for axis, metric, label in zip(axes, ['MAE_USD', 'RMSE_USD', 'MdAPE_pct'],
                                   ['MAE ($)', 'RMSE ($)', 'MdAPE (%)']):
        april[metric].plot.barh(ax=axis, color='#277289')
        axis.set_xlabel(label)
        axis.set_ylabel('')
        axis.ticklabel_format(axis='x', style='plain')
    figure.suptitle('April 2026 validation · bounded sales')
    figure.savefig(out/'april_model_comparison.png', dpi=160)
    plt.close(figure)

    chosen = bands.loc[(bands.split == 'validation') & (bands.population == 'bounded')]
    price_order = ['Lower-priced', 'Mid-range', 'Upper-mid-range', 'Luxury']
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for axis, metric, label in zip(axes, ['MAE_USD', 'MdAPE_pct'], ['MAE ($)', 'MdAPE (%)']):
        chosen.pivot(index='price_band', columns='model', values=metric).loc[price_order].plot(ax=axis, marker='o')
        axis.set_xlabel('')
        axis.set_ylabel(label)
    figure.suptitle('April validation errors by actual sale-price band · bounded sales')
    figure.savefig(out/'april_price_band_errors.png', dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, len(predictions), figsize=(4 * len(predictions), 7),
                                squeeze=False, layout='constrained')
    for index, (name, splits) in enumerate(predictions.items()):
        data = splits['validation']
        actual, predicted = (data[key][data['bounded']] / 1e6 for key in ('actual', 'predicted'))
        limit = max(actual.max(), predicted.max())
        axis = axes[0, index]
        axis.hexbin(actual, predicted, gridsize=36, bins='log', mincnt=1,
                    extent=(0, limit, 0, limit), cmap='viridis')
        axis.plot([0, limit], [0, limit], color='grey', linewidth=1)
        axis.set(xlabel='Actual ($M)', ylabel='Predicted ($M)', title=name)
        axis = axes[1, index]
        errors = np.sort(np.abs(predicted - actual))
        axis.plot(errors, np.arange(1, len(errors) + 1) / len(errors), color='#277289')
        axis.set(xlabel='Absolute error ($M)', ylabel='Share at or below error')
    for axis in axes[0]:
        axis.set(xlim=(0, 10), ylim=(0, 10))
    axes[1, 0].sharex(axes[1, -1])
    error_max = max(axis.get_xlim()[1] for axis in axes[1])
    for axis in axes[1]:
        axis.set(xlim=(0, error_max), ylim=(0, 1))
    figure.suptitle('April predictions and absolute error distributions · bounded sales')
    figure.savefig(out/'april_predictions_and_errors.png', dpi=160)
    plt.close(figure)


def run(root):
    week8 = json.loads((root/'outputs/week08/verification.json').read_text(encoding='utf-8'))
    assert week8['status'] == 'passed' and week8['selection']['selected_model_id'].startswith('W07 ')
    historical = {name: digest for key in ('historical_hashes', 'source_hashes', 'output_hashes')
                  for name, digest in week8[key].items()
                  if not name.startswith('outputs/week09/') and name != 'docs/WEEK9_RESULTS.md'}
    for name, digest in historical.items():
        assert sha256(root/name) == digest, f'Prior artifact differs: {name}'
    specs = pd.read_csv(root/'outputs/week08/model_inventory.csv')
    spec = specs.loc[specs.artifact == BASELINE_PATH].iloc[0]
    assert sha256(root/BASELINE_PATH) == spec.sha256
    artifact, numeric, categorical = load_model(root, spec)
    reference = artifact['pipeline']
    out = root/'outputs/week09'
    out.mkdir(parents=True, exist_ok=True)
    splits, bounded, audit = experiments.load_splits(root)
    bands = training_price_bands(splits['train'][avm.TARGET])
    polygons = gpd.read_file(root/'data/external/school_districts/districts_2024_25.geojson')
    frames, coverage = {}, {}
    for split in SPLITS:
        frames[split], coverage[split] = spatial_join(engineer(splits[split], valuation_year=2026), polygons)
    folds = list(rolling_folds(frames['train'], numeric, categorical))
    x_train, y_train = prepare(frames['train'].loc[bounded['train'].index], numeric, categorical)
    available, unavailable = estimators()
    print(f'Search families: {", ".join(available)}', flush=True)
    studies, models, best_params = [], {BASELINE: (reference, None)}, {}
    with threadpool_limits(limits=WORKERS):
        for name, estimator in available.items():
            pipeline = boosting_pipeline(name, estimator, numeric, categorical)
            results, params = search(name, pipeline, folds)
            studies.append(results)
            best_params[name] = dict(fixed=estimator.get_params(), tuned=params)
            start = perf_counter()
            fitted = pipeline.set_params(**{f'model__{k}': v for k, v in params.items()}).fit(x_train, y_train)
            models[name] = fitted, perf_counter() - start
        search_results = pd.concat(studies, ignore_index=True)
        search_results.to_csv(out/'hyperparameter_search.csv', index=False)
        # Only construct the April model inputs after every family configuration is frozen.
        prepared = {split: prepare(frames[split], numeric, categorical) for split in SPLITS}
        metrics, band_metrics, regional_metrics, predictions, artifacts = [], [], [], {}, {}
        for name, (model, fit_seconds) in models.items():
            overall, by_band, regions, predictions[name] = evaluate(
                model, name, frames, prepared, audit, bands, fit_seconds)
            metrics.extend(overall)
            band_metrics.extend(by_band)
            regional_metrics.extend(regions)
            if name != BASELINE:
                # The archival Week 8 runner discovers *.joblib throughout outputs.
                path = out/'models_private'/f'{name.lower()}_pipeline.pkl'
                path.parent.mkdir(exist_ok=True)
                joblib.dump(dict(pipeline=model, numeric=numeric, categorical=categorical,
                                 bounds=audit['bounds'], valuation_year=2026), path, compress=3)
                loaded = joblib.load(path)['pipeline']
                x_validation, _ = prepared['validation']
                np.testing.assert_allclose(loaded.predict(x_validation.iloc[:32]),
                                           predictions[name]['validation']['predicted'][:32])
                artifacts[name] = dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size)
            else:
                artifacts[name] = dict(path=BASELINE_PATH, bytes=(root/BASELINE_PATH).stat().st_size)
    comparison = add_deltas(pd.DataFrame(metrics), ['split', 'population'])
    by_band = add_deltas(pd.DataFrame(band_metrics), ['split', 'population', 'price_band'])
    geography = add_deltas(pd.DataFrame(regional_metrics), ['split', 'population', 'geography', 'region'])
    previous = pd.read_csv(root/'outputs/week08/metrics_summary.csv')
    for row in comparison.loc[comparison.model == BASELINE].itertuples():
        match = previous.loc[(previous.model_id == spec.model_id) & (previous.split == row.split) &
                             (previous.population == row.population) & (previous.price_band == 'All')].iloc[0]
        assert row.n == match.n
        for metric in METRICS + ['bias_USD']:
            np.testing.assert_allclose(getattr(row, metric), match[metric], rtol=1e-8, atol=1e-6)
    assessment, decision = selection(comparison, by_band, geography)
    for name, table in [('model_comparison', comparison), ('price_band_comparison', by_band),
                        ('geographic_comparison', geography), ('candidate_assessment', assessment)]:
        table.to_csv(out/f'{name}.csv', index=False)
    plot_results(out, comparison, by_band, predictions)
    packages = ['scikit-learn', 'numpy', 'pandas', 'geopandas']
    packages += [name.lower() for name in available if name != 'HistGradientBoosting']
    metadata = dict(seed=SEED, workers=WORKERS, trials_per_family=TRIALS, ranges=RANGES,
                    best_parameters=best_params, unavailable=unavailable,
                    packages={package: version(package) for package in packages},
                    features=dict(numeric=numeric, categorical=categorical),
                    bounds=audit['bounds'], price_bands=bands, coverage=coverage,
                    artifacts=artifacts, decision=decision)
    # Some optional estimators expose NaN as a default missing-value parameter.
    for settings in best_params.values():
        for key, value in settings['fixed'].items():
            if isinstance(value, float) and not np.isfinite(value):
                settings['fixed'][key] = str(value)
    avm._json_dump(out/'search_configuration.json', metadata)
    from src.week9_report import write_report
    write_report(root, comparison, by_band, geography, search_results, assessment, metadata)
    for name, digest in historical.items():
        assert sha256(root/name) == digest, f'Prior artifact changed: {name}'
    files = [p for p in out.rglob('*') if p.is_file() and p.name != 'verification.json']
    files += [root/'docs/WEEK9_RESULTS.md']
    avm._json_dump(out/'verification.json', dict(
        status='passed', search_fits=len(search_results), final_refits=len(available),
        evaluated_models=len(models), verified_prior_files=len(historical),
        baseline_reproduced=True, may_predictions=0,
        hashes={p.relative_to(root).as_posix(): sha256(p) for p in sorted(files)}))
    print(f'Week 9 complete: {decision}', flush=True)
