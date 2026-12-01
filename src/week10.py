"""Freeze a candidate on April, then evaluate it on May without refitting."""
import json
from statistics import median
from time import perf_counter

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src import avm, experiments
from src.evaluation import METRICS, assign_price_bands, regression_metrics
from src.features import DISTRICTS, engineer, spatial_join
from src.week7 import permutation, subgroup_table, summarize_permutation
from src.week8 import sha256
from src.week9 import BASELINE, add_deltas, evaluate, prepare, selection

CANDIDATES = (BASELINE, 'HistGradientBoosting', 'LightGBM')
SEEDS = (42, 77, 123)
MIN_GROUP = 50
DISTRICT_FILE = 'data/external/school_districts/districts_2024_25.geojson'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def subgroup_analysis(frame, prediction, bounds, bands, split):
    errors = frame[['CountyOrParish', *DISTRICTS]].copy()
    errors['actual'] = frame[avm.TARGET]
    errors['predicted'] = prediction
    errors['price_band'] = assign_price_bands(errors.actual, bands)
    for column, source, cuts in [
        ('property_age_years', 'PropertyAge', [0, 20, 40, 60, 80, np.inf]),
        ('living_area_sqft', 'LivingArea', [0, 1000, 1500, 2000, 3000, np.inf]),
        ('lot_size_sqft', 'LotSizeSquareFeet', [0, 3000, 6000, 10000, 20000, np.inf]),
    ]:
        labels = [f'{lo:g}–<{hi:g}' if np.isfinite(hi) else f'{lo:g}+' for lo, hi in zip(cuts, cuts[1:])]
        values = frame[source].where(frame[source].gt(0)) if source == 'LotSizeSquareFeet' else frame[source]
        errors[column] = pd.cut(values, cuts, labels=labels, right=False)
    results = []
    inside = errors.actual.between(bounds['train_price_min'], bounds['train_price_max'])
    for population, group in [('bounded', errors.loc[inside]), ('all_cleaned', errors)]:
        for key in errors.columns.difference(['actual', 'predicted']):
            subgroup = subgroup_table(group, key, minimum=MIN_GROUP)
            results.append(subgroup.assign(split=split, population=population, dimension=key))
        if population == 'all_cleaned':
            tail = group.assign(price_tail=np.select(
                [group.actual.lt(bounds['train_price_min']), group.actual.gt(bounds['train_price_max'])],
                ['Below lower bound', 'Above upper bound'], default='Inside bounds'))
            results.append(subgroup_table(tail, 'price_tail', minimum=MIN_GROUP).assign(
                split=split, population=population, dimension='price_tail'))
    return pd.concat(results, ignore_index=True)


def audit_data(raw, splits, frames, cleaning, coverage, features):
    locations, same_day = {}, {}
    for split, frame in splits.items():
        address = (frame.UnparsedAddress.astype('string').str.upper()
                   .str.replace(r'[^A-Z0-9 ]+', ' ', regex=True)
                   .str.replace(r'\s+', ' ', regex=True).str.strip())
        zip_code = frame.PostalCode.astype('string').str.extract(r'^(\d{5})', expand=False)
        key = (address + '|' + zip_code).where(address.ne(''))
        locations[split] = set(key.dropna())
        transactions = frame[[avm.DATE_COL, avm.TARGET]].assign(address_zip=key).dropna(subset=['address_zip'])
        groups = transactions.groupby(['address_zip', avm.DATE_COL])[avm.TARGET].agg(['size', 'nunique'])
        same_day[split] = dict(address_zip_matches=int(groups['size'].gt(1).sum()),
                               conflicting_recorded_prices=int(groups['nunique'].gt(1).sum()))
    return dict(cleaning=cleaning, coverage=coverage, features=features,
                same_day_address_zip_audit=same_day,
                repeat_address_zip_across_splits={split: len(locations['train'] & locations[split])
                                                  for split in ('validation', 'test')},
                invalid_raw_closing_dates=int(pd.to_datetime(raw[avm.DATE_COL], errors='coerce', utc=True).isna().sum()),
                missing_model_values={split: {c: int(frame[c].isna().sum()) for c in
                                             features['numeric'] + features['categorical']}
                                      for split, frame in frames.items()})


def complexity(pipeline):
    model = pipeline['model']
    if hasattr(model, 'estimators_'):
        trees = model.estimators_
        return len(trees), sum(tree.tree_.node_count for tree in trees)
    if hasattr(model, 'booster_'):
        info = model.booster_.dump_model()['tree_info']
        return len(info), sum(2 * tree['num_leaves'] - 1 for tree in info)
    predictors = [tree for iteration in model._predictors for tree in iteration]
    return len(predictors), sum(len(tree.nodes) for tree in predictors)


def run(root):
    from src.prediction import SalePricePredictor

    out = root/'outputs/week10'
    out.mkdir(parents=True, exist_ok=True)
    w9 = root/'outputs/week09'
    historical = read_json(w9/'verification.json')['hashes']
    for name, digest in historical.items():
        assert sha256(root/name) == digest, name
    config = read_json(w9/'search_configuration.json')
    features = config['features']
    numeric, categorical = features['numeric'], features['categorical']
    assert not set(numeric + categorical) & avm.FORBIDDEN_FEATURES
    splits, bounded, audit = experiments.load_splits(root)
    bands = config['price_bands']
    bounds = audit['bounds']
    assert bounds == config['bounds']
    district_path = root/DISTRICT_FILE
    district_hash = sha256(district_path)
    assert district_hash == read_json(district_path.parent/'provenance.json')['sha256']
    polygons = gpd.read_file(district_path)
    frames, coverage = {}, {}
    for split in ('train', 'validation'):
        frames[split], coverage[split] = spatial_join(engineer(splits[split], valuation_year=2026), polygons)
    prepared = {split: prepare(frame, numeric, categorical) for split, frame in frames.items()}
    x_train, y_train = prepare(frames['train'].loc[bounded['train'].index], numeric, categorical)
    x_valid, y_valid = prepare(frames['validation'].loc[bounded['validation'].index], numeric, categorical)
    models, metric_rows, band_rows, geo_rows, predictions, stability_rows = {}, [], [], [], {}, []
    with threadpool_limits(limits=2):
        for name in CANDIDATES:
            prior = config['artifacts'][name]
            artifact = joblib.load(root/prior['path'])
            assert artifact['numeric'] == numeric and artifact['categorical'] == categorical
            model = artifact['pipeline']
            assert list(model.feature_names_in_) == numeric + categorical
            models[name] = model
            rows, model_bands, regions, predictions[name] = evaluate(
                model, name, frames, prepared, audit, bands, None)
            trees, nodes = complexity(model)
            timing = []
            for _ in range(3):
                start = perf_counter()
                model.predict(prepared['validation'][0])
                timing.append(perf_counter() - start)
            for row in rows:
                row.update(tree_count=trees, node_count=nodes, serialized_bytes=prior['bytes'],
                           april_batch_median_seconds=median(timing))
            metric_rows.extend(rows)
            band_rows.extend(model_bands)
            geo_rows.extend(regions)
            print(f'Reproduced April for {name}', flush=True)

        comparison = add_deltas(pd.DataFrame(metric_rows), ['split', 'population'])
        old = pd.read_csv(w9/'model_comparison.csv').set_index(['model', 'split', 'population'])
        for row in comparison.itertuples():
            prior = old.loc[(row.model, row.split, row.population)]
            assert row.n == prior.n
            for metric in METRICS + ['bias_USD']:
                np.testing.assert_allclose(getattr(row, metric), prior[metric], rtol=1e-8, atol=1e-6)
        by_band = add_deltas(pd.DataFrame(band_rows), ['split', 'population', 'price_band'])
        geography = add_deltas(pd.DataFrame(geo_rows), ['split', 'population', 'geography', 'region'])
        assessment, choice = selection(comparison, by_band, geography)
        selected = choice['recommended']
        assert selected == config['decision']['recommended']
        model = models[selected]
        artifact_path = out/'final_pipeline.pkl'
        joblib.dump(dict(pipeline=model, **features, valuation_year=2026,
                         district_sha256=district_hash, model=selected), artifact_path, compress=3)
        selection_path = out/'selection_before_may.json'
        avm._json_dump(selection_path, dict(**choice, evidence='December–March training and April validation',
                                            artifact_sha256=sha256(artifact_path), parameters=model['model'].get_params(),
                                            candidates=list(CANDIDATES), may_used_for_selection=False))
        selection_hash = sha256(selection_path)

        for name, candidate in models.items():
            for seed in SEEDS:
                if seed == 42 or name == BASELINE:
                    prediction = candidate.predict(x_valid)
                    seconds = None
                else:
                    refit = clone(candidate).set_params(model__random_state=seed)
                    start = perf_counter()
                    refit.fit(x_train, y_train)
                    seconds = perf_counter() - start
                    prediction = refit.predict(x_valid)
                stability_rows.append(dict(model=name, seed=seed, fit_seconds=seconds,
                                           fixed_reference=name == BASELINE,
                                           **regression_metrics(y_valid, prediction)))
                print(f'Stability {name}, seed {seed}', flush=True)
        stability = pd.DataFrame(stability_rows)
        ranked = stability.groupby('seed')[['MAE_USD', 'RMSE_USD', 'MdAPE_pct']].rank().mean(axis=1)
        stability['balanced_rank'] = ranked.groupby(stability.seed).rank(method='min')
        stable_metrics = [*METRICS, 'bias_USD']
        stable_summary = stability.loc[~stability.fixed_reference].groupby('model')[stable_metrics].agg(['mean', 'std'])
        stable_summary.columns = [f'{metric}_{stat}' for metric, stat in stable_summary.columns]
        stable_summary = stable_summary.reset_index()
        importance = summarize_permutation(permutation(
            model, x_valid, y_valid, {key: [key] for key in numeric + categorical}, repeats=3))

        # May scoring starts only after the decision and selected artifact have been frozen.
        frames['test'], coverage['test'] = spatial_join(engineer(splits['test'], valuation_year=2026), polygons)
        test = prepare(frames['test'], numeric, categorical)
        test_rows, _, _, test_predictions = evaluate(
            model, selected, {'test': frames['test']}, {'test': test}, audit, bands, None)
    test_comparison = pd.DataFrame(test_rows)
    robustness = pd.concat([
        subgroup_analysis(frames[split], pred['predicted'], bounds, bands, split)
        for split, pred in [('validation', predictions[selected]['validation']),
                            ('test', test_predictions['test'])]
    ], ignore_index=True)
    tail = []
    for split, arrays in [('validation', predictions[selected]['validation']), ('test', test_predictions['test'])]:
        squared = (arrays['actual'] - arrays['predicted'])**2
        tail.append({'split': split, 'outside_count': int((~arrays['bounded']).sum()),
                     'outside_SSE_pct': 100 * squared[~arrays['bounded']].sum() / squared.sum(),
                     'largest_actual_USD': arrays['actual'].max()})
    raw, _ = avm.load_raw(root/'data/raw')
    quality = audit_data(raw, splits, frames, audit['cleaning'], coverage, features)
    predictor = SalePricePredictor(artifact_path, district_path)
    example = read_json(root/'docs/week10_example_property.json')
    example_price = predictor.predict(example)[0]
    # Verify raw inference through the same transformations on a comparable historical record.
    sample = frames['validation'].loc[frames['validation'].PostalCode.astype('string').str.fullmatch(r'[0-9]{5}', na=False)
                                      & frames['validation'].YearBuilt.between(1600, 2026)
                                      & frames['validation'].Latitude.between(32, 43)
                                      & frames['validation'].Longitude.between(-125, -113)].iloc[0]
    raw_fields = avm.NUMERIC_CANDIDATES + avm.CATEGORICAL_CANDIDATES
    record = {key: sample[key].item() if isinstance(sample[key], np.generic) else sample[key]
              for key in raw_fields if pd.notna(sample[key])}
    index = frames['validation'].index.get_loc(sample.name)
    np.testing.assert_allclose(predictor.predict(record)[0], predictions[selected]['validation']['predicted'][index])
    for name, table in {
        'final_model_comparison': comparison, 'may_retrospective': test_comparison,
        'robustness_analysis': robustness, 'seed_stability': stability,
        'seed_stability_summary': stable_summary, 'feature_importance': importance.reset_index(),
        'tail_sensitivity': pd.DataFrame(tail), 'candidate_assessment': assessment,
    }.items():
        table.to_csv(out/f'{name}.csv', index=False)
    avm._json_dump(out/'data_quality_audit.json', quality)
    from src.week10_report import deliver
    deliver(root, comparison, test_comparison, robustness, stability, stable_summary, importance,
            tail, quality, selected, predictions[selected]['validation'], test_predictions['test'], example_price)
    assert sha256(selection_path) == selection_hash
    assert sha256(artifact_path) == read_json(selection_path)['artifact_sha256']
    for name, digest in historical.items():
        assert sha256(root/name) == digest, name
    outputs = [path for path in out.rglob('*') if path.is_file() and path.name != 'verification.json']
    outputs += [root/'docs/WEEK10_RESULTS.md']
    avm._json_dump(out/'verification.json', dict(status='passed', selected=selected,
        seed_refits=int(stability.fit_seconds.notna().sum()),
        historical_files_verified=len(historical), inference_parity=True, example_price_USD=example_price,
        selection_sha256=selection_hash, hashes={p.relative_to(root).as_posix(): sha256(p) for p in outputs}))
    print(f'Week 10 verified. Selected {selected}. Example prediction: ${example_price:,.2f}', flush=True)
