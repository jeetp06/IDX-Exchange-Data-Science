"""Re-score saved Week 9 pipelines and verify the generated deliverables."""
import json
from pathlib import Path
import sys

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import experiments
from src.evaluation import METRICS, metric_rows, regression_metrics
from src.features import engineer, spatial_join
from src.week8 import sha256
from src.week9 import BASELINE, SPLITS, WORKERS, large_errors, prepare, selection


def verify(root=ROOT):
    out = root/'outputs/week09'
    manifest = json.loads((out/'verification.json').read_text(encoding='utf-8'))
    config = json.loads((out/'search_configuration.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'passed' and manifest['may_predictions'] == 0
    for name, digest in manifest['hashes'].items():
        assert sha256(root/name) == digest, name
        if name.endswith('.png'):
            with Image.open(root/name) as figure:
                figure.verify()
    comparison = pd.read_csv(out/'model_comparison.csv')
    bands = pd.read_csv(out/'price_band_comparison.csv')
    geography = pd.read_csv(out/'geographic_comparison.csv')
    assessment, decision = selection(comparison, bands, geography)
    pd.testing.assert_frame_equal(
        assessment.reset_index(drop=True), pd.read_csv(out/'candidate_assessment.csv'),
        check_dtype=False)
    assert decision == config['decision']
    studies = pd.read_csv(out/'hyperparameter_search.csv')
    assert len(studies) == manifest['search_fits']
    assert set(studies.validation_month) == {'2026-01', '2026-02', '2026-03'}
    assert set(studies.model) == set(config['best_parameters'])
    for name, trials in studies.groupby('model'):
        assert trials.groupby('trial').size().eq(3).all()
        assert trials.trial.nunique() == config['trials_per_family']
        averages = trials.groupby('trial')[['MAE_USD', 'MdAPE_pct']].mean()
        for metric in averages.columns:
            np.testing.assert_allclose(trials[f'cv_mean_{metric}'], trials.trial.map(averages[metric]))
        winner = averages.sort_values(['MAE_USD', 'MdAPE_pct'], kind='stable').index[0]
        assert trials.selected.equals(trials.trial.eq(winner))
        assert json.loads(trials.loc[trials.selected, 'parameters'].iloc[0]) == config['best_parameters'][name]['tuned']

    splits, bounded, _ = experiments.load_splits(root)
    polygons = gpd.read_file(root/'data/external/school_districts/districts_2024_25.geojson')
    prepared = {}
    for split in SPLITS:
        frame, _ = spatial_join(engineer(splits[split], valuation_year=2026), polygons)
        features, actual = prepare(frame, **config['features'])
        prepared[split] = features, actual, frame.index.isin(bounded[split].index)
    assert len(comparison) == 4 * manifest['evaluated_models']
    assert not comparison.duplicated(['model', 'split', 'population']).any()
    assert set(config['artifacts']) == set(config['best_parameters']) | {BASELINE}
    with threadpool_limits(limits=WORKERS):
        for name, info in config['artifacts'].items():
            model = joblib.load(root/info['path'])['pipeline']
            for split, (features, actual, inside) in prepared.items():
                prediction = model.predict(features)
                for population, mask in [('bounded', inside), ('all_cleaned', np.ones(len(actual), bool))]:
                    tail = large_errors(actual[mask], prediction[mask])
                    result = {**regression_metrics(actual[mask], prediction[mask]), **tail}
                    row = comparison.loc[(comparison.model == name) & (comparison.split == split) &
                                         (comparison.population == population)].iloc[0]
                    assert result['n'] == row.n
                    for metric in METRICS + ['bias_USD', *tail]:
                        np.testing.assert_allclose(result[metric], row[metric], rtol=1e-8, atol=1e-6)
                    saved_bands = bands.loc[(bands.model == name) & (bands.split == split) &
                                            (bands.population == population)].set_index('price_band')
                    for band in metric_rows(actual[mask], prediction[mask], config['price_bands'])[1:]:
                        saved = saved_bands.loc[band['price_band']]
                        assert band['n'] == saved.n
                        for metric in METRICS + ['bias_USD']:
                            np.testing.assert_allclose(band[metric], saved[metric], rtol=1e-8, atol=1e-6)
    print(f"PASS: {manifest['search_fits']} fold fits, {len(comparison)} re-scored model rows, "
          f"artifact hashes, charts, and Week 10 choice ({decision['recommended']})")


if __name__ == '__main__':
    verify()
