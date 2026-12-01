"""Check Week 10 artifacts and reproduce inference in a new process."""
import json
from pathlib import Path
import subprocess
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
from src.evaluation import METRICS, regression_metrics
from src.features import engineer, spatial_join
from src.week8 import sha256
from src.week9 import prepare
from src.week10 import DISTRICT_FILE, read_json


def verify(root=ROOT):
    out = root/'outputs/week10'
    manifest = read_json(out/'verification.json')
    assert manifest['status'] == 'passed' and manifest['inference_parity']
    for name, digest in manifest['hashes'].items():
        assert sha256(root/name) == digest, name
        if name.endswith('.png'):
            with Image.open(root/name) as picture:
                picture.verify()
    assert len(list((out/'figures').glob('*.png'))) == 7
    for name, digest in read_json(root/'outputs/week09/verification.json')['hashes'].items():
        assert sha256(root/name) == digest, name
    selection = read_json(out/'selection_before_may.json')
    assert selection['may_used_for_selection'] is False
    assert selection['artifact_sha256'] == sha256(out/'final_pipeline.pkl')
    assert manifest['selection_sha256'] == sha256(out/'selection_before_may.json')
    may = pd.read_csv(out/'may_retrospective.csv')
    assert set(may.model) == {selection['recommended']}
    assert may.set_index('population').n.to_dict() == {'bounded': 11919, 'all_cleaned': 12020}
    artifact = joblib.load(out/'final_pipeline.pkl')
    assert artifact['district_sha256'] == sha256(root/DISTRICT_FILE)
    splits, bounded, _ = experiments.load_splits(root)
    frame, _ = spatial_join(engineer(splits['test'], valuation_year=artifact['valuation_year']),
                            gpd.read_file(root/DISTRICT_FILE))
    features, actual = prepare(frame, artifact['numeric'], artifact['categorical'])
    with threadpool_limits(limits=2):
        predicted = artifact['pipeline'].predict(features)
    masks = {'bounded': frame.index.isin(bounded['test'].index), 'all_cleaned': np.ones(len(frame), bool)}
    for row in may.itertuples():
        mask = masks[row.population]
        computed = regression_metrics(actual[mask], predicted[mask])
        for metric in METRICS + ['bias_USD']:
            np.testing.assert_allclose(computed[metric], getattr(row, metric), rtol=1e-8, atol=1e-6)
    stability = pd.read_csv(out/'seed_stability.csv')
    assert set(stability.seed) == {42, 77, 123}
    assert len(stability) == 9 and stability.fit_seconds.notna().sum() == manifest['seed_refits']
    assert manifest['seed_refits'] == 4 and stability.fixed_reference.sum() == 3
    assert pd.read_csv(out/'robustness_analysis.csv').n.min() >= 50
    run = subprocess.run([sys.executable, str(root/'scripts/predict_sale_price.py'),
                          str(root/'docs/week10_example_property.json')], check=True,
                         capture_output=True, text=True, cwd=root)
    price, = json.loads(run.stdout)['predicted_sale_prices_usd']
    np.testing.assert_allclose(price, manifest['example_price_USD'], rtol=1e-12)
    assert np.isfinite(price) and price > 0
    print(f'PASS: seven charts, archived files, frozen May protocol, four seed refits, '
          f'and fresh-process prediction ${price:,.2f}')


if __name__ == '__main__':
    verify()
