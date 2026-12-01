"""Predict a single-family sale price from raw property attributes."""
import argparse
import json
import math
from pathlib import Path
import re

import geopandas as gpd
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src import avm, experiments
from src.features import engineer, spatial_join
from src.week8 import sha256


def validate(properties, year):
    if not isinstance(properties, list) or not properties:
        raise ValueError('Supply a property object or a nonempty list of objects.')
    allowed = set(avm.NUMERIC_CANDIDATES + avm.CATEGORICAL_CANDIDATES)
    cleaned = []
    for index, record in enumerate(properties, 1):
        if not isinstance(record, dict) or set(record) - allowed:
            raise ValueError(f'Property {index} must contain only supported input fields: {sorted(allowed)}')
        row = {key: record.get(key) for key in sorted(allowed)}
        for key in avm.NUMERIC_CANDIDATES:
            value = row[key]
            if value is None:
                continue
            message = f'Property {index}: {key} must be a finite number or null.'
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(message)
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(message)
            limits = {'Latitude': (32, 43), 'Longitude': (-125, -113), 'YearBuilt': (1600, year)}
            low, high = limits.get(key, (0, math.inf))
            integral = key in {'YearBuilt', 'BedroomsTotal', 'BathroomsTotalInteger'}
            if not low <= value <= high or (key == 'LivingArea' and value == 0) or (integral and value % 1):
                raise ValueError(f'Property {index}: invalid {key}.')
        if (row['Latitude'] is None) != (row['Longitude'] is None):
            raise ValueError(f'Property {index}: provide latitude and longitude together.')
        if any(row[key] is not None and (not isinstance(row[key], str) or not row[key].strip())
               for key in avm.CATEGORICAL_CANDIDATES):
            raise ValueError(f'Property {index}: ZIP and county must be nonempty strings or null.')
        if row['PostalCode'] is not None and not re.fullmatch(r'[0-9]{5}', row['PostalCode']):
            raise ValueError(f'Property {index}: PostalCode must be a five-digit string.')
        if not any(value is not None for value in row.values()):
            raise ValueError(f'Property {index}: supply at least one attribute.')
        cleaned.append(row)
    return pd.DataFrame(cleaned)


class SalePricePredictor:
    def __init__(self, artifact, districts):
        self.artifact = joblib.load(artifact)
        if sha256(districts) != self.artifact['district_sha256']:
            raise ValueError('District boundary file differs from the training snapshot.')
        self.districts = gpd.read_file(districts)

    def predict(self, properties):
        records = [properties] if isinstance(properties, dict) else properties
        year = self.artifact['valuation_year']
        frame = validate(records, year)
        frame, _ = spatial_join(engineer(frame, valuation_year=year), self.districts)
        features = experiments.inputs(frame, self.artifact['numeric'], self.artifact['categorical'])
        with threadpool_limits(limits=2):
            prices = self.artifact['pipeline'].predict(features)
        if any(not math.isfinite(price) or price <= 0 for price in prices):
            raise ValueError('The model returned a nonpositive or nonfinite price for this input.')
        return prices.tolist()


def main(root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='UTF-8 JSON property object or list')
    parser.add_argument('--artifact', type=Path, default=root/'outputs/week10/final_pipeline.pkl')
    parser.add_argument('--districts', type=Path,
                        default=root/'data/external/school_districts/districts_2024_25.geojson')
    args = parser.parse_args()
    try:
        predictor = SalePricePredictor(args.artifact, args.districts)
        prices = predictor.predict(json.loads(args.input.read_text(encoding='utf-8-sig')))
    except (ValueError, OSError) as error:
        parser.exit(2, f'Prediction failed: {error}\n')
    print(json.dumps({'predicted_sale_prices_usd': prices}))
