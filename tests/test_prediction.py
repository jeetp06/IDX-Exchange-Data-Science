import unittest

import pandas as pd

from src.prediction import validate


class PredictionInputTests(unittest.TestCase):
    def test_accepts_zip_and_preserves_missing_attributes(self):
        frame = validate([{'PostalCode': '01234', 'BedroomsTotal': 3}], 2026)
        self.assertEqual(frame.loc[0, 'PostalCode'], '01234')
        self.assertEqual(frame.loc[0, 'BedroomsTotal'], 3)
        self.assertTrue(pd.isna(frame.loc[0, 'LivingArea']))

    def test_rejects_unsupported_fields_and_invalid_values(self):
        for record in [
            {'ClosePrice': 1000000}, {'LivingArea': 0}, {'YearBuilt': 2027},
            {'BathroomsTotalInteger': 2.5}, {'BedroomsTotal': True},
            {'LivingArea': 10**500},
            {'LotSizeSquareFeet': float('inf')}, {'PostalCode': 91206},
            {'Latitude': 34}, {'Latitude': 0, 'Longitude': 0}, {},
        ]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                validate([record], 2026)

    def test_rejects_empty_or_malformed_batch(self):
        for batch in ([], 'invalid', [3]):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                validate(batch, 2026)
