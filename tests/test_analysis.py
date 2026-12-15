"""Проверка зафиксированной выгрузки и результатов после запуска анализа."""
import sqlite3
import unittest
from contextlib import closing

import numpy as np
import pandas as pd

from src.config import DB_PATH, RAW_PRODUCTS_CSV, REPORTS, SAMPLE
from src.eda import load_data_from_db, select_perfume
from src.regression import features, split_data


class AnalysisTests(unittest.TestCase):
    def test_database(self):
        raw = pd.read_csv(RAW_PRODUCTS_CSV, dtype={"sku": "string"})
        full = load_data_from_db()
        self.assertEqual(full.shape, (7386, 21))
        self.assertEqual(full.sku.nunique(), 6247)
        for col in ["country", "segment", "brand", "price", "offer_name"]:
            pd.testing.assert_series_equal(raw[col].convert_dtypes(), full[col].convert_dtypes())
        with closing(sqlite3.connect(DB_PATH)) as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_filter(self):
        sample = select_perfume(load_data_from_db())
        self.assertEqual(len(sample), 4887)
        self.assertTrue(sample.sku.is_unique)
        self.assertTrue((sample.price > 0).all())
        self.assertTrue((sample.volume_ml > 0).all())
        self.assertFalse(sample.offer_name.str.contains(r"набор|\d\*\d").any())
        self.assertTrue(sample.offer_name.str.contains("01 + Mandarin", regex=False).any())
        np.testing.assert_allclose(sample.price_per_ml, sample.price / sample.volume_ml)

    def test_split(self):
        a, b = split_data(pd.read_csv(SAMPLE))
        self.assertFalse(set(a.product_id) & set(b.product_id))
        self.assertEqual((len(a), len(b)), (3904, 983))
        x, z = features(a, b)
        self.assertEqual(list(x), list(z))
        self.assertNotIn("price_per_ml", x)
        self.assertEqual(np.linalg.matrix_rank(x.assign(intercept=1)), 16)

    def test_predictions(self):
        _, test = split_data(pd.read_csv(SAMPLE))
        pred = pd.read_csv(REPORTS / "predictions.csv")
        self.assertEqual(pred.offer_id.tolist(), test.offer_id.tolist())
        self.assertTrue((pred.log > 0).all())
        self.assertAlmostEqual((test.price.to_numpy() - pred.log).abs().mean(), 5094.37, 2)


if __name__ == "__main__":
    unittest.main()
