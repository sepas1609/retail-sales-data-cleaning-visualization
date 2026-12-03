"""Unit tests for the retail sales data cleaning pipeline."""

from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd

from src.data_cleaning import (
    CATEGORY_MAP,
    GENDER_MAP,
    REGION_MAP,
    clean_retail_sales,
    load_raw_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "retail_sales_raw.csv"


class TestRetailSalesCleaning(unittest.TestCase):
    """Verify data quality invariants on the cleaned retail sales dataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_raw_data(RAW_CSV)
        cls.cleaned_df, cls.report = clean_retail_sales(cls.raw_df)

    def test_no_duplicate_orders(self) -> None:
        self.assertEqual(self.cleaned_df["order_id"].duplicated().sum(), 0)
        self.assertEqual(self.cleaned_df.duplicated().sum(), 0)

    def test_no_missing_values_in_cleaned_data(self) -> None:
        self.assertEqual(self.cleaned_df.isna().sum().sum(), 0)

    def test_numeric_bounds(self) -> None:
        self.assertTrue((self.cleaned_df["quantity"] > 0).all())
        self.assertTrue((self.cleaned_df["quantity"] <= 100).all())
        self.assertTrue((self.cleaned_df["unit_price"] > 0).all())
        self.assertTrue((self.cleaned_df["customer_age"] >= 18).all())
        self.assertTrue((self.cleaned_df["customer_age"] <= 100).all())
        self.assertTrue((self.cleaned_df["discount_pct"] >= 0.0).all())
        self.assertTrue((self.cleaned_df["discount_pct"] <= 0.5).all())
        self.assertTrue((self.cleaned_df["customer_rating"] >= 1.0).all())
        self.assertTrue((self.cleaned_df["customer_rating"] <= 5.0).all())

    def test_standardized_categories(self) -> None:
        valid_regions = set(REGION_MAP.values()) | {"Unknown"}
        valid_categories = set(CATEGORY_MAP.values()) | {"Unknown"}
        valid_genders = set(GENDER_MAP.values()) | {"Unknown"}

        self.assertTrue(set(self.cleaned_df["region"]).issubset(valid_regions))
        self.assertTrue(set(self.cleaned_df["product_category"]).issubset(valid_categories))
        self.assertTrue(set(self.cleaned_df["customer_gender"]).issubset(valid_genders))

    def test_engineered_revenue_consistency(self) -> None:
        expected_net = (self.cleaned_df["gross_amount"] - self.cleaned_df["discount_amount"]).round(2)
        pd.testing.assert_series_equal(
            self.cleaned_df["net_revenue"],
            expected_net,
            check_names=False,
        )


if __name__ == "__main__":
    unittest.main()
