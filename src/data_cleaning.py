"""Modular data cleaning and preprocessing pipeline for retail sales data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REGION_MAP = {
    "north america": "North America",
    "n. america": "North America",
    "na": "North America",
    "europe": "Europe",
    "eu": "Europe",
    "asia pacific": "Asia Pacific",
    "asia-pacific": "Asia Pacific",
    "apac": "Asia Pacific",
    "latin america": "Latin America",
    "latam": "Latin America",
}

CATEGORY_MAP = {
    "electronics": "Electronics",
    "home & kitchen": "Home & Kitchen",
    "home and kitchen": "Home & Kitchen",
    "apparel": "Apparel",
    "office supplies": "Office Supplies",
    "office_supplies": "Office Supplies",
    "beauty & health": "Beauty & Health",
    "beauty and health": "Beauty & Health",
}

GENDER_MAP = {
    "female": "Female",
    "f": "Female",
    "male": "Male",
    "m": "Male",
    "non-binary": "Non-Binary",
    "other": "Non-Binary",
}

PAYMENT_MAP = {
    "credit card": "Credit Card",
    "debit card": "Debit Card",
    "paypal": "PayPal",
    "upi": "UPI",
    "bank transfer": "Bank Transfer",
}


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load raw CSV data while preserving string anomalies for explicit cleaning."""
    return pd.read_csv(filepath, dtype=str, keep_default_na=True)


def audit_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a data quality audit summary for a DataFrame."""
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_order_ids": int(df["order_id"].duplicated().sum()) if "order_id" in df.columns else 0,
        "total_missing_cells": int(sum(missing_by_col.values())),
        "missing_by_column": missing_by_col,
    }


def _standardize_mapped_column(series: pd.Series, mapping: dict[str, str], default: str = "Unknown") -> pd.Series:
    """Normalize whitespace/casing and map known variants to canonical labels."""
    cleaned = series.astype(str).str.strip().str.lower()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "none": np.nan, "n/a": np.nan, "--": np.nan})
    mapped = cleaned.map(mapping)
    return mapped.fillna(default)


def _clean_currency_series(series: pd.Series) -> pd.Series:
    """Strip currency symbols/commas and coerce to float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .str.replace(r"(?i)\busd\b", "", regex=True)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "N/A": np.nan, "n/a": np.nan, "--": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_retail_sales(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw retail sales data and engineer analytical features.

    Returns:
        Tuple of (cleaned DataFrame, audit report dictionary).
    """
    before_audit = audit_dataframe(raw_df)
    df = raw_df.copy()

    # 1. Deduplicate exact rows and duplicate order IDs
    rows_start = len(df)
    df = df.drop_duplicates().drop_duplicates(subset=["order_id"], keep="first").copy()
    duplicates_removed = rows_start - len(df)

    # 2. Parse mixed date formats and drop unparseable dates
    df["order_date"] = pd.to_datetime(df["order_date"].astype(str).str.strip(), format="mixed", errors="coerce")
    invalid_dates_removed = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"]).copy()

    # 3. Standardize categorical columns
    df["region"] = _standardize_mapped_column(df["region"], REGION_MAP, default="Unknown")
    df["product_category"] = _standardize_mapped_column(df["product_category"], CATEGORY_MAP, default="Unknown")
    df["customer_gender"] = _standardize_mapped_column(df["customer_gender"], GENDER_MAP, default="Unknown")
    df["payment_method"] = _standardize_mapped_column(df["payment_method"], PAYMENT_MAP, default="Unknown")
    df["product_name"] = df["product_name"].astype(str).str.strip()

    # 4. Clean numeric columns and handle out-of-range anomalies
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    invalid_qty_mask = df["quantity"].isna() | (df["quantity"] <= 0) | (df["quantity"] > 100)
    invalid_qty_removed = int(invalid_qty_mask.sum())
    df = df.loc[~invalid_qty_mask].copy()
    df["quantity"] = df["quantity"].astype(int)

    df["unit_price"] = _clean_currency_series(df["unit_price"])
    df.loc[(df["unit_price"] <= 0) | (df["unit_price"] > 5000), "unit_price"] = np.nan
    product_price_medians = df.groupby("product_name")["unit_price"].transform("median")
    category_price_medians = df.groupby("product_category")["unit_price"].transform("median")
    df["unit_price"] = df["unit_price"].fillna(product_price_medians).fillna(category_price_medians)

    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce")
    df["unit_cost"] = df["unit_cost"].fillna(df["unit_price"] * 0.6)

    df["customer_age"] = pd.to_numeric(df["customer_age"], errors="coerce")
    df.loc[(df["customer_age"] < 18) | (df["customer_age"] > 100), "customer_age"] = np.nan
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median()).round().astype(int)

    df["discount_pct"] = pd.to_numeric(df["discount_pct"], errors="coerce")
    df.loc[(df["discount_pct"] < 0) | (df["discount_pct"] > 0.5), "discount_pct"] = np.nan
    df["discount_pct"] = df["discount_pct"].fillna(0.0)

    df["customer_rating"] = pd.to_numeric(df["customer_rating"], errors="coerce")
    df.loc[(df["customer_rating"] < 1.0) | (df["customer_rating"] > 5.0), "customer_rating"] = np.nan
    cat_rating_medians = df.groupby("product_category")["customer_rating"].transform("median")
    df["customer_rating"] = df["customer_rating"].fillna(cat_rating_medians).round(1)

    # 5. Feature engineering
    df["gross_amount"] = (df["quantity"] * df["unit_price"]).round(2)
    df["discount_amount"] = (df["gross_amount"] * df["discount_pct"]).round(2)
    df["net_revenue"] = (df["gross_amount"] - df["discount_amount"]).round(2)
    df["total_cost"] = (df["quantity"] * df["unit_cost"]).round(2)
    df["profit"] = (df["net_revenue"] - df["total_cost"]).round(2)
    df["profit_margin_pct"] = np.where(
        df["net_revenue"] > 0, ((df["profit"] / df["net_revenue"]) * 100).round(2), 0.0
    )

    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["order_quarter"] = df["order_date"].dt.to_period("Q").astype(str)
    df["day_of_week"] = df["order_date"].dt.day_name()

    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[17, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    ).astype(str)

    df["discount_tier"] = pd.cut(
        df["discount_pct"],
        bins=[-0.01, 0.001, 0.101, 0.201, 1.0],
        labels=["No Discount", "Low (5-10%)", "Medium (15-20%)", "High (25%+)"],
    ).astype(str)

    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)

    after_audit = audit_dataframe(df)
    report = {
        "before": before_audit,
        "after": after_audit,
        "cleaning_actions": {
            "duplicates_removed": duplicates_removed,
            "invalid_dates_removed": invalid_dates_removed,
            "invalid_quantities_removed": invalid_qty_removed,
        },
    }
    return df, report


def run_pipeline(
    raw_path: str | Path,
    cleaned_path: str | Path,
    report_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the end-to-end cleaning pipeline and persist outputs."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, report = clean_retail_sales(raw_df)

    cleaned_out = Path(cleaned_path)
    cleaned_out.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_out, index=False)

    if report_path is not None:
        report_out = Path(report_path)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cleaned_df, summary = run_pipeline(
        raw_path=root / "data" / "raw" / "retail_sales_raw.csv",
        cleaned_path=root / "data" / "processed" / "retail_sales_cleaned.csv",
        report_path=root / "reports" / "data_quality_report.json",
    )
    print(json.dumps(summary, indent=2))
