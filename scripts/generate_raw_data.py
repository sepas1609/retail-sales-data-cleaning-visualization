"""Generate a realistic, messy raw retail sales dataset for cleaning & EDA."""

from __future__ import annotations

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd


SEED = 42

PRODUCTS_BY_CATEGORY = {
    "Electronics": [
        ("Wireless Noise-Canceling Headphones", 149.99, 0.38),
        ("USB-C Docking Station", 89.50, 0.42),
        ("4K UltraSharp Monitor", 429.00, 0.30),
        ("Mechanical Keyboard", 119.00, 0.40),
        ("Portable SSD 1TB", 99.99, 0.35),
    ],
    "Home & Kitchen": [
        ("Espresso Coffee Maker", 249.00, 0.36),
        ("Air Purifier HEPA", 179.50, 0.34),
        ("Stainless Steel Cookware Set", 199.99, 0.38),
        ("Smart LED Desk Lamp", 45.00, 0.45),
        ("Electric Kettle", 39.99, 0.42),
    ],
    "Apparel": [
        ("Merino Wool Sweater", 89.00, 0.50),
        ("Running Sneakers", 129.00, 0.48),
        ("Waterproof Rain Jacket", 145.00, 0.46),
        ("Cotton Chino Pants", 64.50, 0.52),
        ("Performance Polo Shirt", 42.00, 0.55),
    ],
    "Office Supplies": [
        ("Ergonomic Mesh Chair", 319.00, 0.35),
        ("Standing Desk Converter", 189.00, 0.37),
        ("Premium Fountain Pen Set", 54.00, 0.52),
        ("Leather Notebook & Planner", 28.50, 0.58),
        ("Monitor Riser Stand", 39.00, 0.48),
    ],
    "Beauty & Health": [
        ("Electric Sonic Toothbrush", 79.99, 0.44),
        ("Vitamin C Facial Serum", 34.50, 0.62),
        ("Aromatherapy Diffuser", 42.00, 0.50),
        ("Smart Body Composition Scale", 59.99, 0.40),
        ("Hydrating Night Cream", 48.00, 0.60),
    ],
}

REGION_VARIANTS = {
    "North America": ["North America", "north america", "N. America", "NA", " North America "],
    "Europe": ["Europe", "europe", "EU", "EUROPE"],
    "Asia Pacific": ["Asia Pacific", "APAC", "asia pacific", "Asia-Pacific"],
    "Latin America": ["Latin America", "LATAM", "latin america"],
}

CATEGORY_VARIANTS = {
    "Electronics": ["Electronics", "electronics", "ELECTRONICS", "Electronics "],
    "Home & Kitchen": ["Home & Kitchen", "home & kitchen", "Home and Kitchen", "HOME & KITCHEN"],
    "Apparel": ["Apparel", "apparel", "APPAREL", " Apparel"],
    "Office Supplies": ["Office Supplies", "office supplies", "Office_Supplies"],
    "Beauty & Health": ["Beauty & Health", "beauty & health", "Beauty and Health"],
}

GENDER_VARIANTS = {
    "Female": ["Female", "female", "F", "FEMALE"],
    "Male": ["Male", "male", "M", "MALE"],
    "Non-Binary": ["Non-Binary", "non-binary", "Other"],
}

PAYMENT_VARIANTS = [
    "Credit Card", "credit card", "Debit Card", "debit card",
    "PayPal", "paypal", "UPI", "Bank Transfer",
]


def format_dirty_date(dt: pd.Timestamp, rng: random.Random) -> str:
    """Format a timestamp into one of several inconsistent date string formats."""
    fmt_choice = rng.random()
    if fmt_choice < 0.45:
        return dt.strftime("%Y-%m-%d")
    if fmt_choice < 0.70:
        return dt.strftime("%d/%m/%Y")
    if fmt_choice < 0.88:
        return dt.strftime("%b %d, %Y")
    return dt.strftime("%Y.%m.%d")


def format_dirty_price(price: float, rng: random.Random) -> str:
    """Format a unit price with inconsistent currency prefixes or commas."""
    choice = rng.random()
    if choice < 0.55:
        return f"{price:.2f}"
    if choice < 0.80:
        return f"${price:,.2f}"
    if choice < 0.93:
        return f"USD {price:.2f}"
    return f" {price:,.2f} "


def generate_raw_dataset(n_base_rows: int = 1200, seed: int = SEED) -> pd.DataFrame:
    """Generate a synthetic raw retail sales DataFrame with realistic anomalies."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2025-12-31")
    total_days = (end_date - start_date).days

    categories = list(PRODUCTS_BY_CATEGORY.keys())
    category_weights = [0.30, 0.24, 0.18, 0.16, 0.12]
    regions = list(REGION_VARIANTS.keys())
    region_weights = [0.38, 0.28, 0.22, 0.12]

    rows = []
    for idx in range(n_base_rows):
        order_id = f"ORD-{10001 + idx}"

        # Slight seasonal uplift in Q4 (Oct-Dec)
        day_offset = int(rng.randint(0, total_days))
        dt = start_date + pd.Timedelta(days=day_offset)
        if dt.month in (11, 12) or rng.random() > 0.15:
            pass
        else:
            dt = start_date + pd.Timedelta(days=int(rng.randint(0, total_days)))

        if rng.random() < 0.008:
            order_date = rng.choice(["2024-02-30", "TBD", "", "invalid-date"])
        else:
            order_date = format_dirty_date(dt, rng)

        customer_id = f"CUST-{rng.randint(1001, 1450)}"

        # Customer age with missing & impossible values
        age_roll = rng.random()
        if age_roll < 0.06:
            customer_age = np.nan
        elif age_roll < 0.075:
            customer_age = rng.choice([-5, 0, 210, 999])
        else:
            customer_age = int(np.clip(np_rng.normal(36, 12), 18, 78))

        # Gender
        if rng.random() < 0.03:
            customer_gender = rng.choice(["", "N/A"])
        else:
            clean_g = rng.choices(["Female", "Male", "Non-Binary"], weights=[0.48, 0.47, 0.05])[0]
            customer_gender = rng.choice(GENDER_VARIANTS[clean_g])

        # Region
        if rng.random() < 0.035:
            region = ""
        else:
            clean_r = rng.choices(regions, weights=region_weights)[0]
            region = rng.choice(REGION_VARIANTS[clean_r])

        # Category & Product
        clean_cat = rng.choices(categories, weights=category_weights)[0]
        cat_str = rng.choice(CATEGORY_VARIANTS[clean_cat])
        prod_name, base_price, cost_margin = rng.choice(PRODUCTS_BY_CATEGORY[clean_cat])

        # Quantity
        qty_roll = rng.random()
        if qty_roll < 0.015:
            quantity = rng.choice([-1, -2, -5])
        elif qty_roll < 0.025:
            quantity = rng.choice(["", "N/A", "two"])
        elif qty_roll < 0.032:
            quantity = rng.choice([500, 999])  # data entry typo
        else:
            quantity = int(rng.choices([1, 2, 3, 4, 5, 6], weights=[0.42, 0.28, 0.15, 0.08, 0.04, 0.03])[0])

        # Unit Price (with small natural variation + dirty formatting)
        noisy_price = round(base_price * rng.uniform(0.95, 1.05), 2)
        price_roll = rng.random()
        if price_roll < 0.025:
            unit_price = rng.choice(["", "N/A", "--"])
        elif price_roll < 0.033:
            unit_price = str(rng.choice([-45.0, 99999.99]))
        else:
            unit_price = format_dirty_price(noisy_price, rng)

        # Unit cost (needed to compute profit cleanly, or can be derived; include as column)
        unit_cost = round(noisy_price * (1.0 - cost_margin), 2)

        # Discount percentage
        disc_roll = rng.random()
        if disc_roll < 0.04:
            discount_pct = np.nan
        elif disc_roll < 0.05:
            discount_pct = rng.choice([-0.10, 1.50])
        else:
            discount_pct = rng.choices([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], weights=[0.40, 0.20, 0.18, 0.12, 0.06, 0.04])[0]

        # Payment method
        if rng.random() < 0.025:
            payment_method = ""
        else:
            payment_method = rng.choice(PAYMENT_VARIANTS)

        # Customer rating
        rat_roll = rng.random()
        if rat_roll < 0.10:
            customer_rating = np.nan
        elif rat_roll < 0.11:
            customer_rating = rng.choice([0.0, 6.5, -1.0])
        else:
            customer_rating = round(float(np.clip(np_rng.normal(4.1, 0.75), 1.0, 5.0)), 1)

        rows.append(
            {
                "order_id": order_id,
                "order_date": order_date,
                "customer_id": customer_id,
                "customer_age": customer_age,
                "customer_gender": customer_gender,
                "region": region,
                "product_category": cat_str,
                "product_name": prod_name,
                "quantity": quantity,
                "unit_price": unit_price,
                "unit_cost": unit_cost,
                "discount_pct": discount_pct,
                "payment_method": payment_method,
                "customer_rating": customer_rating,
            }
        )

    df = pd.DataFrame(rows)

    # Inject 35 exact duplicate rows + 10 shuffled-position duplicates
    dup_indices = rng.sample(range(len(df)), 35)
    df_dups = df.iloc[dup_indices].copy()
    df = pd.concat([df, df_dups], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    out_path = project_root / "data" / "raw" / "retail_sales_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_raw_dataset()
    df.to_csv(out_path, index=False)
    print(f"Generated raw dataset: {out_path} ({len(df)} rows, {len(df.columns)} columns)")


if __name__ == "__main__":
    main()
