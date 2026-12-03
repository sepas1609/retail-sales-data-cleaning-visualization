# Retail Sales Data Cleaning & Visualization

An end-to-end Python data cleaning, preprocessing, and exploratory visualization project demonstrating how to transform a messy, real-world retail sales dataset into an analysis-ready dataset and actionable business insights.

---

## Project Objectives

1. **Audit Raw Data Quality**: Identify missing values, duplicate orders, mixed date formats, inconsistent categorical labels, dirty currency strings, and out-of-range numeric anomalies.
2. **Build a Modular Cleaning Pipeline**: Implement reproducible, unit-tested Python transformations (`src/data_cleaning.py`) with automated data quality reporting (`reports/data_quality_report.json`).
3. **Engineer Analytical Features**: Derive `gross_amount`, `discount_amount`, `net_revenue`, `total_cost`, `profit`, `profit_margin_pct`, temporal fields (`order_month`, `order_quarter`, `day_of_week`), `age_group`, and `discount_tier`.
4. **Visualize Business Insights**: Produce publication-quality charts (`src/visualize.py`) covering data quality, revenue trends, category performance, regional sales, customer demographics, and discount impact.

---

## Repository Structure

```text
retail-sales-data-cleaning-visualization/
├── data/
│   ├── raw/
│   │   └── retail_sales_raw.csv          # Raw messy dataset (1,235 rows, 14 columns)
│   └── processed/
│       └── retail_sales_cleaned.csv      # Cleaned dataset (1,145 rows, 26 columns)
├── notebooks/
│   └── 01_data_cleaning_and_eda.ipynb    # Step-by-step interactive walkthrough
├── reports/
│   ├── data_quality_report.json          # Before/after audit metrics
│   └── figures/                          # Generated charts (PNG)
│       ├── 01_data_quality_before_after.png
│       ├── 02_monthly_revenue_trend.png
│       ├── 03_category_performance.png
│       ├── 04_regional_sales_breakdown.png
│       ├── 05_customer_demographics_spending.png
│       └── 06_correlation_and_discount_impact.png
├── scripts/
│   ├── generate_raw_data.py              # Reproducible raw dataset generator
│   └── build_notebook.py                 # Programmatic notebook generator
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                  # Modular cleaning & feature engineering pipeline
│   └── visualize.py                      # Matplotlib & Seaborn visualization suite
├── tests/
│   └── test_data_cleaning.py             # Unit tests for data quality invariants
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Data Quality Audit Summary

| Metric | Raw Dataset | Cleaned Dataset |
| --- | ---: | ---: |
| **Rows** | 1,235 | 1,145 |
| **Columns** | 14 | 26 |
| **Exact Duplicate Rows** | 35 | 0 |
| **Duplicate `order_id`s** | 35 | 0 |
| **Total Missing Cells** | 468 | 0 |

### Issues Resolved in `src/data_cleaning.py`
- **Deduplication**: Removed 35 duplicate rows / `order_id`s.
- **Mixed Date Parsing**: Standardized `YYYY-MM-DD`, `DD/MM/YYYY`, `Mon DD, YYYY`, and `YYYY.MM.DD` formats; removed 10 unparseable dates.
- **Categorical Normalization**: Mapped casing, whitespace, and abbreviation variants (e.g., `NA`, `N. America` → `North America`; `APAC` → `Asia Pacific`; `Home and Kitchen` → `Home & Kitchen`).
- **Currency & Numeric Sanitization**: Stripped `$`, `USD`, and commas from `unit_price`; removed 45 invalid/outlier quantities (`<= 0` or `> 100`); capped out-of-range prices, ages, discounts, and ratings, then imputed with group/overall medians.

![Data Quality Audit](reports/figures/01_data_quality_before_after.png)

---

## Key Business Insights

- **Overall Performance**: Across **1,145** valid orders (2024–2025), total net revenue reached **$304,296.58** with **$103,817.70** in profit (**34.12%** average profit margin) and an average order value (AOV) of **$265.76**.
- **Top Revenue Category**: **Electronics** leads revenue at **$124,651.26** ($37,103.62 profit), followed by **Home & Kitchen** (**$76,829.25**) and **Office Supplies** (**$51,042.21**), while **Apparel** and **Beauty & Health** achieve higher percentage margins.
- **Regional Leaders**: **North America** (**$88,590.16**) and **Europe** (**$87,193.01**) account for the largest revenue shares, followed by **Asia Pacific** (**$74,056.43**) and **Latin America** (**$31,933.30**).
- **Discount Impact**: Higher discount tiers noticeably compress profit margins, highlighting the importance of targeted rather than blanket discounting.

### Visualizations

| Monthly Revenue & Profit Trend | Product Category Performance |
| :---: | :---: |
| ![Monthly Revenue Trend](reports/figures/02_monthly_revenue_trend.png) | ![Category Performance](reports/figures/03_category_performance.png) |

| Regional Sales Breakdown | Customer Demographics & Spending |
| :---: | :---: |
| ![Regional Sales](reports/figures/04_regional_sales_breakdown.png) | ![Customer Demographics](reports/figures/05_customer_demographics_spending.png) |

![Discount Strategy & Correlations](reports/figures/06_correlation_and_discount_impact.png)

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the cleaning pipeline
python src/data_cleaning.py

# 4. Generate all visualizations
python src/visualize.py

# 5. Run unit tests
python -m unittest discover -s tests -v
```
