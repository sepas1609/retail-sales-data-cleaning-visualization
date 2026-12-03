"""Build the exploratory data analysis and cleaning Jupyter notebook."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Global Retail Sales — Data Cleaning & Exploratory Visualization\n\n"
            "This notebook walks through auditing a messy raw retail sales dataset, applying a modular "
            "cleaning and feature-engineering pipeline, and visualizing key business insights."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import seaborn as sns\n"
            "import matplotlib.pyplot as plt\n\n"
            "from src.data_cleaning import load_raw_data, audit_dataframe, clean_retail_sales\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_PATH = PROJECT_ROOT / 'data' / 'raw' / 'retail_sales_raw.csv'\n"
            "raw_df = load_raw_data(RAW_PATH)\n"
            "print(f'Raw shape: {raw_df.shape}')\n"
            "raw_df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Data Quality Audit (Before Cleaning)\n"
            "We inspect missing values, duplicate rows, inconsistent categorical labels, mixed date formats, "
            "and dirty numeric strings (`$`, `USD`, negative quantities, out-of-range ages)."
        ),
        nbf.v4.new_code_cell(
            "before_audit = audit_dataframe(raw_df)\n"
            "print(json.dumps(before_audit, indent=2))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Run Cleaning & Feature Engineering Pipeline\n"
            "The `clean_retail_sales` function deduplicates orders, parses mixed date formats, normalizes "
            "categorical variants, strips currency symbols, handles outliers, imputes missing values, and "
            "computes financial metrics (`net_revenue`, `profit`, `profit_margin_pct`)."
        ),
        nbf.v4.new_code_cell(
            "cleaned_df, report = clean_retail_sales(raw_df)\n"
            "print(f'Cleaned shape: {cleaned_df.shape}')\n"
            "print('Cleaning actions:', report['cleaning_actions'])\n"
            "cleaned_df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Exploratory Summary Statistics\n"
            "Let's summarize revenue, profit, and order volume across product categories and regions."
        ),
        nbf.v4.new_code_cell(
            "category_kpis = (\n"
            "    cleaned_df.groupby('product_category', as_index=False)\n"
            "    .agg(\n"
            "        orders=('order_id', 'count'),\n"
            "        total_revenue=('net_revenue', 'sum'),\n"
            "        total_profit=('profit', 'sum'),\n"
            "        avg_rating=('customer_rating', 'mean'),\n"
            "    )\n"
            "    .sort_values('total_revenue', ascending=False)\n"
            ")\n"
            "category_kpis['margin_pct'] = (category_kpis['total_profit'] / category_kpis['total_revenue'] * 100).round(2)\n"
            "category_kpis"
        ),
        nbf.v4.new_code_cell(
            "region_kpis = (\n"
            "    cleaned_df[cleaned_df['region'] != 'Unknown']\n"
            "    .groupby('region', as_index=False)\n"
            "    .agg(\n"
            "        orders=('order_id', 'count'),\n"
            "        total_revenue=('net_revenue', 'sum'),\n"
            "        avg_order_value=('net_revenue', 'mean'),\n"
            "    )\n"
            "    .sort_values('total_revenue', ascending=False)\n"
            ")\n"
            "region_kpis"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Visualizations\n"
            "All 6 publication-quality figures are generated via `src/visualize.py` and saved to `reports/figures/`."
        ),
        nbf.v4.new_code_cell(
            "from src.visualize import generate_all_visualizations\n\n"
            "figures = generate_all_visualizations(\n"
            "    cleaned_csv=PROJECT_ROOT / 'data' / 'processed' / 'retail_sales_cleaned.csv',\n"
            "    report_json=PROJECT_ROOT / 'reports' / 'data_quality_report.json',\n"
            "    figures_dir=PROJECT_ROOT / 'reports' / 'figures',\n"
            ")\n"
            "for fig_path in figures:\n"
            "    print(fig_path.name)"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out_path = root / "notebooks" / "01_data_cleaning_and_eda.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbf.write(notebook, out_path)
    print(f"Created notebook: {out_path}")
