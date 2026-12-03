"""Generate exploratory data analysis and data quality visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def plot_data_quality_audit(report: dict, out_dir: Path) -> Path:
    """Plot missing values before/after cleaning and row filtering breakdown."""
    before_missing = report["before"]["missing_by_column"]
    cols = [c for c, v in before_missing.items() if v > 0]
    before_vals = [before_missing[c] for c in cols]
    after_vals = [report["after"]["missing_by_column"].get(c, 0) for c in cols]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    y_pos = np.arange(len(cols))
    axes[0].barh(y_pos - 0.18, before_vals, height=0.35, label="Raw Data", color="#E07A5F")
    axes[0].barh(y_pos + 0.18, after_vals, height=0.35, label="Cleaned Data", color="#3D405B")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cols)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Missing Cell Count")
    axes[0].set_title("Missing Values: Before vs. After Cleaning")
    axes[0].legend()

    actions = report["cleaning_actions"]
    stages = [
        "Raw Rows",
        "Duplicates\nRemoved",
        "Invalid Dates\nRemoved",
        "Invalid Qty\nRemoved",
        "Clean Rows",
    ]
    counts = [
        report["before"]["row_count"],
        actions["duplicates_removed"],
        actions["invalid_dates_removed"],
        actions["invalid_quantities_removed"],
        report["after"]["row_count"],
    ]
    colors = ["#457B9D", "#E76F51", "#E76F51", "#E76F51", "#2A9D8F"]
    bars = axes[1].bar(stages, counts, color=colors, width=0.58)
    axes[1].set_ylabel("Row Count")
    axes[1].set_title("Pipeline Row Audit Summary")
    for bar, val in zip(bars, counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle("Data Quality Audit: Raw vs. Processed Dataset", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "01_data_quality_before_after.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_monthly_revenue_trend(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot monthly net revenue, profit, and 3-month rolling revenue average."""
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), profit=("profit", "sum"))
        .sort_values("order_month")
    )
    monthly["rev_3m_avg"] = monthly["net_revenue"].rolling(window=3, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(monthly["order_month"], monthly["net_revenue"], marker="o", linewidth=2.2, label="Net Revenue", color="#1D3557")
    ax.plot(monthly["order_month"], monthly["profit"], marker="s", linewidth=2.0, label="Profit", color="#2A9D8F")
    ax.plot(
        monthly["order_month"],
        monthly["rev_3m_avg"],
        linestyle="--",
        linewidth=1.8,
        label="3-Month Rolling Avg (Revenue)",
        color="#E76F51",
    )

    peak_idx = monthly["net_revenue"].idxmax()
    peak_row = monthly.loc[peak_idx]
    ax.annotate(
        f"Peak: ${peak_row['net_revenue']:,.0f}",
        xy=(peak_row["order_month"], peak_row["net_revenue"]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#1D3557",
        arrowprops=dict(arrowstyle="->", color="#1D3557", lw=1.0),
    )

    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    plt.xticks(rotation=45, ha="right")
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Amount (USD)")
    ax.set_title("Monthly Net Revenue & Profit Trend (2024–2025)")
    ax.legend(loc="upper left")

    out_path = out_dir / "02_monthly_revenue_trend.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_category_performance(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot total net revenue and average profit margin by product category."""
    cat_summary = (
        df.groupby("product_category", as_index=False)
        .agg(
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "count"),
        )
        .sort_values("net_revenue", ascending=True)
    )
    cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["net_revenue"]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bars1 = axes[0].barh(cat_summary["product_category"], cat_summary["net_revenue"], color="#457B9D")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].set_xlabel("Total Net Revenue (USD)")
    axes[0].set_title("Total Net Revenue by Category")
    for bar, val in zip(bars1, cat_summary["net_revenue"]):
        axes[0].text(val + 1000, bar.get_y() + bar.get_height() / 2, f"${val:,.0f}", va="center", fontsize=9)
    axes[0].set_xlim(0, cat_summary["net_revenue"].max() * 1.18)

    bars2 = axes[1].barh(cat_summary["product_category"], cat_summary["margin_pct"], color="#2A9D8F")
    axes[1].set_xlabel("Profit Margin (%)")
    axes[1].set_title("Profit Margin (%) by Category")
    for bar, val in zip(bars2, cat_summary["margin_pct"]):
        axes[1].text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    axes[1].set_xlim(0, cat_summary["margin_pct"].max() * 1.18)

    fig.suptitle("Product Category Performance", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "03_category_performance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_regional_sales(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot regional net revenue and average order value."""
    reg_df = df[df["region"] != "Unknown"]
    reg_summary = (
        reg_df.groupby("region", as_index=False)
        .agg(
            net_revenue=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
            order_count=("order_id", "count"),
        )
        .sort_values("net_revenue", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    sns.barplot(data=reg_summary, x="region", y="net_revenue", hue="region", palette="Blues_d", legend=False, ax=axes[0])
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Total Net Revenue (USD)")
    axes[0].set_title("Total Net Revenue by Region")
    for idx, row in reg_summary.reset_index(drop=True).iterrows():
        axes[0].text(idx, row["net_revenue"] + 1500, f"${row['net_revenue']:,.0f}", ha="center", fontsize=9)

    sns.barplot(data=reg_summary, x="region", y="avg_order_value", hue="region", palette="crest", legend=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[1].set_xlabel("Region")
    axes[1].set_ylabel("Average Order Value (USD)")
    axes[1].set_title("Average Order Value (AOV) by Region")
    for idx, row in reg_summary.reset_index(drop=True).iterrows():
        axes[1].text(idx, row["avg_order_value"] + 4, f"${row['avg_order_value']:,.2f}", ha="center", fontsize=9)

    fig.suptitle("Regional Sales Breakdown", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "04_regional_sales_breakdown.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_customer_demographics(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot spending by age group and order value distribution by gender."""
    age_order = ["18-25", "26-35", "36-45", "46-55", "56+"]
    age_summary = (
        df.groupby("age_group", as_index=False)["net_revenue"]
        .sum()
        .set_index("age_group")
        .reindex(age_order)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(data=age_summary, x="age_group", y="net_revenue", hue="age_group", palette="viridis", legend=False, ax=axes[0])
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].set_xlabel("Customer Age Group")
    axes[0].set_ylabel("Total Net Revenue (USD)")
    axes[0].set_title("Total Revenue by Customer Age Group")

    gender_df = df[df["customer_gender"].isin(["Female", "Male", "Non-Binary"])]
    sns.boxplot(data=gender_df, x="customer_gender", y="net_revenue", hue="customer_gender", palette="Set2", legend=False, showfliers=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[1].set_xlabel("Customer Gender")
    axes[1].set_ylabel("Order Net Revenue (USD)")
    axes[1].set_title("Order Value Distribution by Gender (Excl. Outliers)")

    fig.suptitle("Customer Demographics & Spending Behavior", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "05_customer_demographics_spending.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_discount_and_correlations(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot discount tier impact on profit margin and numeric correlation heatmap."""
    tier_order = ["No Discount", "Low (5-10%)", "Medium (15-20%)", "High (25%+)"]
    tier_summary = (
        df.groupby("discount_tier", as_index=False)["profit_margin_pct"]
        .mean()
        .set_index("discount_tier")
        .reindex(tier_order)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    sns.barplot(data=tier_summary, x="discount_tier", y="profit_margin_pct", hue="discount_tier", palette="flare", legend=False, ax=axes[0])
    axes[0].set_xlabel("Discount Tier")
    axes[0].set_ylabel("Average Profit Margin (%)")
    axes[0].set_title("Impact of Discounts on Profit Margin")
    axes[0].tick_params(axis="x", rotation=15)
    for idx, row in tier_summary.reset_index(drop=True).iterrows():
        axes[0].text(idx, row["profit_margin_pct"] + 0.8, f"{row['profit_margin_pct']:.1f}%", ha="center", fontsize=9)

    num_cols = ["quantity", "unit_price", "discount_pct", "net_revenue", "profit", "customer_age", "customer_rating"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=axes[1])
    axes[1].set_title("Numeric Feature Correlation Matrix")

    fig.suptitle("Discount Strategy & Feature Correlations", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "06_correlation_and_discount_impact.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    cleaned_csv: str | Path,
    report_json: str | Path,
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save all project charts."""
    df = pd.read_csv(cleaned_csv, parse_dates=["order_date"])
    report = json.loads(Path(report_json).read_text(encoding="utf-8"))
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    return [
        plot_data_quality_audit(report, out_dir),
        plot_monthly_revenue_trend(df, out_dir),
        plot_category_performance(df, out_dir),
        plot_regional_sales(df, out_dir),
        plot_customer_demographics(df, out_dir),
        plot_discount_and_correlations(df, out_dir),
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    paths = generate_all_visualizations(
        cleaned_csv=root / "data" / "processed" / "retail_sales_cleaned.csv",
        report_json=root / "reports" / "data_quality_report.json",
        figures_dir=root / "reports" / "figures",
    )
    for p in paths:
        print(f"Saved: {p}")
