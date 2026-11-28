
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    orders = pd.read_csv(DATA / "orders.csv", parse_dates=["order_date"])
    customers = pd.read_csv(DATA / "customers.csv", parse_dates=["signup_date", "last_order_date"])

    # Feature engineering and date extraction
    orders["year"] = orders["order_date"].dt.year
    orders["month"] = orders["order_date"].dt.month
    orders["year_month"] = orders["order_date"].dt.to_period("M").astype(str)
    orders["day_name"] = orders["order_date"].dt.day_name()
    orders["order_value"] = orders["revenue"]

    # Data checks and customer-level aggregation
    duplicate_orders = int(orders["order_id"].duplicated().sum())
    customer_sales = orders.groupby("customer_id", as_index=False).agg(
        order_count=("order_id", "nunique"),
        total_revenue=("revenue", "sum"),
        avg_order_value=("revenue", "mean")
    )
    customer_analysis = customers.merge(customer_sales, on="customer_id", how="left").fillna(
        {"order_count": 0, "total_revenue": 0, "avg_order_value": 0}
    )

    monthly_sales = orders.groupby("year_month", as_index=False).agg(
        revenue=("revenue", "sum"), orders=("order_id", "nunique"), units=("quantity", "sum")
    )
    category_sales = orders.groupby("product_category", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
    region_sales = orders.groupby("region", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
    churn_by_segment = customers.groupby("segment", as_index=False).agg(
        customers=("customer_id", "count"), churn_rate=("churned", "mean")
    )
    churn_by_region = customers.groupby("region", as_index=False).agg(
        customers=("customer_id", "count"), churn_rate=("churned", "mean")
    )

    # Pivot tables
    pd.pivot_table(orders, values="revenue", index="region", columns="product_category",
                   aggfunc="sum", fill_value=0).to_csv(OUT / "revenue_region_category_pivot.csv")
    pd.pivot_table(orders, values="revenue", index="year_month", columns="region",
                   aggfunc="sum", fill_value=0).to_csv(OUT / "monthly_region_pivot.csv")
    monthly_sales.to_csv(OUT / "monthly_sales_summary.csv", index=False)
    churn_by_segment.to_csv(OUT / "churn_by_segment.csv", index=False)

    # Monthly trend
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(monthly_sales["year_month"], monthly_sales["revenue"], marker="o")
    ax.set(title="Monthly Revenue Trend", xlabel="Month", ylabel="Revenue (₹)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(OUT/"monthly_revenue_trend.png", dpi=160); plt.close(fig)

    # Category revenue
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(category_sales["product_category"], category_sales["revenue"])
    ax.set(title="Revenue by Product Category", xlabel="Category", ylabel="Revenue (₹)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(OUT/"category_revenue.png", dpi=160); plt.close(fig)

    # Churn by segment
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(churn_by_segment["segment"], churn_by_segment["churn_rate"])
    ax.set(title="Customer Churn Rate by Segment", xlabel="Customer segment", ylabel="Churn rate", ylim=(0,1))
    fig.tight_layout(); fig.savefig(OUT/"churn_by_segment.png", dpi=160); plt.close(fig)

    # Regional revenue
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(region_sales["region"], region_sales["revenue"])
    ax.set(title="Revenue by Region", xlabel="Region", ylabel="Revenue (₹)")
    fig.tight_layout(); fig.savefig(OUT/"regional_revenue.png", dpi=160); plt.close(fig)

    top_category = category_sales.iloc[0]
    top_region = region_sales.iloc[0]
    overall_churn = customers["churned"].mean()
    report = [
        "E-COMMERCE SALES AND CUSTOMER CHURN ANALYSIS",
        "=" * 48,
        f"Orders analysed: {len(orders):,}",
        f"Customers analysed: {len(customers):,}",
        f"Duplicate order IDs: {duplicate_orders}",
        f"Overall revenue: ₹{orders['revenue'].sum():,.2f}",
        f"Average order value: ₹{orders['revenue'].mean():,.2f}",
        f"Overall churn rate: {overall_churn:.1%}",
        f"Highest revenue category: {top_category['product_category']} (₹{top_category['revenue']:,.2f})",
        f"Highest revenue region: {top_region['region']} (₹{top_region['revenue']:,.2f})",
        "",
        "Actionable recommendations:",
        "1. Review monthly revenue dips and align campaigns with weaker months.",
        "2. Prioritise retention outreach for customers inactive for more than 90 days.",
        "3. Study the best-performing category and region before allocating more campaign budget.",
        "4. Test targeted offers for at-risk customers and measure repeat purchase rate.",
        "5. Monitor average order value, revenue and churn monthly rather than relying on one metric."
    ]
    (OUT/"analysis_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print("\nOutputs saved to:", OUT)

if __name__ == "__main__":
    main()
