from pathlib import Path
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sales_data.csv"
CHART_DIR = BASE_DIR / "static" / "charts"
CHART_DIR.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df = df.dropna(subset=["Order_Date", "Sales", "Profit"])
    # NumPy-backed data validation and derived metrics.
    df["Sales"] = np.where(df["Sales"] < 0, np.nan, df["Sales"])
    df["Profit_Margin"] = np.divide(
        df["Profit"].to_numpy(dtype=float),
        df["Sales"].to_numpy(dtype=float),
        out=np.zeros(len(df), dtype=float),
        where=df["Sales"].to_numpy(dtype=float) != 0
    ) * 100
    df = df.dropna(subset=["Sales"])
    return df

def inr(value):
    return f"₹{value:,.0f}"

def make_charts(df):
    # Matplotlib generates chart images in Python. No JavaScript is used.
    if df.empty:
        for filename, size in [("monthly_sales.png", (8.4, 3.0)),
                               ("category_sales.png", (5.2, 3.2)),
                               ("region_sales.png", (6.4, 3.0))]:
            fig, ax = plt.subplots(figsize=size, dpi=145)
            ax.text(0.5, 0.5, "No data for selected filters", ha="center", va="center",
                    color="#929daa", fontsize=10)
            ax.axis("off")
            fig.savefig(CHART_DIR / filename, bbox_inches="tight", facecolor="white")
            plt.close(fig)
        return

    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#E8EDF0",
        "axes.labelcolor": "#8792A0",
        "xtick.color": "#8792A0",
        "ytick.color": "#8792A0",
        "text.color": "#2B394D",
        "figure.facecolor": "white",
        "axes.facecolor": "white"
    })

    monthly = (df.set_index("Order_Date").resample("MS")["Sales"].sum()
               .rename_axis("Month").reset_index())
    fig, ax = plt.subplots(figsize=(8.4, 3.0), dpi=145)
    ax.plot(monthly["Month"], monthly["Sales"], color="#329879", linewidth=2.7,
            marker="o", markersize=4.5, markerfacecolor="white",
            markeredgewidth=1.8, markeredgecolor="#329879")
    ax.fill_between(monthly["Month"], monthly["Sales"], color="#329879", alpha=.09)
    ax.grid(axis="y", color="#EEF1F3", linewidth=.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#E8EDF0")
    ax.tick_params(axis="both", labelsize=8, length=0, pad=8)
    ax.set_ylabel("Revenue (INR)", fontsize=8, labelpad=8)
    ax.set_xticks(monthly["Month"])
    ax.set_xticklabels(monthly["Month"].dt.strftime("%b"), fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR/"monthly_sales.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    category = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=145)
    colors = ["#329879", "#D5A65C", "#7186AA", "#9A83AE", "#78AAB1"]
    ax.pie(category.values, startangle=90, counterclock=False,
           colors=colors[:len(category)], wedgeprops={"width":.30, "edgecolor":"white", "linewidth":3})
    ax.set(aspect="equal")
    fig.tight_layout()
    fig.savefig(CHART_DIR/"category_sales.png", bbox_inches="tight", facecolor="white", transparent=False)
    plt.close(fig)

    region = df.groupby("Region")["Sales"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=145)
    bars = ax.barh(region.index, region.values, color="#329879", height=.52)
    for bar in bars:
        bar.set_alpha(.88)
    ax.grid(axis="x", color="#EEF1F3", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#E8EDF0")
    ax.tick_params(axis="both", labelsize=8, length=0, pad=7)
    ax.set_xlabel("Revenue (INR)", fontsize=8, labelpad=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR/"region_sales.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

@app.route("/")
def dashboard():
    df = load_data()
    categories = ["All"] + sorted(df["Category"].dropna().unique().tolist())
    regions = ["All"] + sorted(df["Region"].dropna().unique().tolist())

    start = request.args.get("start") or df["Order_Date"].min().strftime("%Y-%m-%d")
    end = request.args.get("end") or df["Order_Date"].max().strftime("%Y-%m-%d")
    selected_category = request.args.get("category", "All")
    selected_region = request.args.get("region", "All")

    filtered = df.copy()
    if start:
        filtered = filtered[filtered["Order_Date"] >= pd.to_datetime(start)]
    if end:
        filtered = filtered[filtered["Order_Date"] <= pd.to_datetime(end)]
    if selected_category != "All":
        filtered = filtered[filtered["Category"] == selected_category]
    if selected_region != "All":
        filtered = filtered[filtered["Region"] == selected_region]

    # NumPy keeps KPI calculations numeric and safely handles empty/zero totals.
    sales_values = filtered["Sales"].to_numpy(dtype=float)
    profit_values = filtered["Profit"].to_numpy(dtype=float)
    quantity_values = filtered["Quantity"].to_numpy(dtype=float)

    total_sales = float(np.nansum(sales_values))
    total_profit = float(np.nansum(profit_values))
    total_orders = int(filtered["Order_ID"].nunique())
    total_units = int(np.nansum(quantity_values))
    margin = float(np.divide(total_profit * 100, total_sales)) if total_sales else 0.0
    average_order = float(np.divide(total_sales, total_orders)) if total_orders else 0.0

    if not filtered.empty:
        make_charts(filtered)
    else:
        # Draw empty but valid chart assets when filters return no rows.
        make_charts(df.iloc[0:0].assign(Order_Date=pd.Series(dtype="datetime64[ns]")))

    products = (filtered.groupby("Product")
                .agg(sales=("Sales", "sum"), units=("Quantity", "sum"), profit=("Profit", "sum"))
                .sort_values("sales", ascending=False).head(8).reset_index())
    recent = filtered.sort_values("Order_Date", ascending=False).head(8)

    kpis = [
        {"label": "Total revenue", "value": inr(total_sales), "note": "Gross sales generated", "icon": "↗", "tone": "green"},
        {"label": "Net profit", "value": inr(total_profit), "note": "Profit after costs", "icon": "⌁", "tone": "gold"},
        {"label": "Total orders", "value": f"{total_orders:,}", "note": "Unique transactions", "icon": "▤", "tone": "blue"},
        {"label": "Units sold", "value": f"{total_units:,}", "note": "Items purchased", "icon": "◫", "tone": "purple"},
    ]

    category_rows = filtered.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    category_data = [{"name": name, "sales": inr(value), "percent": (value/total_sales*100 if total_sales else 0)}
                     for name, value in category_rows.items()]
    region_data = filtered.groupby("Region")["Sales"].sum().sort_values(ascending=False)

    return render_template(
        "index.html", kpis=kpis, categories=categories, regions=regions,
        selected_category=selected_category, selected_region=selected_region,
        start=start, end=end, category_data=category_data, region_data=region_data,
        products=products.to_dict("records"),
        recent=[{"id": r.Order_ID, "date": r.Order_Date.strftime("%d %b %Y"),
                 "product": r.Product, "region": r.Region, "sales": inr(r.Sales)}
                for r in recent.itertuples(index=False)],
        margin=f"{margin:.1f}%", margin_width=max(0, min(100, margin)),
        average_order=inr(average_order), row_count=len(filtered),
        total_sales_raw=total_sales, total_profit_raw=total_profit,
        total_orders_raw=total_orders, total_units_raw=total_units
    )

if __name__ == "__main__":
    app.run(debug=True)
