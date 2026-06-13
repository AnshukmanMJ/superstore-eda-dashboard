"""
eda_analysis.py
===============
Production-grade EDA & Visualization Pipeline — Superstore Dataset
Author : MJ
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")   # headless — no display required
warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_PATH   = BASE_DIR / "data" / "superstore_dataset.csv"
OUTPUT_DIR  = BASE_DIR / "output" / "plots"
CACHE_PATH  = BASE_DIR / "data" / "superstore_eda_summary.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Seaborn theme — publication-ready
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.15)
PALETTE = sns.color_palette("husl", 8)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA INGESTION & MEMORY PROFILE
# ══════════════════════════════════════════════════════════════════════════════

def load_and_optimize(path: Path) -> tuple[pd.DataFrame, dict]:
    """
    Load CSV, print deep memory baseline, then apply full optimization pass.

    Memory strategy
    ───────────────
    •  Date columns   → datetime64[ns]     (parsed with pd.to_datetime — vectorized)
    •  float64 cols   → float32            (halves memory for every float column)
    •  int64 cols     → int32 / int16      (Quantity fits int16; Row ID fits int32)
    •  High-cardinality strings → left as object (Order ID, Product Name, etc.)
    •  Low-cardinality strings  → category (Ship Mode, Segment, Region, Category,
                                             Sub-Category, Country, State, City)
    """
    df = pd.read_csv(path, low_memory=False)

    print("=" * 60)
    print("BASELINE MEMORY PROFILE (df.info deep)")
    print("=" * 60)
    df.info(memory_usage="deep")
    baseline_mb = df.memory_usage(deep=True).sum() / 1_048_576
    print(f"\nBaseline footprint : {baseline_mb:.2f} MB\n")

    # ── 1a. Date columns → datetime64[ns]  O(n) vectorized ──────────────────
    date_cols = ["Order Date", "Ship Date"]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col])  # strict ISO-like inference (pandas 2.x default)

    # ── 1b. Downcast numerics ────────────────────────────────────────────────
    # float64 → float32  (vectorized cast; no element-wise work)
    float_cols = df.select_dtypes(include="float64").columns
    df[float_cols] = df[float_cols].astype(np.float32)

    # int64 → smallest safe int type
    df["Row ID"]   = df["Row ID"].astype(np.int32)
    df["Quantity"] = df["Quantity"].astype(np.int16)   # max ~14 units — int16 safe

    # ── 1c. Low-cardinality strings → category ──────────────────────────────
    # Categorical encoding: O(n) hash-based, ~20-40× memory reduction per col
    cat_cols = ["Ship Mode", "Segment", "Country", "City",
                "State", "Region", "Category", "Sub-Category"]
    df[cat_cols] = df[cat_cols].astype("category")

    optimized_mb = df.memory_usage(deep=True).sum() / 1_048_576
    reduction    = (1 - optimized_mb / baseline_mb) * 100

    print("=" * 60)
    print("OPTIMIZED MEMORY PROFILE")
    print("=" * 60)
    df.info(memory_usage="deep")
    print(f"\nOptimized footprint : {optimized_mb:.2f} MB")
    print(f"Memory reduction    : {reduction:.1f}%\n")

    mem_stats = {
        "baseline_mb"        : round(baseline_mb, 2),
        "optimized_mb"       : round(optimized_mb, 2),
        "memory_reduction_pct": round(reduction, 1),
        "total_rows"         : len(df),
        "total_cols"         : len(df.columns),
        "dtype_changes": {
            "float64_to_float32" : list(float_cols),
            "int64_to_int32"     : ["Row ID"],
            "int64_to_int16"     : ["Quantity"],
            "object_to_category" : cat_cols,
            "str_to_datetime"    : date_cols,
        },
    }
    return df, mem_stats


# ══════════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL OUTLIER ANALYSIS (IQR — fully vectorized)
# ══════════════════════════════════════════════════════════════════════════════

def flag_outliers(df: pd.DataFrame,
                  columns: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Vectorized IQR outlier detection.

    Algorithm : O(n) per column — uses np.percentile (C-level BLAS sort)
    ─────────────────────────────────────────────────────────────────────
    IQR  = Q75 − Q25
    lower = Q25 − 1.5 × IQR
    upper = Q75 + 1.5 × IQR

    Returns df with a boolean '_outlier' column per target col and a composite
    'is_outlier' flag for any-column membership.
    """
    if columns is None:
        columns = ["Sales", "Profit"]

    df = df.copy()

    for col in columns:
        vals          = df[col].to_numpy(dtype=np.float32)  # O(1) view
        q25, q75      = np.percentile(vals, [25, 75])        # O(n) one-pass
        iqr           = q75 - q25
        lower, upper  = q25 - 1.5 * iqr, q75 + 1.5 * iqr

        flag_col      = f"{col}_outlier"
        df[flag_col]  = (vals < lower) | (vals > upper)      # vectorized boolean mask

        n_out = df[flag_col].sum()
        pct   = n_out / len(df) * 100
        print(f"[IQR] {col:12s}  Q25={q25:>9.2f}  Q75={q75:>9.2f}  "
              f"IQR={iqr:>9.2f}  "
              f"bounds=[{lower:.2f}, {upper:.2f}]  "
              f"outliers={n_out} ({pct:.1f}%)")

    # Composite flag — any column is an outlier  (vectorized OR across bool cols)
    flag_cols    = [f"{c}_outlier" for c in columns]
    df["is_outlier"] = df[flag_cols].any(axis=1)

    total = df["is_outlier"].sum()
    print(f"\n[IQR] Total flagged rows (any column) : {total} / {len(df)} "
          f"({total/len(df)*100:.1f}%)\n")

    # Collect stats for JSON export
    iqr_stats: dict = {"columns": {}, "total_flagged": int(total),
                       "total_pct": round(total / len(df) * 100, 1)}
    for col in (columns or []):
        vals         = df[col].to_numpy(dtype=np.float32)
        q25, q75     = np.percentile(vals, [25, 75])
        iqr          = q75 - q25
        iqr_stats["columns"][col] = {
            "q25"   : round(float(q25), 2),
            "q75"   : round(float(q75), 2),
            "iqr"   : round(float(iqr), 2),
            "lower" : round(float(q25 - 1.5 * iqr), 2),
            "upper" : round(float(q75 + 1.5 * iqr), 2),
            "count" : int(df[f"{col}_outlier"].sum()),
            "pct"   : round(df[f"{col}_outlier"].sum() / len(df) * 100, 1),
        }

    return df, iqr_stats


# ══════════════════════════════════════════════════════════════════════════════
# 3. PLOTTING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, name: str) -> None:
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved → {path}")


def plot_a_sales_distribution(df: pd.DataFrame) -> None:
    """
    Chart A — Univariate: Histogram + KDE for Sales (outliers excluded).
    Shows right-skew of retail transaction values.
    """
    clean = df.loc[~df["Sales_outlier"], "Sales"].to_numpy(dtype=np.float32)

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(clean, bins=60, kde=True, ax=ax,
                 color=PALETTE[0], edgecolor="white", linewidth=0.4,
                 line_kws={"lw": 2.5, "color": PALETTE[3]})

    # Annotate skewness — computed via pandas (vectorized)
    skew_val = pd.Series(clean).skew()
    ax.axvline(float(np.median(clean)), color=PALETTE[5], lw=1.8,
               linestyle="--", label=f"Median=${np.median(clean):.0f}")
    ax.axvline(float(np.mean(clean)),   color=PALETTE[6], lw=1.8,
               linestyle=":",  label=f"Mean=${np.mean(clean):.0f}")

    ax.set_title(f"Chart A — Sales Distribution (outliers removed)  |  Skewness={skew_val:.2f}",
                 fontweight="bold", pad=14)
    ax.set_xlabel("Sales (USD)")
    ax.set_ylabel("Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    _save(fig, "chart_A_sales_distribution")


def plot_b_profit_by_region_category(df: pd.DataFrame) -> None:
    """
    Chart B — Bivariate: Violin Plot of Profit by Region × Category.
    Reveals statistical variance of profit margins across geographic & product segments.
    """
    clean = df[~df["is_outlier"]].copy()
    # Convert category back to str for seaborn (avoids category dtype warnings)
    clean["Region"]   = clean["Region"].astype(str)
    clean["Category"] = clean["Category"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)

    # Left: Profit by Region
    sns.violinplot(data=clean, x="Region", y="Profit",
                   palette="Set2", inner="quartile", cut=0,
                   linewidth=1.2, ax=axes[0])
    axes[0].set_title("Profit Distribution by Region", fontweight="bold")
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Profit (USD)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    axes[0].axhline(0, color="red", lw=1.0, linestyle="--", alpha=0.6, label="Break-even")
    axes[0].legend(fontsize=9)

    # Right: Profit by Category
    sns.boxplot(data=clean, x="Category", y="Profit",
                palette="Set3", linewidth=1.2,
                flierprops=dict(marker="o", alpha=0.3, markersize=3),
                ax=axes[1])
    axes[1].set_title("Profit Distribution by Category", fontweight="bold")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Profit (USD)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    axes[1].axhline(0, color="red", lw=1.0, linestyle="--", alpha=0.6, label="Break-even")
    axes[1].legend(fontsize=9)

    fig.suptitle("Chart B — Profit Variance by Region & Category",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "chart_B_profit_region_category")


def plot_c_monthly_revenue_and_margin(df: pd.DataFrame) -> None:
    """
    Chart C — Time Series: Dual-axis — Monthly Revenue (bars) + Profit Margin % (line).
    Aggregated via vectorized groupby on Period index.
    """
    tmp = df.copy()
    # Period-based month key — O(n) vectorized
    tmp["YearMonth"] = tmp["Order Date"].dt.to_period("M")

    # groupby aggregation — O(n log k) where k = unique months (~48)
    monthly = (
        tmp.groupby("YearMonth", observed=True)
           .agg(Revenue=("Sales",  "sum"),
                Profit =("Profit", "sum"))
           .reset_index()
    )
    monthly["Margin_Pct"] = (monthly["Profit"] / monthly["Revenue"] * 100).round(2)
    monthly["Period"]     = monthly["YearMonth"].dt.to_timestamp()

    fig, ax1 = plt.subplots(figsize=(16, 6))
    ax2      = ax1.twinx()

    # Revenue bars
    ax1.bar(monthly["Period"], monthly["Revenue"],
            width=20, alpha=0.65, color=PALETTE[0], label="Monthly Revenue")
    ax1.set_ylabel("Revenue (USD)", color=PALETTE[0], fontsize=12)
    ax1.tick_params(axis="y", labelcolor=PALETTE[0])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    # Profit Margin % line
    ax2.plot(monthly["Period"], monthly["Margin_Pct"],
             color=PALETTE[3], lw=2.2, marker="o", markersize=3.5,
             label="Profit Margin %")
    ax2.axhline(0, color="red", lw=0.9, linestyle="--", alpha=0.5)
    ax2.set_ylabel("Profit Margin (%)", color=PALETTE[3], fontsize=12)
    ax2.tick_params(axis="y", labelcolor=PALETTE[3])
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))

    # Unified legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="upper left", framealpha=0.85)

    ax1.set_title("Chart C — Monthly Revenue & Profit Margin Trend (2015–2018)",
                  fontweight="bold", pad=14)
    ax1.set_xlabel("Month")
    fig.tight_layout()
    _save(fig, "chart_C_monthly_trend")


def plot_d_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Chart D — Multivariate: Pearson Correlation Heatmap.
    Evaluates Sales, Profit, Discount, Quantity interactions.
    np.corrcoef is O(n·p²) — negligible for 4 metrics.
    """
    metrics = ["Sales", "Profit", "Discount", "Quantity"]
    corr_df = df[metrics].copy()
    corr_df["Quantity"] = corr_df["Quantity"].astype(np.float32)  # uniform dtype
    corr_matrix = corr_df.corr(method="pearson")

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # upper triangle

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1, vmax=1,
        linewidths=0.8,
        linecolor="white",
        square=True,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Chart D — Correlation Matrix\n(Sales · Profit · Discount · Quantity)",
                 fontweight="bold", pad=14)
    fig.tight_layout()
    _save(fig, "chart_D_correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# 4. CACHED LAYER EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def export_summary_cache(
    df: pd.DataFrame,
    path: Path,
    pipeline_stats: dict | None = None,
) -> None:
    """
    Multi-dimensional aggregation export.  Produces 5 data slices:
      1. monthly_region  — existing (month × region)
      2. monthly_category— month × category (enables category trend lines)
      3. subcategory     — sub-category profitability ranking
      4. discount_buckets— discount tier → avg margin (shows McKinney Ch.8 cut())
      5. pipeline_stats  — memory/outlier metadata for dashboard header

    Complexity : O(n log k) per groupby — all vectorized, zero loops
    """
    tmp = df.copy()
    tmp["YearMonth"]   = tmp["Order Date"].dt.to_period("M").dt.strftime("%Y-%m")
    tmp["Region"]      = tmp["Region"].astype(str)
    tmp["Category"]    = tmp["Category"].astype(str)
    tmp["Sub-Category"] = tmp["Sub-Category"].astype(str)

    def _add_margin(frame: pd.DataFrame) -> pd.DataFrame:
        """Vectorized profit margin % — safe divide."""
        frame["profit_margin_pct"] = (
            (frame["total_profit"] / frame["total_revenue"].replace(0, np.nan)) * 100
        ).round(2)
        fc = frame.select_dtypes(include="float").columns
        frame[fc] = frame[fc].round(2)
        return frame

    # ── 1. Monthly × Region ────────────────────────────────────────────────
    monthly_region = _add_margin(
        tmp.groupby(["YearMonth", "Region"], observed=True)
           .agg(
               total_revenue    = ("Sales",    "sum"),
               total_profit     = ("Profit",   "sum"),
               avg_discount     = ("Discount", "mean"),
               total_orders     = ("Order ID", "nunique"),
               avg_sales_per_tx = ("Sales",    "mean"),
           )
           .reset_index()
    )

    # ── 2. Monthly × Category ──────────────────────────────────────────────
    monthly_category = _add_margin(
        tmp.groupby(["YearMonth", "Category"], observed=True)
           .agg(
               total_revenue = ("Sales",  "sum"),
               total_profit  = ("Profit", "sum"),
               total_orders  = ("Order ID", "nunique"),
           )
           .reset_index()
    )

    # ── 3. Sub-Category profitability (all time) ───────────────────────────
    subcategory = _add_margin(
        tmp.groupby(["Category", "Sub-Category"], observed=True)
           .agg(
               total_revenue = ("Sales",    "sum"),
               total_profit  = ("Profit",   "sum"),
               avg_discount  = ("Discount", "mean"),
               total_orders  = ("Order ID", "nunique"),
           )
           .reset_index()
           .sort_values("total_revenue", ascending=False)
    )

    # ── 4. Discount bucket analysis (pd.cut — McKinney Ch.8) ──────────────
    # O(n) cut + O(n log k) groupby — fully vectorized
    tmp["disc_bucket"] = pd.cut(
        tmp["Discount"],
        bins=[-0.001, 0.0, 0.20, 0.40, 0.60, 1.0],
        labels=["No Discount", "1–20%", "21–40%", "41–60%", "61–80%"],
    ).astype(str)

    disc_grp = tmp.groupby("disc_bucket", observed=True)
    disc_buckets = pd.DataFrame({
        "bucket"           : disc_grp["Sales"].count().index,
        "count"            : disc_grp["Sales"].count().values,
        "avg_profit"       : disc_grp["Profit"].mean().round(2).values,
        "avg_revenue"      : disc_grp["Sales"].mean().round(2).values,
        "avg_discount_pct" : (disc_grp["Discount"].mean() * 100).round(1).values,
    })
    # avg profit margin per bucket — element-wise vectorized
    disc_buckets["avg_margin_pct"] = (
        disc_buckets["avg_profit"] / disc_buckets["avg_revenue"].replace(0, np.nan) * 100
    ).round(2)

    # ── 5. Feature-engineering stats (populated by caller if fe_stats provided) ──
    fe_stats = pipeline_stats.pop("fe_stats", {}) if pipeline_stats else {}

    # ── 6. Assemble payload ────────────────────────────────────────────────
    payload = {
        "meta": {
            "description"  : "Multi-dimensional Superstore EDA — FastAPI cache layer",
            "generated_at" : pd.Timestamp.utcnow().isoformat(),
            "date_range"   : [tmp["YearMonth"].min(), tmp["YearMonth"].max()],
            "regions"      : sorted(tmp["Region"].unique().tolist()),
            "categories"   : sorted(tmp["Category"].unique().tolist()),
        },
        "pipeline_stats"   : pipeline_stats or {},
        "monthly_region"   : monthly_region.to_dict(orient="records"),
        "monthly_category" : monthly_category.to_dict(orient="records"),
        "subcategory"      : subcategory.to_dict(orient="records"),
        "discount_buckets" : disc_buckets.to_dict(orient="records"),
        "feature_engineering": fe_stats,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    kb = path.stat().st_size / 1024
    print(f"[CACHE] Exported → {path}  ({kb:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# 5. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

#  All features created via vectorized ops — O(n), no row iteration.
#  Source: McKinney Ch.7 (derived columns), Ch.11 (dt accessor), Ch.8 (pd.cut)

SCHEMA = [
    {"col": "Row ID",       "dtype": "int32",          "desc": "Sequential row identifier"},
    {"col": "Order ID",     "dtype": "object",         "desc": "Unique order key (multiple products per order)"},
    {"col": "Order Date",   "dtype": "datetime64[ns]", "desc": "Date the order was placed"},
    {"col": "Ship Date",    "dtype": "datetime64[ns]", "desc": "Date the order was shipped"},
    {"col": "Ship Mode",    "dtype": "category",       "desc": "Shipping tier: Same Day / First / Second / Standard"},
    {"col": "Customer ID",  "dtype": "object",         "desc": "Unique customer identifier"},
    {"col": "Segment",      "dtype": "category",       "desc": "Customer segment: Consumer / Corporate / Home Office"},
    {"col": "Country",      "dtype": "category",       "desc": "Always 'United States' in this dataset"},
    {"col": "City",         "dtype": "category",       "desc": "City of the delivery address"},
    {"col": "State",        "dtype": "category",       "desc": "US state of the delivery address"},
    {"col": "Region",       "dtype": "category",       "desc": "Geographic macro-region: West / East / Central / South"},
    {"col": "Category",     "dtype": "category",       "desc": "Product category: Technology / Furniture / Office Supplies"},
    {"col": "Sub-Category", "dtype": "category",       "desc": "17 product sub-categories (Phones, Chairs, Binders…)"},
    {"col": "Sales",        "dtype": "float32",        "desc": "Transaction revenue in USD"},
    {"col": "Quantity",     "dtype": "int16",          "desc": "Units ordered per transaction"},
    {"col": "Discount",     "dtype": "float32",        "desc": "Fractional discount applied (0.0 – 0.8)"},
    {"col": "Profit",       "dtype": "float32",        "desc": "Profit or loss on the transaction in USD"},
]

ENGINEERED_FEATURES = [
    {"name": "ship_lag_days",    "dtype": "int8",     "method": "(Ship Date − Order Date).dt.days",               "desc": "Fulfilment speed — days from order to shipment"},
    {"name": "revenue_per_unit", "dtype": "float32",  "method": "Sales / Quantity",                                "desc": "Normalised revenue per unit sold"},
    {"name": "profit_per_unit",  "dtype": "float32",  "method": "Profit / Quantity",                               "desc": "Per-unit profit contribution"},
    {"name": "effective_margin", "dtype": "float32",  "method": "Profit / Sales",                                  "desc": "True margin ratio before rounding"},
    {"name": "is_loss",          "dtype": "bool",     "method": "Profit < 0",                                      "desc": "Boolean flag for loss-making transactions"},
    {"name": "is_high_discount", "dtype": "bool",     "method": "Discount >= 0.4",                                 "desc": "Flag for aggressive (≥40%) discounts"},
    {"name": "quarter",          "dtype": "int8",     "method": "Order Date.dt.quarter",                           "desc": "Fiscal quarter (1–4) for seasonality analysis"},
    {"name": "season",           "dtype": "category", "method": "month→map({12,1,2:'Winter',…})",                  "desc": "Meteorological season derived from order month"},
    {"name": "order_size",       "dtype": "category", "method": "pd.cut(Sales, [0,100,500,1500,∞])",               "desc": "Transaction size tier: Small/Medium/Large/Enterprise"},
]


def feature_engineering(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Derive 9 new columns from existing data — all vectorized.

    Complexity : O(n) per feature — no apply(), no iterrows()
    Returns (enriched_df, stats_dict_for_JSON)
    """
    df = df.copy()

    # ── 1. Fulfilment lag — Ch.11: timedelta arithmetic ───────────────────
    df["ship_lag_days"] = (
        (df["Ship Date"] - df["Order Date"]).dt.days
    ).astype(np.int8)

    # ── 2. Per-unit economics — vectorized division ────────────────────────
    qty = df["Quantity"].astype(np.float32)
    df["revenue_per_unit"] = (df["Sales"]  / qty).astype(np.float32)
    df["profit_per_unit"]  = (df["Profit"] / qty).astype(np.float32)

    # ── 3. True margin ratio — safe divide ────────────────────────────────
    df["effective_margin"] = (
        df["Profit"] / df["Sales"].replace(0.0, np.nan)
    ).astype(np.float32)

    # ── 4. Boolean flags — O(n) comparison broadcast ──────────────────────
    df["is_loss"]          = df["Profit"]   < 0
    df["is_high_discount"] = df["Discount"] >= 0.4

    # ── 5. Calendar features — Ch.11: dt accessor ─────────────────────────
    df["quarter"] = df["Order Date"].dt.quarter.astype(np.int8)
    df["year"]    = df["Order Date"].dt.year.astype(np.int16)

    month_to_season: dict[int, str] = {
        12: "Winter", 1: "Winter",  2: "Winter",
        3:  "Spring", 4: "Spring",  5: "Spring",
        6:  "Summer", 7: "Summer",  8: "Summer",
        9:  "Fall",   10: "Fall",   11: "Fall",
    }
    # map() is vectorized over Series — O(n) hash-lookup
    df["season"] = df["Order Date"].dt.month.map(month_to_season).astype("category")

    # ── 6. Order size bucket — Ch.8: pd.cut  O(n) ─────────────────────────
    df["order_size"] = pd.cut(
        df["Sales"],
        bins=[0, 100, 500, 1_500, np.inf],
        labels=["Small (<$100)", "Medium ($100–500)", "Large ($500–1.5K)", "Enterprise (>$1.5K)"],
    ).astype("category")

    # ══ Aggregate stats for JSON export ════════════════════════════════════

    # Ship lag distribution (histogram buckets)
    lag_cut = pd.cut(df["ship_lag_days"],
                     bins=[-1, 0, 1, 3, 5, 7, 30],
                     labels=["Same day", "1 day", "2–3 days", "4–5 days", "6–7 days", "7+ days"])
    ship_lag_dist = (
        lag_cut.value_counts()
               .reindex(["Same day", "1 day", "2–3 days", "4–5 days", "6–7 days", "7+ days"])
               .reset_index()
               .rename(columns={"index": "bucket", "count": "count"})
    )
    ship_lag_dist.columns = ["bucket", "count"]

    # Quarterly aggregation — O(n log 4)
    quarterly = (
        df.groupby("quarter", observed=True)
          .agg(
              total_revenue = ("Sales",    "sum"),
              total_profit  = ("Profit",   "sum"),
              total_orders  = ("Order ID", "nunique"),
              avg_margin    = ("effective_margin", "mean"),
          )
          .reset_index()
    )
    quarterly["quarter"]      = ("Q" + quarterly["quarter"].astype(str))
    quarterly["profit_margin_pct"] = (quarterly["total_profit"] / quarterly["total_revenue"] * 100).round(2)
    fc = quarterly.select_dtypes(include="float").columns
    quarterly[fc] = quarterly[fc].round(2)

    # Seasonal aggregation
    seasonal = (
        df.groupby("season", observed=True)
          .agg(total_revenue=("Sales", "sum"), total_profit=("Profit", "sum"),
               total_orders=("Order ID", "nunique"))
          .reset_index()
    )
    seasonal["profit_margin_pct"] = (seasonal["total_profit"] / seasonal["total_revenue"] * 100).round(2)
    fc2 = seasonal.select_dtypes(include="float").columns
    seasonal[fc2] = seasonal[fc2].round(2)

    # Order size distribution
    order_size_dist = (
        df.groupby("order_size", observed=True)
          .agg(count=("Sales", "count"), total_revenue=("Sales", "sum"),
               avg_profit_margin=("effective_margin", "mean"))
          .reset_index()
    )
    order_size_dist["avg_profit_margin"] = (order_size_dist["avg_profit_margin"] * 100).round(2)
    order_size_dist["total_revenue"]     = order_size_dist["total_revenue"].round(2)
    order_size_dist["order_size"]        = order_size_dist["order_size"].astype(str)

    # Loss transaction analysis
    loss_total = int(df["is_loss"].sum())
    loss_by_cat = (
        df.groupby(["Category", "is_loss"], observed=True)["Sales"]
          .count().unstack(fill_value=0).reset_index()
    )
    loss_by_cat.columns = [str(c) for c in loss_by_cat.columns]
    loss_by_reg = (
        df.groupby(["Region", "is_loss"], observed=True)["Sales"]
          .count().unstack(fill_value=0).reset_index()
    )
    loss_by_reg.columns = [str(c) for c in loss_by_reg.columns]

    n = len(df)
    fe_stats: dict = {
        "features_added"  : [f["name"] for f in ENGINEERED_FEATURES],
        "ship_lag_dist"   : ship_lag_dist.to_dict(orient="records"),
        "quarterly"       : quarterly.to_dict(orient="records"),
        "seasonal"        : seasonal.to_dict(orient="records"),
        "order_size_dist" : order_size_dist.to_dict(orient="records"),
        "loss_analysis"   : {
            "total_loss_txns" : loss_total,
            "loss_pct"        : round(loss_total / n * 100, 1),
            "high_disc_txns"  : int(df["is_high_discount"].sum()),
            "high_disc_pct"   : round(df["is_high_discount"].sum() / n * 100, 1),
            "by_category"     : loss_by_cat.to_dict(orient="records"),
            "by_region"       : loss_by_reg.to_dict(orient="records"),
        },
        "avg_ship_lag_by_mode": (
            df.groupby("Ship Mode", observed=True)["ship_lag_days"]
              .mean().round(1)
              .reset_index()
              .rename(columns={"ship_lag_days": "avg_days"})
              .assign(**{"Ship Mode": lambda x: x["Ship Mode"].astype(str)})
              .to_dict(orient="records")
        ),
    }

    print(f"[FE] Added {len(ENGINEERED_FEATURES)} features  |  "
          f"loss txns={loss_total} ({loss_total/n*100:.1f}%)  |  "
          f"avg ship lag={df['ship_lag_days'].mean():.1f} days")

    return df, fe_stats


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(data_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Orchestrates all EDA stages. Returns the final flagged DataFrame.
    Safe to call from FastAPI startup or a Jupyter kernel.
    """
    src = data_path or DATA_PATH
    print(f"\n{'═'*60}")
    print(f"  Superstore EDA Pipeline  |  source: {src.name}")
    print(f"{'═'*60}\n")

    # Stage 1 — Ingest & optimize
    df, mem_stats = load_and_optimize(src)

    # Stage 2 — Outlier flagging
    print("── STAGE 2: IQR Outlier Analysis ──")
    df, iqr_stats = flag_outliers(df, columns=["Sales", "Profit"])

    # Stage 3 — Feature engineering
    print("── STAGE 3: Feature Engineering ──")
    df, fe_stats = feature_engineering(df)

    # Stage 4 — Plots
    print("── STAGE 4: Generating Plots ──")
    plot_a_sales_distribution(df)
    plot_b_profit_by_region_category(df)
    plot_c_monthly_revenue_and_margin(df)
    plot_d_correlation_heatmap(df)

    # Stage 5 — Cache export
    print("── STAGE 5: Exporting Summary Cache ──")
    pipeline_stats = {**mem_stats, "outliers": iqr_stats, "fe_stats": fe_stats,
                      "schema": SCHEMA, "engineered_features": ENGINEERED_FEATURES}
    export_summary_cache(df, CACHE_PATH, pipeline_stats=pipeline_stats)

    print(f"\n{'═'*60}")
    print("  Pipeline complete.")
    print(f"  Plots  → {OUTPUT_DIR}/")
    print(f"  Cache  → {CACHE_PATH}")
    print(f"{'═'*60}\n")

    return df


if __name__ == "__main__":
    run_pipeline()
