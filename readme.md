# Superstore EDA Dashboard

> A production-grade exploratory data analysis pipeline and interactive dashboard built on the Tableau Superstore dataset — covering memory optimisation, IQR outlier detection, feature engineering, and multi-dimensional profitability analysis.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-black?style=flat&logo=next.js&logoColor=white)
![Recharts](https://img.shields.io/badge/Recharts-2.x-22d3ee?style=flat)
![Tailwind](https://img.shields.io/badge/Tailwind-3.x-38bdf8?style=flat&logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat)

---

## Overview

End-to-end EDA project that takes the raw Kaggle Superstore CSV(2015-2019) through a five-stage Python pipeline, then surfaces the results in an interactive dark-themed dashboard. The pipeline enforces strict vectorisation throughout — no `iterrows`, no `apply` for row-wise logic — and applies dtype downcasting to cut memory usage by ~40% before any analysis begins.

The project answers: *"What does retail profitability actually look like across regions, product categories, discount tiers, and time — and how do you build an EDA workflow rigorous enough to publish?"*

(P.S. This has been a proper end-to-end project focused on writing correct, memory-efficient pandas code rather than rushing to conclusions. The vectorisation constraints and dtype strategy were deliberate choices informed by McKinney's *Python for Data Analysis*. Open to feedback on feature engineering choices or dashboard layout.)

---

## Pipeline Stages

| Stage | Function | What it does |
|---|---|---|
| **1 — Ingest & optimise** | `load_and_optimize()` | Loads CSV, downcasts `float64→float32`, `int64→int32/int16`, encodes 8 low-cardinality string columns as `category`, parses dates to `datetime64[ns]` |
| **2 — Outlier detection** | `flag_outliers()` | Vectorised IQR fence on Sales and Profit; composite `is_outlier` boolean mask across columns; O(n) per column via `np.percentile` |
| **3 — Feature engineering** | `feature_engineering()` | Derives 9 new columns — fulfilment lag, per-unit economics, margin ratio, loss/discount flags, calendar features, order size tiers; all O(n), zero `apply()` |
| **4 — Chart generation** | `plot_a/b/c/d_*()` | Four Matplotlib/Seaborn figures: sales distribution, profit variance by region & category, monthly revenue + margin trend, Pearson correlation heatmap |
| **5 — JSON cache export** | `export_summary_cache()` | Writes multi-dimensional JSON (monthly×region, monthly×category, sub-category ranking, discount buckets, pipeline metadata) for the Next.js frontend |

---

## Architecture

```
superstore_dataset.csv
        │
        ▼
┌──────────────────────┐
│  load_and_optimize() │  ← dtype downcasting, ~40% memory reduction
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   flag_outliers()    │  ← IQR fence, composite is_outlier mask
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ feature_engineering()│  ← 9 derived columns, all vectorised
└──────┬───────────────┘
       │
  ┌────┴──────────────────────────┐
  ▼                               ▼
plot_a/b/c/d_*()       export_summary_cache()
output/plots/*.png     data/superstore_eda_summary.json
                                  │
                                  ▼
                       frontend/public/ (served to browser)
                                  │
                                  ▼
                       Next.js 14 Dashboard (Recharts)
```

---

## Features

- **Memory-optimised ingestion** — dtype strategy cuts footprint ~40% before any analysis; `category` encoding for 8 string columns gives 20–40× per-column reduction
- **Vectorised IQR outlier detection** — per-column fence computed in a single `np.percentile` pass; composite any-column flag with no loops
- **9 engineered features** — `ship_lag_days`, `revenue_per_unit`, `profit_per_unit`, `effective_margin`, `is_loss`, `is_high_discount`, `quarter`, `season`, `order_size`
- **4 publication-ready charts** — histogram + KDE, violin + box by segment, dual-axis time series, Pearson heatmap; saved as 150 DPI PNGs
- **Interactive Next.js dashboard** — region and category filters applied across all charts simultaneously; dark-themed, fully responsive
- **Discount impact analysis** — 5-bucket breakdown (No Discount → 61–80%) showing how margin collapses under aggressive discounting
- **Seasonal & quarterly breakdowns** — Q1–Q4 and Spring/Summer/Fall/Winter aggregations for temporal pattern surfacing
- **Ship lag analysis** — fulfilment speed distribution and average lag by shipping mode

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data pipeline | Python 3.9+, pandas 2.x, NumPy 2.x |
| Visualisation | Matplotlib 3.x, Seaborn 0.13.x |
| Dependency management | [uv](https://github.com/astral-sh/uv) |
| Frontend | Next.js 14, TypeScript |
| Charts | Recharts 2.x |
| Styling | Tailwind CSS 3.x |
| Testing | pytest |

---

## Project Structure

```
superstore-eda-dashboard/
├── eda_analysis.py              # Five-stage EDA pipeline — run this first
├── pyproject.toml               # Python dependencies (managed with uv)
├── uv.lock
├── data/
│   ├── superstore_dataset.csv   # Raw Superstore dataset (~10K rows)
│   └── superstore_eda_summary.json  # Pre-computed JSON cache
├── output/
│   └── plots/                   # Generated charts (gitignored)
│       ├── chart_A_sales_distribution.png
│       ├── chart_B_profit_region_category.png
│       ├── chart_C_monthly_trend.png
│       └── chart_D_correlation_heatmap.png
└── frontend/
    ├── app/
    │   ├── page.tsx             # Main dashboard — all charts and filters
    │   ├── layout.tsx           # Root layout + metadata
    │   └── globals.css          # Tailwind base + mono font
    ├── public/
    │   └── superstore_eda_summary.json  # Served directly to the browser
    ├── package.json
    └── tailwind.config.ts
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- Node.js 18+
- [uv](https://github.com/astral-sh/uv) — `pip install uv`

### 1 — Clone and install Python dependencies

```bash
git clone https://github.com/AnshukmanMJ/superstore-eda-dashboard.git
cd superstore-eda-dashboard

uv sync
```

### 2 — Run the EDA pipeline

```bash
python eda_analysis.py
```

This will:
- Print the memory profile (before and after optimisation)
- Print IQR outlier stats for Sales and Profit
- Save four charts to `output/plots/`
- Write `data/superstore_eda_summary.json`

### 3 — Copy the JSON cache to the frontend

```bash
cp data/superstore_eda_summary.json frontend/public/
```

The pre-computed cache is already included in the repo — this step is only needed if you regenerate it.

### 4 — Start the dashboard

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## Engineered Features

| Feature | dtype | Method | Description |
|---|---|---|---|
| `ship_lag_days` | `int8` | `(Ship Date − Order Date).dt.days` | Fulfilment speed in days |
| `revenue_per_unit` | `float32` | `Sales / Quantity` | Normalised revenue per unit |
| `profit_per_unit` | `float32` | `Profit / Quantity` | Per-unit profit contribution |
| `effective_margin` | `float32` | `Profit / Sales` | True margin ratio |
| `is_loss` | `bool` | `Profit < 0` | Loss-making transaction flag |
| `is_high_discount` | `bool` | `Discount >= 0.4` | Aggressive (≥40%) discount flag |
| `quarter` | `int8` | `Order Date.dt.quarter` | Fiscal quarter (1–4) |
| `season` | `category` | month → map | Meteorological season |
| `order_size` | `category` | `pd.cut(Sales, [0,100,500,1500,∞])` | Transaction size tier |

---

## Memory Optimisation Strategy

| Change | Columns affected | Rationale |
|---|---|---|
| `float64` → `float32` | Sales, Profit, Discount | Halves per-column footprint; precision adequate for currency values |
| `int64` → `int32` | Row ID | Max value fits in 32-bit range |
| `int64` → `int16` | Quantity | Max ~14 units — well within int16 bounds |
| `object` → `category` | Ship Mode, Segment, Country, City, State, Region, Category, Sub-Category | 8 low-cardinality columns; 20–40× reduction each via hash encoding |
| `object` → `datetime64[ns]` | Order Date, Ship Date | Enables `.dt` accessor for all temporal features without loops |

---

## Dataset

The [Tableau Superstore dataset](https://community.tableau.com/s/question/0D54T00000CWeX8SAL/sample-superstore-sales-excelxls) — a synthetic US retail dataset covering four years of orders (2015–2018) across three product categories, four geographic regions, and ~10,000 transactions.

---

## Demo Screenshots & Deployment

Project live at: https://superstore-eda-dashboard-fbnx.vercel.app/
<img width="1309" height="796" alt="Screenshot 2026-06-13 at 16 24 57" src="https://github.com/user-attachments/assets/c6bc82e6-9bd7-457d-b64f-47f879ce3d7c" />
<img width="1278" height="859" alt="Screenshot 2026-06-13 at 16 25 15" src="https://github.com/user-attachments/assets/e9edeb2e-0208-48c7-81f3-9738d3fe9af5" />

## License

MIT
