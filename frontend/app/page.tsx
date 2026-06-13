"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell,
  Legend, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";

// ─────────────────────────────────────────────────────────────────────────────
// TYPES
// ─────────────────────────────────────────────────────────────────────────────
interface MonthlyRegion   { YearMonth: string; Region: string; total_revenue: number; total_profit: number; avg_discount: number; total_orders: number; avg_sales_per_tx: number; profit_margin_pct: number; }
interface MonthlyCategory { YearMonth: string; Category: string; total_revenue: number; total_profit: number; total_orders: number; profit_margin_pct: number; }
interface SubCategory     { Category: string; "Sub-Category": string; total_revenue: number; total_profit: number; avg_discount: number; total_orders: number; profit_margin_pct: number; }
interface DiscountBucket  { bucket: string; count: number; avg_profit: number; avg_revenue: number; avg_discount_pct: number; avg_margin_pct: number; }
interface SchemaRow       { col: string; dtype: string; desc: string; }
interface EngFeature      { name: string; dtype: string; method: string; desc: string; }
interface ShipLagRow      { bucket: string; count: number; }
interface QuarterRow      { quarter: string; total_revenue: number; total_profit: number; total_orders: number; profit_margin_pct: number; }
interface SeasonRow       { season: string; total_revenue: number; total_profit: number; profit_margin_pct: number; }
interface OrderSizeRow    { order_size: string; count: number; total_revenue: number; avg_profit_margin: number; }
interface ShipModeAvg     { "Ship Mode": string; avg_days: number; }

interface EDAPayload {
  meta: { regions: string[]; categories: string[]; date_range: [string, string] };
  pipeline_stats: {
    baseline_mb: number; optimized_mb: number; memory_reduction_pct: number;
    total_rows: number; total_cols: number;
    dtype_changes: Record<string, string[]>;
    outliers: { total_flagged: number; total_pct: number; columns: Record<string, { q25: number; q75: number; iqr: number; lower: number; upper: number; count: number; pct: number }> };
    schema: SchemaRow[];
    engineered_features: EngFeature[];
  };
  monthly_region: MonthlyRegion[];
  monthly_category: MonthlyCategory[];
  subcategory: SubCategory[];
  discount_buckets: DiscountBucket[];
  feature_engineering: {
    ship_lag_dist: ShipLagRow[];
    quarterly: QuarterRow[];
    seasonal: SeasonRow[];
    order_size_dist: OrderSizeRow[];
    avg_ship_lag_by_mode: ShipModeAvg[];
    loss_analysis: { total_loss_txns: number; loss_pct: number; high_disc_txns: number; high_disc_pct: number };
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────
const REGION_COLORS: Record<string, string> = { West: "#22d3ee", East: "#4ade80", Central: "#fbbf24", South: "#f472b6" };
const CAT_COLORS:    Record<string, string> = { Technology: "#818cf8", Furniture: "#fb923c", "Office Supplies": "#34d399" };
const DTYPE_COLORS:  Record<string, string> = { float32: "#22d3ee", float64: "#555", category: "#a78bfa", "datetime64[ns]": "#fbbf24", int8: "#4ade80", int16: "#4ade80", int32: "#4ade80", int64: "#555", object: "#666", bool: "#f472b6" };
const SEASON_COLORS: Record<string, string> = { Spring: "#4ade80", Summer: "#fbbf24", Fall: "#fb923c", Winter: "#818cf8" };
const BUCKET_ORDER = ["No Discount", "1–20%", "21–40%", "41–60%", "61–80%"];
const SEASON_ORDER = ["Spring", "Summer", "Fall", "Winter"];

const tt  = { backgroundColor: "#111", border: "1px solid #222", borderRadius: "6px", color: "#eee", fontSize: "12px", padding: "8px 12px" };
const fmtK   = (v: number) => v >= 1e6 ? `$${(v/1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v/1e3).toFixed(1)}K` : `$${v.toFixed(0)}`;
const fmtPct = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;

// ─────────────────────────────────────────────────────────────────────────────
// MICRO-COMPONENTS
// ─────────────────────────────────────────────────────────────────────────────
function Tag({ children, color = "#22d3ee" }: { children: React.ReactNode; color?: string }) {
  return (
    <span className="mono text-[10px] px-2 py-0.5 rounded-sm border font-medium"
          style={{ color, borderColor: color + "44", backgroundColor: color + "10" }}>
      {children}
    </span>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 mb-6">
      <span className="text-[10px] mono uppercase tracking-[0.2em] text-[#444] shrink-0">{children}</span>
      <span className="flex-1 h-px bg-[#1a1a1a]" />
    </div>
  );
}

function KpiCard({ label, value, sub, color = "#efefef" }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#2a2a2a] transition-colors">
      <p className="text-[10px] uppercase tracking-widest text-[#444] mono mb-2">{label}</p>
      <p className="text-2xl font-semibold mono" style={{ color }}>{value}</p>
      {sub && <p className="text-[11px] text-[#555] mt-1">{sub}</p>}
    </div>
  );
}

function DtypeTag({ dtype }: { dtype: string }) {
  const color = DTYPE_COLORS[dtype] ?? "#666";
  return <Tag color={color}>{dtype}</Tag>;
}

function ChartCard({ title, sub, children }: { title: string; sub?: string; children: React.ReactNode }) {
  return (
    <div>
      <p className="text-sm font-semibold text-[#ccc] mb-0.5">{title}</p>
      {sub && <p className="text-[11px] text-[#555] mb-3">{sub}</p>}
      <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">{children}</div>
    </div>
  );
}

function CodeSnippet({ code }: { code: string }) {
  const html = code
    .replace(/\b(import|from|as|def|return|for|in|if|not|and|or|None|True|False)\b/g, '<span class="kw">$1</span>')
    .replace(/\b(np|pd|df|tmp|summary|monthly|vals|iqr|q25|q75)\b/g, '<span class="op">$1</span>')
    .replace(/"([^"]*)"/g, '"<span class="str">$1</span>"')
    .replace(/'([^']*)'/g, `'<span class="str">$1</span>'`)
    .replace(/\b(\d+\.?\d*)\b/g, '<span class="num">$1</span>')
    .replace(/(#.*)$/gm, '<span class="cm">$1</span>');
  return <pre className="code-block text-[11px] leading-relaxed overflow-x-auto" dangerouslySetInnerHTML={{ __html: html }} />;
}

// ─────────────────────────────────────────────────────────────────────────────
// STATIC DATA
// ─────────────────────────────────────────────────────────────────────────────
const PIPELINE_STEPS = [
  { num: "01", title: "Ingest & Profile",     tag: "pandas",  color: "#22d3ee", stat: "9,994 rows · 21 cols",    desc: "pd.read_csv + df.info(memory_usage='deep') baseline. Inspect dtypes, null counts, value ranges." },
  { num: "02", title: "Memory Optimize",      tag: "numpy",   color: "#a78bfa", stat: "10.14 MB → 3.82 MB",      desc: "Downcast float64→float32, int64→int16/int32, encode 8 string cols as category dtype." },
  { num: "03", title: "Outlier Analysis",     tag: "numpy",   color: "#fbbf24", stat: "2,576 rows flagged (25.8%)", desc: "Vectorized IQR with np.percentile. Boolean masks only — zero row iteration." },
  { num: "04", title: "Feature Engineering",  tag: "pandas",  color: "#f472b6", stat: "9 new derived columns",   desc: "ship_lag_days, per-unit economics, loss flag, quarter/season, order size bucket." },
  { num: "05", title: "Aggregate & Export",   tag: "pandas",  color: "#4ade80", stat: "5 data slices · 105 KB",  desc: "groupby across month×region, month×category, sub-category. pd.cut discount buckets. JSON." },
];

const CONCEPTS = [
  { chapter: "Ch 4 · NumPy", title: "Vectorized IQR Outlier Detection", impact: "~0.1ms for 9,994 rows — no Python loop", color: "#22d3ee",
    body: "McKinney's core thesis: replace element-wise loops with NumPy C-level array ops. np.percentile computes Q25/Q75 in one pass; the boolean mask broadcasts across the whole array simultaneously.",
    code: `vals = df["Sales"].to_numpy(dtype=np.float32)
q25, q75 = np.percentile(vals, [25, 75])  # single O(n) pass
iqr = q75 - q25
lower, upper = q25 - 1.5 * iqr, q75 + 1.5 * iqr
df["Sales_outlier"] = (vals < lower) | (vals > upper)  # broadcast` },
  { chapter: "Ch 5 · pandas dtypes", title: "Memory Downcasting via dtype Coercion", impact: "62.3% memory reduction (10.14 MB → 3.82 MB)", color: "#a78bfa",
    body: "pandas defaults to the widest safe dtype. Explicit casting to the smallest fitting type cuts memory 2.65×. float32 covers all USD amounts; int16 safely holds Quantity (max 14); category dtype stores 8 repeated strings as int8 codes.",
    code: `float_cols = df.select_dtypes(include="float64").columns
df[float_cols] = df[float_cols].astype(np.float32)
df["Quantity"] = df["Quantity"].astype(np.int16)
cat_cols = ["Ship Mode","Region","Category","Sub-Category","Segment"]
df[cat_cols] = df[cat_cols].astype("category")  # stores codes, not strings` },
  { chapter: "Ch 11 · Time Series", title: "Period-based Temporal Aggregation", impact: "9,994 rows → 48 clean monthly buckets", color: "#fb923c",
    body: "The .dt accessor exposes datetime components without loops. to_period('M') maps every date to its containing month-period, enabling trivial groupby across 4 years of data.",
    code: `df["Order Date"] = pd.to_datetime(df["Order Date"])
tmp["YearMonth"] = df["Order Date"].dt.to_period("M")
tmp["quarter"]   = df["Order Date"].dt.quarter   # Ch.11 dt accessor
tmp["season"]    = df["Order Date"].dt.month.map(month_to_season)` },
  { chapter: "Ch 8 · GroupBy", title: "Named Aggregation with split-apply-combine", impact: "192 region×month records in one pass", color: "#4ade80",
    body: "Named aggregation (the dict inside .agg()) renames output columns in-place without a .rename() pass. observed=True prevents empty phantom groups for category dtypes — a common pandas gotcha.",
    code: `summary = (
    df.groupby(["YearMonth","Region"], observed=True)
      .agg(
          total_revenue    = ("Sales",    "sum"),
          total_orders     = ("Order ID", "nunique"),
          avg_sales_per_tx = ("Sales",    "mean"),
      )
      .reset_index()
)` },
  { chapter: "Ch 8 · Binning", title: "pd.cut for Discount Tier Analysis", impact: "Pinpoints exactly where margin turns negative", color: "#fbbf24",
    body: "pd.cut bins a continuous variable into labelled intervals in O(n) — no apply, no loop. Combined with groupby it answers 'what happens to profit margin as discount increases?' in two lines. Above 20% discount, average margin flips negative.",
    code: `tmp["disc_bucket"] = pd.cut(
    tmp["Discount"],
    bins=[-0.001, 0.0, 0.20, 0.40, 0.60, 1.0],
    labels=["No Discount","1–20%","21–40%","41–60%","61–80%"],
)
disc_stats = tmp.groupby("disc_bucket")["Profit"].mean()` },
];

// ─────────────────────────────────────────────────────────────────────────────
// MAIN PAGE
// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard() {
  const [data, setData]       = useState<EDAPayload | null>(null);
  const [activeRegions, setActiveRegions] = useState(new Set(["West","East","Central","South"]));
  const [activeYear, setActiveYear]       = useState("All");
  const [metricMode, setMetricMode]       = useState<"revenue"|"profit">("revenue");
  const [subSort, setSubSort]             = useState<"revenue"|"margin">("revenue");
  const [openConcept, setOpenConcept]     = useState<number|null>(null);
  const [schemaOpen, setSchemaOpen]       = useState(false);

  useEffect(() => {
    fetch("/superstore_eda_summary.json").then(r => r.json()).then(setData);
  }, []);

  // ── Derived ───────────────────────────────────────────────────────────────
  const years = useMemo(() => {
    if (!data) return [];
    return ["All", ...Array.from(new Set(data.monthly_region.map(r => r.YearMonth.slice(0,4)))).sort()];
  }, [data]);

  const filteredMR = useMemo(() =>
    data?.monthly_region.filter(r =>
      activeRegions.has(r.Region) &&
      (activeYear === "All" || r.YearMonth.startsWith(activeYear))
    ) ?? [], [data, activeRegions, activeYear]);

  const kpis = useMemo(() => {
    if (!filteredMR.length) return null;
    const rev    = filteredMR.reduce((s,r) => s + r.total_revenue, 0);
    const profit = filteredMR.reduce((s,r) => s + r.total_profit, 0);
    const orders = filteredMR.reduce((s,r) => s + r.total_orders, 0);
    const disc   = filteredMR.reduce((s,r) => s + r.avg_discount, 0) / filteredMR.length;
    return { rev, profit, margin: profit/rev*100, orders, disc };
  }, [filteredMR]);

  const monthlyTrend = useMemo(() => {
    const map = new Map<string,{rev:number;profit:number;orders:number}>();
    filteredMR.forEach(r => {
      const c = map.get(r.YearMonth) ?? {rev:0,profit:0,orders:0};
      c.rev += r.total_revenue; c.profit += r.total_profit; c.orders += r.total_orders;
      map.set(r.YearMonth, c);
    });
    const arr = Array.from(map.entries()).sort(([a],[b]) => a.localeCompare(b));
    return arr.map(([month,v],i) => ({
      month: month.slice(2),
      Revenue: Math.round(v.rev), Profit: Math.round(v.profit), Orders: v.orders,
      MoMGrowth: i>0 ? +((v.rev/arr[i-1][1].rev-1)*100).toFixed(1) : 0,
    }));
  }, [filteredMR]);

  const catTrend = useMemo(() => {
    if (!data) return [];
    const filtered = data.monthly_category.filter(r => activeYear==="All" || r.YearMonth.startsWith(activeYear));
    const map = new Map<string,Record<string,number>>();
    filtered.forEach(r => {
      const c = map.get(r.YearMonth) ?? {};
      c[r.Category] = Math.round(metricMode==="revenue" ? r.total_revenue : r.total_profit);
      map.set(r.YearMonth, c);
    });
    return Array.from(map.entries()).sort(([a],[b]) => a.localeCompare(b)).map(([m,v]) => ({month:m.slice(2),...v}));
  }, [data, activeYear, metricMode]);

  const subData = useMemo(() =>
    data ? [...data.subcategory]
      .sort((a,b) => subSort==="revenue" ? b.total_revenue-a.total_revenue : b.profit_margin_pct-a.profit_margin_pct)
      .slice(0,12) : [], [data, subSort]);

  const yearlyRegion = useMemo(() => {
    const map = new Map<string,Record<string,number>>();
    data?.monthly_region.forEach(r => {
      const yr = r.YearMonth.slice(0,4);
      const c = map.get(yr) ?? {};
      c[r.Region] = Math.round((c[r.Region]??0) + r.total_revenue);
      map.set(yr, c);
    });
    return Array.from(map.entries()).sort(([a],[b])=>a.localeCompare(b)).map(([year,v])=>({year,...v}));
  }, [data]);

  const discData = useMemo(() =>
    BUCKET_ORDER.map(b => data?.discount_buckets.find(d => d.bucket===b)).filter(Boolean) as DiscountBucket[],
  [data]);

  const seasonData = useMemo(() =>
    data ? SEASON_ORDER.map(s => data.feature_engineering.seasonal.find(r=>r.season===s)).filter(Boolean) as SeasonRow[] : [],
  [data]);

  const ps = data?.pipeline_stats;
  const fe = data?.feature_engineering;

  if (!data || !kpis || !ps || !fe) {
    return (
      <main className="flex h-screen items-center justify-center">
        <p className="mono text-[#333] text-sm animate-pulse">loading pipeline data…</p>
      </main>
    );
  }

  const toggleRegion = (r: string) => setActiveRegions(prev => {
    const n = new Set(prev);
    if (n.has(r)) { if (n.size>1) n.delete(r); } else n.add(r);
    return n;
  });

  const FilterBtn = ({ active, onClick, children, color }: { active: boolean; onClick: ()=>void; children: React.ReactNode; color?: string }) => (
    <button onClick={onClick} className="px-2.5 py-1 rounded text-[11px] mono border transition-all"
      style={active
        ? { background:(color??"#22d3ee")+"18", borderColor:(color??"#22d3ee")+"66", color:color??"#22d3ee" }
        : { background:"transparent", borderColor:"#1e1e1e", color:"#555" }}>
      {children}
    </button>
  );

  return (
    <div className="min-h-screen bg-[#080808] text-[#efefef]">

      {/* ── NAV ── */}
      <nav className="sticky top-0 z-50 border-b border-[#161616] bg-[#080808]/96 backdrop-blur-sm">
        <div className="max-w-7xl mx-auto px-4 h-12 flex items-center justify-between">
          <span className="mono text-[#22d3ee] font-bold text-sm tracking-tight">SUPERSTORE_EDA</span>
          <div className="hidden sm:flex items-center gap-5">
            {[["dataset","Dataset"],["pipeline","Pipeline"],["analysis","Analysis"],["features","Features"],["concepts","Concepts"]].map(([id,label]) => (
              <a key={id} href={`#${id}`} className="text-[11px] mono text-[#444] hover:text-[#22d3ee] transition-colors">{label}</a>
            ))}
          </div>
          <span className="text-[#333] text-xs mono">{data.meta.date_range[0]} → {data.meta.date_range[1]}</span>
        </div>
      </nav>

      <div className="max-w-7xl mx-auto px-4 py-10 space-y-16">

        {/* ═══ HERO ═══ */}
        <section className="fade-up">
          <div className="flex flex-wrap gap-2 mb-5">
            {[["Python 3.11","#22d3ee"],["pandas 2.x","#4ade80"],["NumPy 2.x","#a78bfa"],["seaborn 0.13","#fbbf24"],["matplotlib 3.9","#f472b6"]]
              .map(([l,c]) => <Tag key={l} color={c}>{l}</Tag>)}
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight mb-2">Retail Profitability EDA</h1>
          <p className="text-[#555] max-w-2xl text-sm leading-relaxed mb-6">
            A production-grade exploratory data analysis pipeline on the Superstore dataset — concepts from{" "}
            <em className="text-[#777]">Python for Data Analysis</em> (McKinney, O'Reilly).
            Every operation is vectorized. No Python loops touch the DataFrame.
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              { l:"Rows processed",   v: ps.total_rows.toLocaleString(),        c:"#22d3ee" },
              { l:"Memory saved",     v: `${ps.memory_reduction_pct}%`,          c:"#4ade80" },
              { l:"Outliers flagged", v: `${ps.outliers.total_flagged.toLocaleString()} rows`, c:"#fbbf24" },
              { l:"Features derived", v: `${ps.engineered_features.length} new`, c:"#a78bfa" },
            ].map(({l,v,c}) => (
              <div key={l} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg px-4 py-3">
                <p className="text-[10px] mono uppercase text-[#444] mb-1">{l}</p>
                <p className="mono font-semibold text-lg" style={{color:c}}>{v}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ═══ DATASET ═══ */}
        <section id="dataset">
          <SectionLabel>Dataset · Superstore 2015–2018</SectionLabel>

          {/* Description card */}
          <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5 mb-5">
            <div className="flex flex-col sm:flex-row sm:items-start gap-4">
              <div className="flex-1">
                <div className="flex items-center gap-3 mb-3">
                  <h3 className="font-semibold text-[#ddd]">Sample Superstore Dataset</h3>
                  <a href="https://www.kaggle.com/datasets/vivek468/superstore-dataset-final"
                     target="_blank" rel="noopener noreferrer">
                    <Tag color="#20BEFF">Kaggle ↗</Tag>
                  </a>
                  <Tag color="#555">Originally from Tableau</Tag>
                </div>
                <p className="text-[12px] text-[#666] leading-relaxed max-w-3xl">
                  A fictional US retail dataset originally shipped with <strong className="text-[#888]">Tableau Desktop</strong> and
                  widely adopted for BI and data analysis practice. It simulates{" "}
                  <strong className="text-[#888]">4 years (2015–2018)</strong> of order data for a single US superstore
                  chain — spanning <strong className="text-[#888]">3 product categories</strong>,{" "}
                  <strong className="text-[#888]">17 sub-categories</strong>, and{" "}
                  <strong className="text-[#888]">4 geographic regions</strong>. Each row is one product
                  in one order (a single order can have multiple rows). Key numerical signals are{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">Sales</code>,{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">Profit</code>, and{" "}
                  <code className="mono text-[#22d3ee] text-[11px]">Discount</code>.
                  This combination makes it ideal for studying <em>margin erosion through discounting</em> —
                  the central finding of this analysis.
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2 shrink-0">
                {[["Rows","9,994"],["Columns","21"],["Years","2015–18"],["Regions","4"],["Categories","3"],["Sub-cats","17"]].map(([l,v])=>(
                  <div key={l} className="bg-[#141414] border border-[#1e1e1e] rounded px-3 py-2 text-center">
                    <p className="mono text-[#22d3ee] font-bold text-base">{v}</p>
                    <p className="text-[10px] text-[#555] mono uppercase">{l}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Schema table toggle */}
          <button onClick={()=>setSchemaOpen(o=>!o)}
                  className="w-full flex items-center justify-between px-4 py-3 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg hover:border-[#2a2a2a] transition-colors">
            <span className="text-sm font-semibold text-[#ccc]">Column Schema <span className="text-[#555] font-normal text-xs mono">({ps.schema.length} columns)</span></span>
            <span className="text-[#444] text-lg leading-none">{schemaOpen ? "−" : "+"}</span>
          </button>

          {schemaOpen && (
            <div className="mt-2 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden fade-up">
              <div className="overflow-x-auto">
                <table className="w-full text-[11px]">
                  <thead>
                    <tr className="border-b border-[#1a1a1a]">
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider w-40">Column</th>
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider w-36">Optimized dtype</th>
                      <th className="text-left px-4 py-2.5 mono text-[#444] font-medium uppercase tracking-wider">Description</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ps.schema.map((row, i) => (
                      <tr key={row.col} className={`border-b border-[#111] ${i%2===0 ? "bg-[#0a0a0a]" : ""}`}>
                        <td className="px-4 py-2.5 mono text-[#22d3ee] font-medium">{row.col}</td>
                        <td className="px-4 py-2.5"><DtypeTag dtype={row.dtype}/></td>
                        <td className="px-4 py-2.5 text-[#666]">{row.desc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        {/* ═══ PIPELINE STEPS ═══ */}
        <section id="pipeline">
          <SectionLabel>EDA Pipeline · 5 stages</SectionLabel>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {PIPELINE_STEPS.map((step,i) => (
              <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-all">
                <div className="flex items-start justify-between mb-3">
                  <span className="mono text-3xl font-bold" style={{color:step.color+"28"}}>{step.num}</span>
                  <Tag color={step.color}>{step.tag}</Tag>
                </div>
                <h3 className="font-semibold text-sm text-[#ddd] mb-1">{step.title}</h3>
                <p className="text-[11px] text-[#555] leading-relaxed mb-3">{step.desc}</p>
                <p className="mono text-[11px] font-medium" style={{color:step.color}}>{step.stat}</p>
              </div>
            ))}
          </div>
        </section>

        {/* ═══ PREPROCESSING ═══ */}
        <section id="preprocessing">
          <SectionLabel>Data Preprocessing · memory optimization + outlier flagging</SectionLabel>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

            {/* Memory bar visual */}
            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
              <p className="text-sm font-semibold text-[#ccc] mb-1">Memory Footprint Before vs After</p>
              <p className="text-[11px] text-[#555] mb-5">Explicit dtype coercion — pandas Ch.5</p>
              {[
                { label:"Before (raw CSV)", mb: ps.baseline_mb,   max: ps.baseline_mb, color:"#555" },
                { label:"After (optimized)", mb: ps.optimized_mb,  max: ps.baseline_mb, color:"#4ade80" },
              ].map(({label,mb,max,color}) => (
                <div key={label} className="mb-4">
                  <div className="flex justify-between mb-1.5">
                    <span className="text-[11px] text-[#666]">{label}</span>
                    <span className="mono text-[11px]" style={{color}}>{mb.toFixed(2)} MB</span>
                  </div>
                  <div className="h-6 bg-[#141414] rounded overflow-hidden border border-[#1a1a1a]">
                    <div className="h-full rounded transition-all flex items-center px-2"
                         style={{width:`${(mb/max)*100}%`, backgroundColor:color+"28", borderRight:`2px solid ${color}`}}>
                      <span className="mono text-[10px]" style={{color}}>{((mb/max)*100).toFixed(0)}%</span>
                    </div>
                  </div>
                </div>
              ))}
              <div className="mt-5 pt-4 border-t border-[#1a1a1a] flex items-center justify-between">
                <span className="text-[11px] text-[#555]">Total reduction</span>
                <span className="mono text-[#4ade80] font-semibold text-lg">−{ps.memory_reduction_pct}%</span>
              </div>
            </div>

            {/* Dtype migration */}
            <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
              <p className="text-sm font-semibold text-[#ccc] mb-1">Dtype Migration Map</p>
              <p className="text-[11px] text-[#555] mb-4">What each column type became after optimization</p>
              <div className="space-y-2.5">
                {[
                  { from:"float64", to:"float32", cols: ps.dtype_changes.float64_to_float32, saving:"50% per value" },
                  { from:"int64",   to:"int32",   cols: ps.dtype_changes.int64_to_int32,     saving:"50% per value" },
                  { from:"int64",   to:"int16",   cols: ps.dtype_changes.int64_to_int16,     saving:"75% per value" },
                  { from:"object",  to:"category",cols: ps.dtype_changes.object_to_category?.slice(0,5), saving:"~95% for repeated strings" },
                  { from:"object",  to:"datetime64[ns]", cols: ps.dtype_changes.str_to_datetime, saving:"enables .dt accessor" },
                ].map(({from,to,cols,saving}) => (
                  <div key={from+to} className="flex items-start gap-2 text-[11px]">
                    <DtypeTag dtype={from}/>
                    <span className="text-[#444] mt-0.5">→</span>
                    <DtypeTag dtype={to}/>
                    <span className="text-[#333] mt-0.5 mx-1">·</span>
                    <span className="text-[#555] mono flex-1 truncate">{cols?.join(", ") ?? "—"}</span>
                    <span className="text-[#333] shrink-0 italic text-[10px]">{saving}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* IQR Outlier stats */}
          <div className="mt-4 bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
            <p className="text-sm font-semibold text-[#ccc] mb-1">IQR Outlier Bounds</p>
            <p className="text-[11px] text-[#555] mb-4">
              Computed with <code className="mono text-[#fbbf24] text-[11px]">np.percentile(vals, [25, 75])</code> — vectorized, single-pass
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {Object.entries(ps.outliers.columns).map(([col, s]) => (
                <div key={col} className="bg-[#141414] border border-[#1a1a1a] rounded-lg p-4">
                  <div className="flex items-center justify-between mb-3">
                    <code className="mono text-[#22d3ee] text-sm">{col}</code>
                    <span className="mono text-[#fbbf24] text-sm font-medium">{s.count.toLocaleString()} outliers ({s.pct}%)</span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[10px]">
                    {[["Q25",`$${s.q25.toFixed(0)}`,"#22d3ee"],["IQR",`$${s.iqr.toFixed(0)}`,"#a78bfa"],["Q75",`$${s.q75.toFixed(0)}`,"#22d3ee"],
                      ["Lower",`$${s.lower.toFixed(0)}`,"#f87171"],["—","fence","#333"],["Upper",`$${s.upper.toFixed(0)}`,"#4ade80"]
                    ].map(([label,val,color]) => (
                      <div key={label} className="text-center">
                        <p className="text-[#444] mb-0.5 uppercase tracking-wider">{label}</p>
                        <p className="mono font-medium" style={{color}}>{val}</p>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* ═══ GLOBAL FILTERS ═══ */}
        <section>
          <SectionLabel>Filters · applied globally to all charts below</SectionLabel>
          <div className="flex flex-wrap gap-5 items-center">
            <div className="flex items-center gap-2">
              <span className="text-[10px] mono uppercase text-[#444]">Year</span>
              <div className="flex gap-1">
                {years.map(y => <FilterBtn key={y} active={activeYear===y} onClick={()=>setActiveYear(y)}>{y}</FilterBtn>)}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] mono uppercase text-[#444]">Region</span>
              <div className="flex gap-1 flex-wrap">
                {data.meta.regions.map(r => (
                  <FilterBtn key={r} active={activeRegions.has(r)} onClick={()=>toggleRegion(r)} color={REGION_COLORS[r]}>{r}</FilterBtn>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* ═══ KPIs ═══ */}
        <section>
          <SectionLabel>Key Metrics · {activeYear==="All" ? "2015–2018 cumulative" : activeYear}</SectionLabel>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <KpiCard label="Total Revenue"  value={fmtK(kpis.rev)}    sub="transactional net" color="#22d3ee"/>
            <KpiCard label="Total Profit"   value={fmtK(kpis.profit)} color={kpis.profit>=0?"#4ade80":"#f87171"}/>
            <KpiCard label="Profit Margin"  value={fmtPct(kpis.margin)} color={kpis.margin>5?"#4ade80":kpis.margin>0?"#fbbf24":"#f87171"}/>
            <KpiCard label="Total Orders"   value={kpis.orders.toLocaleString()} sub="unique order IDs"/>
            <KpiCard label="Avg Discount"   value={`${(kpis.disc*100).toFixed(1)}%`} color={kpis.disc>0.25?"#f87171":"#fbbf24"}/>
          </div>
        </section>

        {/* ═══ ANALYSIS CHARTS ═══ */}
        <section id="analysis" className="space-y-8">
          <SectionLabel>Analysis · {monthlyTrend.length} time points · {filteredMR.length} slices</SectionLabel>

          {/* Monthly Revenue + Profit */}
          <ChartCard title="Monthly Revenue & Profit" sub="pd.to_period('M') + groupby — McKinney Ch.11 Time Series">
            <ResponsiveContainer width="100%" height={250}>
              <AreaChart data={monthlyTrend} margin={{top:4,right:12,left:4,bottom:0}}>
                <defs>
                  <linearGradient id="gRev"    x1="0" y1="0" x2="0" y2="1"><stop offset="5%"  stopColor="#22d3ee" stopOpacity={0.2}/><stop offset="95%" stopColor="#22d3ee" stopOpacity={0}/></linearGradient>
                  <linearGradient id="gProfit" x1="0" y1="0" x2="0" y2="1"><stop offset="5%"  stopColor="#4ade80" stopOpacity={0.2}/><stop offset="95%" stopColor="#4ade80" stopOpacity={0}/></linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                <XAxis dataKey="month" tick={{fill:"#444",fontSize:10}} tickLine={false} interval={5}/>
                <YAxis tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={52}/>
                <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[fmtK(v),n]}/>
                <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                <ReferenceLine y={0} stroke="#f87171" strokeDasharray="3 2" strokeOpacity={0.4}/>
                <Area type="monotone" dataKey="Revenue" stroke="#22d3ee" fill="url(#gRev)"    strokeWidth={1.5} dot={false}/>
                <Area type="monotone" dataKey="Profit"  stroke="#4ade80" fill="url(#gProfit)" strokeWidth={1.5} dot={false}/>
              </AreaChart>
            </ResponsiveContainer>
          </ChartCard>

          {/* MoM Growth + Orders */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ChartCard title="Month-over-Month Revenue Growth %" sub="Derived: (current_month − prev_month) / prev_month × 100">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={monthlyTrend} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="month" tick={{fill:"#444",fontSize:10}} tickLine={false} interval={5}/>
                  <YAxis tickFormatter={v=>`${v}%`} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={38}/>
                  <Tooltip contentStyle={tt} formatter={(v:number)=>[`${v}%`,"MoM Growth"]}/>
                  <ReferenceLine y={0} stroke="#333"/>
                  <Bar dataKey="MoMGrowth" radius={[2,2,0,0]}>
                    {monthlyTrend.map((d,i) => <Cell key={i} fill={d.MoMGrowth>=0?"#4ade80":"#f87171"} fillOpacity={0.75}/>)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard title="Monthly Order Volume" sub="groupby Order ID nunique — named aggregation Ch.8">
              <ResponsiveContainer width="100%" height={200}>
                <AreaChart data={monthlyTrend} margin={{top:4,right:8,left:4,bottom:0}}>
                  <defs>
                    <linearGradient id="gOrders" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%"  stopColor="#a78bfa" stopOpacity={0.25}/>
                      <stop offset="95%" stopColor="#a78bfa" stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="month" tick={{fill:"#444",fontSize:10}} tickLine={false} interval={5}/>
                  <YAxis tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={30}/>
                  <Tooltip contentStyle={tt}/>
                  <Area type="monotone" dataKey="Orders" stroke="#a78bfa" fill="url(#gOrders)" strokeWidth={1.5} dot={false}/>
                </AreaChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Category Trend + Sub-category */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div>
              <div className="flex items-center justify-between mb-0.5">
                <p className="text-sm font-semibold text-[#ccc]">Category Trend</p>
                <div className="flex gap-1">
                  {(["revenue","profit"] as const).map(m => (
                    <FilterBtn key={m} active={metricMode===m} onClick={()=>setMetricMode(m)}>{m}</FilterBtn>
                  ))}
                </div>
              </div>
              <p className="text-[11px] text-[#555] mb-3">monthly_category groupby — Ch.11</p>
              <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={catTrend} margin={{top:4,right:8,left:4,bottom:0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                    <XAxis dataKey="month" tick={{fill:"#444",fontSize:10}} tickLine={false} interval={5}/>
                    <YAxis tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={52}/>
                    <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[fmtK(v),n]}/>
                    <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                    <ReferenceLine y={0} stroke="#f87171" strokeDasharray="3 2" strokeOpacity={0.4}/>
                    {data.meta.categories.map(c => <Line key={c} type="monotone" dataKey={c} stroke={CAT_COLORS[c]} strokeWidth={1.5} dot={false} connectNulls/>)}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-0.5">
                <p className="text-sm font-semibold text-[#ccc]">Sub-Category Profitability</p>
                <div className="flex gap-1">
                  {(["revenue","margin"] as const).map(m => (
                    <FilterBtn key={m} active={subSort===m} onClick={()=>setSubSort(m)}>sort: {m}</FilterBtn>
                  ))}
                </div>
              </div>
              <p className="text-[11px] text-[#555] mb-3">groupby ["Category","Sub-Category"] — Ch.8</p>
              <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4">
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={subData} layout="vertical" margin={{top:4,right:40,left:0,bottom:0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#141414" horizontal={false}/>
                    <XAxis type="number" tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false}/>
                    <YAxis type="category" dataKey="Sub-Category" width={90} tick={{fill:"#777",fontSize:10}} tickLine={false} axisLine={false}/>
                    <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[n==="profit_margin_pct"?`${v}%`:fmtK(v),n]}/>
                    <Bar dataKey={subSort==="revenue"?"total_revenue":"profit_margin_pct"} radius={[0,3,3,0]}>
                      {subData.map((d,i) => <Cell key={i} fill={CAT_COLORS[d.Category]??"#666"} fillOpacity={d.profit_margin_pct>=0?0.85:0.45}/>)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Yearly Region + Discount */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ChartCard title="Yearly Revenue by Region" sub="stacked groupby — split-apply-combine Ch.8">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={yearlyRegion} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="year" tick={{fill:"#555",fontSize:11}} tickLine={false}/>
                  <YAxis tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={52}/>
                  <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[fmtK(v),n]}/>
                  <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                  {data.meta.regions.map(r => (
                    <Bar key={r} dataKey={r} stackId="a" fill={REGION_COLORS[r]}
                         radius={r===data.meta.regions[data.meta.regions.length-1]?[3,3,0,0]:[0,0,0,0]}/>
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard title="Discount Tier → Avg Profit Margin" sub="pd.cut() binning — Ch.8 · confirms margin erosion above 20%">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={discData} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="bucket" tick={{fill:"#777",fontSize:10}} tickLine={false}/>
                  <YAxis tickFormatter={v=>`${v}%`} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={38}/>
                  <Tooltip contentStyle={tt} formatter={(v:number)=>[`${v}%`,"Avg Margin"]}/>
                  <ReferenceLine y={0} stroke="#444"/>
                  <Bar dataKey="avg_margin_pct" radius={[3,3,0,0]}>
                    {discData.map((d,i) => <Cell key={i} fill={d.avg_margin_pct>=0?"#4ade80":"#f87171"} fillOpacity={0.8}/>)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Regional Margin Timeline */}
          <ChartCard title="Profit Margin % · Regional Trend" sub="Vectorized (total_profit / total_revenue) × 100 per (month, region) bucket">
            <ResponsiveContainer width="100%" height={220}>
              <LineChart
                data={(() => {
                  const map = new Map<string,Record<string,number>>();
                  filteredMR.forEach(r => { const c=map.get(r.YearMonth)??{}; c[r.Region]=+r.profit_margin_pct.toFixed(1); map.set(r.YearMonth,c); });
                  return Array.from(map.entries()).sort(([a],[b])=>a.localeCompare(b)).map(([m,v])=>({month:m.slice(2),...v}));
                })()}
                margin={{top:4,right:16,left:4,bottom:0}}>
                <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                <XAxis dataKey="month" tick={{fill:"#444",fontSize:10}} tickLine={false} interval={5}/>
                <YAxis tickFormatter={v=>`${v}%`} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={38}/>
                <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[`${v}%`,n]}/>
                <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                <ReferenceLine y={0} stroke="#f87171" strokeDasharray="3 2" strokeOpacity={0.5}/>
                {data.meta.regions.filter(r=>activeRegions.has(r)).map(r => (
                  <Line key={r} type="monotone" dataKey={r} stroke={REGION_COLORS[r]} strokeWidth={1.5} dot={false} connectNulls/>
                ))}
              </LineChart>
            </ResponsiveContainer>
          </ChartCard>
        </section>

        {/* ═══ FEATURE ENGINEERING ═══ */}
        <section id="features">
          <SectionLabel>Feature Engineering · 9 derived columns · all vectorized</SectionLabel>

          {/* Feature cards grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 mb-8">
            {ps.engineered_features.map((f,i) => (
              <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-4 hover:border-[#252525] transition-colors">
                <div className="flex items-center justify-between mb-2">
                  <code className="mono text-[#22d3ee] text-sm font-medium">{f.name}</code>
                  <DtypeTag dtype={f.dtype}/>
                </div>
                <p className="text-[11px] text-[#888] mb-2">{f.desc}</p>
                <code className="mono text-[10px] text-[#444] bg-[#0a0a0a] border border-[#1a1a1a] rounded px-2 py-1 block">{f.method}</code>
              </div>
            ))}
          </div>

          {/* FE Charts row 1 */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">

            {/* Ship Lag Distribution */}
            <ChartCard title="Fulfilment Speed Distribution" sub="ship_lag_days = (Ship Date − Order Date).dt.days — timedelta arithmetic Ch.11">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={fe.ship_lag_dist} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="bucket" tick={{fill:"#777",fontSize:10}} tickLine={false}/>
                  <YAxis tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={38}/>
                  <Tooltip contentStyle={tt} formatter={(v:number)=>[v.toLocaleString(),"Orders"]}/>
                  <Bar dataKey="count" radius={[3,3,0,0]} fill="#22d3ee" fillOpacity={0.7}/>
                </BarChart>
              </ResponsiveContainer>
              {/* Ship mode avg */}
              <div className="mt-3 pt-3 border-t border-[#141414] grid grid-cols-4 gap-2">
                {fe.avg_ship_lag_by_mode.map(m => (
                  <div key={m["Ship Mode"]} className="text-center">
                    <p className="mono text-[#22d3ee] text-sm font-semibold">{m.avg_days}d</p>
                    <p className="text-[10px] text-[#444] leading-tight mt-0.5">{m["Ship Mode"].replace(" Class","")}</p>
                  </div>
                ))}
              </div>
            </ChartCard>

            {/* Quarterly Performance */}
            <ChartCard title="Quarterly Revenue & Profit" sub="quarter = Order Date.dt.quarter — dt accessor Ch.11">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={fe.quarterly} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="quarter" tick={{fill:"#777",fontSize:11}} tickLine={false}/>
                  <YAxis tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={52}/>
                  <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[fmtK(v),n]}/>
                  <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                  <ReferenceLine y={0} stroke="#333"/>
                  <Bar dataKey="total_revenue" name="Revenue" fill="#22d3ee" fillOpacity={0.7} radius={[3,3,0,0]}/>
                  <Bar dataKey="total_profit"  name="Profit"  radius={[3,3,0,0]}>
                    {fe.quarterly.map((d,i) => <Cell key={i} fill={d.total_profit>=0?"#4ade80":"#f87171"} fillOpacity={0.8}/>)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* FE Charts row 2 */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">

            {/* Order Size Distribution */}
            <ChartCard title="Order Size Tier Distribution" sub="pd.cut(Sales, [0,100,500,1500,∞]) — binning Ch.8">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={fe.order_size_dist} layout="vertical" margin={{top:4,right:60,left:0,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414" horizontal={false}/>
                  <XAxis type="number" tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false}/>
                  <YAxis type="category" dataKey="order_size" width={115} tick={{fill:"#777",fontSize:10}} tickLine={false} axisLine={false}/>
                  <Tooltip contentStyle={tt}
                    formatter={(v:number,n:string)=>[n==="avg_profit_margin"?`${v}%`:fmtK(v),n]}/>
                  <Bar dataKey="total_revenue" name="Revenue" fill="#a78bfa" fillOpacity={0.7} radius={[0,3,3,0]}/>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* Seasonal Analysis */}
            <ChartCard title="Seasonal Revenue & Profit" sub="season = month→map(month_to_season) — Ch.8 value mapping">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={seasonData} margin={{top:4,right:8,left:4,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#141414"/>
                  <XAxis dataKey="season" tick={{fill:"#777",fontSize:11}} tickLine={false}/>
                  <YAxis tickFormatter={fmtK} tick={{fill:"#444",fontSize:10}} tickLine={false} axisLine={false} width={52}/>
                  <Tooltip contentStyle={tt} formatter={(v:number,n:string)=>[fmtK(v),n]}/>
                  <Legend wrapperStyle={{fontSize:11,color:"#666"}}/>
                  <Bar dataKey="total_revenue" name="Revenue" radius={[3,3,0,0]}>
                    {seasonData.map((d,i) => <Cell key={i} fill={SEASON_COLORS[d.season]??"#666"} fillOpacity={0.7}/>)}
                  </Bar>
                  <Bar dataKey="total_profit" name="Profit" radius={[3,3,0,0]}>
                    {seasonData.map((d,i) => <Cell key={i} fill={d.total_profit>=0?"#4ade80":"#f87171"} fillOpacity={0.75}/>)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Loss Analysis summary bar */}
          <div className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg p-5">
            <p className="text-sm font-semibold text-[#ccc] mb-1">Loss Transaction Analysis</p>
            <p className="text-[11px] text-[#555] mb-5">
              <code className="mono text-[#f472b6] text-[11px]">is_loss = Profit &lt; 0</code>
              {" "}&nbsp;·&nbsp;{" "}
              <code className="mono text-[#f472b6] text-[11px]">is_high_discount = Discount ≥ 0.4</code>
              {" "}&nbsp;·&nbsp; boolean flag columns, no apply()
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              {[
                { label:"Loss transactions",     v: fe.loss_analysis.total_loss_txns.toLocaleString(), sub:`${fe.loss_analysis.loss_pct}% of all orders`, color:"#f87171" },
                { label:"Profitable transactions",v: (ps.total_rows - fe.loss_analysis.total_loss_txns).toLocaleString(), sub:`${(100-fe.loss_analysis.loss_pct).toFixed(1)}% of all orders`, color:"#4ade80" },
                { label:"High-discount orders",   v: fe.loss_analysis.high_disc_txns.toLocaleString(), sub:`≥40% discount applied`, color:"#fbbf24" },
                { label:"Discount drives loss",   v:`~${(fe.loss_analysis.high_disc_txns/fe.loss_analysis.total_loss_txns*100).toFixed(0)}%`, sub:"of losses have ≥40% discount", color:"#f472b6" },
              ].map(({label,v,sub,color}) => (
                <div key={label} className="bg-[#141414] border border-[#1a1a1a] rounded-lg p-4">
                  <p className="text-[10px] mono uppercase text-[#444] mb-1.5 tracking-wider">{label}</p>
                  <p className="mono text-2xl font-bold" style={{color}}>{v}</p>
                  <p className="text-[10px] text-[#555] mt-1">{sub}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* ═══ BOOK CONCEPTS ═══ */}
        <section id="concepts">
          <SectionLabel>O'Reilly Concepts · Python for Data Analysis — Wes McKinney</SectionLabel>
          <div className="space-y-2">
            {CONCEPTS.map((c,i) => {
              const open = openConcept===i;
              return (
                <div key={i} className="bg-[#0f0f0f] border border-[#1e1e1e] rounded-lg overflow-hidden hover:border-[#252525] transition-colors">
                  <button className="w-full px-5 py-4 flex items-start justify-between gap-4 text-left"
                          onClick={()=>setOpenConcept(open?null:i)}>
                    <div className="flex items-start gap-3 flex-1 min-w-0">
                      <Tag color={c.color}>{c.chapter}</Tag>
                      <div>
                        <p className="text-sm font-semibold text-[#ddd]">{c.title}</p>
                        <p className="text-[11px] mono mt-0.5" style={{color:c.color}}>{c.impact}</p>
                      </div>
                    </div>
                    <span className="text-[#444] shrink-0 text-xl leading-none">{open?"−":"+"}</span>
                  </button>
                  {open && (
                    <div className="px-5 pb-5 border-t border-[#151515] pt-4 space-y-4 fade-up">
                      <p className="text-[12px] text-[#666] leading-relaxed">{c.body}</p>
                      <CodeSnippet code={c.code}/>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* ═══ FOOTER ═══ */}
        <footer className="border-t border-[#141414] pt-6 pb-8 flex flex-col sm:flex-row items-center justify-between gap-3">
          <p className="text-[11px] mono text-[#333]">superstore_eda · next.js 14 · recharts · tailwind · python for data analysis</p>
          <div className="flex gap-4">
            {[["#dataset","dataset"],["#pipeline","pipeline"],["#analysis","analysis"],["#features","features"],["#concepts","concepts"]].map(([href,label]) => (
              <a key={href} href={href} className="text-[11px] text-[#333] hover:text-[#22d3ee] mono transition-colors">↑ {label}</a>
            ))}
          </div>
        </footer>

      </div>
    </div>
  );
}
