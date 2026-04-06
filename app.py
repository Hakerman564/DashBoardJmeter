import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import argparse
import io

# ─── CLI argument: --file path/to/results.csv ──────────────────────────────────
def get_cli_file():
    """Return file path passed via: streamlit run app.py -- --file ruta.csv"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--file", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.file

CLI_FILE = get_cli_file()

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JMeter Performance Report",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
code, pre { font-family: 'JetBrains Mono', monospace; }

.metric-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-value { font-size: 2rem; font-weight: 800; color: #38bdf8; }
.metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.1em; }
.metric-sub   { font-size: 0.85rem; color: #64748b; margin-top: 0.2rem; }

.section-title {
    font-size: 1.1rem; font-weight: 700; color: #e2e8f0;
    border-left: 3px solid #38bdf8; padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

[data-testid="stSidebar"] { background: #0f172a; }
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helper functions ──────────────────────────────────────────────────────────

@st.cache_data
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    # Datetime
    df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")

    # Booleans / types
    df["success"] = df["success"].astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    ).fillna(False)

    # Numeric coerce
    for col in ["elapsed", "bytes", "sentBytes", "Latency", "Connect", "IdleTime"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derived
    df["error"] = ~df["success"]
    df["throughput_kbps"] = df["bytes"] / 1024 / (df["elapsed"] / 1000)

    # ── Flag real HTTP samples vs parent transaction rows ──────────────────────
    # Parent/transaction rows have URL == "null" or NaN and no dataType (text)
    # Real HTTP requests have an actual URL
    url_col = "URL" if "URL" in df.columns else None
    if url_col:
        df["is_sampler"] = df[url_col].notna() & (df[url_col].str.strip() != "null")
    else:
        # Fallback: rows with a dataType value are real samples
        df["is_sampler"] = df.get("dataType", pd.Series(dtype=str)).notna()

    return df


def kpi_card(col, value, label, sub=""):
    col.markdown(
        f"""<div class="metric-card">
              <div class="metric-value">{value}</div>
              <div class="metric-label">{label}</div>
              {'<div class="metric-sub">' + sub + '</div>' if sub else ''}
            </div>""",
        unsafe_allow_html=True,
    )


def pct_color(val):
    if val > 5:  return "🔴"
    if val > 1:  return "🟡"
    return "🟢"


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ JMeter Reporter")
    st.markdown("---")

    if CLI_FILE:
        st.success(f"📂 File loaded from CLI:\n`{CLI_FILE}`")
        uploaded = CLI_FILE
    else:
        uploaded = st.file_uploader("Upload JMeter CSV", type=["csv", "jtl"])

    st.markdown("### Filters")
    label_filter   = st.multiselect("Labels / Transactions", [])
    success_filter = st.radio("Show requests", ["All", "Success only", "Errors only"])

    st.markdown("---")
    st.markdown("**Percentiles**")
    p50 = st.checkbox("P50", value=True)
    p90 = st.checkbox("P90", value=True)
    p95 = st.checkbox("P95", value=True)
    p99 = st.checkbox("P99", value=True)

# ─── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# ⚡ JMeter Performance Dashboard")

if not uploaded:
    st.info("👈  Upload a JMeter results CSV (or .jtl) from the sidebar to begin.")
    st.markdown(
        "**Tip:** también puedes cargar el archivo directo desde la terminal:\n"
        "```bash\nstreamlit run jmeter_report.py -- --file ruta/al/archivo.csv\n```"
    )
    st.stop()

df_raw = load_data(uploaded)

# Populate label filter after load
all_labels = sorted(df_raw["label"].dropna().unique().tolist())
with st.sidebar:
    label_filter = st.multiselect(
        "Labels / Transactions", all_labels, default=all_labels, key="labels"
    )

# Apply filters
df = df_raw[df_raw["label"].isin(label_filter)] if label_filter else df_raw
if success_filter == "Success only":
    df = df[df["success"]]
elif success_filter == "Errors only":
    df = df[df["error"]]

if df.empty:
    st.warning("No data after filters.")
    st.stop()

# ── Separate samplers (HTTP requests) from parent transaction rows ─────────────
df_s = df[df["is_sampler"]].copy()   # only real HTTP requests → for RT KPIs
df_s_valid = df_s[df_s["elapsed"] > 0]

# ─── KPIs ──────────────────────────────────────────────────────────────────────
total    = len(df_s)
err_rate = df_s["error"].mean() * 100 if total > 0 else 0.0

# Response time KPIs — exclude parent transaction rows (inflated elapsed)
avg_rt    = df_s_valid["elapsed"].mean()    if not df_s_valid.empty else 0
median_rt = df_s_valid["elapsed"].median()  if not df_s_valid.empty else 0
p90_rt    = df_s_valid["elapsed"].quantile(0.9) if not df_s_valid.empty else 0

# Req/sec — correct formula: total requests / test wall-clock duration
duration_s = (df["datetime"].max() - df["datetime"].min()).total_seconds()
tps = total / duration_s if duration_s > 0 else 0

st.markdown('<div class="section-title">Summary KPIs</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5, c6 = st.columns(6)
kpi_card(c1, f"{total:,}",       "Total Requests")
kpi_card(c2, f"{err_rate:.1f}%", "Error Rate",      f"{pct_color(err_rate)}")
kpi_card(c3, f"{avg_rt:.0f} ms", "Avg Response")
kpi_card(c4, f"{median_rt:.0f} ms", "Median RT")
kpi_card(c5, f"{p90_rt:.0f} ms", "P90 Response")
kpi_card(c6, f"{tps:.1f}",       "Req / sec")

st.markdown("---")

# ─── Response Time Over Time ────────────────────────────────────────────────────
st.markdown('<div class="section-title">Response Time Over Time</div>', unsafe_allow_html=True)

df_time = df_s_valid.set_index("datetime").resample("5s")["elapsed"].agg(["mean", "median", "max"]).reset_index()
fig_rt = go.Figure()
fig_rt.add_trace(go.Scatter(x=df_time["datetime"], y=df_time["mean"],   name="Avg",    line=dict(color="#38bdf8", width=2)))
fig_rt.add_trace(go.Scatter(x=df_time["datetime"], y=df_time["median"], name="Median", line=dict(color="#a78bfa", width=2)))
fig_rt.add_trace(go.Scatter(x=df_time["datetime"], y=df_time["max"],    name="Max",    line=dict(color="#f87171", width=1, dash="dot")))
fig_rt.update_layout(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Time", yaxis_title="Response Time (ms)", legend=dict(orientation="h"),
    height=300, margin=dict(t=10, b=10)
)
st.plotly_chart(fig_rt, use_container_width=True)

# ─── Per-Label Stats ────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Per-Label Statistics</div>', unsafe_allow_html=True)

grp = df_s.groupby("label").agg(
    Count=("elapsed", "count"),
    Avg_ms=("elapsed", "mean"),
    Median_ms=("elapsed", "median"),
    Max_ms=("elapsed", "max"),
    P90_ms=("elapsed", lambda x: np.percentile(x, 90)),
    P95_ms=("elapsed", lambda x: np.percentile(x, 95)),
    P99_ms=("elapsed", lambda x: np.percentile(x, 99)),
    Errors=("error", "sum"),
    Error_pct=("error", lambda x: x.mean() * 100),
    Avg_KB=("bytes", lambda x: x.mean() / 1024),
).reset_index()

grp.columns = ["Label", "Count", "Avg (ms)", "Median (ms)", "Max (ms)",
               "P90 (ms)", "P95 (ms)", "P99 (ms)", "Errors", "Error %", "Avg KB"]

cols_to_show = ["Label", "Count", "Avg (ms)", "Median (ms)", "Max (ms)"]
if p50: cols_to_show.append("Median (ms)")
if p90: cols_to_show.append("P90 (ms)")
if p95: cols_to_show.append("P95 (ms)")
if p99: cols_to_show.append("P99 (ms)")
cols_to_show = list(dict.fromkeys(cols_to_show))
cols_to_show += ["Errors", "Error %", "Avg KB"]

def highlight_errors(val):
    if isinstance(val, float) and val > 5:
        return "color: #f87171; font-weight: bold"
    return ""

styled = (
    grp[cols_to_show]
    .style
    .format({c: "{:.1f}" for c in grp.select_dtypes("float").columns if c in cols_to_show})
    .applymap(highlight_errors, subset=["Error %"])
)
st.dataframe(styled, use_container_width=True, height=280)

# ─── Error Analysis ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Error Analysis</div>', unsafe_allow_html=True)

err_df = df_s[df_s["error"]]
col_a, col_b = st.columns(2)

with col_a:
    if not err_df.empty:
        err_by_label = err_df.groupby("label").size().reset_index(name="Errors")
        fig_err = px.bar(
            err_by_label, x="label", y="Errors", color="Errors",
            color_continuous_scale="Reds", template="plotly_dark",
            title="Errors by Label"
        )
        fig_err.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              height=280, margin=dict(t=30, b=10), showlegend=False)
        st.plotly_chart(fig_err, use_container_width=True)
    else:
        st.success("🎉 Zero errors in the filtered dataset!")

with col_b:
    if "responseCode" in df_s.columns:
        rc = df_s.groupby("responseCode").size().reset_index(name="Count")
        fig_rc = px.pie(rc, names="responseCode", values="Count",
                        color_discrete_sequence=px.colors.sequential.Blues_r,
                        template="plotly_dark", title="HTTP Response Codes")
        fig_rc.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280, margin=dict(t=30, b=10))
        st.plotly_chart(fig_rc, use_container_width=True)

# ─── Throughput & Bandwidth ─────────────────────────────────────────────────────
st.markdown('<div class="section-title">Throughput & Bandwidth</div>', unsafe_allow_html=True)

df_thr = df_s.set_index("datetime").resample("5s").agg(
    Requests=("elapsed", "count"),
    KB_received=("bytes", lambda x: x.sum() / 1024),
).reset_index()

fig_thr = make_subplots(specs=[[{"secondary_y": True}]])
fig_thr.add_trace(go.Bar(x=df_thr["datetime"], y=df_thr["Requests"],
                          name="Req/5s", marker_color="#38bdf8", opacity=0.7), secondary_y=False)
fig_thr.add_trace(go.Scatter(x=df_thr["datetime"], y=df_thr["KB_received"],
                              name="KB received", line=dict(color="#34d399", width=2)), secondary_y=True)
fig_thr.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=280,
                      margin=dict(t=10, b=10), legend=dict(orientation="h"))
fig_thr.update_yaxes(title_text="Requests / 5s", secondary_y=False)
fig_thr.update_yaxes(title_text="KB Received", secondary_y=True)
st.plotly_chart(fig_thr, use_container_width=True)


# ─── Response Time Distribution ─────────────────────────────────────────────────
st.markdown('<div class="section-title">Response Time Distribution</div>', unsafe_allow_html=True)

fig_hist = px.histogram(df_s_valid, x="elapsed", color="label", nbins=60,
                         template="plotly_dark", barmode="overlay",
                         opacity=0.7, title="Response Time Histogram (ms)")
fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       height=300, margin=dict(t=30, b=10))
st.plotly_chart(fig_hist, use_container_width=True)

# ─── Raw data / export ──────────────────────────────────────────────────────────
with st.expander("🗂  Raw data & Export"):
    st.dataframe(df_s.head(500), use_container_width=True)
    csv_bytes = df_s.to_csv(index=False).encode()
    st.download_button("⬇ Download filtered CSV", csv_bytes,
                       "jmeter_filtered.csv", "text/csv")

    summary_bytes = grp.to_csv(index=False).encode()
    st.download_button("⬇ Download summary CSV", summary_bytes,
                       "jmeter_summary.csv", "text/csv")