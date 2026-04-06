"""
JMeter Performance Dashboard — Single-File Edition
===================================================
Features:
  • HH:MM:SS time axis matching JMeter's own display
  • All response times in seconds
  • Moving-average smoothing (configurable via sidebar)
  • Multi-transaction comparison within one file
  • Business-friendly language throughout
  • Independent filter for per-transaction stats
  • Transactions per second chart (line+markers, true per-second granularity)
  • Response codes per second chart (line+markers, true per-second granularity)
  • Exact timestamps in hover tooltips
"""

import re
import io
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ─── CLI: streamlit run jmeter_report.py -- --file results.jtl ─────────────────
def _get_cli_file() -> str | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--file", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.file

CLI_FILE = _get_cli_file()

# ─── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Performance Report",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Epilogue:wght@400;600;800;900&display=swap');

html, body, [class*="css"]    { font-family: 'Epilogue', sans-serif; }
code, pre, .mono               { font-family: 'IBM Plex Mono', monospace; }

/* ── KPI cards ─────────────────────────────────────────────────────────────── */
.kpi-card {
    background: linear-gradient(145deg, #0b1120 0%, #111827 100%);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 1rem 0.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    height: 110px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #0ea5e9, #6366f1);
}
.kpi-val {
    font-size: 1.55rem;
    font-weight: 900;
    color: #38bdf8;
    line-height: 1;
    white-space: nowrap;
}
.kpi-label {
    font-size: 0.6rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: .1em;
    margin-top: .35rem;
    line-height: 1.3;
}
.kpi-sub {
    font-size: 1.1rem;
    margin-top: .15rem;
    line-height: 1;
}

/* Section headings */
.sec-head {
    font-size: 1rem; font-weight: 700; color: #e2e8f0;
    border-left: 3px solid #0ea5e9; padding-left: .7rem;
    margin: 1.6rem 0 .8rem;
}

/* Sidebar */
[data-testid="stSidebar"]   { background: #080e1a; }
[data-testid="stSidebar"] * { color: #94a3b8 !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"]      { border-radius: 6px 6px 0 0; }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=30, b=10, l=10, r=10),
    font=dict(family="Epilogue, sans-serif"),
    legend=dict(orientation="h", y=-0.15),
)

# ─── Date extraction from filename ──────────────────────────────────────────────
_DATE_PATTERNS = [
    (r"(\d{1,2})(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{4})",
     lambda m: datetime.strptime(f"{m.group(1)}{m.group(2)}{m.group(3)}", "%d%b%Y")),
    (r"(\d{4})[-_](\d{2})[-_](\d{2})",
     lambda m: datetime.strptime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", "%Y-%m-%d")),
    (r"(\d{2})[-_](\d{2})[-_](\d{4})",
     lambda m: datetime.strptime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", "%d-%m-%Y")),
    (r"(20\d{2})(0[1-9]|1[0-2])(\d{2})",
     lambda m: datetime.strptime(f"{m.group(1)}{m.group(2)}{m.group(3)}", "%Y%m%d")),
]

def extract_date_from_filename(name: str) -> datetime | None:
    for pattern, parser in _DATE_PATTERNS:
        m = re.search(pattern, name, re.IGNORECASE)
        if m:
            try:
                return parser(m)
            except ValueError:
                continue
    return None


def extract_test_name(name: str) -> str:
    stem = Path(name).stem
    for pattern, _ in _DATE_PATTERNS:
        stem = re.sub(pattern, "", stem, flags=re.IGNORECASE)
    return re.sub(r"[\[\]_\-\s]+", " ", stem).strip() or stem


# ─── Data loading & normalisation ───────────────────────────────────────────────
@st.cache_data(show_spinner="Parsing results file…")
def load_jtl(file_obj, filename: str = "") -> pd.DataFrame:
    df = pd.read_csv(file_obj)
    df.columns = df.columns.str.strip()

    df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")

    df["success"] = (
        df["success"].astype(str).str.strip().str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )

    for col in ["elapsed", "bytes", "sentBytes", "Latency", "Connect", "IdleTime"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["error"] = ~df["success"]

    url_col = "URL" if "URL" in df.columns else None
    if url_col:
        # Muestras normales (peticiones HTTP)
        normal_sampler = df[url_col].notna() & (df[url_col].str.strip() != "null")
        
        # Muestras de transacción (padres) basadas en responseMessage
        transaction_sampler = pd.Series(False, index=df.index)
        if "responseMessage" in df.columns:
            transaction_sampler = (
                (df[url_col].isna() | (df[url_col].str.strip() == "null")) &
                df["responseMessage"].str.contains("samples in transaction", case=False, na=False)
            )
        
        df["is_sampler"] = normal_sampler | transaction_sampler
    else:
        df["is_sampler"] = df.get("dataType", pd.Series(dtype=str)).notna()

    df["elapsed_s"] = df["elapsed"] / 1000.0

    t0 = df["datetime"].min()
    df["rel_s"] = (df["datetime"] - t0).dt.total_seconds()

    df["_filename"]  = filename
    df["_test_name"] = extract_test_name(filename)
    extracted_date   = extract_date_from_filename(filename)
    df["_test_date"]  = extracted_date.strftime("%Y-%m-%d") if extracted_date else "Unknown"

    return df

# ─── Statistics helpers ──────────────────────────────────────────────────────────
def moving_avg(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1, center=True).mean()


def hhmmss_ticks(duration_s: float, n_ticks: int = 10) -> tuple[list, list]:
    step = max(1, int(duration_s / n_ticks))
    vals = list(range(0, int(duration_s) + step, step))
    def fmt(s):
        s = int(round(s))
        h, rem = divmod(s, 3600)
        m, s   = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    return vals, [fmt(v) for v in vals]


def hhmmss_axis(duration_s: float, n_ticks: int = 10) -> dict:
    vals, labels = hhmmss_ticks(duration_s, n_ticks)
    return dict(
        gridcolor="#1e293b",
        tickmode="array",
        tickvals=vals,
        ticktext=labels,
    )


def bin_by_seconds(df, time_col, bin_s, agg):
    if df.empty:
        return pd.DataFrame(columns=[time_col] + list(agg.keys()))

    t_max  = df[time_col].max()
    bins   = np.arange(0, t_max + bin_s, bin_s)
    labels = bins[:-1]
    df     = df.copy()
    df["_bin"] = pd.cut(df[time_col], bins=bins, labels=labels, right=False)
    df["_bin"] = pd.to_numeric(df["_bin"], errors="coerce")

    result = df.groupby("_bin", observed=True).agg(**agg).reset_index()
    result.rename(columns={"_bin": time_col}, inplace=True)
    return result


def compute_label_stats(df_s: pd.DataFrame, percentiles: list) -> pd.DataFrame:
    agg = {
        "Requests":   ("elapsed_s", "count"),
        "Avg (s)":    ("elapsed_s", "mean"),
        "Median (s)": ("elapsed_s", "median"),
        "Min (s)":    ("elapsed_s", "min"),
        "Max (s)":    ("elapsed_s", "max"),
        "Errors":     ("error",     "sum"),
        "Error %":    ("error",     lambda x: x.mean() * 100),
        "Avg KB":     ("bytes",     lambda x: x.mean() / 1024 if "bytes" in df_s.columns else 0),
    }
    for p in percentiles:
        agg[f"P{p} (s)"] = ("elapsed_s", lambda x, _p=p: np.percentile(x.dropna(), _p))

    grp = df_s.groupby("label").agg(**agg).reset_index()
    grp.rename(columns={"label": "Transaction / Endpoint"}, inplace=True)
    return grp


def traffic_light(val: float) -> str:
    if val > 5:  return "🔴"
    if val > 1:  return "🟡"
    return "🟢"


def format_time_seconds(seconds: float) -> str:
    """Convert seconds since start to HH:MM:SS string."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ─── KPI renderer ────────────────────────────────────────────────────────────────
def render_kpis(cols_values: list):
    for col, value, label, sub in cols_values:
        sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
        col.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-val">{value}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'{sub_html}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─── Single-file dashboard ───────────────────────────────────────────────────────
def render_file_dashboard(
    df_raw, label_filter, success_filter,
    n_points, selected_pcts, file_label="",
):
    # Aplicar filtros globales (excepto label_filter para la tabla independiente)
    df = df_raw[df_raw["label"].isin(label_filter)] if label_filter else df_raw
    if success_filter == "Successful only":
        df = df[df["success"]]
    elif success_filter == "Failed only":
        df = df[df["error"]]

    if df.empty:
        st.warning("No data matching the current filters.")
        return

    df_s       = df[df["is_sampler"]].copy()
    df_s_valid = df_s[df_s["elapsed_s"] > 0]

    if df_s_valid.empty:
        st.warning("No valid request samples found.")
        return

    # ── KPIs ─────────────────────────────────────────────────────────────────
    total     = len(df_s)
    err_rate  = df_s["error"].mean() * 100
    avg_rt    = df_s_valid["elapsed_s"].mean()
    median_rt = df_s_valid["elapsed_s"].median()
    p90_rt    = df_s_valid["elapsed_s"].quantile(0.90)
    p95_rt    = df_s_valid["elapsed_s"].quantile(0.95)
    duration  = df["rel_s"].max()
    tps       = total / duration if duration > 0 else 0

    heading = file_label if file_label else "Overall Summary"
    st.markdown(f'<div class="sec-head">{heading}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    render_kpis([
        (c1, f"{total:,}",         "Total Requests",  None),
        (c2, f"{err_rate:.1f}%",   "Failure Rate",    traffic_light(err_rate)),
        (c3, f"{avg_rt:.3f} s",    "Avg Response",    None),
        (c4, f"{median_rt:.3f} s", "Median Response", None),
        (c5, f"{p90_rt:.3f} s",    "P90 Response",    None),
        (c6, f"{p95_rt:.3f} s",    "P95 Response",    None),
        (c7, f"{tps:.1f}",         "Requests / sec",  None),
    ])

    st.markdown("---")

    # ── Response Time Over Time ───────────────────────────────────────────────
    st.markdown('<div class="sec-head">Response Time Over Time</div>', unsafe_allow_html=True)

    t_max = df_s_valid["rel_s"].max() if not df_s_valid.empty else 1
    bin_s = max(1, int(t_max / n_points))

    df_time = bin_by_seconds(
        df_s_valid, "rel_s", bin_s,
        agg=dict(
            mean   =("elapsed_s", "mean"),
            median =("elapsed_s", "median"),
            max    =("elapsed_s", "max"),
        ),
    )
    df_time = df_time.dropna(subset=["mean"])
    df_time["time_str"] = df_time["rel_s"].apply(format_time_seconds)

    MARKER_SIZE = 6
    MARKER = dict(size=MARKER_SIZE, symbol="circle")

    fig_rt = go.Figure()
    fig_rt.add_trace(go.Scatter(
        x=df_time["rel_s"], y=df_time["mean"],
        name="Avg Response",
        mode="lines+markers",
        line=dict(color="#38bdf8", width=2),
        marker={**MARKER, "color": "#38bdf8"},
        hovertemplate="Time: %{text}<br>Avg: %{y:.3f} s<extra></extra>",
        text=df_time["time_str"],
    ))
    fig_rt.add_trace(go.Scatter(
        x=df_time["rel_s"], y=df_time["median"],
        name="Median Response",
        mode="lines+markers",
        line=dict(color="#a78bfa", width=1.5),
        marker={**MARKER, "color": "#a78bfa"},
        hovertemplate="Time: %{text}<br>Median: %{y:.3f} s<extra></extra>",
        text=df_time["time_str"],
    ))
    fig_rt.add_trace(go.Scatter(
        x=df_time["rel_s"], y=df_time["max"],
        name="Peak",
        mode="lines+markers",
        line=dict(color="#f87171", width=1, dash="dot"),
        marker={**MARKER, "color": "#f87171"},
        hovertemplate="Time: %{text}<br>Peak: %{y:.3f} s<extra></extra>",
        text=df_time["time_str"],
    ))
    fig_rt.update_layout(
        **PLOTLY_LAYOUT,
        xaxis_title="Elapsed time (HH:MM:SS)",
        yaxis_title="Response Time (s)",
        yaxis=dict(rangemode="tozero", gridcolor="#1e293b"),
        xaxis=hhmmss_axis(duration),
        height=340,
    )
    st.plotly_chart(fig_rt, use_container_width=True)

    # ── Per-label stats (INDEPENDIENTE del filtro global de transacciones) ───
    st.markdown('<div class="sec-head">Performance by Transaction</div>', unsafe_allow_html=True)

    # Crear un DataFrame base para la tabla que NO esté filtrado por label_filter
    # pero sí por success_filter y is_sampler.
    if success_filter == "Successful only":
        df_table_base = df_raw[df_raw["success"] & df_raw["is_sampler"]].copy()
    elif success_filter == "Failed only":
        df_table_base = df_raw[df_raw["error"] & df_raw["is_sampler"]].copy()
    else:
        df_table_base = df_raw[df_raw["is_sampler"]].copy()

    all_available_labels = sorted(df_table_base["label"].dropna().unique().tolist())
    # El multiselect independiente. Como valor por defecto usamos TODOS los disponibles.
    table_labels = st.multiselect(
        "Filter transactions for this table",
        options=all_available_labels,
        default=all_available_labels,
        key="table_label_filter"
    )

    # Aplicar el filtro de la tabla al DataFrame base
    df_table = df_table_base[df_table_base["label"].isin(table_labels)] if table_labels else df_table_base
    grp = compute_label_stats(df_table, selected_pcts)

    float_cols = [c for c in grp.select_dtypes("float").columns]

    def _highlight_err(val):
        if isinstance(val, (int, float)) and val > 5:
            return "color: #f87171; font-weight: bold"
        return ""

    styled = (
        grp.style
        .format({c: "{:.3f}" for c in float_cols if c not in ("Error %", "Avg KB")})
        .format({"Error %": "{:.1f}", "Avg KB": "{:.1f}"})
        .applymap(_highlight_err, subset=["Error %"])
    )
    st.dataframe(styled, use_container_width=True, height=300)

    # ── Error analysis ────────────────────────────────────────────────────────
    st.markdown('<div class="sec-head">Failure Analysis</div>', unsafe_allow_html=True)
    err_df = df_s[df_s["error"]]
    ca, cb = st.columns(2)

    with ca:
        if not err_df.empty:
            ebl = err_df.groupby("label").size().reset_index(name="Failures")
            fig_e = px.bar(ebl, x="label", y="Failures",
                           color="Failures", color_continuous_scale="Reds",
                           template="plotly_dark", title="Failures per Transaction")
            fig_e.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=False)
            st.plotly_chart(fig_e, use_container_width=True)
        else:
            st.success("🎉 Zero failures in this dataset!")

    with cb:
        if "responseCode" in df_s.columns:
            rc = df_s.groupby("responseCode").size().reset_index(name="Count")
            fig_rc = px.pie(rc, names="responseCode", values="Count",
                            color_discrete_sequence=px.colors.sequential.Blues_r,
                            template="plotly_dark", title="HTTP Status Code Breakdown")
            fig_rc.update_layout(**PLOTLY_LAYOUT, height=280)
            st.plotly_chart(fig_rc, use_container_width=True)

    # ── Throughput & Bandwidth (con granularidad variable) ──────────────────────
    st.markdown('<div class="sec-head">Request Volume & Bandwidth</div>', unsafe_allow_html=True)

    df_thr = bin_by_seconds(
        df_s, "rel_s", bin_s,
        agg=dict(
            Requests    =("elapsed_s", "count"),
            KB_received =("bytes",     lambda x: x.sum() / 1024),
        ),
    )
    df_thr["time_str"] = df_thr["rel_s"].apply(format_time_seconds)
    fig_thr = make_subplots(specs=[[{"secondary_y": True}]])
    fig_thr.add_trace(go.Bar(
        x=df_thr["rel_s"], y=df_thr["Requests"],
        name="Requests", marker_color="#38bdf8", opacity=0.65,
        hovertemplate="Time: %{text}<br>Requests: %{y}<extra></extra>",
        text=df_thr["time_str"],
    ), secondary_y=False)
    fig_thr.add_trace(go.Scatter(
        x=df_thr["rel_s"], y=df_thr["KB_received"],
        name="KB Received", line=dict(color="#34d399", width=2),
        mode="lines+markers",
        marker=dict(size=6, symbol="circle"),
        hovertemplate="Time: %{text}<br>KB: %{y:.1f}<extra></extra>",
        text=df_thr["time_str"],
    ), secondary_y=True)
    fig_thr.update_layout(**PLOTLY_LAYOUT, height=280, xaxis=hhmmss_axis(duration))
    fig_thr.update_yaxes(title_text="Requests per interval", secondary_y=False)
    fig_thr.update_yaxes(title_text="Data Received (KB)", secondary_y=True)
    fig_thr.update_xaxes(title_text="Elapsed time (HH:MM:SS)")
    st.plotly_chart(fig_thr, use_container_width=True)

    # ── Transactions per Second (TPS) ─────────────────────────────────────────
    st.markdown('<div class="sec-head">Transactions per Second</div>', unsafe_allow_html=True)

    t_max_tps = df_s["rel_s"].max() if not df_s.empty else 1
    bin_s_tps = max(1, int(t_max_tps / n_points))
    df_tps = bin_by_seconds(
        df_s, "rel_s", bin_s_tps,
        agg=dict(
            Transactions=("elapsed_s", "count")
        ),
    )
    # Normalise counts to transactions-per-second regardless of bin width
    df_tps["TPS"] = df_tps["Transactions"] / bin_s_tps
    df_tps["time_str"] = df_tps["rel_s"].apply(format_time_seconds)
    fig_tps = go.Figure()
    fig_tps.add_trace(go.Scatter(
        x=df_tps["rel_s"], y=df_tps["TPS"],
        name="Transactions / sec",
        mode="lines+markers",
        line=dict(color="#38bdf8", width=2),
        marker=dict(size=6, symbol="circle"),
        hovertemplate="Time: %{text}<br>TPS: %{y:.2f}<extra></extra>",
        text=df_tps["time_str"],
    ))
    fig_tps.update_layout(
        **PLOTLY_LAYOUT,
        xaxis_title="Elapsed time (HH:MM:SS)",
        yaxis_title="Transactions per second",
        xaxis=hhmmss_axis(t_max_tps),
        yaxis=dict(rangemode="tozero", gridcolor="#1e293b"),
        height=280,
    )
    st.plotly_chart(fig_tps, use_container_width=True)

    # ── Response Codes per Second ──────────────────────────────────────────────
    # JMeter counts ALL HTTP responses (sub-requests included), independent of
    # the transaction/label filter. We replicate that by starting from df_raw
    # and only applying the success_filter (not the label filter).
    st.markdown('<div class="sec-head">Response Codes per Second</div>', unsafe_allow_html=True)

    if "responseCode" in df_raw.columns:
        # Base: todos los samplers del archivo, solo filtrado por success
        if success_filter == "Successful only":
            df_codes_base = df_raw[df_raw["success"] & df_raw["is_sampler"]].copy()
        elif success_filter == "Failed only":
            df_codes_base = df_raw[df_raw["error"] & df_raw["is_sampler"]].copy()
        else:
            df_codes_base = df_raw[df_raw["is_sampler"]].copy()

        df_codes = df_codes_base[df_codes_base["responseCode"].notna()].copy()

        if not df_codes.empty:
            t_max_codes = df_codes["rel_s"].max()
            # Granularidad igual a la del resto de charts (respeta n_points)
            bin_s_codes = max(1, int(t_max_codes / n_points))
            bins   = np.arange(0, t_max_codes + bin_s_codes, bin_s_codes)
            bin_labels = bins[:-1]
            df_codes["time_bin"] = pd.cut(
                df_codes["rel_s"], bins=bins, labels=bin_labels, right=False
            )
            df_codes["time_bin"] = pd.to_numeric(df_codes["time_bin"], errors="coerce")

            # Conteo por intervalo y código — igual que JMeter (sin dividir entre bin_s)
            code_counts = (
                df_codes.groupby(["time_bin", "responseCode"])
                .size()
                .reset_index(name="count")
            )

            pivot = (
                code_counts
                .pivot(index="time_bin", columns="responseCode", values="count")
                .fillna(0)
                .reset_index()
                .rename_axis(None, axis=1)
            )
            pivot["time_str"] = pivot["time_bin"].apply(format_time_seconds)

            code_cols = [c for c in pivot.columns if c not in ("time_bin", "time_str")]

            # Paleta diferenciada: verde para 2xx, amarillo para 3xx,
            # naranja para 4xx, rojo para 5xx, gris para el resto
            def _code_color(code):
                s = str(code)
                if s.startswith("2"): return "#34d399"
                if s.startswith("3"): return "#fbbf24"
                if s.startswith("4"): return "#f97316"
                if s.startswith("5"): return "#f87171"
                return "#94a3b8"

            fig_codes = go.Figure()
            for code in code_cols:
                fig_codes.add_trace(go.Scatter(
                    x=pivot["time_bin"],
                    y=pivot[code],
                    mode="lines+markers",
                    name=str(code),
                    line=dict(width=1.5, color=_code_color(code)),
                    marker=dict(size=4, color=_code_color(code)),
                    hovertemplate=(
                        "Time: %{text}<br>"
                        f"Code {code}: " + "%{y} responses<extra></extra>"
                    ),
                    text=pivot["time_str"],
                ))
            gran_label = (
                f"{bin_s_codes}s" if bin_s_codes < 60
                else f"{bin_s_codes // 60}m {bin_s_codes % 60}s".replace(" 0s", "")
            )
            fig_codes.update_layout(
                **PLOTLY_LAYOUT,
                xaxis_title=f"Elapsed time (HH:MM:SS)  ·  granularity: {gran_label}",
                yaxis_title="Number of responses / interval",
                xaxis=hhmmss_axis(t_max_codes),
                yaxis=dict(rangemode="tozero", gridcolor="#1e293b"),
                height=300,
                legend_title="Response Code",
            )
            st.plotly_chart(fig_codes, use_container_width=True)
        else:
            st.info("No response codes available for this dataset.")
    else:
        st.info("Column 'responseCode' not found. Cannot display response codes per second.")

    # ── Distribution ─────────────────────────────────────────────────────────
    st.markdown('<div class="sec-head">Response Time Distribution</div>', unsafe_allow_html=True)

    fig_hist = px.histogram(df_s_valid, x="elapsed_s", color="label", nbins=60,
                             template="plotly_dark", barmode="overlay", opacity=0.7,
                             labels={"elapsed_s": "Response Time (s)", "label": "Transaction"},
                             title="How response times are distributed")
    fig_hist.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig_hist, use_container_width=True)

    # ── Export ────────────────────────────────────────────────────────────────
    with st.expander("📥  Download data"):
        st.dataframe(df_s.head(500), use_container_width=True)
        st.download_button("⬇ Filtered requests (CSV)",
                           df_s.to_csv(index=False).encode(),
                           "requests_filtered.csv", "text/csv")
        st.download_button("⬇ Summary by transaction (CSV)",
                           grp.to_csv(index=False).encode(),
                           "summary.csv", "text/csv")


# ─── Multi-sample chart ──────────────────────────────────────────────────────────
def render_multi_sample(df_all: pd.DataFrame, n_points: int):
    st.markdown('<div class="sec-head">Multi-Sample Comparison (within file)</div>',
                unsafe_allow_html=True)

    df_s = df_all[df_all["is_sampler"] & (df_all["elapsed_s"] > 0)].copy()
    labels = sorted(df_s["label"].unique())

    fig = go.Figure()
    colors = px.colors.qualitative.Bold
    max_duration = 0
    for i, lbl in enumerate(labels):
        sub   = df_s[df_s["label"] == lbl].copy()
        bin_s = max(1, int(sub["rel_s"].max() / n_points))
        t     = bin_by_seconds(sub, "rel_s", bin_s, agg=dict(elapsed_s=("elapsed_s", "mean")))
        t["smooth"] = moving_avg(t["elapsed_s"], max(1, n_points // 10))
        t["time_str"] = t["rel_s"].apply(format_time_seconds)
        max_duration = max(max_duration, sub["rel_s"].max())
        fig.add_trace(go.Scatter(
            x=t["rel_s"], y=t["smooth"], name=lbl,
            mode="lines+markers",
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=9, symbol="circle"),
            hovertemplate="Time: %{text}<br>Avg: %{y:.3f} s<extra></extra>",
            text=t["time_str"],
        ))
    fig.update_layout(**PLOTLY_LAYOUT,
                      xaxis_title="Elapsed time (HH:MM:SS)",
                      xaxis=hhmmss_axis(max_duration),
                      yaxis_title="Avg Response Time (s)", height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="sec-head">Response Time Spread per Transaction</div>',
                unsafe_allow_html=True)
    fig_box = px.box(df_s, x="label", y="elapsed_s", color="label",
                     template="plotly_dark", points=False,
                     labels={"elapsed_s": "Response Time (s)", "label": "Transaction"})
    fig_box.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚡ Performance Reporter")
    st.markdown("---")

    if CLI_FILE:
        st.success(f"📂 CLI file:\n`{CLI_FILE}`")
        uploaded_file = CLI_FILE
    else:
        uploaded_file = st.file_uploader(
            "Upload JMeter results (JTL / CSV)",
            type=["csv", "jtl"],
        )

    st.markdown("### Filters")
    label_filter_placeholder = st.empty()
    success_filter = st.radio("Show requests", ["All", "Successful only", "Failed only"])

    st.markdown("### Chart Options")
    n_points = st.number_input(
        "Number of points on chart",
        min_value=5, max_value=500, value=70, step=1,
        help="Exact number of data points rendered on the Response Time Over Time chart. "
             "Lower = fewer, more averaged points. Higher = more granular detail.",
    )

    st.markdown("### Percentile Columns")
    pct_options = {
        50: st.checkbox("P50", value=True),
        75: st.checkbox("P75", value=True),
        90: st.checkbox("P90", value=True),
        95: st.checkbox("P95", value=True),
        99: st.checkbox("P99", value=True),
    }
    selected_pcts = [p for p, on in pct_options.items() if on]

    st.markdown("---")
    st.caption(
        "Tip — pass a file directly:\n"
        "```\nstreamlit run jmeter_report.py -- --file results.jtl\n```"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# ⚡ Performance Test Dashboard")

if not uploaded_file:
    st.info("👈  Upload a JMeter results file (JTL / CSV) from the sidebar to begin.")
    st.markdown(
        "**Tip:** also load directly from terminal:\n"
        "```bash\nstreamlit run jmeter_report.py -- --file path/to/results.csv\n```"
    )
    st.stop()

# ─── Load file ───────────────────────────────────────────────────────────────
if isinstance(uploaded_file, str):           # CLI path
    fname = Path(uploaded_file).name
    with open(uploaded_file, "rb") as fh:
        df_raw = load_jtl(io.BytesIO(fh.read()), fname)
else:                                        # browser upload
    fname  = uploaded_file.name
    df_raw = load_jtl(uploaded_file, fname)

st.caption(f"File: `{fname}`")

# ─── Populate label filter ────────────────────────────────────────────────────
all_labels = sorted(df_raw["label"].dropna().unique().tolist())
with st.sidebar:
    label_filter = label_filter_placeholder.multiselect(
        "Transactions to include", all_labels, default=all_labels, key="labels"
    )

# ─── Tabs ─────────────────────────────────────────────────────────────────────
unique_labels = df_raw[df_raw["is_sampler"]]["label"].nunique()

tabs     = ["📊 Overview"]
if unique_labels > 1:
    tabs.append("🔀 Multi-Sample")
tabs.append("🗂 Raw Data")

tab_objs = st.tabs(tabs)

with tab_objs[0]:
    render_file_dashboard(df_raw, label_filter, success_filter,
                          n_points, selected_pcts)

if unique_labels > 1:
    with tab_objs[1]:
        filtered = df_raw[df_raw["label"].isin(label_filter)] if label_filter else df_raw
        render_multi_sample(filtered, n_points)

with tab_objs[-1]:
    st.dataframe(df_raw[df_raw["is_sampler"]].head(1000), use_container_width=True)