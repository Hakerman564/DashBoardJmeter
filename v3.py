"""
JMeter Performance Dashboard — Prototipo Mínimo
================================================
Componentes incluidos:
  • KPI Summary — métricas clave del test (requests, error rate, tiempos en ms, TPS)
  • Response Time Over Time — gráfico granular estilo JMeter, una línea por transacción,
                             con selector drag & drop de samples y control de puntos máximos

Uso desde línea de comandos:
    streamlit run jmeter_dashboard.py -- --file results.jtl
"""

import io
import re
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN DE PÁGINA
# ═══════════════════════════════════════════════════════════════════════════════

def configure_page() -> None:
    """Configura la página de Streamlit (debe ser lo primero)."""
    st.set_page_config(
        page_title="Performance Report",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )


def apply_custom_styles() -> None:
    """Aplica estilos CSS personalizados a la aplicación."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Epilogue:wght@400;600;800;900&display=swap');
    
    html, body, [class*="css"] { font-family: 'Epilogue', sans-serif; }
    code, pre, .mono            { font-family: 'IBM Plex Mono', monospace; }
    
    /* KPI cards */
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
    .kpi-val   { font-size:1.55rem; font-weight:900; color:#38bdf8; line-height:1; white-space:nowrap; }
    .kpi-label { font-size:0.6rem; color:#64748b; text-transform:uppercase;
                 letter-spacing:.1em; margin-top:.35rem; line-height:1.3; }
    .kpi-sub   { font-size:1.1rem; margin-top:.15rem; line-height:1; }
    
    /* Section headers */
    .sec-head {
        font-size:1rem; font-weight:700; color:#e2e8f0;
        border-left:3px solid #0ea5e9; padding-left:.7rem;
        margin:1.6rem 0 .8rem;
    }
    
    /* Selection boxes labels */
    .box-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: .08em;
        margin-bottom: 4px;
    }
    
    /* Multi-select height */
    div[data-testid="stMultiSelect"] > div {
        min-height: 120px !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTES GLOBALES
# ═══════════════════════════════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=30, b=10, l=10, r=10),
    font=dict(family="Epilogue, sans-serif"),
    legend=dict(orientation="h", y=-0.18),
)

TRACE_COLORS = [
    "#38bdf8", "#a78bfa", "#34d399", "#fb923c",
    "#f472b6", "#facc15", "#60a5fa", "#f87171",
    "#4ade80", "#e879f9", "#fbbf24", "#67e8f9",
]

DATE_PATTERNS = [
    (r"(\d{1,2})(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{4})",
     lambda m: datetime.strptime(f"{m.group(1)}{m.group(2)}{m.group(3)}", "%d%b%Y")),
    (r"(\d{4})[-_](\d{2})[-_](\d{2})",
     lambda m: datetime.strptime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", "%Y-%m-%d")),
    (r"(\d{2})[-_](\d{2})[-_](\d{4})",
     lambda m: datetime.strptime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", "%d-%m-%Y")),
    (r"(20\d{2})(0[1-9]|1[0-2])(\d{2})",
     lambda m: datetime.strptime(f"{m.group(1)}{m.group(2)}{m.group(3)}", "%Y%m%d")),
]


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILIDADES DE TIEMPO
# ═══════════════════════════════════════════════════════════════════════════════

def format_time_seconds(seconds: float) -> str:
    """Convierte segundos a formato HH:MM:SS."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def create_time_axis(duration_s: float, n_ticks: int = 10) -> Dict[str, Any]:
    """Crea configuración de eje X con formato HH:MM:SS."""
    step = max(1, int(duration_s / n_ticks))
    vals = list(range(0, int(duration_s) + step, step))
    
    return dict(
        gridcolor="#1e293b",
        tickmode="array",
        tickvals=vals,
        ticktext=[format_time_seconds(v) for v in vals],
    )


def get_traffic_light_emoji(error_rate: float) -> str:
    """Retorna emoji según el porcentaje de error."""
    if error_rate > 20:
        return "🔴"
    if error_rate > 5:
        return "🟡"
    return "🟢"


def format_granularity_label(granularity_ms: int) -> str:
    """Formatea la granularidad en formato legible (ej: '3 min, 48 sec')."""
    g = granularity_ms
    if g >= 60000:
        mins = g // 60000
        secs = (g % 60000) // 1000
        return f"{mins} min, {secs} sec" if secs else f"{mins} min"
    elif g >= 1000:
        secs = g // 1000
        ms_remainder = g % 1000
        return f"{secs} sec, {ms_remainder} ms" if ms_remainder else f"{secs} sec"
    else:
        return f"{g} ms"


def calculate_optimal_granularity(duration_ms: int, max_points: int) -> int:
    """
    Calcula la granularidad óptima al estilo JMeter.
    Equivalente a: max(100, duration_ms / max_points)
    Luego redondea a la centena de milisegundo más cercana para una mejor visualización.
    """
    if max_points <= 0:
        return 1000
    granularity = max(100, duration_ms // max_points)
    # Redondeo a la centena (similar a JMeter)
    return round(granularity / 100) * 100


# ═══════════════════════════════════════════════════════════════════════════════
#  MANEJO DE ARCHIVOS Y METADATA
# ═══════════════════════════════════════════════════════════════════════════════

def get_cli_file() -> Optional[str]:
    """Lee el argumento --file de la línea de comandos."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--file", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.file


def extract_date_from_filename(filename: str) -> Optional[datetime]:
    """Extrae fecha del nombre del archivo usando patrones predefinidos."""
    for pattern, parser in DATE_PATTERNS:
        match = re.search(pattern, filename, re.IGNORECASE)
        if match:
            try:
                return parser(match)
            except ValueError:
                continue
    return None


def extract_test_name(filename: str) -> str:
    """Extrae nombre del test eliminando fecha y caracteres especiales."""
    stem = Path(filename).stem
    for pattern, _ in DATE_PATTERNS:
        stem = re.sub(pattern, "", stem, flags=re.IGNORECASE)
    return re.sub(r"[\[\]_\-\s]+", " ", stem).strip() or stem


# ═══════════════════════════════════════════════════════════════════════════════
#  CARGA Y PROCESAMIENTO DE DATOS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Procesando archivo de resultados…")
def load_jtl_file(file_obj, filename: str = "") -> pd.DataFrame:
    """
    Carga y normaliza un archivo JTL/CSV de JMeter.
    
    Args:
        file_obj: File-like object (BytesIO o file handle)
        filename: Nombre del archivo para extraer metadata
        
    Returns:
        DataFrame con columnas originales + columnas derivadas
    """
    df = pd.read_csv(file_obj)
    df.columns = df.columns.str.strip()
    
    # Timestamp a datetime
    df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")
    
    # Normalizar columna success
    df["success"] = (
        df["success"].astype(str).str.strip().str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )
    
    # Convertir columnas numéricas
    for col in ["elapsed", "bytes", "sentBytes", "Latency", "Connect", "IdleTime"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df["error"] = ~df["success"]
    
    # Identificar samplers reales
    df["is_sampler"] = identify_samplers(df)
    
    # Columnas de tiempo
    df["elapsed_ms"] = df["elapsed"]
    df["elapsed_s"] = df["elapsed"] / 1000.0
    
    # Tiempo relativo al inicio
    t0 = df["datetime"].min()
    df["rel_s"] = (df["datetime"] - t0).dt.total_seconds()
    
    # Metadata del test
    df["_filename"] = filename
    df["_test_name"] = extract_test_name(filename)
    extracted_date = extract_date_from_filename(filename)
    df["_test_date"] = extracted_date.strftime("%Y-%m-%d") if extracted_date else "Unknown"
    
    return df


def identify_samplers(df: pd.DataFrame) -> pd.Series:
    """Identifica qué filas corresponden a samplers reales (no controladores)."""
    url_col = "URL" if "URL" in df.columns else None
    
    if url_col:
        normal_sampler = df[url_col].notna() & (df[url_col].str.strip() != "null")
        
        transaction_sampler = pd.Series(False, index=df.index)
        if "responseMessage" in df.columns:
            transaction_sampler = (
                (df[url_col].isna() | (df[url_col].str.strip() == "null")) &
                df["responseMessage"].str.contains("samples in transaction", case=False, na=False)
            )
        
        return normal_sampler | transaction_sampler
    else:
        return df.get("dataType", pd.Series(dtype=str)).notna()


def load_file_from_source() -> Tuple[pd.DataFrame, str]:
    """
    Carga archivo desde CLI o file uploader.
    
    Returns:
        Tuple (DataFrame, filename)
    """
    cli_file = get_cli_file()
    
    if cli_file:
        filename = Path(cli_file).name
        with open(cli_file, "rb") as fh:
            df = load_jtl_file(io.BytesIO(fh.read()), filename)
        return df, filename
    else:
        uploaded_file = st.file_uploader(
            "Sube el archivo de resultados JMeter (JTL / CSV)",
            type=["csv", "jtl"],
        )
        
        if not uploaded_file:
            st.info("Sube un archivo JMeter (JTL / CSV) para comenzar.")
            st.markdown(
                "**Tip:** también puedes cargarlo desde la terminal:\n"
                "```bash\nstreamlit run jmeter_dashboard.py -- --file path/to/results.csv\n```"
            )
            st.stop()
        
        filename = uploaded_file.name
        df = load_jtl_file(uploaded_file, filename)
        return df, filename


def prepare_data_for_dashboard(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, float, List[str]]:
    """
    Prepara los datos para los componentes del dashboard.
    
    Returns:
        Tuple (df_samplers, df_valid, duration_seconds, all_labels)
    """
    # Solo samplers reales
    df_s = df_raw[df_raw["is_sampler"]].copy()
    
    # Excluir registros con tiempo 0
    df_valid = df_s[df_s["elapsed_ms"] > 0].copy()
    
    # Duración total del test
    duration = df_raw["rel_s"].max()
    
    # Lista de labels disponibles
    all_labels = sorted(df_valid["label"].dropna().unique().tolist())
    
    return df_s, df_valid, duration, all_labels


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPONENTE 1: KPI SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_kpi_metrics(df_samplers: pd.DataFrame, df_valid: pd.DataFrame, duration: float) -> Dict[str, Any]:
    """
    Calcula todas las métricas para el KPI Summary.
    
    Returns:
        Diccionario con las métricas calculadas
    """
    total_requests = len(df_samplers)
    error_rate = df_samplers["error"].mean() * 100
    tps = total_requests / duration if duration > 0 else 0
    
    # Métricas de tiempo (solo samplers válidos)
    metrics = {
        "total_requests": total_requests,
        "error_rate": error_rate,
        "tps": tps,
    }
    
    if not df_valid.empty:
        metrics.update({
            "avg_ms": df_valid["elapsed_ms"].mean(),
            "median_ms": df_valid["elapsed_ms"].median(),
            "p90_ms": df_valid["elapsed_ms"].quantile(0.90),
            "p95_ms": df_valid["elapsed_ms"].quantile(0.95),
        })
    else:
        metrics.update({
            "avg_ms": 0,
            "median_ms": 0,
            "p90_ms": 0,
            "p95_ms": 0,
        })
    
    return metrics


def render_kpi_card(col, value: str, label: str, sub: Optional[str] = None) -> None:
    """Renderiza una tarjeta KPI individual."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    col.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_summary(df_samplers: pd.DataFrame, df_valid: pd.DataFrame, duration: float) -> None:
    """Renderiza la sección completa de KPI Summary."""
    metrics = calculate_kpi_metrics(df_samplers, df_valid, duration)
    
    st.markdown('<div class="sec-head">Overall Summary</div>', unsafe_allow_html=True)
    
    cols = st.columns(7)
    
    kpi_data = [
        (f"{metrics['total_requests']:,}", "Total Requests", None),
        (f"{metrics['error_rate']:.1f}%", "Failure Rate", get_traffic_light_emoji(metrics['error_rate'])),
        (f"{metrics['avg_ms']:.0f} ms", "Avg Response", None),
        (f"{metrics['median_ms']:.0f} ms", "Median Response", None),
        (f"{metrics['p90_ms']:.0f} ms", "P90 Response", None),
        (f"{metrics['p95_ms']:.0f} ms", "P95 Response", None),
        (f"{metrics['tps']:.1f}", "Requests / sec", None),
    ]
    
    for col, (value, label, sub) in zip(cols, kpi_data):
        render_kpi_card(col, value, label, sub)
    
    st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPONENTE 2: RESPONSE TIME OVER TIME
# ═══════════════════════════════════════════════════════════════════════════════

def initialize_session_state(all_labels: List[str]) -> None:
    """Inicializa el estado de sesión para el selector de samples."""
    if "active_labels" not in st.session_state:
        st.session_state["active_labels"] = list(all_labels)
    if "ms_active" not in st.session_state:
        st.session_state["ms_active"] = st.session_state["active_labels"]
    if "ms_available" not in st.session_state:
        st.session_state["ms_available"] = []


def build_granular_trace(
    df_label: pd.DataFrame,
    granularity_ms: int,
    test_start_ms: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Construye serie temporal granular para un label específico,
    agrupando por intervalos de tiempo de tamaño `granularity_ms`.
    No se aplica submuestreo adicional.
    
    Returns:
        Tuple (x_seconds, y_values, hover_texts)
    """
    df_label = df_label.copy()
    # Bucket desde el inicio del test
    df_label["bucket"] = np.floor((df_label["timeStamp"] - test_start_ms) / granularity_ms).astype(int)
    
    # Calcular promedio por bucket
    per_bucket = (
        df_label.groupby("bucket")["elapsed_ms"]
        .mean()
        .reset_index()
        .sort_values("bucket")
    )
    
    # Convertir bucket a segundos transcurridos (centro del bucket)
    x_sec = (per_bucket["bucket"].to_numpy(dtype=float) * granularity_ms) / 1000
    y = per_bucket["elapsed_ms"].to_numpy(dtype=float)
    hover_texts = [format_time_seconds(v) for v in x_sec]
    
    return x_sec, y, hover_texts


def render_sample_selector_controls(all_labels: List[str]) -> None:
    """Renderiza los botones de control del selector de samples."""
    ctrl_left, ctrl_mid, ctrl_right = st.columns([3, 1, 1])
    
    with ctrl_mid:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑 Limpiar gráfico", use_container_width=True):
            st.session_state["active_labels"] = []
            st.session_state["ms_active"] = []
            st.rerun()
    
    with ctrl_right:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("＋ Agregar todos", use_container_width=True):
            st.session_state["active_labels"] = list(all_labels)
            st.session_state["ms_active"] = list(all_labels)
            st.rerun()


def render_sample_selector_boxes(all_labels: List[str]) -> None:
    """Renderiza las dos cajas de selección de samples (izquierda y derecha)."""
    inactive_labels = sorted([l for l in all_labels if l not in st.session_state["active_labels"]])
    
    box_left, box_right = st.columns(2)
    
    with box_left:
        st.markdown('<div class="box-label">📦 Samples disponibles</div>', unsafe_allow_html=True)
        st.multiselect(
            label="disponibles",
            options=inactive_labels,
            default=[],
            key="ms_available",
            label_visibility="collapsed",
            placeholder="Selecciona un sample para añadirlo al gráfico →",
            on_change=move_to_active,
            args=(all_labels,),
        )
    
    with box_right:
        st.markdown('<div class="box-label">📊 Samples a graficar</div>', unsafe_allow_html=True)
        st.multiselect(
            label="a graficar",
            options=st.session_state["active_labels"],
            default=st.session_state["active_labels"],
            key="ms_active",
            label_visibility="collapsed",
            placeholder="Vacío — agrega samples desde la caja izquierda",
            on_change=sync_active_from_right,
        )


def move_to_active(all_labels: List[str]) -> None:
    """Callback: mueve samples seleccionados de izquierda a derecha."""
    if st.session_state["ms_available"]:
        new_active = list(st.session_state["active_labels"])
        for lbl in all_labels:
            if lbl in st.session_state["ms_available"] and lbl not in new_active:
                new_active.append(lbl)
        st.session_state["active_labels"] = new_active
        st.session_state["ms_active"] = new_active
        st.session_state["ms_available"] = []
        st.rerun()


def sync_active_from_right() -> None:
    """Callback: sincroniza active_labels con la selección de la derecha."""
    st.session_state["active_labels"] = st.session_state["ms_active"]
    st.rerun()


def render_response_time_chart(
    df_valid: pd.DataFrame,
    selected_labels: List[str],
    granularity_ms: int,
    duration: float,
) -> None:
    """Renderiza el gráfico de Response Time Over Time."""
    test_start_ms = int(df_valid["timeStamp"].min())
    fig = go.Figure()
    
    if not selected_labels:
        fig.update_layout(
            **PLOTLY_LAYOUT,
            height=400,
            xaxis_title="Elapsed time (HH:MM:SS)",
            yaxis_title="Avg Response Time (ms)",
            annotations=[dict(
                text="Agrega samples desde la caja izquierda para visualizar",
                x=0.5, y=0.5, xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=14, color="#64748b"),
            )],
            showlegend=True,
        )
    else:
        for i, label in enumerate(selected_labels):
            df_label = df_valid[df_valid["label"] == label]
            if df_label.empty:
                continue
            
            color = TRACE_COLORS[i % len(TRACE_COLORS)]
            x, y, hover = build_granular_trace(df_label, granularity_ms, test_start_ms)
            
            fig.add_trace(go.Scatter(
                x=x,
                y=y,
                name=label,
                mode="lines+markers",
                line=dict(color=color, width=1.8),
                marker=dict(size=4, color=color, symbol="circle"),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Time: %{text}<br>"
                    "Avg: %{y:.0f} ms<extra></extra>"
                ),
                text=hover,
            ))
        
        # Configurar rango Y
        all_y = [y for trace in fig.data for y in trace.y if y is not None]
        if all_y:
            y_min, y_max = min(all_y), max(all_y)
            y_padding = (y_max - y_min) * 0.15 if y_max != y_min else y_max * 0.05
            y_range = [y_min - y_padding, y_max + y_padding]
        else:
            y_range = None
        
        yaxis_config = dict(gridcolor="#1e293b", automargin=True)
        if y_range:
            yaxis_config["range"] = y_range
        
        fig.update_layout(
            **PLOTLY_LAYOUT,
            height=420,
            xaxis_title="Elapsed time (HH:MM:SS)",
            yaxis_title="Avg Response Time (ms)",
            yaxis=yaxis_config,
            xaxis=create_time_axis(duration),
            xaxis_range=[-duration * 0.01, duration * 1.01],
            showlegend=True,
        )
    
    st.plotly_chart(fig, use_container_width=True)


def render_response_time_over_time(df_valid: pd.DataFrame, all_labels: List[str], duration: float) -> None:
    """Renderiza la sección completa de Response Time Over Time."""
    st.markdown('<div class="sec-head">Response Time Over Time</div>', unsafe_allow_html=True)
    
    initialize_session_state(all_labels)
    
    # Controles de granularidad
    col1, col2 = st.columns([2, 1])
    
    with col1:
        max_points = st.number_input(
            "Máximo número de puntos por traza (define la granularidad automática)",
            min_value=10,
            max_value=2000,
            value=200,
            step=10,
            key="max_points",
            help=(
                "JMeter utiliza este valor para calcular automáticamente el intervalo de agrupación: "
                "granularidad = max(100ms, duración_total / max_points). "
                "Este control es la base para el modo automático."
            ),
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)  # alinear verticalmente
        use_auto_granularity = st.checkbox("Granularidad automática (estilo JMeter)", value=True)
    
    # Calcular duración total en milisegundos
    duration_ms = int(df_valid["timeStamp"].max() - df_valid["timeStamp"].min())
    
    if use_auto_granularity:
        granularity_ms = calculate_optimal_granularity(duration_ms, max_points)
        st.caption(f"Granularidad automática: {format_granularity_label(granularity_ms)} "
                   f"(basada en {max_points} puntos máximos)")
    else:
        granularity_ms = st.number_input(
            "Granularidad manual (ms)",
            min_value=100,
            max_value=60000,
            value=calculate_optimal_granularity(duration_ms, max_points),
            step=100,
            key="manual_granularity",
            help="Intervalo de agrupación en milisegundos. Cada punto representa el promedio de ese intervalo."
        )
        st.caption(f"Granularidad seleccionada: {format_granularity_label(granularity_ms)}")
    
    # Renderizar selectores y gráfico
    render_sample_selector_controls(all_labels)
    render_sample_selector_boxes(all_labels)
    
    selected_labels = list(st.session_state["active_labels"])
    render_response_time_chart(df_valid, selected_labels, granularity_ms, duration)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Punto de entrada principal de la aplicación."""
    configure_page()
    apply_custom_styles()
    
    st.markdown("# ⚡ Performance Test Dashboard")
    
    # Cargar datos
    df_raw, filename = load_file_from_source()
    st.caption(f"Archivo: `{filename}`")
    
    # Preparar datos
    df_samplers, df_valid, duration, all_labels = prepare_data_for_dashboard(df_raw)
    
    if df_valid.empty:
        st.warning("No se encontraron muestras válidas en el archivo.")
        return
    
    # Renderizar componentes
    render_kpi_summary(df_samplers, df_valid, duration)
    render_response_time_over_time(df_valid, all_labels, duration)


if __name__ == "__main__":
    main()