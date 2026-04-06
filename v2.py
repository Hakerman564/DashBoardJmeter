"""
JMeter Performance Dashboard — Prototipo Mínimo
================================================
Componentes incluidos:
  • KPI Summary          — métricas clave del test (requests, error rate, tiempos en ms, TPS)
  • Response Time Over Time — gráfico granular estilo JMeter, una línea por transacción,
                             con selector drag & drop de samples y control de puntos máximos

Uso desde línea de comandos:
    streamlit run jmeter_dashboard.py -- --file results.jtl
"""

import io
import re
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN DE PÁGINA
#  Sin sidebar, layout wide para aprovechar el ancho completo de pantalla.
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Performance Report",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ═══════════════════════════════════════════════════════════════════════════════
#  ESTILOS GLOBALES
#  Define la apariencia de KPI cards, encabezados de sección y los
#  contenedores de selección de samples.
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Epilogue:wght@400;600;800;900&display=swap');

html, body, [class*="css"] { font-family: 'Epilogue', sans-serif; }
code, pre, .mono            { font-family: 'IBM Plex Mono', monospace; }

/* ── KPI cards ──────────────────────────────────────────────────────────── */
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

/* ── Encabezados de sección ─────────────────────────────────────────────── */
.sec-head {
    font-size:1rem; font-weight:700; color:#e2e8f0;
    border-left:3px solid #0ea5e9; padding-left:.7rem;
    margin:1.6rem 0 .8rem;
}

/* ── Etiquetas de las cajas de selección ────────────────────────────────── */
.box-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: .08em;
    margin-bottom: 4px;
}

/* ── Altura mínima de los multiselect (simula caja con espacio) ─────────── */
div[data-testid="stMultiSelect"] > div {
    min-height: 120px !important;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSTANTES DE LAYOUT PLOTLY
#  Configuración base compartida por todos los gráficos Plotly.
# ═══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=30, b=10, l=10, r=10),
    font=dict(family="Epilogue, sans-serif"),
    legend=dict(orientation="h", y=-0.18),
)

# Paleta de colores para las líneas del gráfico — una por label/transacción.
# Se cicla automáticamente si hay más labels que colores definidos.
TRACE_COLORS = [
    "#38bdf8", "#a78bfa", "#34d399", "#fb923c",
    "#f472b6", "#facc15", "#60a5fa", "#f87171",
    "#4ade80", "#e879f9", "#fbbf24", "#67e8f9",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI: CARGA DE ARCHIVO POR LÍNEA DE COMANDOS
#  Uso: streamlit run jmeter_dashboard.py -- --file results.jtl
# ═══════════════════════════════════════════════════════════════════════════════
def _get_cli_file() -> str | None:
    """Lee el argumento --file de la línea de comandos si existe."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--file", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.file

CLI_FILE = _get_cli_file()


# ═══════════════════════════════════════════════════════════════════════════════
#  SECCIÓN: SAMPLES — CARGA Y PROCESAMIENTO DE DATOS JMETER
#  ─────────────────────────────────────────────────────────
#  Entradas:  archivo CSV/JTL con columnas estándar de JMeter
#  Salidas:   DataFrame enriquecido con columnas derivadas:
#               - datetime    : timestamp absoluto (ms → datetime)
#               - success     : booleano normalizado
#               - error       : inverso de success
#               - is_sampler  : identifica samplers reales vs. controladores padre
#               - elapsed_ms  : tiempo de respuesta en milisegundos
#               - elapsed_s   : tiempo de respuesta en segundos (opcional)
#               - rel_s       : segundos transcurridos desde el inicio del test
#               - _filename   : nombre del archivo fuente
#               - _test_name  : nombre del test extraído del filename
#               - _test_date  : fecha extraída del filename (o "Unknown")
# ═══════════════════════════════════════════════════════════════════════════════

# Patrones para extraer fecha del nombre del archivo.
# Soporta: 15Jan2024 | 2024-01-15 | 15-01-2024 | 20240115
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
    """Intenta extraer una fecha válida del nombre del archivo."""
    for pattern, parser in _DATE_PATTERNS:
        m = re.search(pattern, name, re.IGNORECASE)
        if m:
            try:
                return parser(m)
            except ValueError:
                continue
    return None


def extract_test_name(name: str) -> str:
    """Elimina la fecha y caracteres especiales del filename para obtener el nombre del test."""
    stem = Path(name).stem
    for pattern, _ in _DATE_PATTERNS:
        stem = re.sub(pattern, "", stem, flags=re.IGNORECASE)
    return re.sub(r"[\[\]_\-\s]+", " ", stem).strip() or stem


@st.cache_data(show_spinner="Procesando archivo de resultados…")
def load_jtl(file_obj, filename: str = "") -> pd.DataFrame:
    """
    Carga y normaliza un archivo JTL/CSV de JMeter.

    Parámetros
    ----------
    file_obj : file-like object  — BytesIO o file handle del archivo JTL/CSV.
    filename : str               — Nombre del archivo para extraer metadata.

    Retorna
    -------
    pd.DataFrame con columnas originales + columnas derivadas descritas arriba.
    """
    df = pd.read_csv(file_obj)
    df.columns = df.columns.str.strip()

    # Timestamp Unix (ms) → datetime Python
    df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")

    # "true"/"false" string → booleano real
    df["success"] = (
        df["success"].astype(str).str.strip().str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )

    # Columnas numéricas que JMeter puede exportar como string
    for col in ["elapsed", "bytes", "sentBytes", "Latency", "Connect", "IdleTime"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["error"] = ~df["success"]

    # Identificar samplers reales vs. controladores de transacción (nodos padre).
    # Los controladores tienen URL nula y un responseMessage especial de JMeter.
    url_col = "URL" if "URL" in df.columns else None
    if url_col:
        normal_sampler = df[url_col].notna() & (df[url_col].str.strip() != "null")
        transaction_sampler = pd.Series(False, index=df.index)
        if "responseMessage" in df.columns:
            transaction_sampler = (
                (df[url_col].isna() | (df[url_col].str.strip() == "null")) &
                df["responseMessage"].str.contains("samples in transaction", case=False, na=False)
            )
        df["is_sampler"] = normal_sampler | transaction_sampler
    else:
        df["is_sampler"] = df.get("dataType", pd.Series(dtype=str)).notna()

    # Tiempo de respuesta en milisegundos y segundos
    df["elapsed_ms"] = df["elapsed"]                 # milisegundos
    df["elapsed_s"]  = df["elapsed"] / 1000.0       # segundos (opcional)

    # Tiempo relativo al inicio del test en segundos → eje X de los gráficos
    t0 = df["datetime"].min()
    df["rel_s"] = (df["datetime"] - t0).dt.total_seconds()

    # Metadata del test extraída del nombre de archivo
    df["_filename"]  = filename
    df["_test_name"] = extract_test_name(filename)
    extracted_date   = extract_date_from_filename(filename)
    df["_test_date"]  = extracted_date.strftime("%Y-%m-%d") if extracted_date else "Unknown"

    return df

# ── Fin de la sección SAMPLES ─────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILIDADES DE TIEMPO
#  Compartidas por KPI Summary y Response Time Over Time.
# ═══════════════════════════════════════════════════════════════════════════════

def format_time_seconds(seconds: float) -> str:
    """Convierte segundos a string HH:MM:SS para los tooltips del gráfico."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def hhmmss_axis(duration_s: float, n_ticks: int = 10) -> dict:
    """
    Genera la configuración de eje X de Plotly con ticks en formato HH:MM:SS.

    Parámetros
    ----------
    duration_s : duración total del test en segundos.
    n_ticks    : número aproximado de ticks a mostrar.
    """
    step = max(1, int(duration_s / n_ticks))
    vals = list(range(0, int(duration_s) + step, step))

    def fmt(s):
        s = int(round(s))
        h, rem = divmod(s, 3600)
        m, s   = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    return dict(
        gridcolor="#1e293b",
        tickmode="array",
        tickvals=vals,
        ticktext=[fmt(v) for v in vals],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPONENTE 1: KPI SUMMARY
#  7 métricas clave del test en tarjetas visuales horizontales.
#
#  Métricas:
#    Total Requests | Failure Rate | Avg | Median | P90 | P95 | Req/sec
#
#  Entradas:
#    df_s       — DataFrame filtrado, solo is_sampler == True
#    df_s_valid — df_s con elapsed_ms > 0
#    duration   — duración total del test en segundos
# ═══════════════════════════════════════════════════════════════════════════════

def _traffic_light(error_rate: float) -> str:
    """Emoji semáforo según porcentaje de error: >20% rojo, >5% amarillo, resto verde."""
    if error_rate > 20: return "🔴"
    if error_rate > 5: return "🟡"
    return "🟢"


def _render_kpi_card(col, value: str, label: str, sub: str | None = None):
    """Renderiza una tarjeta KPI en la columna Streamlit dada."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    col.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_summary(df_s: pd.DataFrame, df_s_valid: pd.DataFrame, duration: float):
    """
    Renderiza la sección KPI Summary.
    Todas las métricas de tiempo se muestran en milisegundos.
    """
    total     = len(df_s)
    err_rate  = df_s["error"].mean() * 100

    # Métricas en ms
    avg_ms    = df_s_valid["elapsed_ms"].mean()
    median_ms = df_s_valid["elapsed_ms"].median()
    p90_ms    = df_s_valid["elapsed_ms"].quantile(0.90)
    p95_ms    = df_s_valid["elapsed_ms"].quantile(0.95)
    tps       = total / duration if duration > 0 else 0

    st.markdown('<div class="sec-head">Overall Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    _render_kpi_card(c1, f"{total:,}",         "Total Requests",  None)
    _render_kpi_card(c2, f"{err_rate:.1f}%",   "Failure Rate",    _traffic_light(err_rate))
    _render_kpi_card(c3, f"{avg_ms:.0f} ms",   "Avg Response",    None)
    _render_kpi_card(c4, f"{median_ms:.0f} ms","Median Response", None)
    _render_kpi_card(c5, f"{p90_ms:.0f} ms",   "P90 Response",    None)
    _render_kpi_card(c6, f"{p95_ms:.0f} ms",   "P95 Response",    None)
    _render_kpi_card(c7, f"{tps:.1f}",         "Requests / sec",  None)
    st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPONENTE 2: RESPONSE TIME OVER TIME
#  ─────────────────────────────────────
#  Gráfico granular estilo JMeter: agrupa por segundo exacto (1 bin = 1s)
#  y submuestrea uniformemente si el resultado supera `max_points`.
#  Dibuja una línea independiente por cada label/transacción seleccionado.
#
#  Sub-componente: selector de samples (dos cajas lado a lado)
#    Caja izquierda  — "Samples disponibles": labels NO graficados actualmente.
#    Caja derecha    — "Samples a graficar":  labels que sí se grafican.
#    Seleccionar ítems en la caja izquierda los mueve a la derecha.
#    Deseleccionar en la caja derecha los elimina del gráfico.
#    Botón "Limpiar gráfico" → vacía el lado derecho.
#    Botón "Agregar todos"   → mueve todos al lado derecho.
#
#  Entradas:
#    df_s_valid : DataFrame samplers con elapsed_ms > 0 y columnas rel_s, label
#    all_labels : lista de todos los labels disponibles en el archivo
#    duration   : duración total del test en segundos (eje X)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_granular_trace(
    df_label: pd.DataFrame,
    max_points: int,
    test_start_ms: int,
    test_end_ms: int,
    granularity_ms: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Construye la serie de tiempo granular estilo JMeter para un label.
    Estrategia:
      1. Agrupar por bucket de granularity_ms desde el inicio del test.
      2. Si el número de puntos supera max_points, submuestrear uniformemente.
    """
    df_label = df_label.copy()
    df_label["bucket"] = np.floor((df_label["timeStamp"] - test_start_ms) / granularity_ms).astype(int)
    st.text("timeStamp" + " - " + str(test_start_ms) + " / " + str(granularity_ms))
    per_bucket = (
        df_label.groupby("bucket")["elapsed_ms"]      # <-- uso de elapsed_ms
        .mean()
        .reset_index()
        .sort_values("bucket")
    )

    x_sec = (per_bucket["bucket"].to_numpy(dtype=float) * granularity_ms) / 1000
    st.text("bucket" + " * " + str(granularity_ms) + " / 1000")
    y = per_bucket["elapsed_ms"].to_numpy(dtype=float)
    st.text("elapsed_ms")

    if len(x_sec) > max_points:
        # Subsample uniformly over the total time range (not array indices)
        time_min = x_sec[0]
        time_max = x_sec[-1]
        target_times = np.linspace(time_min, time_max, max_points)

        indices = np.searchsorted(x_sec, target_times)
        indices = np.clip(indices, 0, len(x_sec) - 1)
        indices = np.unique(indices)

        x_sec = x_sec[indices]
        y = y[indices]

    hover = [format_time_seconds(v) for v in x_sec]
    return x_sec, y, hover


def _move_to_active(all_labels: list[str]):
    """Callback del multiselect izquierdo: añade los ítems seleccionados a active_labels."""
    if st.session_state["ms_available"]:
        new_active = list(st.session_state["active_labels"])
        for lbl in all_labels:
            if lbl in st.session_state["ms_available"] and lbl not in new_active:
                new_active.append(lbl)
        st.session_state["active_labels"] = new_active
        # Sincronizar también el multiselect derecho
        st.session_state["ms_active"] = new_active
        # Limpiar la selección izquierda para la próxima vez
        st.session_state["ms_available"] = []
        # Forzar rerun para actualizar la UI
        st.rerun()


def _sync_active_from_right():
    """Callback del multiselect derecho: actualiza active_labels con los ítems que quedan."""
    st.session_state["active_labels"] = st.session_state["ms_active"]
    st.rerun()


def render_response_time_over_time(
    df_s_valid: pd.DataFrame,
    all_labels: list[str],
    duration: float,
):
    """
    Renderiza el panel de control de samples y el gráfico Response Time Over Time.
    Versión con persistencia robusta de la selección activa y sincronización correcta.
    """
    st.markdown('<div class="sec-head">Response Time Over Time</div>', unsafe_allow_html=True)

    # ── Estado inicial de los samples activos ──────────────────────────────
    if "active_labels" not in st.session_state:
        st.session_state["active_labels"] = list(all_labels)
    if "ms_active" not in st.session_state:
        st.session_state["ms_active"] = st.session_state["active_labels"]

    # ── Fila de controles superiores ────────────────────────────────────────
    ctrl_left, ctrl_mid, ctrl_right = st.columns([3, 1, 1])

    with ctrl_left:
        max_points = st.number_input(
            "Puntos máximos por traza",
            min_value=10,
            max_value=2000,
            value=200,
            step=10,
            key="max_points",
            help=(
                "Límite de puntos que se grafican por transacción. "
                "El gráfico siempre agrupa por segundo exacto (granularidad JMeter). "
                "Si hay más segundos que este límite, se submuestrea uniformemente."
            ),
        )
        # Compute JMeter's default granularity: max(100ms, total_duration / max_points)
        # This must be computed before the number_input so it can be used as default
        _current_max_points = st.session_state.get("max_points", 200)
        _test_start_ms = int(df_s_valid["timeStamp"].min())
        _test_end_ms   = int(df_s_valid["timeStamp"].max())
        _total_duration_ms = _test_end_ms - _test_start_ms
        _jmeter_default_granularity = max(100, int(_total_duration_ms // _current_max_points))
        # Round to nearest 100ms for cleaner UI display
        _jmeter_default_granularity = round(_jmeter_default_granularity / 100) * 100
        granularity_ms = st.number_input(
            "Group timeline values for (ms)",
            min_value=100,
            max_value=60000,
            value=st.session_state.get("granularity_ms", _jmeter_default_granularity),
            step=100,
            key="granularity_ms",
            help=(
                "Ventana de agrupación en milisegundos. "
                f"JMeter calcula automáticamente: max(100, duración_total / puntos_máximos). "
                f"Valor equivalente a JMeter para este archivo: {_jmeter_default_granularity:,} ms."
            ),
        )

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

    # ── Dos cajas de selección lado a lado ─────────────────────────────────
    box_left, box_right = st.columns(2)

    with box_left:
        st.markdown('<div class="box-label">📦 Samples disponibles</div>', unsafe_allow_html=True)

        inactive_labels = sorted(
            [l for l in all_labels if l not in st.session_state["active_labels"]]
        )

        # Multiselect izquierdo: los ítems seleccionados se añaden a los activos
        st.multiselect(
            label="disponibles",
            options=inactive_labels,
            default=[],
            key="ms_available",
            label_visibility="collapsed",
            placeholder="Selecciona un sample para añadirlo al gráfico →",
            on_change=_move_to_active,
            args=(all_labels,),
        )

    with box_right:
        st.markdown('<div class="box-label">📊 Samples a graficar</div>', unsafe_allow_html=True)

        # Multiselect derecho: muestra los activos, se sincroniza con session_state
        st.multiselect(
            label="a graficar",
            options=st.session_state["active_labels"],
            default=st.session_state["active_labels"],
            key="ms_active",
            label_visibility="collapsed",
            placeholder="Vacío — agrega samples desde la caja izquierda",
            on_change=_sync_active_from_right,
        )

    # ── Construcción del gráfico ──────────────────────────────────────────────
    selected_labels = list(st.session_state["active_labels"])
    test_start_ms = int(df_s_valid["timeStamp"].min())
    test_end_ms = int(df_s_valid["timeStamp"].max())
    duration_ms = test_end_ms - test_start_ms
    duration_corrected = duration_ms / 1000
    fig = go.Figure()

    if not selected_labels:
        # Gráfico vacío con mensaje orientativo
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
            df_label = df_s_valid[df_s_valid["label"] == label]
            if df_label.empty:
                continue

            color = TRACE_COLORS[i % len(TRACE_COLORS)]
            x, y, hover = _build_granular_trace(df_label, int(max_points), test_start_ms, test_end_ms, int(granularity_ms))

            # Una línea con marcadores por label/transacción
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

        # Collect all Y values from all traces to compute a tight range with padding
        all_y = []
        for trace in fig.data:
            all_y.extend([v for v in trace.y if v is not None])

        if all_y:
            y_min = min(all_y)
            y_max = max(all_y)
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
        xaxis=hhmmss_axis(duration_corrected),
        xaxis_range=[-duration_corrected * 0.01, duration_corrected * 1.01],  # padding lateral
        showlegend=True,
)

    st.plotly_chart(fig, use_container_width=True)

    # Format granularity in human-readable form like JMeter: "3 min, 48 sec" or "45 sec" or "500 ms"
    g = int(granularity_ms)
    if g >= 60000:
        mins = g // 60000
        secs = (g % 60000) // 1000
        granularity_label = f"{mins} min, {secs} sec" if secs else f"{mins} min"
    elif g >= 1000:
        secs = g // 1000
        ms_remainder = g % 1000
        granularity_label = f"{secs} sec, {ms_remainder} ms" if ms_remainder else f"{secs} sec"
    else:
        granularity_label = f"{g} ms"

    st.caption(f"Elapsed time (granularity: {granularity_label})")


# ═══════════════════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA DE LA APLICACIÓN
#  Orquesta la carga del archivo y la renderización de los dos componentes.
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("# ⚡ Performance Test Dashboard")

# ── Carga del archivo ─────────────────────────────────────────────────────────
# Prioridad: argumento CLI > file uploader en pantalla
if CLI_FILE:
    uploaded_file = CLI_FILE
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

# Parsear y normalizar el archivo
if isinstance(uploaded_file, str):          # Ruta CLI → abrir desde disco
    fname = Path(uploaded_file).name
    with open(uploaded_file, "rb") as fh:
        df_raw = load_jtl(io.BytesIO(fh.read()), fname)
else:                                        # Objeto subido desde el browser
    fname  = uploaded_file.name
    df_raw = load_jtl(uploaded_file, fname)

st.caption(f"Archivo: `{fname}`")

# ── Preparar datos para los componentes ──────────────────────────────────────
# Solo samplers reales (excluye controladores padre de JMeter)
df_s = df_raw[df_raw["is_sampler"]].copy()

# Excluir registros con tiempo de respuesta 0 (incompletos o controladores)
df_s_valid = df_s[df_s["elapsed_ms"] > 0].copy()

# Duración total del test en segundos (eje X y cálculo de TPS)
duration = df_raw["rel_s"].max()

# Lista ordenada de todos los labels/transacciones disponibles en el archivo
all_labels = sorted(df_s_valid["label"].dropna().unique().tolist())

if df_s_valid.empty:
    st.warning("No se encontraron muestras válidas en el archivo.")
    st.stop()

# ── Renderizar componentes ────────────────────────────────────────────────────

# Componente 1: KPI Summary
render_kpi_summary(df_s, df_s_valid, duration)

# Componente 2: Selector de samples + gráfico granular por transacción
render_response_time_over_time(df_s_valid, all_labels, duration)