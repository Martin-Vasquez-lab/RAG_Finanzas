"""Dashboard de observabilidad del agente (EP3, IL3.1/IL3.2).

Lee `logs/traces.jsonl` (ver `src/observability/tracer.py`) y lo
visualiza: KPIs agregados, latencia por paso, tokens/costo por escenario,
línea de tiempo de errores, consistencia de secuencia de herramientas
entre corridas repetidas del mismo escenario, y un explorador de la traza
completa de un `run_id`.

No conecta a Groq ni ejecuta el agente: es de solo lectura sobre los
eventos que ya se generaron en corridas anteriores (`python -m
src.agent.graph` o los tests `live`, con un `Tracer` conectado).

Uso: `streamlit run dashboard/app.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.observability.obs_metrics import (
    error_rate,
    latency_percentiles_by_step,
    resource_usage_by_scenario,
    retries_summary,
)
from src.observability.tracer import TRACES_PATH, leer_traces

SAMPLE_TRACES_PATH = TRACES_PATH.parent / "sample_traces.jsonl"

st.set_page_config(page_title="Observabilidad del agente — EP3", layout="wide")
st.title("Observabilidad del agente de auditoría (EP3)")

usando_muestra = not TRACES_PATH.exists()
fuente = SAMPLE_TRACES_PATH if usando_muestra else TRACES_PATH
st.caption(f"Fuente: `{fuente}`")
if usando_muestra:
    st.warning(
        "`logs/traces.jsonl` no existe todavía: mostrando la muestra pequeña y "
        "enmascarada `logs/sample_traces.jsonl` (no gasta API). Corre un escenario "
        "con un `Tracer` conectado para ver datos reales."
    )

eventos = leer_traces(fuente)

if not eventos:
    st.info(
        "Todavía no hay eventos en `logs/traces.jsonl` ni en la muestra. Corre al "
        "menos un escenario con un `Tracer` conectado a `AgentDependencies` "
        "(ver `python -m src.agent.graph` o los tests `live`) y recarga esta página."
    )
    st.stop()

df = pd.DataFrame(eventos)

# --------------------------------------------------------------------------- #
# Filtros (sidebar)
# --------------------------------------------------------------------------- #
escenarios_disponibles = sorted(df["scenario"].unique())
escenarios_elegidos = st.sidebar.multiselect(
    "Escenario", escenarios_disponibles, default=escenarios_disponibles
)
df_filtrado = df[df["scenario"].isin(escenarios_elegidos)] if escenarios_elegidos else df
eventos_filtrados = df_filtrado.to_dict("records")

# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
llamadas_llm = df_filtrado[df_filtrado["kind"] == "llm_call"]
resumen_errores = error_rate(eventos_filtrados)
resumen_reintentos = retries_summary(eventos_filtrados)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Eventos", len(df_filtrado))
col2.metric("Corridas (run_id)", df_filtrado["run_id"].nunique())
col3.metric("Costo estimado total (USD)", f"${llamadas_llm['estimated_cost_usd'].sum():.6f}")
col4.metric("Tasa de error", f"{resumen_errores['tasa_error']:.1%}")
col5.metric("Reintentos totales", resumen_reintentos["total_reintentos"])

st.divider()

# --------------------------------------------------------------------------- #
# Latencia por paso
# --------------------------------------------------------------------------- #
st.subheader("Latencia por paso (p50 / p95)")
latencia_por_paso = latency_percentiles_by_step(eventos_filtrados)
df_latencia = pd.DataFrame(
    [{"paso": paso, "p50_s": r["p50_s"], "p95_s": r["p95_s"], "n": r["n"]} for paso, r in latencia_por_paso.items()]
).sort_values("p95_s", ascending=False)
fig_latencia = px.bar(
    df_latencia.melt(id_vars=["paso", "n"], value_vars=["p50_s", "p95_s"], var_name="percentil", value_name="segundos"),
    x="paso",
    y="segundos",
    color="percentil",
    barmode="group",
    title="Latencia por paso",
)
st.plotly_chart(fig_latencia, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tokens / costo por escenario
# --------------------------------------------------------------------------- #
st.subheader("Tokens y costo por escenario")
recursos = resource_usage_by_scenario(eventos_filtrados)
df_recursos = pd.DataFrame(
    [
        {
            "escenario": escenario,
            "tokens_entrada": r["tokens_entrada_total"],
            "tokens_salida": r["tokens_salida_total"],
            "costo_usd": r["costo_estimado_total_usd"],
            "llamadas_llm": r["num_llamadas_llm"],
        }
        for escenario, r in recursos.items()
    ]
)
col_izq, col_der = st.columns(2)
with col_izq:
    fig_tokens = px.bar(
        df_recursos.melt(id_vars=["escenario"], value_vars=["tokens_entrada", "tokens_salida"], var_name="tipo", value_name="tokens"),
        x="escenario",
        y="tokens",
        color="tipo",
        barmode="stack",
        title="Tokens por escenario",
    )
    st.plotly_chart(fig_tokens, use_container_width=True)
with col_der:
    fig_costo = px.bar(df_recursos, x="escenario", y="costo_usd", title="Costo estimado (USD) por escenario")
    st.plotly_chart(fig_costo, use_container_width=True)

# --------------------------------------------------------------------------- #
# Línea de tiempo de errores
# --------------------------------------------------------------------------- #
st.subheader("Línea de tiempo de errores")
df_errores = df_filtrado[df_filtrado["status"] == "error"].copy()
if df_errores.empty:
    st.success("No se registraron errores en los eventos filtrados.")
else:
    df_errores["timestamp_end"] = pd.to_datetime(df_errores["timestamp_end"])
    fig_errores = px.scatter(
        df_errores,
        x="timestamp_end",
        y="step",
        color="error_type",
        symbol="scenario",
        hover_data=["run_id", "retry_count"],
        title="Errores en el tiempo",
    )
    st.plotly_chart(fig_errores, use_container_width=True)

# --------------------------------------------------------------------------- #
# Consistencia de secuencia de herramientas entre corridas repetidas
# --------------------------------------------------------------------------- #
st.subheader("Consistencia de secuencia de herramientas por escenario")
st.caption(
    "Entre corridas repetidas (mismo `scenario`, distinto `run_id`): ¿se ejecutó la misma "
    "secuencia de herramientas? Esto es consistencia de COMPORTAMIENTO, medible desde la traza; "
    "la consistencia de la RESPUESTA (mismo RUT/monto/nivel de riesgo) se mide aparte contra "
    "`tests/ground_truth.json` -ver `docs/evidencia_observabilidad.md`- porque la traza enmascara "
    "esos valores por privacidad."
)
filas_consistencia = []
for escenario in escenarios_elegidos or escenarios_disponibles:
    df_esc = df_filtrado[(df_filtrado["scenario"] == escenario) & (df_filtrado["kind"] == "tool")]
    secuencias = df_esc.sort_values(["run_id", "step_index"]).groupby("run_id")["step"].apply(tuple)
    if len(secuencias) < 2:
        continue
    conteo = secuencias.value_counts()
    tasa = conteo.iloc[0] / len(secuencias)
    filas_consistencia.append(
        {"escenario": escenario, "corridas": len(secuencias), "secuencia_mas_frecuente": str(conteo.index[0]), "tasa_coincidencia": round(tasa, 4)}
    )
if filas_consistencia:
    st.dataframe(pd.DataFrame(filas_consistencia), use_container_width=True)
else:
    st.info("Ningún escenario filtrado tiene todavía 2+ corridas (`run_id` distintos) para comparar.")

# --------------------------------------------------------------------------- #
# Explorador de traza por run_id
# --------------------------------------------------------------------------- #
st.subheader("Explorador de traza por run_id")
run_id_elegido = st.selectbox("run_id", sorted(df_filtrado["run_id"].unique()))
df_run = df_filtrado[df_filtrado["run_id"] == run_id_elegido].sort_values("step_index")
st.dataframe(
    df_run[
        ["step_index", "step", "kind", "status", "error_type", "retry_count", "input_tokens", "output_tokens", "estimated_cost_usd", "latency_seconds"]
    ],
    use_container_width=True,
)
