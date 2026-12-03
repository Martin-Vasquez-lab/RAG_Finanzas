"""Análisis de `logs/traces.jsonl` (EP3, IL3.2): identifica cuellos de
botella, el paso que más tokens consume, y patrones de error/reintento,
a partir de datos REALES -nada se inventa; si no hay trazas todavía, lo
dice explícitamente en vez de fabricar un hallazgo-.

Deliberadamente NO incluye propuestas de mejora/optimización: identificar
el cuello de botella es un hecho objetivo que se puede sacar de los datos;
decidir CÓMO resolverlo es el juicio técnico del equipo (ver IE7 de la
pauta de EP3 -evaluado en la presentación, no delegable a IA-). Este
script deja los datos listos para que esa discusión se escriba a mano en
`docs/analisis_logs.md`, bajo la sección "Propuestas".

Uso: `python -m src.observability.analyze_logs`
"""

from __future__ import annotations

from pathlib import Path

from src.observability.obs_metrics import (
    error_rate,
    latency_percentiles_by_step,
    resource_usage_by_scenario,
    retries_summary,
)
from src.observability.tracer import TRACES_PATH, leer_traces

DOCS_PATH = Path(__file__).resolve().parent.parent.parent / "docs" / "analisis_logs.md"


def _tokens_por_step(events: list[dict]) -> dict[str, int]:
    llamadas = [e for e in events if e.get("kind") == "llm_call"]
    por_step: dict[str, int] = {}
    for e in llamadas:
        por_step[e["step"]] = por_step.get(e["step"], 0) + e.get("input_tokens", 0) + e.get("output_tokens", 0)
    return dict(sorted(por_step.items(), key=lambda kv: kv[1], reverse=True))


def generar_informe_markdown(events: list[dict]) -> str:
    """Construye el contenido de `docs/analisis_logs.md` a partir de
    eventos ya leídos (testable sin tocar disco)."""
    if not events:
        return (
            "# Análisis de logs del agente (EP3)\n\n"
            "Todavía no hay eventos en `logs/traces.jsonl` -este informe se "
            "regenera corriendo `python -m src.observability.analyze_logs` "
            "después de ejecutar al menos un escenario con un `Tracer` "
            "conectado.\n"
        )

    latencia_por_paso = latency_percentiles_by_step(events)
    paso_mas_lento = max(latencia_por_paso.items(), key=lambda kv: kv[1]["p95_s"]) if latencia_por_paso else None
    tokens_por_paso = _tokens_por_step(events)
    errores = error_rate(events)
    reintentos = retries_summary(events)
    recursos = resource_usage_by_scenario(events)

    lineas = ["# Análisis de logs del agente (EP3)", ""]
    lineas.append(f"Generado desde {len(events)} eventos reales en `logs/traces.jsonl`.")
    lineas.append("")

    lineas.append("## Latencia por paso (p50/p95, segundos)")
    lineas.append("")
    lineas.append("| Paso | n | p50 (s) | p95 (s) |")
    lineas.append("|---|---|---|---|")
    for paso, resumen in sorted(latencia_por_paso.items(), key=lambda kv: kv[1]["p95_s"], reverse=True):
        lineas.append(f"| {paso} | {resumen['n']} | {resumen['p50_s']} | {resumen['p95_s']} |")
    lineas.append("")
    if paso_mas_lento:
        lineas.append(
            f"**Cuello de botella (mayor p95):** `{paso_mas_lento[0]}` "
            f"({paso_mas_lento[1]['p95_s']} s, n={paso_mas_lento[1]['n']})."
        )
        lineas.append("")

    lineas.append("## Tokens consumidos por paso (llamadas al LLM)")
    lineas.append("")
    lineas.append("| Paso | Tokens totales (entrada + salida) |")
    lineas.append("|---|---|")
    for paso, tokens in tokens_por_paso.items():
        lineas.append(f"| {paso} | {tokens} |")
    lineas.append("")
    if tokens_por_paso:
        paso_mas_caro = next(iter(tokens_por_paso))
        lineas.append(f"**Paso que más tokens consume:** `{paso_mas_caro}` ({tokens_por_paso[paso_mas_caro]} tokens).")
        lineas.append("")

    lineas.append("## Errores")
    lineas.append("")
    lineas.append(f"- Total de pasos registrados: {errores['total']}")
    lineas.append(f"- Pasos con error: {errores['errores']} (tasa: {errores['tasa_error']:.2%})")
    if errores["por_tipo"]:
        lineas.append("- Por tipo de error:")
        for tipo, n in sorted(errores["por_tipo"].items(), key=lambda kv: kv[1], reverse=True):
            lineas.append(f"  - `{tipo}`: {n}")
    lineas.append("")

    lineas.append("## Reintentos")
    lineas.append("")
    lineas.append(f"- Total de reintentos registrados: {reintentos['total_reintentos']}")
    lineas.append(f"- Pasos que necesitaron al menos un reintento: {reintentos['pasos_con_reintento']}")
    if reintentos["por_paso"]:
        lineas.append("- Reintentos por paso:")
        for paso, n in sorted(reintentos["por_paso"].items(), key=lambda kv: kv[1], reverse=True):
            lineas.append(f"  - `{paso}`: {n}")
    lineas.append("")

    lineas.append("## Uso de recursos por escenario")
    lineas.append("")
    lineas.append("| Escenario | Llamadas LLM | Llamadas herramienta | Tokens in | Tokens out | Costo (USD) | Latencia total (s) |")
    lineas.append("|---|---|---|---|---|---|---|")
    for escenario, r in recursos.items():
        lineas.append(
            f"| {escenario} | {r['num_llamadas_llm']} | {r['num_llamadas_herramienta']} | "
            f"{r['tokens_entrada_total']} | {r['tokens_salida_total']} | "
            f"{r['costo_estimado_total_usd']} | {r['latencia_total_s']} |"
        )
    lineas.append("")

    lineas.append("## Propuestas")
    lineas.append("")
    lineas.append(
        "_Pendiente: el equipo redacta aquí, a mano, las propuestas de mejora "
        "fundamentadas en los datos de arriba (IE7 de la pauta no se delega a IA)._"
    )
    lineas.append("")

    return "\n".join(lineas)


def main() -> None:
    events = leer_traces(TRACES_PATH)
    contenido = generar_informe_markdown(events)
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(contenido, encoding="utf-8")
    print(f"Leídos {len(events)} eventos de {TRACES_PATH}")
    print(f"Escrito: {DOCS_PATH}")


if __name__ == "__main__":
    main()
