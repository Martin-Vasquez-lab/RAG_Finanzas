"""Métricas de observabilidad (EP3, IL3.1), calculadas de dos fuentes
distintas a propósito:

1. Desde eventos de `logs/traces.jsonl` (ver `tracer.py`): latencia,
   tasa de errores, reintentos, uso de recursos (tokens/costo/llamadas)
   por escenario. Estas funciones NUNCA necesitan el valor real de un
   RUT/monto -los eventos llegan potencialmente enmascarados (ver
   `tracer.mask_sensitive`)-, así que trabajan bien aunque el enmascarado
   esté activo (el caso normal).

2. Desde los resultados estructurados REALES de una corrida (el
   `InformeAuditoria` que produce `generar_informe`, en memoria durante la
   ejecución del escenario, nunca desde el log enmascarado): precisión por
   exact-match contra `tests/ground_truth.json`, y consistencia entre
   corridas repetidas de la misma pregunta. Esto SÍ necesita el valor real
   -comparar "[RUT]" contra "[RUT]" no prueba nada-, por eso es
   deliberadamente una fuente de datos separada de los logs.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence


# --------------------------------------------------------------------------- #
# 1) Métricas desde logs/traces.jsonl
# --------------------------------------------------------------------------- #


def _filtrar(events: Sequence[dict], *, step: str | None = None, kind: str | None = None) -> list[dict]:
    resultado = events
    if step is not None:
        resultado = [e for e in resultado if e.get("step") == step]
    if kind is not None:
        resultado = [e for e in resultado if e.get("kind") == kind]
    return list(resultado)


def _percentil(valores: list[float], p: float) -> float:
    """Percentil por interpolación lineal (método "nearest-rank" con
    interpolación, equivalente a `numpy.percentile` por defecto), sin
    depender de numpy para mantener esta capa sin dependencias nuevas."""
    if not valores:
        return 0.0
    datos = sorted(valores)
    if len(datos) == 1:
        return datos[0]
    rank = (p / 100) * (len(datos) - 1)
    bajo = math.floor(rank)
    alto = math.ceil(rank)
    if bajo == alto:
        return datos[int(rank)]
    fraccion = rank - bajo
    return datos[bajo] + (datos[alto] - datos[bajo]) * fraccion


def latency_percentiles(events: Sequence[dict], *, step: str | None = None, kind: str | None = None) -> dict:
    """p50/p95 de latencia (segundos), global o filtrado por `step`/`kind`."""
    filtrados = _filtrar(events, step=step, kind=kind)
    latencias = [e["latency_seconds"] for e in filtrados if "latency_seconds" in e]
    return {
        "n": len(latencias),
        "p50_s": round(_percentil(latencias, 50), 4),
        "p95_s": round(_percentil(latencias, 95), 4),
    }


def latency_percentiles_by_step(events: Sequence[dict]) -> dict[str, dict]:
    """`latency_percentiles` desglosado por cada `step` distinto -para
    encontrar cuál paso es el cuello de botella (ver `analyze_logs.py`)."""
    pasos = sorted({e["step"] for e in events if "step" in e})
    return {paso: latency_percentiles(events, step=paso) for paso in pasos}


def error_rate(events: Sequence[dict], *, step: str | None = None) -> dict:
    """Tasa de error global (o de un `step`), desglosada por `error_type`."""
    filtrados = _filtrar(events, step=step)
    total = len(filtrados)
    errores = [e for e in filtrados if e.get("status") == "error"]
    por_tipo = Counter(e.get("error_type") or "desconocido" for e in errores)
    return {
        "total": total,
        "errores": len(errores),
        "tasa_error": round(len(errores) / total, 4) if total else 0.0,
        "por_tipo": dict(por_tipo),
    }


def retries_summary(events: Sequence[dict]) -> dict:
    """Cuántos pasos necesitaron al menos un reintento, y el total de
    reintentos, global y por `step`."""
    con_reintento = [e for e in events if e.get("retry_count", 0) > 0]
    por_paso: dict[str, int] = {}
    for e in con_reintento:
        por_paso[e["step"]] = por_paso.get(e["step"], 0) + e.get("retry_count", 0)
    return {
        "pasos_con_reintento": len(con_reintento),
        "total_reintentos": sum(e.get("retry_count", 0) for e in events),
        "por_paso": por_paso,
    }


def resource_usage_by_scenario(events: Sequence[dict]) -> dict[str, dict]:
    """Tokens, costo estimado y número de llamadas LLM por escenario
    (`scenario`, tal como lo etiquetó el `Tracer` de esa corrida)."""
    escenarios = sorted({e["scenario"] for e in events if "scenario" in e})
    resultado: dict[str, dict] = {}
    for escenario in escenarios:
        del_escenario = [e for e in events if e.get("scenario") == escenario]
        llamadas_llm = [e for e in del_escenario if e.get("kind") == "llm_call"]
        resultado[escenario] = {
            "num_llamadas_llm": len(llamadas_llm),
            "num_llamadas_herramienta": len([e for e in del_escenario if e.get("kind") == "tool"]),
            "tokens_entrada_total": sum(e.get("input_tokens", 0) for e in llamadas_llm),
            "tokens_salida_total": sum(e.get("output_tokens", 0) for e in llamadas_llm),
            "costo_estimado_total_usd": round(sum(e.get("estimated_cost_usd", 0.0) for e in llamadas_llm), 6),
            "latencia_total_s": round(sum(e.get("latency_seconds", 0.0) for e in del_escenario), 4),
        }
    return resultado


# --------------------------------------------------------------------------- #
# 2) Precisión (exact-match) y consistencia, desde resultados REALES (no logs)
# --------------------------------------------------------------------------- #


def exact_match_field(expected: Any, actual: Any) -> bool:
    """Comparación exacta, tolerante a tipos numéricos mixtos (p.ej.
    `1245000` vs `1245000.0`) y a `None` en ambos lados (ambos `None` SÍ
    cuenta como coincidencia: "no aplica" correctamente identificado)."""
    if expected is None and actual is None:
        return True
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    return expected == actual


def precision_contra_ground_truth(resultados: Sequence[dict], ground_truth: Sequence[dict]) -> dict:
    """`resultados`: lista de dicts con al menos `id`, `rut_emisor`,
    `monto_total`, `nivel_riesgo_fraude` (la salida real de
    `InformeAuditoria` de una corrida, por campo `id` de
    `tests/ground_truth.json`, campo `expected_*`).

    Devuelve exact-match accuracy por campo y el conteo de casos
    comparados (si un `id` de `resultados` no tiene entrada en
    `ground_truth`, se omite -no se puede evaluar sin referencia-)."""
    gt_por_id = {g["id"]: g for g in ground_truth}
    campos = {
        "rut_emisor": "expected_rut",
        "monto_total": "expected_monto_clp",
        "nivel_riesgo_fraude": "expected_nivel_riesgo",
    }
    aciertos = {campo: 0 for campo in campos}
    comparados = 0
    for resultado in resultados:
        gt = gt_por_id.get(resultado.get("id"))
        if gt is None:
            continue
        comparados += 1
        for campo, campo_gt in campos.items():
            if exact_match_field(gt.get(campo_gt), resultado.get(campo)):
                aciertos[campo] += 1
    return {
        "casos_comparados": comparados,
        "accuracy_por_campo": {
            campo: round(aciertos[campo] / comparados, 4) if comparados else 0.0 for campo in campos
        },
        "accuracy_global": (
            round(sum(aciertos.values()) / (comparados * len(campos)), 4) if comparados else 0.0
        ),
    }


def consistency_rate(valores: Sequence[Any]) -> dict:
    """Tasa de coincidencia entre N corridas de la MISMA pregunta (o
    parafraseada): proporción de valores iguales al más frecuente
    ("moda"). 1.0 = todas las corridas dieron el mismo valor."""
    valores = list(valores)
    if not valores:
        return {"n": 0, "tasa_coincidencia": 0.0, "valor_mas_frecuente": None}
    conteo = Counter(valores)
    valor_mas_frecuente, frecuencia = conteo.most_common(1)[0]
    return {
        "n": len(valores),
        "tasa_coincidencia": round(frecuencia / len(valores), 4),
        "valor_mas_frecuente": valor_mas_frecuente,
    }
