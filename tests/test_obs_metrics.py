"""Tests DETERMINISTAS de las métricas de observabilidad (EP3, IL3.1).
Sin API: datos de ejemplo construidos a mano, no corridas reales."""

from __future__ import annotations

from src.observability.obs_metrics import (
    consistency_rate,
    error_rate,
    exact_match_field,
    latency_percentiles,
    latency_percentiles_by_step,
    precision_contra_ground_truth,
    resource_usage_by_scenario,
    retries_summary,
)


def _evento(step, kind, scenario="caso_base", status="ok", latency_seconds=1.0, **extra):
    base = {
        "step": step,
        "kind": kind,
        "scenario": scenario,
        "status": status,
        "latency_seconds": latency_seconds,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost_usd": 0.0,
        "retry_count": 0,
        "error_type": None,
    }
    base.update(extra)
    return base


def test_latency_percentiles_p50_p95():
    eventos = [_evento("llm_node", "llm_call", latency_seconds=v) for v in [1, 2, 3, 4, 10]]
    resumen = latency_percentiles(eventos)
    assert resumen["n"] == 5
    assert resumen["p50_s"] == 3
    assert resumen["p95_s"] > 4  # cola larga del 10 pesa en el p95


def test_latency_percentiles_vacio_no_revienta():
    assert latency_percentiles([])["n"] == 0


def test_latency_percentiles_by_step_separa_cada_paso():
    eventos = [
        _evento("recuperar_documentos", "tool", latency_seconds=1.0),
        _evento("recuperar_documentos", "tool", latency_seconds=3.0),
        _evento("llm_node", "llm_call", latency_seconds=5.0),
    ]
    resumen = latency_percentiles_by_step(eventos)
    assert resumen["recuperar_documentos"]["n"] == 2
    assert resumen["llm_node"]["n"] == 1


def test_error_rate_cuenta_y_desglosa_por_tipo():
    eventos = [
        _evento("consultar_tipo_cambio", "tool", status="ok"),
        _evento("consultar_tipo_cambio", "tool", status="error", error_type="fuente_externa_no_disponible"),
        _evento("llm_node", "llm_call", status="error", error_type="RateLimitError"),
    ]
    resumen = error_rate(eventos)
    assert resumen["total"] == 3
    assert resumen["errores"] == 2
    assert resumen["tasa_error"] == round(2 / 3, 4)
    assert resumen["por_tipo"]["RateLimitError"] == 1
    assert resumen["por_tipo"]["fuente_externa_no_disponible"] == 1


def test_error_rate_filtrado_por_step():
    eventos = [
        _evento("llm_node", "llm_call", status="error", error_type="RateLimitError"),
        _evento("recuperar_documentos", "tool", status="ok"),
    ]
    resumen = error_rate(eventos, step="recuperar_documentos")
    assert resumen["total"] == 1
    assert resumen["errores"] == 0


def test_retries_summary_suma_reintentos_por_paso():
    eventos = [
        _evento("planner", "llm_call", retry_count=1),
        _evento("planner", "llm_call", retry_count=2),
        _evento("llm_node", "llm_call", retry_count=0),
    ]
    resumen = retries_summary(eventos)
    assert resumen["pasos_con_reintento"] == 2
    assert resumen["total_reintentos"] == 3
    assert resumen["por_paso"]["planner"] == 3


def test_resource_usage_by_scenario_separa_tokens_y_costo():
    eventos = [
        _evento("llm_node", "llm_call", scenario="caso_base", input_tokens=100, output_tokens=50, estimated_cost_usd=0.001),
        _evento("llm_node", "llm_call", scenario="caso_base", input_tokens=200, output_tokens=60, estimated_cost_usd=0.002),
        _evento("recuperar_documentos", "tool", scenario="caso_base"),
        _evento("llm_node", "llm_call", scenario="fuente_caida", input_tokens=10, output_tokens=5, estimated_cost_usd=0.0001),
    ]
    resumen = resource_usage_by_scenario(eventos)
    assert resumen["caso_base"]["num_llamadas_llm"] == 2
    assert resumen["caso_base"]["num_llamadas_herramienta"] == 1
    assert resumen["caso_base"]["tokens_entrada_total"] == 300
    assert resumen["caso_base"]["tokens_salida_total"] == 110
    assert resumen["fuente_caida"]["num_llamadas_llm"] == 1


def test_exact_match_field_tolera_tipos_numericos_mixtos():
    assert exact_match_field(1245000, 1245000.0) is True
    assert exact_match_field(None, None) is True
    assert exact_match_field(None, "76.123.456-7") is False
    assert exact_match_field("alto", "bajo") is False


def test_precision_contra_ground_truth_calcula_por_campo():
    ground_truth = [
        {"id": "F-1023", "expected_rut": "76.123.456-7", "expected_monto_clp": 1245000, "expected_nivel_riesgo": "bajo"},
        {"id": "NC-045", "expected_rut": "11.222.333-4", "expected_monto_clp": 5000000, "expected_nivel_riesgo": "alto"},
    ]
    resultados = [
        {"id": "F-1023", "rut_emisor": "76.123.456-7", "monto_total": 1245000, "nivel_riesgo_fraude": "bajo"},
        # RUT equivocado, monto y riesgo correctos:
        {"id": "NC-045", "rut_emisor": "99.999.999-9", "monto_total": 5000000, "nivel_riesgo_fraude": "alto"},
    ]
    resumen = precision_contra_ground_truth(resultados, ground_truth)
    assert resumen["casos_comparados"] == 2
    assert resumen["accuracy_por_campo"]["rut_emisor"] == 0.5
    assert resumen["accuracy_por_campo"]["monto_total"] == 1.0
    assert resumen["accuracy_por_campo"]["nivel_riesgo_fraude"] == 1.0


def test_precision_contra_ground_truth_omite_ids_sin_referencia():
    ground_truth = [{"id": "F-1023", "expected_rut": "x", "expected_monto_clp": 1, "expected_nivel_riesgo": "bajo"}]
    resultados = [{"id": "ID-DESCONOCIDO", "rut_emisor": "y", "monto_total": 2, "nivel_riesgo_fraude": "alto"}]
    resumen = precision_contra_ground_truth(resultados, ground_truth)
    assert resumen["casos_comparados"] == 0
    assert resumen["accuracy_global"] == 0.0


def test_consistency_rate_todas_iguales_es_1():
    resumen = consistency_rate(["alto", "alto", "alto"])
    assert resumen["tasa_coincidencia"] == 1.0
    assert resumen["valor_mas_frecuente"] == "alto"


def test_consistency_rate_mayoria_minoritaria():
    resumen = consistency_rate(["alto", "alto", "medio"])
    assert resumen["n"] == 3
    assert resumen["tasa_coincidencia"] == round(2 / 3, 4)
    assert resumen["valor_mas_frecuente"] == "alto"


def test_consistency_rate_vacio_no_revienta():
    resumen = consistency_rate([])
    assert resumen["n"] == 0
    assert resumen["valor_mas_frecuente"] is None
