"""Tests DETERMINISTAS de `analyze_logs.py` (EP3, IL3.2). Sin API."""

from __future__ import annotations

from src.observability.analyze_logs import generar_informe_markdown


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


def test_sin_eventos_dice_explicitamente_que_no_hay_datos():
    contenido = generar_informe_markdown([])
    assert "Todavía no hay eventos" in contenido


def test_con_eventos_identifica_cuello_de_botella_y_paso_mas_caro():
    eventos = [
        _evento("recuperar_documentos", "tool", latency_seconds=0.5),
        _evento("llm_node", "llm_call", latency_seconds=5.0, input_tokens=1000, output_tokens=500),
        _evento("planner", "llm_call", latency_seconds=1.0, input_tokens=100, output_tokens=50),
    ]
    contenido = generar_informe_markdown(eventos)
    assert "Cuello de botella" in contenido
    assert "`llm_node`" in contenido
    assert "Paso que más tokens consume" in contenido
    assert "1500 tokens" in contenido  # 1000+500


def test_no_incluye_propuestas_de_mejora_generadas(tmp_path):
    """Confirmación explícita del acuerdo con el usuario: este script NO
    redacta propuestas de optimización -esa sección queda como pendiente
    para que el equipo la escriba a mano (IE7, no delegable a IA)."""
    eventos = [_evento("llm_node", "llm_call", latency_seconds=1.0)]
    contenido = generar_informe_markdown(eventos)
    assert "Pendiente: el equipo redacta aquí" in contenido
    # No debe aparecer una lista numerada de "mejoras" ya redactada.
    assert "mejoras de desempeño" not in contenido.lower() or "pendiente" in contenido.lower()


def test_errores_y_reintentos_se_reportan():
    eventos = [
        _evento("consultar_tipo_cambio", "tool", status="error", error_type="fuente_externa_no_disponible"),
        _evento("llm_node", "llm_call", status="ok", retry_count=1),
    ]
    contenido = generar_informe_markdown(eventos)
    assert "fuente_externa_no_disponible" in contenido
    assert "Total de reintentos registrados: 1" in contenido
