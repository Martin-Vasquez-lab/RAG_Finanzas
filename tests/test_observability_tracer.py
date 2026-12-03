"""Tests DETERMINISTAS del tracer de observabilidad (EP3, IL3.2). Sin API.

Qué prueba:
1. `mask_sensitive` enmascara RUT y montos sin tocar el resto del texto.
2. `Tracer.log_event`/`log_llm_call` escriben a disco y acumulan en memoria
   con los campos esperados (incluido el conteo de pasos).
3. `leer_traces` relee exactamente lo escrito.
4. Integración real contra el grafo del agente (con un LLM simulado, igual
   que `test_agent_graph.py`): conectar un `Tracer` a `AgentDependencies`
   deja eventos para el planner, el nodo `llm` y cada herramienta
   ejecutada -sin cambiar la secuencia que ya prueba `test_agent_graph.py`.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from src.agent.case_store import CaseLog, FindingsIndex
from src.agent.chunk_store import ChunkStore
from src.agent.graph import build_agent_graph, run_agent_turn
from src.agent.informe_store import InformeStore
from src.agent.tools import AgentDependencies
from src.external_data import IndicadoresExternos
from src.observability.tracer import Tracer, leer_traces, mask_sensitive
from tests.agent_test_helpers import (
    PLAN_JSON_OK,
    FakeChatModel,
    FakeEmbeddings,
    FakeRetriever,
    ScriptedToolCallingLLM,
    ai_final,
    ai_tool_call,
    make_chunk,
)


def test_mask_sensitive_enmascara_rut_y_monto_sin_tocar_el_resto():
    texto = "El RUT 76.123.456-7 tiene un monto de $1.245.000 CLP registrado."
    enmascarado = mask_sensitive(texto)
    assert "76.123.456-7" not in enmascarado
    assert "1.245.000" not in enmascarado
    assert "[RUT]" in enmascarado
    assert "[MONTO]" in enmascarado
    assert "CLP registrado" in enmascarado


def test_mask_sensitive_no_falla_con_valores_no_string():
    assert mask_sensitive(123) == 123
    assert mask_sensitive(None) is None


def test_log_event_escribe_a_disco_y_acumula_en_memoria(tmp_path):
    archivo = tmp_path / "traces.jsonl"
    tracer = Tracer(scenario="caso_base", session_id="sesion-1", run_id="run-1", path=archivo)

    tracer.log_event("recuperar_documentos", "tool", status="ok", latency_seconds=0.5)
    tracer.log_event("juzgar_relevancia", "llm_call", status="error", error_type="RateLimitError", retry_count=2)

    assert len(tracer.events) == 2
    assert tracer.events[0].step_index == 1
    assert tracer.events[1].step_index == 2
    assert tracer.events[0].run_id == "run-1"
    assert tracer.events[0].scenario == "caso_base"
    assert tracer.events[1].status == "error"
    assert tracer.events[1].error_type == "RateLimitError"
    assert tracer.events[1].retry_count == 2

    lineas = archivo.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == 2

    releido = leer_traces(archivo)
    assert len(releido) == 2
    assert releido[0]["step"] == "recuperar_documentos"
    assert releido[1]["step"] == "juzgar_relevancia"


def test_log_llm_call_extrae_tokens_y_costo_desde_usage_metadata(tmp_path):
    archivo = tmp_path / "traces.jsonl"
    tracer = Tracer(scenario="caso_base", session_id="sesion-1", path=archivo)
    response = AIMessage(content="ok", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})

    evento = tracer.log_llm_call("llm_node", response, 1.23, "openai/gpt-oss-120b")

    assert evento.input_tokens == 100
    assert evento.output_tokens == 20
    assert evento.estimated_cost_usd > 0
    assert evento.kind == "llm_call"
    assert evento.status == "ok"


def test_log_event_enmascara_detail_por_defecto(tmp_path):
    archivo = tmp_path / "traces.jsonl"
    tracer = Tracer(scenario="caso_base", session_id="sesion-1", path=archivo)

    evento = tracer.log_event(
        "generar_informe", "llm_call", detail={"pregunta": "RUT 76.123.456-7, monto $1.245.000"}
    )
    assert "76.123.456-7" not in evento.detail["pregunta"]
    assert "1.245.000" not in evento.detail["pregunta"]


def test_log_event_sin_enmascarado_cuando_mask_pii_es_falso(tmp_path):
    archivo = tmp_path / "traces.jsonl"
    tracer = Tracer(scenario="caso_base", session_id="sesion-1", path=archivo, mask_pii=False)

    evento = tracer.log_event("generar_informe", "llm_call", detail={"pregunta": "RUT 76.123.456-7"})
    assert "76.123.456-7" in evento.detail["pregunta"]


def _deps_con_tracer(tmp_path, llm, tracer, retriever_docs=None):
    return AgentDependencies(
        retriever=FakeRetriever(
            retriever_docs
            or [make_chunk(0, "factura_F1023.txt", "Factura F-1023 | Monto total: $1.245.000 CLP")]
        ),
        llm=llm,
        planner_llm=FakeChatModel([PLAN_JSON_OK] * 10),
        chunk_store=ChunkStore(),
        informe_store=InformeStore(),
        case_log=CaseLog(tmp_path / "hallazgos.jsonl"),
        findings_index=FindingsIndex(FakeEmbeddings()),
        external_fetch=lambda: IndicadoresExternos(
            fecha_consulta="2026-10-28", disponible=False, error="no usado en este test"
        ),
        max_retries=1,
        retry_backoff_seconds=0.0,
        tracer=tracer,
    )


def test_tracer_conectado_al_grafo_registra_planner_llm_y_herramientas(tmp_path):
    archivo = tmp_path / "traces.jsonl"
    tracer = Tracer(scenario="caso_base", session_id="sesion-trace", run_id="run-trace", path=archivo)

    script = [
        ai_tool_call("recuperar_documentos", {"pregunta": "monto de F-1023"}, "call-1"),
        ai_final("Listo, sin hallazgos que registrar."),
    ]
    deps = _deps_con_tracer(tmp_path, ScriptedToolCallingLLM(script), tracer)
    run_agent_turn(build_agent_graph(deps), deps, "monto de F-1023", thread_id="sesion-trace")

    pasos = [e.step for e in tracer.events]
    kinds = {e.step: e.kind for e in tracer.events}

    assert "planner" in pasos
    assert kinds["planner"] == "llm_call"
    assert pasos.count("llm_node") == 2  # dos vueltas por el nodo llm en este guion
    assert kinds["llm_node"] == "llm_call"
    assert "recuperar_documentos" in pasos
    assert kinds["recuperar_documentos"] == "tool"
    assert all(e.status == "ok" for e in tracer.events)
    assert all(e.run_id == "run-trace" and e.scenario == "caso_base" for e in tracer.events)

    # Los eventos quedaron también en disco, en el mismo orden.
    releido = leer_traces(archivo)
    assert [e["step"] for e in releido] == pasos


def test_sin_tracer_el_grafo_se_comporta_igual_que_en_ep2(tmp_path):
    """tracer=None (valor por defecto) no debe registrar nada ni romper
    nada: mismo criterio que token_tracker=None, ya cubierto por toda la
    suite existente de EP2 -esto solo confirma que agregar el campo no
    introdujo una dependencia obligatoria."""
    script = [ai_final("Listo.")]
    deps = AgentDependencies(
        retriever=FakeRetriever([make_chunk(0, "factura_F1023.txt", "Factura F-1023 | Monto: $1.245.000 CLP")]),
        llm=ScriptedToolCallingLLM(script),
        planner_llm=FakeChatModel([PLAN_JSON_OK] * 10),
        chunk_store=ChunkStore(),
        informe_store=InformeStore(),
        case_log=CaseLog(tmp_path / "hallazgos.jsonl"),
        findings_index=FindingsIndex(FakeEmbeddings()),
        external_fetch=lambda: IndicadoresExternos(
            fecha_consulta="2026-10-28", disponible=False, error="no usado en este test"
        ),
        max_retries=1,
        retry_backoff_seconds=0.0,
    )
    resultado = run_agent_turn(build_agent_graph(deps), deps, "monto de F-1023", thread_id="sesion-sin-trace")
    assert resultado["messages"][-1].content == "Listo."
