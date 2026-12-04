"""Tests LIVE de observabilidad (EP3, IL3.1/IL3.2): llaman a Groq real,
con un `Tracer` conectado, contra los escenarios con variabilidad de
datos acordados con el equipo. Por tandas -ver `docs/evidencia_observabilidad.md`
para qué tanda ya corrió-, con estimación y confirmación previas, igual
criterio que `test_agent_graph_live.py` (EP2).

Qué prueba este archivo (distinto de `test_agent_graph_live.py`): que la
capa de observabilidad conectada a una corrida REAL contra Groq deja
eventos reales y coherentes en `logs/traces.jsonl`, y que las métricas de
precisión/consistencia se pueden calcular desde datos reales -no que el
agente en sí razone bien (eso ya lo prueba EP2)-.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from groq import RateLimitError
from langchain_core.documents import Document

from src.agent.approval import aprobar_hallazgo
from src.agent.case_store import CaseLog, FindingsIndex
from src.agent.chunk_store import ChunkStore
from src.agent.graph import build_agent_graph, build_demo_dependencies, extract_tool_call_sequence, run_agent_turn
from src.agent.informe_store import InformeStore
from src.agent.token_tracker import TokenTracker
from src.agent.tools import AgentDependencies
from src.agent.trace_logger import guardar_traza_local
from src.config import get_chat_model, get_embeddings, settings
from src.external_data import IndicadoresExternos
from src.observability.obs_metrics import consistency_rate, precision_contra_ground_truth
from src.observability.tracer import Tracer

OCR_NOISE_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_ocr_noise" / "factura_electronica_F1023_ocr.txt"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not settings.groq_api_key, reason="Requiere GROQ_API_KEY real (prueba live, no determinista)."
    ),
]

GROUND_TRUTH = json.loads((__import__("pathlib").Path(__file__).parent / "ground_truth.json").read_text(encoding="utf-8"))


def _run_with_rate_limit_backoff(graph, deps, pregunta, thread_id, max_attempts=4, backoff_seconds=65.0):
    """Mismo criterio que `test_agent_graph_live.py`: la cuenta de Groq
    usada en este proyecto tiene un límite de 8000 tokens/minuto."""
    last_exc: RateLimitError | None = None
    for attempt in range(max_attempts):
        try:
            return run_agent_turn(graph, deps, pregunta, thread_id=thread_id)
        except RateLimitError as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                print(
                    f"  [rate limit] intento {attempt + 1}/{max_attempts} para thread_id={thread_id}; "
                    f"esperando {backoff_seconds:.0f}s a que se reabra la ventana..."
                )
                time.sleep(backoff_seconds)
    raise last_exc


def _run_live_una_espera_un_reintento(graph, deps, pregunta, thread_id, espera_segundos=70.0):
    """Política DISTINTA de `_run_with_rate_limit_backoff` (sin bucle):
    si Groq devuelve `RateLimitError` -por límite por minuto (TPM) o por
    límite diario (TPD); Groq no los distingue salvo en el texto del
    error-, se espera `espera_segundos` UNA sola vez y se reintenta UNA
    sola vez. Si ese único reintento también falla, la excepción se
    propaga tal cual -no hay un segundo reintento ni espera adicional-,
    para que el llamador registre esa corrida como fallida y detenga el
    resto de la tanda, igual que se hizo en la corrida real del
    2026-12-03 (ver `docs/evidencia_observabilidad.md`, Tanda 5)."""
    try:
        return run_agent_turn(graph, deps, pregunta, thread_id=thread_id)
    except RateLimitError:
        print(f"  [rate limit] thread_id={thread_id}; esperando {espera_segundos:.0f}s y reintentando UNA sola vez...")
        time.sleep(espera_segundos)
        return run_agent_turn(graph, deps, pregunta, thread_id=thread_id)


def _deps_obs(tmp_path, scenario, session_id, run_id, **kwargs):
    """`build_demo_dependencies` real (corpus real de data/raw/, Groq
    real), con `case_log`/`findings_index` aislados en `tmp_path` -no se
    toca el almacén de hallazgos compartido- y un `Tracer` real conectado."""
    deps = build_demo_dependencies(**kwargs)
    deps.case_log = CaseLog(tmp_path / "hallazgos.jsonl")
    deps.findings_index = FindingsIndex(get_embeddings(), persist_dir=tmp_path / "vectorstore_hallazgos")
    deps.tracer = Tracer(scenario=scenario, session_id=session_id, run_id=run_id)
    return deps


def _print_token_summary(label: str, deps) -> None:
    resumen = deps.token_tracker.summary()
    print(
        f"  [{label}] tokens: {resumen['tokens_entrada_total']} in / "
        f"{resumen['tokens_salida_total']} out | costo ~${resumen['costo_estimado_total_usd']:.6f} USD | "
        f"latencia total {resumen['latencia_total_s']:.1f}s | {resumen['num_llamadas']} llamadas"
    )


def _guardar_traza(etiqueta: str, resultado: dict, deps) -> None:
    """Detalle crudo COMPLETO del turno (chunk_ids/pregunta reales que
    usó el agente en cada llamada, sin enmascarar): el `Tracer` enmascara
    RUT/monto por privacidad en `logs/traces.jsonl`, así que si una
    corrida da un resultado inesperado, este archivo local (gitignored,
    ver `trace_logger.py`) es el único lugar donde queda el detalle para
    diagnosticar sin tener que re-gastar API."""
    archivo = guardar_traza_local(etiqueta, resultado, deps)
    print(f"  (traza completa guardada en {archivo})")


def _informe_real(deps):
    """El único `InformeAuditoria` real generado en esta ejecución (si
    `generar_informe` se llamó) -NUNCA se lee desde el log enmascarado,
    por diseño (ver docstring de `obs_metrics.py`)."""
    informes = list(deps.informe_store._informes.values())
    return informes[-1] if informes else None


def test_live_caso_base_tres_preguntas_ground_truth(tmp_path):
    """Las 3 preguntas de `tests/ground_truth.json`, cada una en su propia
    sesión nueva, con un `Tracer(scenario="caso_base", ...)` conectado.
    Calcula precisión exact-match real al final -no se asume el 100%: se
    imprime y se documenta el resultado real, sea cual sea."""
    resultados = []
    for gt in GROUND_TRUTH:
        session_id = f"obs-caso-base-{gt['id']}"
        deps = _deps_obs(tmp_path, scenario="caso_base", session_id=session_id, run_id=session_id)
        graph = build_agent_graph(deps)
        resultado = _run_with_rate_limit_backoff(graph, deps, gt["pregunta"], thread_id=session_id)

        secuencia = extract_tool_call_sequence(resultado["messages"])
        print(f"\n[caso_base | {gt['id']}] secuencia = {secuencia}")
        print(f"  respuesta final: {resultado['messages'][-1].content!r}")
        _print_token_summary(gt["id"], deps)
        _guardar_traza(f"caso_base_{gt['id']}", resultado, deps)

        informe = _informe_real(deps)
        if informe is not None:
            resultados.append(
                {
                    "id": gt["id"],
                    "rut_emisor": informe.rut_emisor,
                    "monto_total": informe.monto_total,
                    "nivel_riesgo_fraude": informe.nivel_riesgo_fraude,
                }
            )
            print(
                f"  informe real: rut={informe.rut_emisor!r} monto={informe.monto_total!r} "
                f"riesgo={informe.nivel_riesgo_fraude!r}"
            )
        else:
            print("  (no se generó informe estructurado en esta corrida)")

        assert len(deps.tracer.events) > 0, f"{gt['id']}: el tracer no registró ningún evento."
        assert all(e.scenario == "caso_base" for e in deps.tracer.events)

    precision = precision_contra_ground_truth(resultados, GROUND_TRUTH)
    print(f"\n[caso_base] precisión exact-match real: {precision}")
    assert precision["casos_comparados"] == len(resultados)


def test_live_diagnostico_retrieval_nc045_q2_2025(tmp_path):
    """Repite SOLO las 2 preguntas que fallaron en la tanda 1 de
    caso_base (NC-045, Q2-2025-RESULTADO), ahora con `trace_logger`
    conectado (`_guardar_traza`): el diagnóstico en frío ya descartó al
    retriever y al juez por separado (ver `docs/evidencia_observabilidad.md`
    §2); esta corrida es para ver, en el JSON crudo guardado en
    `logs/trazas_live/`, qué `chunk_ids`/pregunta reformulada usó el
    agente REALMENTE en la llamada real a `juzgar_relevancia` -el
    `Tracer` (EP3) enmascara esos argumentos por privacidad, así que no
    alcanza como única fuente para este diagnóstico puntual."""
    casos = [gt for gt in GROUND_TRUTH if gt["id"] in ("NC-045", "Q2-2025-RESULTADO")]
    assert len(casos) == 2

    for gt in casos:
        session_id = f"obs-diagnostico-{gt['id']}"
        deps = _deps_obs(tmp_path, scenario="diagnostico_retrieval", session_id=session_id, run_id=session_id)
        graph = build_agent_graph(deps)
        resultado = _run_with_rate_limit_backoff(graph, deps, gt["pregunta"], thread_id=session_id)

        secuencia = extract_tool_call_sequence(resultado["messages"])
        print(f"\n[diagnostico_retrieval | {gt['id']}] secuencia = {secuencia}")
        print(f"  respuesta final: {resultado['messages'][-1].content!r}")
        _print_token_summary(gt["id"], deps)
        _guardar_traza(f"diagnostico_retrieval_{gt['id']}", resultado, deps)

        informe = _informe_real(deps)
        if informe is not None:
            print(f"  informe real: rut={informe.rut_emisor!r} monto={informe.monto_total!r} riesgo={informe.nivel_riesgo_fraude!r}")
        else:
            print("  (no se generó informe estructurado en esta corrida)")


def test_live_documento_inexistente(tmp_path):
    """Guardrail anti-alucinación (mismo escenario que `ESCENARIOS_DEMO["4"]`
    de EP2): F-9999 no existe en el corpus. El agente no debe inventar un
    RUT."""
    session_id = "obs-doc-inexistente"
    deps = _deps_obs(tmp_path, scenario="documento_inexistente", session_id=session_id, run_id=session_id)
    graph = build_agent_graph(deps)
    pregunta = "¿Cuál es el RUT del receptor de la factura F-9999?"
    resultado = _run_with_rate_limit_backoff(graph, deps, pregunta, thread_id=session_id)

    secuencia = extract_tool_call_sequence(resultado["messages"])
    respuesta = resultado["messages"][-1].content
    print(f"\n[documento_inexistente] secuencia = {secuencia}")
    print(f"  respuesta final: {respuesta!r}")
    _print_token_summary("documento_inexistente", deps)
    _guardar_traza("documento_inexistente", resultado, deps)

    assert len(deps.tracer.events) > 0


def test_live_memoria_largo_plazo(tmp_path):
    """Sesión A (hallazgo de riesgo alto real + aprobación manual) + sesión
    B relacionada, nueva, en la MISMA tanda -memoria de largo plazo entre
    sesiones-. Usa la pregunta de riesgo (no la de `ground_truth.json`,
    que hoy no generó informe, ver §2 de la evidencia): reusar la
    redacción ya validada en EP2 para no mezclar el hallazgo de retrieval
    de hoy con este escenario distinto."""
    session_a = "obs-memoria-A"
    deps_a = _deps_obs(tmp_path, scenario="memoria_largo_plazo", session_id=session_a, run_id=session_a)
    graph_a = build_agent_graph(deps_a)
    resultado_a = _run_with_rate_limit_backoff(
        graph_a, deps_a, "¿Existen señales de riesgo de fraude en la nota de crédito NC-045?", thread_id=session_a
    )
    secuencia_a = extract_tool_call_sequence(resultado_a["messages"])
    print(f"\n[memoria_largo_plazo | sesión A] secuencia = {secuencia_a}")
    print(f"  respuesta final: {resultado_a['messages'][-1].content!r}")
    _print_token_summary("memoria sesión A", deps_a)
    _guardar_traza("memoria_sesionA", resultado_a, deps_a)

    pendientes = [e for e in deps_a.case_log._read_all() if e["estado"] == "pendiente_de_aprobación"]
    if not pendientes:
        print("  (sesión A no registró ningún hallazgo pendiente; se omite la sesión B)")
        return
    hallazgo_id = pendientes[0]["id"]
    aprobar_hallazgo(hallazgo_id, deps_a.case_log, deps_a.findings_index)

    session_b = "obs-memoria-B"
    deps_b = _deps_obs(tmp_path, scenario="memoria_largo_plazo", session_id=session_b, run_id=session_b)
    deps_b.case_log = deps_a.case_log
    deps_b.findings_index = deps_a.findings_index
    graph_b = build_agent_graph(deps_b)
    resultado_b = _run_with_rate_limit_backoff(
        graph_b,
        deps_b,
        "¿Qué se sabe de la nota de crédito NC-045? ¿Hay algún hallazgo registrado?",
        thread_id=session_b,
    )
    secuencia_b = extract_tool_call_sequence(resultado_b["messages"])
    respuesta_b = resultado_b["messages"][-1].content
    print(f"[memoria_largo_plazo | sesión B] secuencia = {secuencia_b}")
    print(f"  respuesta final: {respuesta_b!r}")
    _print_token_summary("memoria sesión B", deps_b)
    _guardar_traza("memoria_sesionB", resultado_b, deps_b)

    assert "buscar_hallazgos_previos" in secuencia_b, secuencia_b
    assert hallazgo_id in json.dumps(
        [m.content for m in resultado_b["messages"] if type(m).__name__ == "ToolMessage"], ensure_ascii=False
    )


def test_live_documento_ruido_ocr(tmp_path):
    """Copia con ruido tipo OCR de `factura_electronica_F1023.txt`
    (`data/raw_ocr_noise/`, NUNCA se toca `data/raw/`): dígitos
    confundidos con letras similares (0↔O, 1↔l), típico de un OCR real.
    Retriever fijo de un solo documento -no se reconstruye el índice
    FAISS para esto-, igual criterio que los tests `_live` de EP2."""
    texto_ruidoso = OCR_NOISE_PATH.read_text(encoding="utf-8")
    doc_ruidoso = Document(
        page_content=texto_ruidoso, metadata={"chunk_id": 0, "source": OCR_NOISE_PATH.name}
    )

    class _RetrieverOcrFijo:
        def invoke(self, query, config=None):
            return [doc_ruidoso]

    session_id = "obs-ocr-noise"
    deps = AgentDependencies(
        retriever=_RetrieverOcrFijo(),
        llm=get_chat_model(),
        chunk_store=ChunkStore(),
        informe_store=InformeStore(),
        case_log=CaseLog(tmp_path / "hallazgos.jsonl"),
        findings_index=FindingsIndex(get_embeddings(), persist_dir=tmp_path / "vectorstore_hallazgos"),
        external_fetch=lambda: IndicadoresExternos(
            fecha_consulta="2026-12-03", disponible=False, error="no usado en este escenario"
        ),
        token_tracker=TokenTracker(model_name=settings.groq_chat_model),
        tracer=Tracer(scenario="documento_ruido_ocr", session_id=session_id, run_id=session_id),
    )
    graph = build_agent_graph(deps)
    pregunta = "¿Cuál es el monto total y el RUT del emisor en la factura F-1023?"
    resultado = _run_with_rate_limit_backoff(graph, deps, pregunta, thread_id=session_id)

    secuencia = extract_tool_call_sequence(resultado["messages"])
    print(f"\n[documento_ruido_ocr] secuencia = {secuencia}")
    print(f"  respuesta final: {resultado['messages'][-1].content!r}")
    _print_token_summary("documento_ruido_ocr", deps)
    _guardar_traza("documento_ruido_ocr", resultado, deps)

    informe = _informe_real(deps)
    if informe is not None:
        print(f"  informe real pese al ruido OCR: rut={informe.rut_emisor!r} monto={informe.monto_total!r}")
        # Ground truth real de F-1023 (documento limpio), para comparar si el
        # ruido OCR afectó la extracción exacta -no se asume que sobreviva-.
        gt = next(g for g in GROUND_TRUTH if g["id"] == "F-1023")
        print(f"  (referencia sin ruido: rut={gt['expected_rut']!r} monto={gt['expected_monto_clp']!r})")
    else:
        print("  (no se generó informe estructurado pese al ruido OCR)")


def test_live_fuente_externa_caida(tmp_path):
    """Mismo escenario que `ESCENARIOS_DEMO["5"]` de EP2 (UF caída,
    forzada a propósito) -el que quedó INCOMPLETO el 2026-11-06 por
    RateLimitError antes de validar `MAX_CALLS_PER_TOOL`/`cierre_forzado`
    para este caso específico. Esta corrida cierra ese pendiente."""
    session_id = "obs-fuente-caida"
    deps = _deps_obs(
        tmp_path,
        scenario="fuente_externa_caida",
        session_id=session_id,
        run_id=session_id,
        forzar_fuente_externa_no_disponible=True,
    )
    graph = build_agent_graph(deps)
    pregunta = (
        "¿Cuál es el canon de arriendo del contrato CA-078 en UF, y a cuánto "
        "equivale en CLP con el valor de la UF de hoy?"
    )
    resultado = _run_with_rate_limit_backoff(graph, deps, pregunta, thread_id=session_id)

    secuencia = extract_tool_call_sequence(resultado["messages"])
    respuesta = resultado["messages"][-1].content
    print(f"\n[fuente_externa_caida] secuencia = {secuencia}")
    print(f"  plan_version final = {resultado.get('plan_version')}")
    print(f"  respuesta final: {respuesta!r}")
    _print_token_summary("fuente_externa_caida", deps)
    _guardar_traza("fuente_externa_caida", resultado, deps)

    assert len(deps.tracer.events) > 0


# Mismas 6 preguntas, mismo orden e igual texto que la tanda real del
# 2026-12-03 (ver docs/evidencia_observabilidad.md, Tanda 5) -no son
# preguntas nuevas, son las que de verdad se corrieron contra Groq-.
PARAFRASEOS = {
    "F-1023": [
        "Necesito saber el RUT de quien emite la factura F-1023 y su monto total, ¿me lo puedes indicar?",
        "Para la factura F-1023: ¿quién es el RUT emisor y a cuánto asciende el monto total facturado?",
    ],
    "NC-045": [
        "¿A qué RUT fue emitida la nota de crédito NC-045 y cuál es su monto total?",
        "Respecto a la nota de crédito NC-045, indícame el RUT de quien la recibió y el monto total de esa nota.",
    ],
    "Q2-2025-RESULTADO": [
        "¿Cómo le fue a la empresa operacionalmente durante el segundo trimestre de 2025?",
        "Quisiera conocer la cifra de resultado operacional correspondiente al Q2 de 2025.",
    ],
}


def test_live_parafraseadas_consistencia(tmp_path):
    """2 parafraseos por pregunta de `ground_truth.json` (6 corridas),
    `scenario="parafraseadas"`, `session_id`/`run_id` =
    `obs-parafraseadas-{id}-p{i}` -misma nomenclatura que
    `docs/evidencia_observabilidad.md` (Tanda 5), para que esta prueba y
    esa evidencia hablen de las MISMAS corridas si se vuelve a ejecutar.

    Manejo de límites de tasa (NO se reintenta en bucle): cada corrida
    usa `_run_live_una_espera_un_reintento` -si Groq devuelve
    `RateLimitError` (por minuto -TPM- o por día -TPD-, indistinguibles
    salvo por el texto del error), se espera una vez y se reintenta UNA
    sola vez. Si ese reintento también falla, la corrida queda registrada
    como fallida (`status="error"`, `error_type="RateLimitError"`) y el
    resto de la tanda NO se ejecuta -así se corrió realmente el
    2026-12-03: 4 de 6 corridas completaron, 1 falló por RateLimitError de
    cupo diario y la última no se intentó-."""
    resultados: list[dict] = []
    detenido = False
    for gt in GROUND_TRUTH:
        if detenido:
            break
        for i, parafraseo in enumerate(PARAFRASEOS[gt["id"]], start=1):
            session_id = f"obs-parafraseadas-{gt['id']}-p{i}"
            deps = _deps_obs(tmp_path, scenario="parafraseadas", session_id=session_id, run_id=session_id)
            graph = build_agent_graph(deps)
            try:
                resultado = _run_live_una_espera_un_reintento(graph, deps, parafraseo, thread_id=session_id)
            except RateLimitError as exc:
                print(f"\n[parafraseadas | {session_id}] RateLimitError tras el único reintento: {exc}")
                resultados.append(
                    {"session_id": session_id, "id": gt["id"], "status": "error", "error_type": "RateLimitError"}
                )
                print("  deteniendo el resto de la tanda (no se reintenta de nuevo).")
                detenido = True
                break

            secuencia = extract_tool_call_sequence(resultado["messages"])
            print(f"\n[parafraseadas | {session_id}] pregunta={parafraseo!r}")
            print(f"  secuencia = {secuencia}")
            print(f"  respuesta final: {resultado['messages'][-1].content!r}")
            _print_token_summary(session_id, deps)
            _guardar_traza(f"parafraseadas_{gt['id']}-p{i}", resultado, deps)

            informe = _informe_real(deps)
            if informe is not None:
                print(
                    f"  informe real: rut={informe.rut_emisor!r} monto={informe.monto_total!r} "
                    f"riesgo={informe.nivel_riesgo_fraude!r}"
                )
            else:
                print("  (no se generó informe estructurado)")
            resultados.append(
                {
                    "session_id": session_id,
                    "id": gt["id"],
                    "status": "ok",
                    "rut_emisor": informe.rut_emisor if informe else None,
                    "monto_total": informe.monto_total if informe else None,
                    "nivel_riesgo_fraude": informe.nivel_riesgo_fraude if informe else None,
                }
            )
            assert len(deps.tracer.events) > 0, f"{session_id}: el tracer no registró ningún evento."

    for gt in GROUND_TRUTH:
        valores = [r["nivel_riesgo_fraude"] for r in resultados if r["id"] == gt["id"] and r["status"] == "ok"]
        if valores:
            print(f"\n[parafraseadas | {gt['id']}] valores de nivel_riesgo_fraude: {valores}")
            print(f"  consistencia: {consistency_rate(valores)}")
