"""Tracer de eventos estructurados del agente (EP3, IL3.2).

Un evento por PASO ejecutado durante un turno del agente: una llamada al
LLM (`kind="llm_call"`: planner, replanner, llm_node, cierre_forzado, o
cualquiera de las 3 cadenas internas que llaman al LLM dentro de una
herramienta -juzgar_relevancia, generar_informe, verificar_afirmaciones-,
ver `tools._invoke_and_record`) o la ejecución de una herramienta
(`kind="tool"`: las 7 de `tools.py`, tal como las despacha
`graph.tools_node`).

No se modela un evento "nodo del grafo" aparte: para planner/replanner/
llm_node/cierre_forzado un nodo del grafo ES exactamente una llamada al
LLM (mismo punto de medición que ya usa `TokenTracker`), así que un evento
extra sería un duplicado sin información nueva. `tools_node` sí reparte
varios pasos -uno por herramienta ejecutada-, y cada uno ya es su propio
evento `kind="tool"`.

Una instancia de `Tracer` = una ejecución (mismo ciclo de vida que
`TokenTracker`/`ChunkStore`): quien arma `AgentDependencies` para un
escenario/test decide `run_id`/`scenario`/`session_id`. Si
`AgentDependencies.tracer is None`, el agente no registra nada (igual que
`token_tracker=None`): esta capa es 100% opcional y no cambia el
comportamiento del agente ni de los 100+ tests deterministas existentes.

Privacidad: por defecto, cualquier texto logueado (campo `detail`) se
enmascara con `mask_sensitive()` antes de escribirse a disco -nunca se
loguean API keys-. Desactivar el enmascarado (`mask_pii=False`) es solo
para depuración local, nunca para datos que vayan a `docs/`.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.agent.token_tracker import _estimate_cost

TRACES_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "traces.jsonl"

# RUT chileno (p.ej. 76.123.456-7) y montos en CLP (p.ej. $1.245.000) son los
# dos tipos de dato sensible que circulan en las preguntas/respuestas de este
# proyecto (ver tests/ground_truth.json). Reemplazo íntegro, no parcial: no
# hay necesidad de conservar ningún dígito para el análisis de observabilidad.
_RUT_RE = re.compile(r"\b\d{1,2}\.\d{3}\.\d{3}-[\dkK]\b")
_MONTO_RE = re.compile(r"\$\s?\d[\d.,]*")


def mask_sensitive(text: Any) -> Any:
    """Enmascara RUT y montos en `text`. No-op sobre valores no-string
    (se usa también para recorrer dicts de `detail` sin discriminar tipos)."""
    if not isinstance(text, str):
        return text
    text = _RUT_RE.sub("[RUT]", text)
    text = _MONTO_RE.sub("[MONTO]", text)
    return text


def _mask_detail(detail: dict | None) -> dict | None:
    if not detail:
        return detail
    return {k: mask_sensitive(v) for k, v in detail.items()}


@dataclass(frozen=True)
class TraceEvent:
    run_id: str
    scenario: str
    session_id: str
    step_index: int
    step: str  # nombre del paso: "recuperar_documentos", "llm_node", "planner", etc.
    kind: str  # "llm_call" | "tool"
    status: str  # "ok" | "error"
    error_type: str | None
    retry_count: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_seconds: float
    timestamp_start: str
    timestamp_end: str
    detail: dict | None = None


@dataclass
class Tracer:
    """Una instancia por ejecución del agente. Ver docstring del módulo."""

    scenario: str
    session_id: str
    run_id: str = field(default_factory=lambda: f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    mask_pii: bool = True
    path: Path = field(default_factory=lambda: TRACES_PATH)
    events: list[TraceEvent] = field(default_factory=list, init=False)
    _step_counter: int = field(default=0, init=False)

    def log_event(
        self,
        step: str,
        kind: str,
        *,
        status: str = "ok",
        latency_seconds: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        error_type: str | None = None,
        retry_count: int = 0,
        detail: dict | None = None,
    ) -> TraceEvent:
        self._step_counter += 1
        ts_end = datetime.now()
        ts_start = ts_end - timedelta(seconds=max(latency_seconds, 0.0))
        evento = TraceEvent(
            run_id=self.run_id,
            scenario=self.scenario,
            session_id=self.session_id,
            step_index=self._step_counter,
            step=step,
            kind=kind,
            status=status,
            error_type=error_type,
            retry_count=retry_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
            latency_seconds=latency_seconds,
            timestamp_start=ts_start.isoformat(),
            timestamp_end=ts_end.isoformat(),
            detail=_mask_detail(detail) if self.mask_pii else detail,
        )
        self.events.append(evento)
        self._escribir(evento)
        return evento

    def log_llm_call(
        self,
        step: str,
        response: Any,
        latency_seconds: float,
        model_name: str,
        *,
        status: str = "ok",
        error_type: str | None = None,
        retry_count: int = 0,
    ) -> TraceEvent:
        """Mismo punto de extracción de tokens que `TokenTracker.record()`,
        para que ambos registros (agregado y traza cruda) nunca diverjan."""
        usage = getattr(response, "usage_metadata", None) or {} if response is not None else {}
        input_tokens = int(usage.get("input_tokens", 0))
        output_tokens = int(usage.get("output_tokens", 0))
        cost = _estimate_cost(model_name, input_tokens, output_tokens)
        return self.log_event(
            step,
            "llm_call",
            status=status,
            latency_seconds=latency_seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            error_type=error_type,
            retry_count=retry_count,
        )

    def _escribir(self, evento: TraceEvent) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(evento), ensure_ascii=False, default=str))
            f.write("\n")


def leer_traces(path: Path = TRACES_PATH) -> list[dict]:
    """Lee todos los eventos de `logs/traces.jsonl` (todas las corridas
    acumuladas), para `analyze_logs.py`, `obs_metrics.py` y el dashboard."""
    if not path.exists():
        return []
    eventos = []
    with path.open("r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                eventos.append(json.loads(linea))
    return eventos
