"""Guarda la traza COMPLETA de una corrida del agente en un archivo JSON
local (`logs/trazas_live/`, ignorado por git), para poder diagnosticar de
verdad si un escenario vuelve a fallar -consulta exacta de cada llamada,
chunks devueltos, decisión de juzgar_relevancia, herramienta elegida en
cada paso- sin depender de lo que se haya impreso por stdout en esa
corrida (gap real: la traza del escenario "riesgo alto" que falló el
2026-11-06 no quedó guardada en ningún lado, solo el resumen agregado).

No sustituye a `docs/evidencia_pruebas.md` (resumen curado, sí se sube al
repo) ni a `TokenTracker` (cifras agregadas): esto es el detalle crudo
para depurar, nunca pensado para commitear.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

TRAZAS_DIR = Path(__file__).resolve().parent.parent.parent / "logs" / "trazas_live"


def _mensaje_a_dict(mensaje: Any) -> dict:
    d: dict = {"tipo": type(mensaje).__name__, "content": getattr(mensaje, "content", "")}
    tool_calls = getattr(mensaje, "tool_calls", None)
    if tool_calls:
        d["tool_calls"] = [
            {"name": tc.get("name"), "args": tc.get("args"), "id": tc.get("id")} for tc in tool_calls
        ]
    tool_call_id = getattr(mensaje, "tool_call_id", None)
    if tool_call_id:
        d["tool_call_id"] = tool_call_id
    usage = getattr(mensaje, "usage_metadata", None)
    if usage:
        d["usage_metadata"] = dict(usage)
    return d


def guardar_traza_local(
    etiqueta: str,
    resultado: dict,
    deps: Any,
    carpeta: Path = TRAZAS_DIR,
) -> Path:
    """Guarda `resultado["messages"]` (cada mensaje, con sus tool_calls y
    contenido completo -incluye los chunks/snippets que devolvió cada
    `recuperar_documentos`, los puntajes de `juzgar_relevancia`, etc.-)
    más el detalle por llamada del `TokenTracker`, en un JSON con marca de
    tiempo. Devuelve la ruta del archivo escrito."""
    carpeta.mkdir(parents=True, exist_ok=True)
    marca = time.strftime("%Y%m%d-%H%M%S")
    archivo = carpeta / f"{marca}_{etiqueta}.json"

    registros_tokens = []
    if getattr(deps, "token_tracker", None) is not None:
        registros_tokens = [asdict(r) for r in deps.token_tracker.records]

    datos = {
        "etiqueta": etiqueta,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "plan_version": resultado.get("plan_version"),
        "plan": resultado.get("plan"),
        "iteration": resultado.get("iteration"),
        "tokens_used": resultado.get("tokens_used"),
        "tool_call_counts": resultado.get("tool_call_counts"),
        "mensajes": [_mensaje_a_dict(m) for m in resultado.get("messages", [])],
        "llamadas_llm_detalle": registros_tokens,
    }
    archivo.write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return archivo
