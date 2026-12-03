"""Test DETERMINISTA (EP3): la muestra versionada que usa el dashboard cuando
no existe logs/traces.jsonl se lee sin errores y no contiene RUT ni montos.
No levanta Streamlit ni gasta API: prueba la función de carga real
(`leer_traces`) contra el archivo de muestra tal como lo hace dashboard/app.py."""

from __future__ import annotations

import re
from pathlib import Path

from src.observability.tracer import leer_traces

SAMPLE_TRACES_PATH = Path(__file__).resolve().parent.parent / "logs" / "sample_traces.jsonl"


def test_muestra_esta_versionada():
    assert SAMPLE_TRACES_PATH.exists(), "logs/sample_traces.jsonl debería estar versionado"


def test_leer_traces_lee_la_muestra_sin_errores():
    eventos = leer_traces(SAMPLE_TRACES_PATH)
    assert 20 <= len(eventos) <= 40
    campos_esperados = {"run_id", "scenario", "session_id", "step", "kind", "status"}
    for evento in eventos:
        assert campos_esperados.issubset(evento.keys())


def test_muestra_cubre_ok_y_error():
    eventos = leer_traces(SAMPLE_TRACES_PATH)
    estados = {e["status"] for e in eventos}
    assert {"ok", "error"}.issubset(estados)


def test_muestra_no_tiene_rut_ni_montos_sin_enmascarar():
    texto = SAMPLE_TRACES_PATH.read_text(encoding="utf-8")
    assert re.search(r"\d{1,2}\.\d{3}\.\d{3}-[\dkK]", texto) is None
    assert "$" not in texto
