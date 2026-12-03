# Análisis de logs del agente (EP3)

Generado desde 132 eventos reales en `logs/traces.jsonl`.

## Latencia por paso (p50/p95, segundos)

| Paso | n | p50 (s) | p95 (s) |
|---|---|---|---|
| llm_node | 50 | 9.8249 | 27.6722 |
| generar_informe | 2 | 10.4842 | 10.4854 |
| juzgar_relevancia | 37 | 0.646 | 7.8627 |
| verificar_afirmaciones | 2 | 3.1338 | 3.1382 |
| planner | 9 | 1.6096 | 1.8589 |
| replanner | 1 | 1.7307 | 1.7307 |
| cierre_forzado | 1 | 1.2476 | 1.2476 |
| recuperar_documentos | 28 | 0.0166 | 0.1068 |
| buscar_hallazgos_previos | 2 | 0.0008 | 0.001 |

**Cuello de botella (mayor p95):** `llm_node` (27.6722 s, n=50).

## Tokens consumidos por paso (llamadas al LLM)

| Paso | Tokens totales (entrada + salida) |
|---|---|
| llm_node | 145388 |
| juzgar_relevancia | 17490 |
| planner | 10090 |
| generar_informe | 3377 |
| cierre_forzado | 2906 |
| verificar_afirmaciones | 2228 |
| replanner | 1245 |

**Paso que más tokens consume:** `llm_node` (145388 tokens).

## Errores

- Total de pasos registrados: 132
- Pasos con error: 6 (tasa: 4.55%)
- Por tipo de error:
  - `tope_llamadas_por_herramienta`: 5
  - `RateLimitError`: 1

## Reintentos

- Total de reintentos registrados: 0
- Pasos que necesitaron al menos un reintento: 0

## Uso de recursos por escenario

| Escenario | Llamadas LLM | Llamadas herramienta | Tokens in | Tokens out | Costo (USD) | Latencia total (s) |
|---|---|---|---|---|---|---|
| caso_base | 35 | 15 | 63491 | 7004 | 0.014777 | 372.132 |
| diagnostico_retrieval | 22 | 8 | 34222 | 4053 | 0.008173 | 127.9424 |
| documento_inexistente | 5 | 3 | 10524 | 1141 | 0.002434 | 29.7034 |
| documento_ruido_ocr | 6 | 3 | 10078 | 1658 | 0.002755 | 6.8604 |
| fuente_externa_caida | 11 | 5 | 19911 | 1571 | 0.004165 | 63.755 |
| memoria_largo_plazo | 13 | 6 | 26410 | 2661 | 0.005957 | 82.6774 |

## Propuestas

_Pendiente: el equipo redacta aquí, a mano, las propuestas de mejora fundamentadas en los datos de arriba (IE7 de la pauta no se delega a IA)._
