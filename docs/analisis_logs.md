# Análisis de logs del agente (EP3)

Generado desde 227 eventos reales en `logs/traces.jsonl`.

## Latencia por paso (p50/p95, segundos)

| Paso | n | p50 (s) | p95 (s) |
|---|---|---|---|
| llm_node | 83 | 11.0176 | 29.8828 |
| generar_informe | 6 | 10.4842 | 23.3856 |
| cierre_forzado | 3 | 18.9755 | 19.736 |
| juzgar_relevancia | 67 | 0.7161 | 9.6055 |
| verificar_afirmaciones | 2 | 3.1338 | 3.1382 |
| planner | 15 | 1.6096 | 2.043 |
| replanner | 1 | 1.7307 | 1.7307 |
| recuperar_documentos | 46 | 0.0157 | 0.1175 |
| buscar_hallazgos_previos | 4 | 0.0008 | 0.001 |

**Cuello de botella (mayor p95):** `llm_node` (29.8828 s, n=83).

## Tokens consumidos por paso (llamadas al LLM)

| Paso | Tokens totales (entrada + salida) |
|---|---|
| llm_node | 241436 |
| juzgar_relevancia | 31719 |
| planner | 17252 |
| generar_informe | 10173 |
| cierre_forzado | 8491 |
| verificar_afirmaciones | 2228 |
| replanner | 1245 |

**Paso que más tokens consume:** `llm_node` (241436 tokens).

## Errores

- Total de pasos registrados: 227
- Pasos con error: 12 (tasa: 5.29%)
- Por tipo de error:
  - `tope_llamadas_por_herramienta`: 8
  - `RateLimitError`: 4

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
| parafraseadas | 67 | 28 | 117227 | 12593 | 0.027029 | 716.402 |

## Propuestas

_Pendiente: el equipo redacta aquí, a mano, las propuestas de mejora fundamentadas en los datos de arriba (IE7 de la pauta no se delega a IA)._
