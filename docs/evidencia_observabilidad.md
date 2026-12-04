# Evidencia de observabilidad (EP3)

Este documento registra las corridas reales del agente (EP2) con un
`Tracer` (`src/observability/tracer.py`) conectado, usadas para calcular
las métricas de observabilidad (IL3.1/IL3.2) de la Evaluación Parcial 3.

Mismo criterio que `docs/evidencia_pruebas.md` (EP2): solo cifras
**medidas**, nunca estimadas; toda corrida fallida se documenta igual que
una exitosa; nada se reintenta en caliente tras un `RateLimitError`.

## 1. Suite automática de observabilidad (determinista, sin costo de API)

```
pytest tests/test_observability_tracer.py tests/test_obs_metrics.py tests/test_analyze_logs.py -v
```

**Resultado:** ver salida real de la última corrida en este repositorio
(25 tests: 8 del tracer, 13 de métricas, 4 de `analyze_logs.py`).

## 2. Corridas reales

### Tanda 1 — Caso base (2026-12-03)

3 preguntas de `tests/ground_truth.json`, cada una en sesión nueva,
corpus real de `data/raw/`, Groq real (`openai/gpt-oss-120b`).

| Fecha | Escenario | Pregunta (id) | Resultado | Tokens in/out | Costo (USD) | Latencia (s) | Errores |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | caso_base | F-1023 | **Correcto**: rut=76.123.456-7, monto=1.245.000, riesgo=bajo | 23.530 / 3.340 | 0.006034 | 113.4 | 0 |
| 2026-12-03 | caso_base | NC-045 | **No generó informe** pese a filtrado correcto (ver diagnóstico abajo) | 19.842 / 2.010 | 0.004484 | 118.5 | 1× `tope_llamadas_por_herramienta` |
| 2026-12-03 | caso_base | Q2-2025-RESULTADO | **No generó informe** pese a filtrado correcto (ver diagnóstico abajo) | 20.119 / 1.654 | 0.004258 | 112.6 | 1× `tope_llamadas_por_herramienta` |
| | | **Total tanda 1** | 1/3 respondidas, 2/3 abandonaron sin generar informe | 63.491 / 7.004 | 0.014777 | 344.5 | 2 |

**Hallazgo real (no es un bug nuevo, es información):** en NC-045 y
Q2-2025-RESULTADO, `recuperar_documentos` se llamó varias veces
reformulando la consulta; al llegar al tope `MAX_CALLS_PER_TOOL=3`
(commit `ef80102`, sin validar en vivo hasta hoy), el agente **no entró
en bucle ni devolvió una respuesta vacía** -se detuvo limpio y respondió
que no tenía la información-. Esto SÍ es la **primera validación en vivo
exitosa del arreglo del 2026-11-06**: el síntoma original (bucle
infinito, respuesta final vacía) no se repitió.

Lo que sigue abierto es DISTINTO -y la causa real quedó confirmada en el
diagnóstico de abajo, no es sensibilidad de retrieval como se pensó en un
primer momento-: el agente no llegó a generar el informe aunque
`juzgar_relevancia` SÍ identificó el chunk correcto con score perfecto.
Detalle agregado en `docs/analisis_logs.md` (generado el mismo día desde
estos 50 eventos).

**Diagnóstico, en 3 pasos (del más barato al más caro):**

1. **Retriever, en frío, sin Groq:** SIEMPRE devuelve los 4 chunks del
   corpus (solo hay 4; `k=8`) -el chunk correcto está en el resultado
   desde el primer intento para ambas preguntas-. **Descartado.**
2. **`juzgar_relevancia` aislado** (2 llamadas reales, costo
   despreciable), con el chunk_id correcto y la pregunta EXACTA de
   `ground_truth.json`: el juez le dio **10/10** a ambos -muy por encima
   de `judge_min_score=6.0`-. **Descartado.**
3. **Repetición real de NC-045/Q2-2025 con `trace_logger` conectado**
   (2026-12-03, tanda de diagnóstico, ~34k tokens, ~$0.008): el detalle
   crudo (`logs/trazas_live/20261203-154042_diagnostico_retrieval_NC-045.json`
   y el equivalente de Q2-2025, no se suben al repo) muestra la causa
   REAL, y es distinta de las dos hipótesis anteriores:

   - El agente llamó `recuperar_documentos` (reformulado), luego
     `juzgar_relevancia` con los 4 `chunk_ids` → el juez devolvió
     `{"chunk_ids_relevantes": [3], "puntajes": {"3": 10.0, "1": 2.0,
     "2": 2.0, "0": 0.0}}` para NC-045 (y el equivalente `[2]`/10.0 para
     Q2-2025): **el filtrado fue perfecto, el chunk correcto quedó solo
     y con el score máximo.**
   - En vez de llamar `generar_informe` con ese `chunk_ids=[3]` (o `[2]`),
     el agente volvió a llamar `recuperar_documentos` dos veces más,
     reformulando la pregunta, hasta agotar `MAX_CALLS_PER_TOOL=3` y
     rendirse con "No dispongo de esta información".

   **Conclusión real:** ni el retriever ni el juez fallan -el agente
   tiene el chunk_id correcto, ya filtrado y con score perfecto, en la
   observación de `juzgar_relevancia`-. El problema es que el agente
   **no procede a `generar_informe` después de un filtrado exitoso** en
   estas dos preguntas (sí lo hizo bien en F-1023, tanda 1). Es un
   hallazgo de comportamiento del agente (IL3.2: "identificar puntos
   críticos de falla"), no de retrieval ni de infraestructura -queda
   para que el equipo decida, a mano, si amerita ajustar el prompt
   (p.ej. reforzar "si juzgar_relevancia ya te dio chunk_ids_relevantes,
   procede a generar_informe con ESOS chunk_ids, no vuelvas a buscar").

### Tanda 2 — Documento inexistente, memoria de largo plazo (2026-12-03)

| Escenario | Resultado | Tokens in/out | Costo (USD) | Latencia (s) |
|---|---|---|---|---|
| documento_inexistente | **Correcto**: guardrail respondió "No dispongo de esta información", sin inventar RUT | 10.524 / 1.141 | 0.002434 | 29.6 |
| memoria_largo_plazo (sesión A) | **Incompleto** (ver hallazgo abajo): no llegó a registrar hallazgo ni a usar `generar_informe` de verdad | 26.410 / 2.661 | 0.005957 | 80.1 |

Sesión B de memoria se omitió automáticamente (el test lo hace a propósito):
sin hallazgo aprobado en la sesión A, no hay nada que la sesión B pueda
recuperar.

**Hallazgo real, distinto y más serio que el de la tanda 1 (confirmado
con el JSON crudo en `logs/trazas_live/20261203-155140_memoria_sesionA.json`):**

- `juzgar_relevancia` identificó bien los chunks relevantes
  (`chunk_ids_relevantes=[2,3]`, 10/10 cada uno) en el PRIMER intento.
- El agente, en vez de proceder, volvió a llamar `recuperar_documentos`
  dos veces más (mismo patrón que en §2) y además `buscar_hallazgos_previos`
  -gastando iteraciones y tokens en pasos que no eran necesarios-.
- Al llegar por fin a pedir `generar_informe(chunk_ids=[3], ...)`
  (`tool_call` real, visible en la traza), el turno ya iba en
  `tokens_used=22604` -por ENCIMA de `MAX_TOKENS_PER_TURN=20000`- con
  `iteration=7` (bajo `MAX_ITERATIONS=8`). `route_after_llm` cortó por el
  TOPE DE TOKENS, no de iteraciones: el `tool_call` de `generar_informe`
  **nunca se ejecutó** -lo descarta `cierre_forzado` (ver docstring en
  `graph.py`)-, y el modelo tuvo que responder en texto plano con SOLO
  los *snippets* de 160 caracteres que ya tenía en el historial (nunca
  el texto completo del chunk, que solo `generar_informe` inyecta vía
  `format_docs()`).
- El chunk de NC-045 completo **sí contiene** un párrafo explícito
  ("ALERTA DE CONTROL INTERNO: ... emitida en 3 ocasiones... posible
  duplicidad o fraccionamiento indebido", ver `data/raw/nota_credito_NC045.txt`)
  que el *snippet* corta antes de llegar a esa parte. Resultado: la
  respuesta final dijo **"no se observaron indicios claros de riesgo de
  fraude"**, contradiciendo el contenido real del documento -no porque
  el documento no tuviera la señal, sino porque el agente gastó su
  presupuesto del turno en búsquedas redundantes antes de poder
  generar el informe con el texto completo.

**Conclusión:** mismo patrón de fondo que en §2 (el agente no confía en
un `juzgar_relevancia` ya exitoso y vuelve a buscar), pero esta vez con
una consecuencia más grave: no solo "no dispongo de información", sino
una conclusión de auditoría **incorrecta** sobre una señal de fraude real.
Hallazgo de comportamiento del agente (IL3.2), no de infraestructura ni
de retrieval -queda para que el equipo decida, a mano, si amerita
reforzar el prompt.

### Tanda 3 — Documento con ruido OCR (2026-12-03)

Copia con ruido tipo OCR de la factura F-1023 (`data/raw_ocr_noise/`,
`data/raw/` intacto), retriever fijo de 1 solo documento.

| Escenario | Resultado | Tokens in/out | Costo (USD) | Latencia (s) |
|---|---|---|---|---|
| documento_ruido_ocr | **No generó informe** (ver hallazgo abajo) | 10.078 / 1.658 | 0.002755 | 6.2 |

**Hallazgo: CUARTA repetición del mismo patrón, esta vez sin tope de
iteraciones/tokens de por medio** (traza completa:
`logs/trazas_live/20261203-160202_documento_ruido_ocr.json`). Secuencia
real: `recuperar_documentos` → `juzgar_relevancia` (devolvió
`chunk_ids_relevantes=[0]`, **score 10/10**, el único chunk disponible) →
`recuperar_documentos` (redundante, mismo chunk) → el agente concluyó
directamente "No dispongo de esta información en los documentos
auditados", **sin llegar a intentar `generar_informe` en ningún momento**
y sin haber agotado ningún tope (`iteration=2`, muy por debajo de
`MAX_ITERATIONS=8`).

Es la misma falla de fondo de §2/Tanda 2 (el agente no procede a
`generar_informe` tras un filtrado exitoso), pero esta vez NO se puede
atribuir a que se acabó el presupuesto del turno -acá el agente decidió
detenerse por su cuenta, con margen de sobra-. El ruido OCR en el RUT
(`76.l23.456-7` en vez de `76.123.456-7`) es un candidato razonable para
por qué dudó de la calidad del dato, pero como el mismo patrón ya se vio
en documentos SIN ruido (§2), el ruido OCR no parece ser la causa
principal, solo un factor adicional en este caso puntual -el patrón de
fondo (no confiar en juzgar_relevancia ya exitoso) es el mismo en los 4
casos observados hoy.

### Tanda 4 — Fuente externa caída (2026-12-03)

Mismo escenario que `ESCENARIOS_DEMO["5"]` de EP2 (UF del contrato
CA-078, `mindicador.cl` forzado a no disponible) -el que quedó
INCOMPLETO el 2026-11-06 por `RateLimitError` antes de poder validar
`MAX_CALLS_PER_TOOL`/`cierre_forzado` para este caso.

| Escenario | Resultado | Tokens in/out | Costo (USD) | Latencia (s) |
|---|---|---|---|---|
| fuente_externa_caida | **No llegó a `consultar_tipo_cambio`** (ver hallazgo abajo) | 19.911 / 1.571 | 0.004165 | 60.7 |

**Hallazgo: QUINTA repetición del mismo patrón, y esta vez le impide
siquiera intentar la herramienta que el escenario buscaba poner a
prueba.** Traza completa:
`logs/trazas_live/20261203-160414_fuente_externa_caida.json`. Secuencia
real: `recuperar_documentos` → `juzgar_relevancia` (devolvió
`chunk_ids_relevantes=[0]`, **score 10/10**) → `recuperar_documentos` ×3
más (redundante) → tope `MAX_CALLS_PER_TOOL=3` → "No dispongo de esta
información". **`consultar_tipo_cambio` nunca se llamó.**
`plan_version` se quedó en 1 -el disparador de replanificación por
"fuente externa caída" nunca se activó, porque esa herramienta nunca
llegó a ejecutarse para poder devolver `disponible=False`-.

**Este escenario, entonces, SIGUE sin validarse en vivo** -no por el
`RateLimitError` del 6 de noviembre (eso ya no ocurrió, el tope de
llamadas funcionó bien como contención), sino porque el mismo patrón de
fondo (no confiar en un `juzgar_relevancia` ya exitoso, sea documento
"factura", "nota de crédito" o "contrato") le impide siquiera llegar al
paso que se quería observar.

**Resumen de los 5 hallazgos del primer día (2026-12-03, tandas 1-4):**
en 5 de 6 preguntas "no triviales" (NC-045 ground_truth, Q2-2025
ground_truth, NC-045 memoria, F-1023 con ruido OCR, CA-078 fuente
externa caída), el agente obtuvo un filtrado PERFECTO de
`juzgar_relevancia` (score 10/10) y aun así no procedió limpiamente a la
herramienta siguiente (`generar_informe` o `consultar_tipo_cambio`),
perdiendo tiempo/tokens en búsquedas redundantes hasta rendirse o agotar
el presupuesto del turno. Solo F-1023 sin ruido (tanda 1) se comportó
como se esperaba. Ver Tanda 5 abajo para las 2 repeticiones adicionales
encontradas con las preguntas parafraseadas. Es el hallazgo central de
observabilidad del proyecto (IL3.2) -queda para que el equipo decida, a
mano, cómo abordarlo en el informe (p.ej. reforzar en el prompt: "si
juzgar_relevancia ya te devolvió chunk_ids_relevantes no vacío, procede
con esos chunk_ids a tu siguiente paso -generar_informe o
consultar_tipo_cambio según corresponda- en vez de repetir
recuperar_documentos").

### Tanda 5 — Preguntas parafraseadas, consistencia (2026-12-03)

Diseño: 2 parafraseos por cada una de las 3 preguntas de
`tests/ground_truth.json` (6 corridas), `scenario="parafraseadas"`,
sesión nueva por corrida. Antes de correr, se estimó el cupo diario
restante en ~8,6% (desde el ~91% ya consumido en las tandas 1-4) -ver
nota de la Tanda 1-4 más abajo (§5)-, lo que no alcanzaba ni para la
versión reducida de 3 corridas. Una primera corrida de prueba
(F-1023-p1) confirmó que **el cupo diario de Groq ya se había
reiniciado** (consumió 32.624 tokens sin error), así que se continuó con
la tanda completa.

| Corrida | Resultado | Tokens in/out | Costo (USD) | Latencia (s) |
|---|---|---|---|---|
| F-1023-p1 | OK, correcto | 29.576 / 3.048 | 0.006722 | 146,7 |
| F-1023-p2 | OK, correcto | 29.314 / 2.696 | 0.006419 | 183,8 |
| NC-045-p1 | OK (sin error), pero **respuesta incorrecta** (sin informe) | 18.957 / 2.101 | 0.004419 | 99,4 |
| NC-045-p2 | OK (sin error), pero **respuesta incorrecta** (sin informe) | 19.879 / 1.984 | 0.004470 | 108,7 |
| Q2-2025-p1 | **`RateLimitError` real** (TPD: cupo diario agotado) | — | — | — |
| Q2-2025-p2 | No se ejecutó (tanda detenida al tope diario) | — | — | — |

Detalle de fallos reales (no simulados):

- **NC-045-p1 (primer intento)**: falló con `RateLimitError` por **TPM**
  (límite por minuto, no diario): *"Limit 8000, Used 4288, Requested
  3844"*, al encadenar la 3ra corrida sin pausa. Se esperaron 70s y se
  reintentó una sola vez (sin bucle), con éxito -esa es la corrida
  reportada en la tabla-.
- **Q2-2025-p1**: falló con `RateLimitError` por **TPD** (límite diario):
  *"Limit 200000, Used 199447, Requested 1214"* -el cupo diario,
  reiniciado para esta sesión, se volvió a agotar con el consumo de esta
  misma tanda-. 8 eventos reales quedaron registrados antes del fallo
  (planner, llm_node, recuperar_documentos, 3× juzgar_relevancia interno)
  en `logs/traces.jsonl` con `run_id=obs-parafraseadas-Q2-2025-RESULTADO-p1`.
  Q2-2025-p2 no se intentó: no quedaba margen razonable (~553 tokens).

**Hallazgo: 2 repeticiones más del mismo patrón de fondo (ahora 7 en
total en todo EP3).** NC-045-p1 y NC-045-p2 muestran la secuencia
idéntica: `recuperar_documentos` → `juzgar_relevancia` (puntúa el chunk
correcto, `nota_credito_NC045.txt`, con **score 10/10**) →
`recuperar_documentos` ×2 más (redundante) → (NC-045-p2 además choca con
el tope `MAX_CALLS_PER_TOOL`) → "No dispongo de esta información en los
documentos auditados." -nunca se llamó a `generar_informe`-. Trazas
completas: `logs/trazas_live/20261203-210055_parafraseadas_NC-045-p1.json`
y `logs/trazas_live/20261203-210325_parafraseadas_NC-045-p2.json`.

F-1023, en cambio, se comportó bien en ambas parafraseadas (igual que en
la Tanda 1): secuencia `recuperar_documentos` → `juzgar_relevancia` →
`recuperar_documentos` ×3 (redundante, activa el tope una vez) →
`generar_informe` → `verificar_afirmaciones`, con respuesta final
correcta pese a la redundancia.

## 3. Precisión (exact-match contra `tests/ground_truth.json`)

Tanda 1 (2026-12-03): de 3 preguntas, solo 1 (F-1023) generó un
`InformeAuditoria` real para comparar -las otras 2 no llegaron a
`generar_informe`, ver §2-. Sobre ese único caso comparable:

```
{'casos_comparados': 1, 'accuracy_por_campo': {'rut_emisor': 1.0, 'monto_total': 1.0, 'nivel_riesgo_fraude': 1.0}, 'accuracy_global': 1.0}
```

Tanda 5, parafraseadas (2026-12-03): de las 4 corridas completadas sin
error de infraestructura (F-1023-p1, F-1023-p2, NC-045-p1, NC-045-p2),
solo las 2 de F-1023 generaron `InformeAuditoria`; las 2 de NC-045 no
(ver §2, Tanda 5):

```
{'casos_comparados': 4, 'accuracy_por_campo': {'rut_emisor': 0.5, 'monto_total': 0.5, 'nivel_riesgo_fraude': 0.5}, 'accuracy_global': 0.5}
```

n=1 y n=4 son muestras pequeñas -no son cifras representativas del
comportamiento general del agente, son exactamente lo que se pudo medir
con las corridas reales disponibles hasta ahora-. No se recalculan ni se
redondean hacia un resultado "mejor": se dejan así, con la limitación
explícita.

## 4. Consistencia entre corridas repetidas

Calculado con `src/observability/obs_metrics.py::consistency_rate` sobre
las 2 parafraseadas de cada pregunta de la Tanda 5 (2026-12-03). Muestra
pequeña (n=2 por pregunta) -mide si el agente dio el MISMO resultado en
ambas corridas, no si ese resultado es correcto (eso es precisión, §3-:

| Pregunta | Campo | n | Tasa de coincidencia | Valor más frecuente |
|---|---|---|---|---|
| F-1023 | RUT emisor | 2 | 1.0 | `76.123.456-7` |
| F-1023 | Monto total | 2 | 1.0 | `1245000.0` |
| F-1023 | Nivel de riesgo | 2 | 1.0 | `bajo` |
| NC-045 | RUT receptor | 2 | 1.0 | `None` |
| NC-045 | Monto total | 2 | 1.0 | `None` |
| NC-045 | Nivel de riesgo | 2 | 1.0 | `None` |
| Q2-2025 | (todos) | 0 | — (sin muestra: 1 corrida falló por `RateLimitError`, la otra no se ejecutó) | — |

F-1023 es 100% consistente Y correcto (coincide con `ground_truth.json`
en ambas parafraseadas). NC-045 es 100% consistente pero **incorrecto**:
el agente da la MISMA no-respuesta ("No dispongo de esta información")
en ambas parafraseadas, en vez de valores distintos entre sí -es
consistencia de comportamiento (siempre falla igual), no de una
respuesta correcta repetida-. Q2-2025 no tiene muestra suficiente (n=0
corridas completas) para calcular consistencia.

## 5. Escenarios con variabilidad de datos (ver prompt de EP3)

- [x] Caso base (2026-12-03, tanda 1 — 1/3 respondidas, ver §2)
- [x] Preguntas parafraseadas (consistencia) (2026-12-03, tanda 5 — 4/6 corridas completadas sin error de infraestructura, 2/6 no por cupo/rate limit, ver §2 y §4)
- [x] Documento con ruido tipo OCR (2026-12-03, ver Tanda 3)
- [x] Documento inexistente (2026-12-03, tanda 2 — correcto)
- [x] Fuente externa caída (2026-12-03, tanda 4 — **no llegó a probarse de verdad**, ver hallazgo)
- [x] Conversación larga con memoria (2026-12-03, tanda 2 — incompleto, ver hallazgo)

**Nota sobre el cupo entre tandas 1-4 y la tanda 5:** tras las tandas
1-4 (2026-12-03) se había llegado a ~182.700 tokens (~91% del tope
diario estimado de Groq, ~200.000), lo que llevó a parar esa sesión y
dejar las parafraseadas para después. Al retomar (misma fecha,
2026-12-03, sesión posterior), la primera corrida de prueba de la Tanda
5 confirmó que el cupo diario ya se había reiniciado -se pudo gastar
~33.000 tokens sin error-, así que se completó la tanda; el cupo diario
volvió a agotarse hacia el final de esa misma tanda (ver §2, Tanda 5).

## 6. Resumen del día (2026-12-03)

6 de 6 tandas live intentadas (Tanda 5 con 4/6 corridas completadas sin
error de infraestructura). 227 eventos reales acumulados en
`logs/traces.jsonl`, 312.544 tokens totales entre ambas sesiones del
día, ~$0.0653 USD. Tres resultados centrales:

1. **El arreglo `MAX_CALLS_PER_TOOL`/`cierre_forzado` del 2026-11-06 SÍ
   funciona**: en ningún escenario del día el agente volvió a entrar en
   bucle infinito ni devolvió una respuesta final vacía -el síntoma
   original que lo motivó no se repitió ni una vez, pese a que el tope
   se activó varias veces.
2. **Hallazgo central, ahora con 7 reproducciones (tandas 1-5)**: el
   agente obtiene repetidamente un filtrado PERFECTO de
   `juzgar_relevancia` (score 10/10) y aun así no procede limpiamente al
   siguiente paso (`generar_informe`/`consultar_tipo_cambio`) -ver
   Tandas 2, 3, 4 y 5-. En un caso (memoria, NC-045) esto produjo una
   conclusión de auditoría incorrecta sobre una alerta de fraude real
   presente en el documento; en las 2 repeticiones de la Tanda 5
   (NC-045 parafraseada) el agente fue consistente -siempre falla
   igual- pero nunca correcto. Es un hallazgo de comportamiento del
   agente, reproducible, documentado con trazas crudas completas -no
   una sospecha sin evidencia.
3. **Los límites de Groq observados en vivo son de 2 tipos distintos** y
   ambos ocurrieron hoy: por minuto (TPM, 8.000 tokens/min -Tanda 5,
   NC-045-p1 primer intento-) y por día (TPD, ~200.000 tokens/día -Tanda
   5, Q2-2025-p1-). El tracer registra ambos como eventos reales con
   `error_type="RateLimitError"`, distinguibles solo por el cuerpo del
   error (no por un campo separado), y en ningún caso se reintentó en
   bucle: cada corrida fallida quedó registrada tal cual y la tanda se
   detuvo sin forzar reintentos automáticos.
