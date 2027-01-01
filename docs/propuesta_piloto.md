# Propuesta de Piloto Interno — Catálogo Digital OFFCORSS (VTEX)

## 1. Objetivo del Piloto
Validar en un piloto ágil y controlado de **2 semanas (10 días hábiles)** cuánto tiempo ahorra y cuántos errores evita el equipo de catálogo digital de **OFFCORSS** al utilizar el pipeline multimodal **100% local** (CV determinista + **FashionCLIP** en CPU + **Ollama VLM** en orden cognitivo) para resolver las **4 funciones clave**:

1. **Generar texto comercial y SEO directamente desde la fotografía** (*solo foto primero*, sin depender de metadata ERP previa): título comercial en español OFFCORSS, descripción corta, atributos destacados, bullets y etiquetas SEO cortas.
2. **Etiquetar y enriquecer metadata con alta precisión:** clasificación visual zero-shot en CPU (**FashionCLIP**, `~0.2 s/foto`) + paleta cromática K-Means/HSV en 3 zonas (`superior`, `media`, `inferior`) + **índice híbrido de confianza** (`25% VLM + 35% FashionCLIP + 40% reglas`) con trazabilidad de tiempo de consulta y enrutamiento opcional a modelo de respaldo.
3. **Detectar inconsistencias y revisar antes de publicar (*Human-in-the-Loop*):** auto-verificador post-extracción Imagen↔Metadata en la interfaz + modo auditoría ERP opcional (reglas deterministas + Auditor Visual + Detector de Inconsistencias con prioridad `URGENTE`/`NORMAL` y retroalimentación guiada).
4. **Validación visual y creativa controlada para `offcorss.com` (VTEX):** formateo automático (`Card 800×1200`, `PDP HD 1600×2400`, `Cuadrado 1200×1200`, WebP `≤ 300 KB`), **3 variaciones controladas de fondo/lienzo** con **0% alteración de la prenda** y **semáforo automático de riesgos y límites del modelo de imagen** (`BLOQUEADO_IA_GENERATIVA`, `SOLO_EDICION_DETERMINISTA`, `VARIACION_FONDO_CONTROLADA`).

---

## 2. Flujo Operativo del Piloto (4 Pasos en Streamlit Local)

```mermaid
flowchart LR
    A["1. Cargar fotos\n(1 o varias prendas)"] --> B["Motor Local 100% Privado\nCV 3 zonas + FashionCLIP (0.2-0.6s)\n+ Ollama VLM (orden cognitivo)"]
    B --> C["2. Metadata y Revisión\nÍndice Confianza · Tiempo consulta\nAuto-verificación · Retroalimentación"]
    C --> D["3. Vista E-Commerce\nCard 800x1200 · Vitrina offcorss.com\n3 Variaciones + Riesgos y Límites"]
    D --> E["4. Decisión y Catálogo\nAprobar / Revisión humana\nExportar ZIP / WebP / CSV / JSON"]
```

### Roles participantes
- **Equipo de Fotografía / Estudio:** deposita las fotos crudas en una carpeta compartida (sin renombrar ni recortar manualmente a `2:3`).
- **Analista de Catálogo Digital (2 personas piloto):** revisa la ficha generada en **Paso 2** (apoyado por el semáforo de confianza, la lectura de FashionCLIP y las alertas de auto-verificación), valida la card y política creativa en **Paso 3** y aprueba o envía a revisión humana en **Paso 4**.
- **Líder Técnico / Data & AI:** calibra la taxonomía (`LineaCatalogo`), selecciona el modelo de Ollama más adecuado según el hardware disponible, monitorea tiempos/confianza y consolida los KPIs semanales.

---

## 3. Plan de Ejecución — 2 Semanas (10 Días Hábiles)

| Bloque | Fase | Actividades clave | Entregable / Hito |
| :---: | :--- | :--- | :--- |
| **Semana 1 · Días 1–2** | **Línea base y calibración local** | Medir tiempo actual por SKU y tasa de retrabajo sobre **20–30 prendas** reales. Desplegar el entorno 100% local (`.venv`, caché offline de FashionCLIP y Ollama con `offcorss-vision:latest`) en 1–2 estaciones y calibrar `LineaCatalogo` y umbral de confianza (`0.75`). | Reporte de línea base (min/SKU) + entorno local operativo y verificado. |
| **Semana 1 · Días 3–5** | **Piloto Solo Foto + Variaciones Controladas** | Procesar **40–60 prendas nuevas** en modo *solo foto*. Evaluar precisión de FashionCLIP + VLM, uso del índice de confianza, ajuste de cards `800×1200` y las **3 variaciones controladas de fondo** respetando el semáforo de política creativa. | Lote de fichas aprobadas y paquetes `.zip` (`WebP + JPG + CSV/JSON`) listos para staging VTEX. |
| **Semana 2 · Días 6–8** | **Auditoría ERP y Casos Complejos** | Ejecutar el modo **Auditoría ERP** (`--ai-review`) sobre **60–100 SKUs** con metadata real (incluyendo discrepancias sembradas de color, manga, línea o conjunto, fotos con menores y licencias) y validar la cola `revision_humana.md`. | Matriz de precisión/recall de inconsistencias + validación de guardrails visuales. |
| **Semana 2 · Días 9–10** | **Evaluación KPIs y Decisión Go / No-Go** | Consolidar ahorro de tiempo, % de fichas aceptadas con edición menor, efectividad del índice de confianza y caso de negocio para pasar a **Fase 2 con GPU dedicada interna** (~2 s/prenda) e integración PIM/VTEX. | Informe ejecutivo del piloto + decisión **Go / No-Go** y plan de Fase 2. |

---

## 4. KPIs, Línea Base Verificada y Criterios Go / No-Go

| Dimensión | Métrica | Evidencia actual (prototipo) | Meta Piloto (Go) |
| :--- | :--- | :---: | :---: |
| **Productividad** | Tiempo manual de catalogación + ajuste de imagen por SKU | ~12–15 min/SKU manual | **≤ 3–4 min/SKU** (ahorro ≥ 65%) |
| **Clasificación visual local** | Precisión estructural en CPU (`FashionCLIP`: prenda, conjunto, manga, toma) | **6/6 prendas reales (100%) · inferencia `0.2–0.6 s`** | **≥ 90%** en lote piloto |
| **Calidad editorial** | Fichas en español OFFCORSS aceptadas con edición nula o menor | Validado con normalizador + orden cognitivo | **≥ 80%** |
| **Estándar E-Commerce** | Imágenes conformes a `800×1200` (`2:3`), WebP `≤ 300 KB` y 0% distorsión | **100%** automatizado (`< 0.3 s/imagen`) | **100%** |
| **Auditoría de inconsistencias** | Detección de discrepancias críticas (`ALTA`: color, línea, conjunto) | Verificado en suite (**48/48 tests OK**) | **≥ 90%** de detección |
| **Privacidad y cumplimiento** | Fotografías enviadas a APIs externas / uso indebido de IA generativa en menores | **0% nube · 100% bloqueo en fotos con menores** | **0%** fugas y **0** incidentes legales |

---

## 5. Riesgos, Límites del Modelo de Imagen y Mitigaciones

1. **Latencia de inferencia VLM en CPU sin GPU dedicada (~6 min/foto medidos en portátil de 8 GB RAM):**
   - *Mitigación en piloto:* FashionCLIP corre en **subproceso aislado** (liberando 100% de su RAM antes de invocar Ollama; en Fase 2 se recomienda agruparlo por lote) y el procesamiento masivo del VLM se corre en **lote nocturno o en segundo plano** (`run_pipeline.py --photo-only`), para que el analista abra Streamlit al día siguiente solo a revisar, aprobar y descargar.
2. **Alucinación de atributos invisibles (composición textil `%`, gramaje, tallaje en cm, espalda no visible):**
   - *Mitigación:* prohibición explícita en prompt y esquema de inventar composición sin ERP, listado automático de límites de visión en el Paso 3 y aprobación humana obligatoria (*Human-in-the-Loop*).
3. **Ambigüedad en prendas infantiles (body vs. camiseta, enterizo vs. conjunto de 2 piezas):**
   - *Mitigación:* arquitectura híbrida **FashionCLIP + CV en 3 zonas + VLM en orden cognitivo** (`observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo`), saneamiento 100% español OFFCORSS e índice híbrido de confianza que alerta casos dudosos (`< 0.75`).
4. **Riesgos y límites de modelos generativos de imagen en moda infantil (protección de menores, fidelidad y licencias):**
   - *Límites técnicos y legales:* modelos de difusión/inpainting deforman tipografías, estampados licenciados y tono RGB real (elevando devoluciones bajo **Ley 1480**), nunca deben aplicarse sobre rostros o cuerpos de menores (**Ley 1581** / ética de marca) y exigen GPU dedicada (`≥ 8–12 GB VRAM`).
   - *Mitigación implementada:* **validación visual controlada y determinista** (`evaluate_visual_model_risks` + **3 variaciones de fondo/lienzo** con **0% alteración de la prenda**) y semáforo automático en Paso 3 (`BLOQUEADO_IA_GENERATIVA`, `SOLO_EDICION_DETERMINISTA`, `VARIACION_FONDO_CONTROLADA`).

---

## 6. Escalabilidad Post-Piloto (Fase 2: de ~6 minutos en CPU a pocos segundos con GPU)

El pipeline está desacoplado por configuración (`setup_local_model.py`, `.offcorss_model.json`, `OLLAMA_MODEL`, `OLLAMA_FALLBACK_MODEL`, `models_config/`) para adaptarse al hardware donde se despliegue sin reescribir la lógica:

- **Aceleración con GPU dedicada interna (1× RTX 4060/4090 o L4 on-premise):** reduce el tiempo de estudio por prenda de **~6 minutos en CPU a ~3–8 segundos** (o `1–3 s` en GPU ≥ 12 GB VRAM), permitiendo además activar modelos locales más capaces (como `qwen2.5vl:7b` como modelo principal o respaldo por baja confianza) manteniendo **100% privacidad local**.
- **Integración directa con PIM / VTEX API:** envío automatizado del catálogo aprobado (JSON/CSV + assets `.webp` `800×1200` y `1600×2400`) desde el Paso 4 sin carga manual.
- **Soporte multi-ángulo por SKU:** combinar foto frontal + trasera + foto de etiqueta para extraer composición textil real e instrucciones de lavado sin intervención manual.
- **Fondos de ambiente controlados (solo con GPU + máscara bloqueada):** habilitados únicamente para prendas clasificadas como `VARIACION_FONDO_CONTROLADA` (lisas en fondo plano, jamás sobre menores ni licencias) con aprobación humana obligatoria.

---

> 🔗 **Documentos relacionados:** [arquitectura.md](arquitectura.md) · [historia_y_decisiones.md](historia_y_decisiones.md)
