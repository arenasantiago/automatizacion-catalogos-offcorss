# OFFCORSS — Pipeline Multimodal Local de Catalogación Digital

Pipeline **100% local y privado** (Visión determinista con **Pillow + NumPy + scikit-learn** + clasificador opcional **FashionCLIP** en CPU + VLM local en **Ollama**) que automatiza la catalogación digital de prendas **directamente desde la fotografía** (*solo foto primero*, sin depender de APIs externas ni metadata ERP previa), cubriendo las **4 funciones del reto Data & AI**.

## Cobertura de las 4 funciones del reto

1. **Generar texto de catálogo (`catalogo`):** nombre comercial descriptivo en español OFFCORSS, descripción corta, atributos destacados filtrables, bullets y etiquetas SEO cortas.
2. **Etiquetar y enriquecer metadata (`metadata_enriquecida` + `clasificacion_visual` + `color_cv`):**
   - **Visión determinista (`<0.2 s`, Pillow + NumPy + `scikit-learn` K-Means):** paleta cromática (K-Means en RGB + reglas HSV para acromáticos, HEX y `%`), calidad técnica Laplaciana, recorte inteligente de fondo y lectura cromática en **3 zonas** (`superior`, `media`, `inferior`).
   - **Clasificador zero-shot local opcional (`FashionCLIP` en CPU, `0.2–0.6 s` de inferencia en subproceso aislado):** libera 100% de la RAM de PyTorch antes de invocar Ollama y entrega probabilidades reales para prenda, 1 pieza vs. conjunto, tipo de manga y tipo de toma (**6/6 prendas reales acertadas**). Si no se instala, el pipeline degrada limpiamente a CV + VLM.
   - **VLM local en orden cognitivo (`observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo`):** anclado en CV + FashionCLIP, saneamiento en español, **índice híbrido de confianza** (`25% VLM + 35% FashionCLIP + 40% reglas`) y enrutador opcional a `--fallback-model`.
3. **Detectar inconsistencias (*Human-in-the-Loop*):** validación determinista contra metadata ERP (tanto desde CLI con `--metadata data/input/metadata_input_ejemplo.json` como cargando un JSON opcional en el Paso 1 de Streamlit) + roles de revisión con el VLM local (auto-verificador opcional, Auditor Visual y Detector de Inconsistencias; configurables con modelos separados si se dispone de GPU).
4. **Validación visual y creativa controlada (`ecommerce_assets.py`):** ajuste determinista al estándar VTEX de [offcorss.com](https://www.offcorss.com/) (`800×1200` card `2:3`, `1600×2400` PDP HD, `1200×1200` cuadrado, WebP `≤ 300 KB`), **3 variaciones controladas de encuadre/lienzo exterior** (sin segmentación ni alteración de píxeles de la prenda) y **evaluador automático de riesgos y límites del modelo de imagen** (`BLOQUEADO_IA_GENERATIVA`, `SOLO_EDICION_DETERMINISTA`, `VARIACION_FONDO_CONTROLADA`).

## Instalación rápida

```bash
pip install -r requirements.txt
ollama serve
python setup_local_model.py
```

`python setup_local_model.py` detecta automáticamente CPU, RAM y GPU/VRAM del equipo, recomienda e instala el modelo multimodal óptimo en Ollama (`qwen2.5vl:3b` en equipos compactos de 8 GB RAM, `qwen2.5vl:7b` en equipos con GPU ≥ 6 GB VRAM / Apple Silicon, y respaldo `qwen2.5vl:32b` en GPU ≥ 24 GB), configura `offcorss-vision:latest` y guarda `.offcorss_model.json` (leído automáticamente por `run_pipeline.py` y `app.py`). También acepta `--yes` (sin confirmación) o `--dry-run` (solo diagnóstico).

**Opcional — activar FashionCLIP zero-shot local en CPU:**

```bash
# Windows CPU (recomendado para evitar descargar PyTorch con CUDA):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers

# O en Linux/macOS:
pip install -r requirements-clip.txt
```

*(Los pesos de FashionCLIP se descargan una sola vez en caché local de Hugging Face y luego corren 100% offline. Si se omite este paso, el pipeline sigue funcionando en modo CV + VLM.)*

## Uso

### 1. Interfaz visual (Streamlit — flujo guiado en 4 pasos)

```bash
streamlit run app.py
```

- **Paso 1 · Cargar fotos:** sube una o varias prendas (o usa las muestras reales en `data/input/`), previsualiza color/calidad CV al instante y lanza el análisis.
- **Paso 2 · Metadata y revisión:** muestra la ficha completa, **Confianza híbrida**, **Tiempo de consulta**, lectura de **FashionCLIP**, alertas de auto-verificación, edición manual y retroalimentación guiada al modelo.
- **Paso 3 · Vista E-Commerce:** 3 pestañas — *Card ajustada y descarga* (`800×1200`, `1600×2400`, `.zip` bajo demanda), *Vista en vitrina offcorss.com* y **`🛡️ Variaciones controladas, riesgos y límites`** (3 variaciones deterministas de encuadre/lienzo + política creativa y límites del modelo de imagen).
- **Paso 4 · Decisión y catálogo:** aprueba o manda a revisión humana, persiste el historial en `data/output/analyzed_history/` y exporta el lote listo para VTEX/PIM.

### 2. Línea de comandos (`run_pipeline.py`)

```bash
# Extraer ficha enriquecida de una foto puntual (solo foto + FashionCLIP + CV + VLM)
python run_pipeline.py --image data/input/imagen-camisa-polo.webp --plots

# Procesar toda la carpeta de fotos sin metadata ERP
python run_pipeline.py --photo-only --input-dir data/input --plots

# Usar modelo derivado y respaldo automático si la confianza baja del umbral (0.75)
python run_pipeline.py --image data/input/conjunto-niñas.webp --model offcorss-vision:latest --fallback-model qwen2.5vl:7b --confidence-threshold 0.75

# Auditoría completa contra metadata ERP de ejemplo (incluye 1 discrepancia sembrada en conjunto-niñas.webp)
python run_pipeline.py --metadata data/input/metadata_input_ejemplo.json --ai-review --plots
```

## Pruebas automatizadas

```bash
python -m unittest discover -s tests -v
```

*(48 pruebas unitarias y de integración deterministas cubriendo ingesta, CV/color, cliente HTTP Ollama y resiliencia, selector por hardware, orden cognitivo VLM, FashionCLIP anchoring, normalización al español, enrutamiento por confianza, validación ERP, auditoría IA, variaciones controladas, riesgos/límites y persistencia.)*

## Escenarios de muestra incluidos (`data/input/` — 6 prendas reales)

1. `imagen-camisa-polo.webp` — Body tipo polo tricolor manga corta (`Body - one piece`, fondo plano).
2. `conjunto-niñowebp.webp` — Conjunto de camiseta manga larga estampada y jogger (`Sets y conjuntos`, fondo plano).
3. `conjunto-niñas.webp` — Conjunto juvenil negro sin mangas con modelo infantil (`Sets y conjuntos`, `con modelo` → activa guardrail `BLOQUEADO_IA_GENERATIVA`).
4. `imagenfoto.webp` — Body manga larga estampado (`Body - one piece`, fondo plano).
5. `loneta.webp` — Pantalón pierna ancha café (`Jeans y pantalones`, `no aplica` manga, fondo plano → apto `VARIACION_FONDO_CONTROLADA`).
6. `miseta.webp` — Body negro/blanco manga corta con estampado tipográfico (`Body - one piece` → activa guardrail `SOLO_EDICION_DETERMINISTA`).

## Documentación entregable (`docs/`)

- **[docs/arquitectura.md](docs/arquitectura.md)** — Arquitectura híbrida 100% local, flujo, decisiones técnicas y análisis de riesgos/límites del modelo de imagen.
- **[docs/historia_y_decisiones.md](docs/historia_y_decisiones.md)** — Crónica de desarrollo Gitflow (22–31 dic), pivote al cuello de botella real, prueba/error y escalamiento por hardware (~6 min en CPU → ~3–8 s con GPU dedicada).
- **[docs/propuesta_piloto.md](docs/propuesta_piloto.md)** — Hoja de ruta ejecutable del piloto interno de **2 semanas (10 días hábiles)**, KPIs Go/No-Go y Fase 2 on-premise.

## Estructura del proyecto

- `app.py` — Interfaz local Streamlit en 4 pasos (incluye auto-configurador de modelo por hardware).
- `setup_local_model.py` — Asistente CLI interactivo que detecta CPU/RAM/GPU e instala automáticamente el modelo Ollama óptimo.
- `run_pipeline.py` — Orquestador CLI reproducible.
- `src/hardware_selector.py` — Detector multiplataforma de hardware y selector/instalador automático de modelo Ollama.
- `src/schemas.py` — Contratos Pydantic v2 (metadata, 3 zonas, FashionCLIP, confianza, riesgos visuales y salidas).
- `src/ingestion.py` — Descubrimiento de imágenes, normalización RGB y SKU automático.
- `src/vision_cv.py` — Paleta K-Means (Pillow + NumPy + `scikit-learn`), calidad técnica, recorte de fondo y 3 submuestreos de zona.
- `src/visual_classifier.py` — Clasificador zero-shot local opcional **FashionCLIP** en subproceso aislado para gestión segura de RAM.
- `src/ollama_client.py` — Cliente HTTP unificado de Ollama (healthcheck, JSON Schema, auto-ajuste de contexto y recuperación ante truncado).
- `src/text_sanitizer.py` — Normalizador 100% español OFFCORSS, detector de bucles/alucinaciones e índice híbrido de confianza.
- `src/vlm_inference.py` — Inferencia Ollama en orden cognitivo, preparación de imagen, enrutador a respaldo y refinamiento conversacional.
- `src/ui_components.py` — Componentes HTML/CSS desacoplados para la interfaz Streamlit (100% fuentes locales).
- `src/validator.py` — Validación determinista opcional ERP vs. visión (`SIN_METADATA`, `OK`, `REVISAR`).
- `src/review_models.py` — Roles de revisión con el VLM local: auto-verificador opcional en UI + Auditor Visual y Detector de Inconsistencias ERP.
- `src/model_factory.py` & `models_config/` — Fábrica y `Modelfile`s de instancias derivadas (`offcorss-vision:latest`, `offcorss-auditor:latest`).
- `src/ecommerce_assets.py` — Formateador VTEX (`800×1200`, `1600×2400`, `.zip`), 3 variaciones deterministas de encuadre/lienzo y evaluador de riesgos/límites visuales.
- `src/analysis_store.py` & `src/exporter.py` — Persistencia local y exportación en memoria/disco JSON/CSV/Markdown.
- `data/output/` — Outputs reales reproducibles (`catalogo_output.json`, `catalogo_output.csv`, `revision_humana.md`) de los 3 escenarios representativos (incluyendo auditoría de inconsistencias ERP).
- `tests/` — Suite de 48 pruebas automatizadas.
