# OFFCORSS — Pipeline Multimodal Local de Catalogación Digital

Pipeline **100% local y privado** (Visión por Computador determinista + **FashionCLIP** en CPU + VLM local en **Ollama**) que automatiza la catalogación digital de prendas **directamente desde la fotografía** (*solo foto primero*, sin depender de APIs externas ni metadata ERP previa), cubriendo las **4 funciones del reto Data & AI**.

## Cobertura de las 4 funciones del reto

1. **Generar texto de catálogo (`catalogo`):** nombre comercial descriptivo en español OFFCORSS, descripción corta, atributos destacados filtrables, bullets y etiquetas SEO cortas.
2. **Etiquetar y enriquecer metadata (`metadata_enriquecida` + `clasificacion_visual` + `color_cv`):**
   - **Visión CV determinista (`<0.2 s`):** paleta cromática K-Means/HSV vectorizada (HEX, RGB, `%`), calidad técnica Laplaciana, recorte inteligente de fondo y lectura cromática en **3 zonas** (`superior`, `media`, `inferior`).
   - **Clasificador zero-shot local (`FashionCLIP` en CPU, `~0.2 s`):** corre en subproceso aislado (libera 100% RAM antes de Ollama) y entrega probabilidades matemáticas reales para prenda, 1 pieza vs. conjunto, tipo de manga y tipo de toma (**6/6 prendas reales acertadas**).
   - **VLM local en orden cognitivo (`observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo`):** anclado en CV + FashionCLIP, saneamiento 100% español, **índice híbrido de confianza** (`25% VLM + 35% FashionCLIP + 40% reglas`) y enrutador opcional a `--fallback-model`.
3. **Detectar inconsistencias (*Human-in-the-Loop*):** auto-verificador post-extracción Imagen↔Metadata en la app (con aplicación de correcciones y retroalimentación guiada) + modo **Auditoría ERP** opcional (reglas deterministas + Auditor Visual + Detector de Inconsistencias).
4. **Validación visual y creativa controlada (`ecommerce_assets.py`):** ajuste automático al estándar VTEX de [offcorss.com](https://www.offcorss.com/) (`800×1200` card `2:3`, `1600×2400` PDP HD, `1200×1200` cuadrado, WebP `≤ 300 KB`), **3 variaciones controladas de fondo** con **0% alteración de la prenda** y **evaluador automático de riesgos y límites del modelo de imagen** (`BLOQUEADO_IA_GENERATIVA`, `SOLO_EDICION_DETERMINISTA`, `VARIACION_FONDO_CONTROLADA`).

## Instalación rápida

```bash
pip install -r requirements.txt
ollama serve
python setup_local_model.py
```

`python setup_local_model.py` detecta automáticamente CPU, RAM y GPU/VRAM del equipo, recomienda e instala el modelo multimodal óptimo en Ollama (`qwen2.5vl:3b` en equipos compactos de 8 GB RAM, `qwen2.5vl:7b` en equipos con GPU ≥ 6 GB VRAM / Apple Silicon, y respaldo `qwen2.5vl:32b` en GPU ≥ 24 GB) y configura `offcorss-vision:latest`. También puede ejecutarse con `--yes` (sin confirmación) o `--dry-run` (solo diagnóstico), o directamente desde el Paso 1 en Streamlit.

*(Opcional — entorno CPU Windows: `pip install torch --index-url https://download.pytorch.org/whl/cpu` y `pip install transformers` para activar FashionCLIP local. Los pesos se descargan una sola vez en caché local y luego corren 100% offline.)*

## Uso

### 1. Interfaz visual (Streamlit — flujo guiado en 4 pasos)

```bash
streamlit run app.py
```

- **Paso 1 · Cargar fotos:** sube una o varias prendas (o usa las muestras reales en `data/input/`), previsualiza color/calidad CV al instante y lanza el análisis.
- **Paso 2 · Metadata y revisión:** muestra la ficha completa, **Confianza híbrida**, **Tiempo de consulta**, lectura de **FashionCLIP**, alertas de auto-verificación, edición manual y retroalimentación guiada al modelo.
- **Paso 3 · Vista E-Commerce:** 3 pestañas — *Card ajustada y descarga* (`800×1200`, `1600×2400`, `.zip`), *Vista en vitrina offcorss.com* y **`🛡️ Variaciones controladas, riesgos y límites`** (3 fondos deterministas + política creativa y límites del modelo de imagen).
- **Paso 4 · Decisión y catálogo:** aprueba o manda a revisión humana, persiste el historial en `data/output/analyzed_history/` y exporta el lote listo para VTEX/PIM.

### 2. Línea de comandos (`run_pipeline.py`)

```bash
# Extraer ficha enriquecida de una foto puntual (solo foto + FashionCLIP + CV + VLM)
python run_pipeline.py --image data/input/imagen-camisa-polo.webp --plots

# Procesar toda la carpeta de fotos sin metadata ERP
python run_pipeline.py --photo-only --input-dir data/input --plots

# Usar modelo derivado y respaldo automático si la confianza baja del umbral (0.75)
python run_pipeline.py --image data/input/conjunto-niñas.webp --model offcorss-vision:latest --fallback-model qwen2.5vl:7b --confidence-threshold 0.75

# Auditoría completa contra metadata ERP con los modelos IA de revisión humana
python run_pipeline.py --ai-review --auditor-model qwen2.5vl:3b --inconsistency-model qwen2.5vl:3b --plots
```

## Pruebas automatizadas

```bash
python -m unittest discover -s tests -v
```

*(42 pruebas unitarias y de integración deterministas cubriendo ingesta, CV, selector por hardware, orden cognitivo VLM, FashionCLIP anchoring, normalización al español, enrutamiento por confianza, auditoría IA, variaciones controladas, riesgos/límites y persistencia.)*

## Escenarios de muestra incluidos (`data/input/` — 6 prendas reales)

1. `imagen-camisa-polo.webp` — Body tipo polo tricolor manga corta (`Body - one piece`, fondo plano).
2. `conjunto-niñowebp.webp` — Conjunto de camiseta manga larga estampada y jogger (`Sets y conjuntos`, fondo plano).
3. `conjunto-niñas.webp` — Conjunto juvenil negro sin mangas con modelo infantil (`Sets y conjuntos`, `con modelo` → activa guardrail `BLOQUEADO_IA_GENERATIVA`).
4. `imagenfoto.webp` — Body manga larga estampado (`Body - one piece`, fondo plano).
5. `loneta.webp` — Pantalón pierna ancha café (`Jeans y pantalones`, `no aplica` manga, fondo plano → apto `VARIACION_FONDO_CONTROLADA`).
6. `miseta.webp` — Body negro/blanco manga corta con estampado tipográfico (`Body - one piece` → activa guardrail `SOLO_EDICION_DETERMINISTA`).

## Documentación entregable (`docs/`)

- **[docs/arquitectura.md](docs/arquitectura.md)** — Arquitectura híbrida 100% local, flujo, decisiones técnicas y análisis de riesgos/límites del modelo de imagen.
- **[docs/historia_y_decisiones.md](docs/historia_y_decisiones.md)** — Crónica de desarrollo Gitflow (22–31 dic), pivote al cuello de botella real, prueba/error y escalamiento por hardware (~5 min en CPU → ~2 s con GPU dedicada).
- **[docs/propuesta_piloto.md](docs/propuesta_piloto.md)** — Hoja de ruta ejecutable del piloto interno de **2 semanas (10 días hábiles)**, KPIs Go/No-Go y Fase 2 on-premise.

## Estructura del proyecto

- `app.py` — Interfaz local Streamlit en 4 pasos (incluye auto-configurador de modelo por hardware).
- `setup_local_model.py` — Asistente CLI interactivo que detecta CPU/RAM/GPU e instala automáticamente el modelo Ollama óptimo.
- `run_pipeline.py` — Orquestador CLI reproducible.
- `src/hardware_selector.py` — Detector multiplataforma de hardware y selector/instalador automático de modelo Ollama.
- `src/schemas.py` — Contratos Pydantic v2 (metadata, 3 zonas, FashionCLIP, confianza, riesgos visuales y salidas).
- `src/ingestion.py` — Descubrimiento de imágenes, normalización RGB y SKU automático.
- `src/vision_cv.py` — Paleta K-Means/HSV vectorizada, calidad técnica, recorte de fondo y 3 submuestreos de zona.
- `src/visual_classifier.py` — Clasificador zero-shot local **FashionCLIP** en subproceso aislado para gestión segura de RAM.
- `src/vlm_inference.py` — Inferencia Ollama en orden cognitivo, saneamiento 100% español, índice híbrido de confianza y enrutador a respaldo.
- `src/validator.py` — Validación determinista opcional ERP vs. visión (`SIN_METADATA`, `OK`, `REVISAR`).
- `src/review_models.py` — Auto-verificador de metadata en UI + Auditor Visual y Detector de Inconsistencias ERP.
- `src/model_factory.py` & `models_config/` — Fábrica y `Modelfile`s de instancias derivadas (`offcorss-vision:latest`, `offcorss-auditor:latest`).
- `src/ecommerce_assets.py` — Formateador VTEX (`800×1200`, `1600×2400`, `.zip`), 3 variaciones controladas y evaluador de riesgos/límites visuales.
- `src/analysis_store.py`, `src/catalog_staging.py` & `src/exporter.py` — Persistencia local, staging de catálogo y exportación JSON/CSV/Markdown.
- `tests/` — Suite de 37 pruebas automatizadas.
