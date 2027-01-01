# Arquitectura y Decisiones Técnicas — Pipeline Multimodal Local (Offcorss)

## 1. Objetivo
Construir un pipeline multimodal **100% local** (sin APIs externas de pago ni servicios en la nube) centrado en **extracción enriquecida de alta precisión directamente desde fotos de prenda**, combinando visión determinista (CV), clasificación zero-shot local de moda (**FashionCLIP** en CPU) e inferencia estructurada con **Ollama** (`qwen2.5vl:3b` / `offcorss-vision:latest`), manteniendo la auditoría ERP como capa opcional.

---

## 2. Arquitectura del Pipeline (Híbrida 100% Local: CV + FashionCLIP + VLM en Orden Cognitivo)

```mermaid
flowchart TD
    A["Entrada: Foto(s) de prenda\n(+ ERP opcional)"] --> B["1. ingestion.py\nValidación, RGB y SKU"]
    B --> C["2. vision_cv.py (CPU <0.2s)\nPillow + NumPy + scikit-learn K-Means\nCalidad técnica · Recorte · 3 zonas CV"]
    B --> C2["2b. visual_classifier.py (CPU opcional)\nFashionCLIP zero-shot (0.2-0.6s inferencia)\nPrenda · Conjunto · Manga · Toma · Edad"]
    C --> D["3. vlm_inference.py (Ollama)\nFoto nítida recortada (672px) + CV + FashionCLIP\nOrden cognitivo: observacion -> metadata -> foto -> copy"]
    C2 --> D
    D --> E["Índice Híbrido de Confianza\n25% VLM + 35% FashionCLIP + 40% Reglas"]
    E -- "Confianza < 0.75 y\nhay fallback_model instalado" --> F["Pase de respaldo\nModelo superior + tira 3 zonas (420x140)"]
    E -- "OK o sin modelo externo" --> G["Saneamiento 100% Español OFFCORSS\n+ Anclaje estructural FashionCLIP"]
    F --> G
    G --> H["4. validator.py + review_models.py\nValidación ERP + roles de revisión VLM\n(Auto-verificador · Auditor · Detector)"]
    H --> I["5. Persistencia, VTEX y Salida\nanalysis_store · ecommerce_assets\nexporter (JSON / CSV / MD) · Streamlit 4 pasos"]
```

### Responsabilidad de cada módulo (`src/`)
1. **`schemas.py`:** Contratos Pydantic v2 (`ProductInputMetadata`, `ColorInfo`, `ZoneSubsampleInfo`, `ImageQualityCV`, `VisualClassifierPrior`, `ExtractionConfidenceReport`, `CatalogCopy`, `EnrichedMetadata`, `PhotoAssessment`, `ValidationResult`, `AutoReviewReport`, `VisualModelRiskReport`, `PipelineOutput`).
2. **`ingestion.py`:** Descubrimiento de imágenes, generación de SKU, validación de resolución/formato y normalización RGB.
3. **`vision_cv.py`:** Paleta cromática determinista (Pillow + NumPy + `scikit-learn` K-Means en RGB + reglas HSV para acromáticos), métricas de calidad técnica (resolución, nitidez Laplaciana, brillo, fondo uniforme), recorte inteligente del fondo (`smart_crop_garment`) y submuestreo cromático en 3 zonas verticales (`superior`, `media`, `inferior`).
4. **`visual_classifier.py`:** Clasificador zero-shot 100% local opcional en CPU con **`patrickjohncyh/fashion-clip`** en subproceso aislado (libera 100% de la RAM de PyTorch antes de invocar Ollama; inferencia `0.2–0.6 s` + carga del proceso). Entrega probabilidades reales para tipo de prenda, 1 pieza vs. conjunto, tipo de manga, modalidad fotográfica (`con modelo` vs. `fondo plano / prenda sola`) y rango de edad.
5. **`ollama_client.py`, `text_sanitizer.py` y `vlm_inference.py`:** Arquitectura desacoplada por responsabilidad: cliente HTTP unificado de Ollama (auto-ajuste de `num_ctx`, fallback HTTP 400 y recuperación ante truncado), saneamiento en español OFFCORSS + índice híbrido de confianza, e inferencia con **Structured Outputs en orden cognitivo** (`observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo`).
6. **`validator.py` y `review_models.py`:** Validación determinista contra ERP + roles de revisión con el VLM local (auto-verificador opcional, Auditor Visual y Detector de Inconsistencias; configurables con modelos separados cuando hay GPU).
7. **`hardware_selector.py`, `model_factory.py` + `models_config/`:** Detección automática de CPU/RAM/GPU, instalación del modelo óptimo en Ollama y creación de instancias derivadas (`offcorss-vision:latest`, `offcorss-auditor:latest`) compartiendo pesos base sin duplicar disco.
8. **`ecommerce_assets.py`:** Formateador estándar VTEX `offcorss.com` (`800×1200` card `2:3`, `1600×2400` PDP HD, fondo `#F1F1F3`, WebP/ZIP), 3 variaciones deterministas de encuadre/lienzo exterior y evaluador de riesgos/límites del modelo de imagen.
9. **`analysis_store.py` y `exporter.py`:** Persistencia local en `data/output/analyzed_history/` y exportación a `catalogo_output.json`, `catalogo_output.csv` y `revision_humana.md`.

---

## 3. Decisiones Técnicas y Trade-offs

| Decisión | Elección | Por qué / Trade-off |
| :--- | :--- | :--- |
| **Orden cognitivo del JSON Schema** | `observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo` | En modelos autorregresivos compactos (3B), generar el título antes de clasificar provoca arrastre de alucinaciones; observar y clasificar primero mejora coherencia y precisión. |
| **Clasificador FashionCLIP local + VLM** | `patrickjohncyh/fashion-clip` (CPU, <1 s) + `qwen2.5vl:3b` | Desacopla percepción estructural (prenda, 1 vs. 2 piezas, manga, toma) de la redacción comercial, aportando probabilidades matemáticas reales al índice de confianza. |
| **Resolución 672 px tras recorte de fondo** | `smart_crop_garment` + `DEFAULT_VLM_IMAGE_MAX_SIZE = 672` | `qwen2.5vl:3b` en Ollama fija `image_min_pixels = 802.816` (`1.066` tokens). Recortar márgenes vacíos y mantener 672 px conserva máxima nitidez usando exactamente el mismo mínimo de tokens visuales. |
| **100% local y degradación segura** | Ollama + PyTorch CPU + cache local | Cero costos por token y privacidad total de fotografías de colecciones no publicadas; si FashionCLIP no está disponible offline, el pipeline degrada limpiamente a CV + VLM. |

---

## 4. Función 4: Validación Visual Controlada — Riesgos y Límites del Modelo de Imagen

En vez de aplicar modelos generativos sin control sobre prendas infantiles, el pipeline implementa **validación creativa determinista** (`generate_controlled_visual_variations` y `evaluate_visual_model_risks` en `src/ecommerce_assets.py`):

1. **Variaciones controladas de encuadre/lienzo con 0% alteración de la prenda (`<0.3 s` en CPU, sin segmentación IA):**
   - **Lienzo Estudio OFFCORSS (`#F1F1F3`, `800×1200`, `2:3`):** estándar de vitrina VTEX `offcorss.com`.
   - **Lienzo Marketplace Blanco (`#FFFFFF`, `1200×1200`, `1:1`):** formato cuadrado listo para marketplaces externos.
   - **Lienzo Editorial Suave (`editorial_tint`):** lienzo pastel neutro (92% blanco + 8% tono real CV de la prenda) para banners y redes, conservando intactos los píxeles de la foto original.

2. **Semáforo automático de política creativa por prenda (`CreativePolicyLevel`):**
   - `BLOQUEADO_IA_GENERATIVA` — fotos `con modelo` infantil: **prohíbe** inpainting/difusión sobre menores (protección de imagen de menores / Ley 1581 y prevención de artefactos anatómicos).
   - `SOLO_EDICION_DETERMINISTA` — prendas con estampados tipográficos/gráficos, licencias o tonos extremos (negro/blanco): evita deformación de letras, logos y color RGB real (prevención de devoluciones / Ley 1480).
   - `VARIACION_FONDO_CONTROLADA` — prendas lisas en fondo plano: aptas para variaciones deterministas hoy y, en Fase 2 con GPU on-premise, para fondos de ambiente únicamente con máscara estricta de la prenda bloqueada y aprobación humana.

3. **Límites explícitos de los modelos de imagen (Visión vs. Generación):**
   - **Modelos de comprensión visual (CV + FashionCLIP + VLM local):** no pueden inferir atributos invisibles (composición textil `%`, gramaje, precio, tallaje en cm) ni la parte trasera/forro si solo existe foto frontal; requieren revisión humana cuando la confianza híbrida cae bajo el umbral (`0.75`).
   - **Modelos generativos de imagen (SDXL / Flux / inpainting):** alteran color real, costuras y tipografía, implican riesgo legal/ético sobre menores y licencias, y exigen GPU dedicada (`≥8–12 GB VRAM`), siendo inviables en CPU de 8 GB RAM frente a la edición determinista local.

---

> 📖 **Bitácora de evolución y decisiones (22–31 dic):** ver [historia_y_decisiones.md](historia_y_decisiones.md).
