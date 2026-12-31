# Historia del Desarrollo, Evolución y Decisiones Técnicas — Reto OFFCORSS

> **Proyecto:** Pipeline Multimodal Local para Catalogación Digital OFFCORSS  
> **Autor:** Santiago Arenas Holguín  
> **Período de desarrollo:** 22 al 31 de diciembre de 2026  
> **Metodología:** Gitflow (`develop` + ramas `feature/*`, issues y plantilla de Pull Request)

---

## 1. Cronología del Proyecto

| Fecha | Etapa | Ramas / Hitos reales | Qué se resolvió |
| :--- | :--- | :--- | :--- |
| **22 dic** | **Inicio y gobernanza (Gitflow)** | `develop`, `.github/pull_request_template.md`, `feature/arquitectura-base` | Se documentó la arquitectura inicial, se crearon issues por entregable y se estableció el flujo de trabajo con Gitflow para mantener trazabilidad en cada avance. |
| **23–24 dic** | **Versión 1: Flujo guiado por metadata + imágenes** | `feature/dataset-escenarios`, `feature/ingestion-vision-cv`, `feature/vlm-ollama`, `feature/validator-exporter`, `feature/pipeline-cli`, `feature/streamlit-demo` | Se construyó el pipeline completo de punta a punta ingresando **metadata base junto a las imágenes** para ayudar al VLM local (`qwen2.5vl:3b`) a describir, estructurar y detectar inconsistencias contra ERP. |
| **24–30 dic** | **Pivote al cuello de botella real + Prueba y error** | Investigación de modelos locales, CV, FashionCLIP y métricas | Al validar el cuello de botella real del equipo de catálogo (documentar colecciones nuevas sin depender de metadata previa), se cambió el eje del flujo para que el sistema **estudie directamente la imagen**. Se realizó una fase intensiva de prueba y error para superar alucinaciones y tiempos en CPU/8 GB RAM. |
| **31 dic** | **Consolidación, validación visual y cierre** | Limpieza de código, Función 4 (riesgos y límites), 37 tests unitarios y último commit | Se integró **FashionCLIP local en subproceso aislado**, orden cognitivo del JSON Schema, índice híbrido de confianza, 3 variaciones visuales controladas con semáforo de riesgos y la documentación final para cerrar el proyecto con el último commit. |

---

## 2. Evolución de las Decisiones Clave

### De "imagen + metadata obligatoria" a "solo foto primero"
1. **Primera aproximación (22–24 dic):** inicialmente el pipeline recibía metadata junto a las fotos de producto, lo cual guiaba al modelo local a responder con mayor estabilidad y permitía detectar discrepancias frente al ERP.
2. **Cambio motivado por el cuello de botella:** el dolor real de negocio ocurre cuando llegan las fotografías de una nueva colección y el equipo debe documentar desde cero. Por eso se rediseñó el flujo para priorizar el **análisis directo de la imagen** (dejando la auditoría ERP como capa opcional).

### Investigación, prueba y error y métricas para precisión real
Durante las pruebas con un modelo compacto 100% local (`qwen2.5vl:3b` en CPU) aparecieron retos concretos (anglicismos como *jumpsuit*, alucinaciones de botones, confusión entre enterizo y conjunto, y presión de RAM). Para resolverlos sin salir del entorno 100% local se introdujeron **modelos especializados y métricas objetivas**:

- **Visión determinista (`vision_cv.py`):** paleta cromática K-Means/HSV, calidad técnica Laplaciana, recorte inteligente de fondo y lectura cromática en 3 zonas (`superior`, `media`, `inferior`).
- **Clasificación visual zero-shot (`visual_classifier.py` — FashionCLIP en CPU):** se incorporó `patrickjohncyh/fashion-clip` corriendo en subproceso aislado (para liberar el 100% de la RAM antes de invocar Ollama). En `~0.2 s` por imagen entrega probabilidades reales de prenda, conjunto, manga y tipo de toma (**6/6 prendas reales acertadas**).
- **Métricas de confianza y detección de errores:**
  - **Índice híbrido de confianza (`25% VLM + 35% FashionCLIP + 40% reglas`)** para cuantificar fiabilidad de la extracción y enrutar a un modelo de respaldo cuando caiga bajo umbral.
  - **Orden cognitivo del JSON Schema** (`observacion_visual` → `metadata_enriquecida` → `evaluacion_foto` → `catalogo`) para que el modelo observe y clasifique antes de redactar copy SEO.
  - **Auto-verificador de inconsistencias y validación visual controlada** con política explícita de riesgos y límites de modelos de imagen (protección de menores, fidelidad de estampados y color).

---

## 3. Cierre y Escalabilidad por Hardware (de ~5 minutos a ~2 segundos)

El pipeline quedó desacoplado por configuración (`OLLAMA_MODEL`, `OLLAMA_FALLBACK_MODEL`, `models_config/`) para que el sistema pueda **instalar y ejecutar un modelo distinto más acorde al hardware** donde se despliegue.

- **Limitación actual en equipo portátil (CPU i7-10510U / 8 GB RAM / GPU MX130 2 GB):** la inferencia multimodal local del VLM toma alrededor de **3 a 5 minutos por prenda** (mientras CV + FashionCLIP toman `< 1 s`).
- **Salto inmediato a producción:** ejecutando exactamente el mismo flujo sobre un equipo o servidor interno con **mayor capacidad gráfica (GPU dedicada ≥ 8–12 GB VRAM)**, el tiempo de estudio por prenda se reduce de **~5 minutos a ~2 segundos**, habilitando además modelos locales de mayor capacidad (como `qwen2.5vl:7b`) manteniendo **100% privacidad on-premise**.

Con la documentación consolidada, la limpieza de código y las **37 pruebas unitarias en verde**, el proyecto se da por completado el **31 de diciembre de 2026** con la subida del último commit.
