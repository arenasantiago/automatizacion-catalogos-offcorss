# Arquitectura y Decisiones Técnicas — Pipeline Multimodal Local (Offcorss)

## 1. Objetivo
Construir un pipeline multimodal **100% local** (sin APIs externas de pago ni servicios en la nube) que acelere la documentación, etiquetado y validación de prendas para el catálogo digital de **Offcorss** a partir de imágenes reales de producto.

---

## 2. Arquitectura del Pipeline (5 Módulos Desacoplados)

```mermaid
flowchart LR
    A["Entrada: Imagen prenda + metadata_input.json"] --> B["1. ingestion.py\nValidación y resize (máx 768px)"]
    B --> C["2. vision_cv.py\nColor dominante real (K-Means / HSV)"]
    C --> D["3. vlm_inference.py\nOllama local (qwen2.5vl:3b)\nJSON estricto (Pydantic)"]
    D --> E["4. validator.py\nDetección de inconsistencias\nImagen vs Metadata"]
    E --> F{"¿Consistente?"}
    F -- "OK" --> G["5. exporter.py\nCatálogo listo (JSON / CSV)"]
    F -- "REVISAR" --> H["Cola de Revisión Humana\n(Reporte de alertas)"]
```

### Responsabilidad de cada módulo (`src/`)
1. **`ingestion.py` (Ingesta y normalización):** valida formato y resolución de la imagen, normaliza a RGB y redimensiona a un máximo de `768px` para equilibrar detalle visual y latencia/RAM en inferencia local.
2. **`vision_cv.py` (Visión determinista):** extrae el color dominante real de la prenda (código HEX + nombre comercial aproximado en español) aplicando clustering **K-Means** sobre la región central y descartando píxeles de fondo blanco/gris claro.
3. **`vlm_inference.py` (Inferencia multimodal local):** invoca un modelo de visión-lenguaje (VLM) ejecutado localmente vía **Ollama** (`http://localhost:11434/api/chat`), usando salida estructurada validada con **Pydantic** (`src/schemas.py`).
4. **`validator.py` (Detección de inconsistencias):** contrasta la metadata original de entrada contra los atributos inferidos por CV + VLM (tipo de prenda, color, categoría/temporada). Clasifica cada ítem en `OK` o `REVISAR` con evidencia explícita para revisión humana.
5. **`exporter.py` (Exportación y visualización):** serializa resultados a `JSON`, `CSV` y reporte `Markdown` de revisión humana, y alimenta la interfaz local en **Streamlit** (`app.py`).

---

## 3. Funciones Cubiertas (3 de 4)
1. **Generación de texto de catálogo:** nombre comercial, descripción corta, atributos destacados y bullets listos para e-commerce.
2. **Etiquetado y enriquecimiento de metadata:** tipo de prenda, estilo, ocasión de uso, temporada, color dominante y sugerencias de combinación.
3. **Detección de inconsistencias:** cruce imagen vs. metadata para prevenir errores de publicación antes de salir a producción.

---

## 4. Decisiones Técnicas y Trade-offs

| Decisión | Elección | Por qué / Trade-off |
| :--- | :--- | :--- |
| **Motor del pipeline** | **Python modular** Menor consumo de RAM, control estricto de tipos (Pydantic), fácil de versionar en Git y reproducible en cualquier máquina con `pip install`. 
| **Inferencia local** | **Ollama + `qwen2.5vl:3b`** | Diseñado para correr en hardware restringido (CPU Intel i7 / 8 GB RAM / 2 GB VRAM) sin depender de GPU de servidor ni APIs cloud. Buen desempeño en español y soporte de JSON estructurado. |
| **Enfoque híbrido (CV + VLM)** | K-Means/HSV + VLM | Los VLMs compactos pueden equivocarse con tonos sutiles; extraer el color real de forma determinista reduce alucinaciones y da trazabilidad. |
| **Contratos de datos** | **Pydantic v2** (`src/schemas.py`) | Garantiza salidas válidas y consumibles por sistemas downstream (ERP/PIM/e-commerce), evitando texto libre impredecible. |
| **Interfaz de demo** | **Streamlit local** (`app.py`) | Permite al equipo de catálogo probar prendas visualmente sin depender de servicios externos. |

---

## 5. Escenarios de Prueba Planificados
1. **Escenario 1 — Prenda estándar (caso feliz):** prenda individual con metadata real correcta → ficha generada, enriquecida y marcada `OK`.
2. **Escenario 2 — Prenda compleja / conjunto:** conjunto o prenda con múltiples colores/detalles → demuestra adaptación a distintos tipos de prenda y combinaciones.
3. **Escenario 3 — Inconsistencia simulada (auditoría):** prenda real con error intencional en la metadata base (color o tipo de prenda) → el validador detecta la discrepancia y la envía a `REVISAR`.
