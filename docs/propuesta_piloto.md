# Propuesta de Piloto Interno — Catálogo Digital Offcorss

## 1. Objetivo del Piloto
Validar en un entorno controlado de **4 semanas** cuánto tiempo ahorra el equipo de catálogo digital al generar fichas y detectar errores de metadata con el pipeline multimodal local, manteniendo **control humano en el bucle (Human-in-the-Loop)**.

---

## 2. Arquitectura de Producción / Piloto Interno

Para pasar del script local a operación real dentro de Offcorss (sin salir de infraestructura propia / on-premise):

1. **Orquestación con n8n (self-hosted):**
   - **Trigger:** nueva carpeta de colección en Drive interno / SharePoint / NAS o webhook desde el PIM/ERP.
   - **Ejecución:** n8n invoca el servicio Python (`FastAPI` envolviendo los 5 módulos de `src/`) y un servidor interno de **Ollama** (en una máquina con GPU dedicada de 12–24 GB VRAM para bajar latencia a <3 s por prenda y escalar a modelos 7B/14B si se requiere).
   - **Ruteo automático:**
     - `OK` → pasa a borrador listo en el PIM / VTEX / Shopify.
     - `REVISAR` → crea tarea o notificación (Teams/Slack/correo) con la foto y el motivo exacto de la inconsistencia.
2. **Taxonomía y tono de marca:**
   - Cargar el diccionario oficial de categorías, colores comerciales y guía de tono de Offcorss como configuración externa (`config/taxonomia_offcorss.json`), sin tocar código.

---

## 3. Plan de Despliegue (4 Semanas)

| Semana | Hito | Entregable |
| :--- | :--- | :--- |
| **Semana 1** | Alineación y taxonomía | Catálogo de etiquetas oficiales + 30 prendas históricas con fichas aprobadas como benchmark. |
| **Semana 2** | Integración on-premise | Despliegue del servicio Python + Ollama + flujo n8n en servidor interno. |
| **Semana 3** | Piloto en sombra (shadow mode) | Procesar 100–200 prendas de una colección real en paralelo al proceso manual y medir calidad. |
| **Semana 4** | Evaluación y decisión Go/No-Go | Reporte de métricas, ajuste de prompts/reglas y plan de rollout al equipo completo. |

---

## 4. Métricas de Éxito (KPIs)
- **Tiempo promedio por ficha:** reducción objetivo ≥ **50%** (de redacción desde cero a revisión/aprobación).
- **Tasa de aceptación sin edición mayor:** ≥ **75%** de fichas aprobadas con retoques mínimos.
- **Precisión en detección de inconsistencias:** porcentaje de errores reales atrapados antes de publicación.
- **Costo marginal por prenda:** **$0** en tokens/APIs externas (solo cómputo interno).

---

## 5. Riesgos y Mitigación
- **Alucinación de materiales/composición** (ej. decir "100% algodón" solo viendo la foto): *Mitigación:* prohibir en el prompt inventar composición textil; ese campo se toma exclusivamente de la ficha técnica del ERP.
- **Variaciones de iluminación en fotos:** *Mitigación:* calibrar la extracción de color y mantener revisión humana cuando la confianza del color sea baja.
- **Privacidad de colecciones no lanzadas:** *Mitigación:* ejecución 100% on-premise garantiza que las fotos inéditas nunca salgan de la red de Offcorss.
