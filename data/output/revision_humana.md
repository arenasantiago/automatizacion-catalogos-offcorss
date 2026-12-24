# Reporte de Validación y Revisión Humana — Catálogo OFFCORSS

> **Generado:** `2026-12-24 12:42:21` · **Pipeline:** Visión CV (K-Means/HSV) + VLM Local (Ollama)

## Resumen Ejecutivo

| Métrica | Valor |
| :--- | :--- |
| Total prendas procesadas | **3** |
| Listas para catálogo (`OK`) | **1** (33.3%) |
| En cola de revisión humana (`REVISAR`) | **2** |
| Tiempo promedio de inferencia VLM | **436.84 s** |

---

## 🚨 Cola de Revisión Humana (`REVISAR`)

### `OFF-ESC02-CONJ-NINO` — conjunto-niñowebp.webp

- **Estado:** `REVISAR` (Severidad máxima: **ALTA**) · **Ref. ERP:** `41092891`
- **Color dominante CV:** Azul marino (`#272C46`)
- **Prenda detectada (VLM):** Pijama · **Línea sugerida:** `Superiores`
- **Resumen:** Se detectaron 2 inconsistencia(s) [severidad máxima: ALTA] en: linea, tipo_prenda. Requiere revisión humana antes de publicar.

| Campo | Metadata Base (ERP) | Detectado (CV / VLM) | Severidad | Motivo |
| :--- | :--- | :--- | :---: | :--- |
| `linea` | Sets y conjuntos | Superiores | **ALTA** | La línea registrada en ERP ('Sets y conjuntos') contradice la categoría visual detectada ('Superiores'). |
| `tipo_prenda` | Conjunto (camiseta manga larga y jogger) | Pijama | **ALTA** | El tipo de prenda en metadata ('Conjunto (camiseta manga larga y jogger)') no corresponde con la prenda identificada en la imagen ('Pijama'). |

**Acción recomendada:** Corregir la ficha en ERP/PIM o confirmar la imagen asociada antes de publicar en e-commerce.

### `OFF-ESC03-CONJ-NINA-ERR` — conjunto-niñas.webp

- **Estado:** `REVISAR` (Severidad máxima: **ALTA**) · **Ref. ERP:** `52170851`
- **Color dominante CV:** Negro (`#151114`)
- **Prenda detectada (VLM):** Jumpsuit · **Línea sugerida:** `Superiores`
- **Resumen:** Se detectaron 4 inconsistencia(s) [severidad máxima: ALTA] en: color, linea, tipo_prenda, tipo_manga. Requiere revisión humana antes de publicar.

| Campo | Metadata Base (ERP) | Detectado (CV / VLM) | Severidad | Motivo |
| :--- | :--- | :--- | :---: | :--- |
| `color` | Rosado pastel | CV: Negro (#151114) \| VLM: #151114 | **ALTA** | Discrepancia cromática: el color dominante detectado en la imagen (Negro / #151114) no coincide con 'Rosado pastel' en la metadata base. |
| `linea` | Vestidos | Superiores | **ALTA** | La línea registrada en ERP ('Vestidos') contradice la categoría visual detectada ('Superiores'). |
| `tipo_prenda` | Vestido manga larga | Jumpsuit | **ALTA** | El tipo de prenda en metadata ('Vestido manga larga') no corresponde con la prenda identificada en la imagen ('Jumpsuit'). |
| `tipo_manga` | manga larga | sin mangas | **MEDIA** | La metadata indica 'manga larga', pero la descripción visual identifica 'sin mangas'. |

**Acción recomendada:** Corregir la ficha en ERP/PIM o confirmar la imagen asociada antes de publicar en e-commerce.

---

## ✅ Prendas Validadas Listas para Catálogo (`OK`)

| SKU | Imagen | Nombre Comercial | Línea | Color CV | Estado | Tiempo (s) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `OFF-ESC01-BODY-POLO` | `imagen-camisa-polo.webp` | OFFCORSS | Superiores | Azul marino (`#0E1828`) | `OK` | 552.67 |
