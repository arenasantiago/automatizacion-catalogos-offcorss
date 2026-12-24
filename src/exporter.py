"""Módulo 5: Exportador de resultados de catálogo (JSON, CSV) y reporte de revisión humana (Markdown)."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.schemas import PipelineOutput, ProductInputMetadata

SEVERITY_RANK = {"ALTA": 3, "MEDIA": 2, "BAJA": 1}


def _max_severity(item: PipelineOutput) -> str:
    """Retorna la severidad más alta encontrada en las inconsistencias de un producto."""
    if not item.validacion.inconsistencias:
        return "NINGUNA"
    return max(
        (inc.severidad for inc in item.validacion.inconsistencias),
        key=lambda sev: SEVERITY_RANK.get(sev, 0),
    )


def export_json(outputs: Sequence[PipelineOutput], output_path: str | Path) -> Path:
    """Exporta la salida estructurada completa del pipeline a JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump() for item in outputs]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_csv(outputs: Sequence[PipelineOutput], output_path: str | Path) -> Path:
    """Exporta una tabla plana lista para Excel / ERP / PIM (UTF-8 con BOM)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sku",
        "image_file",
        "estado_validacion",
        "requiere_revision_humana",
        "severidad_maxima",
        "num_inconsistencias",
        "resumen_validacion",
        "nombre_comercial",
        "descripcion_corta",
        "atributos_destacados",
        "bullets",
        "tipo_prenda",
        "linea",
        "estilo",
        "ocasion_de_uso",
        "temporada",
        "color_dominante_vlm",
        "colores_secundarios",
        "sugerencia_combinacion",
        "color_cv_nombre",
        "color_cv_hex",
        "modelo_usado",
        "tiempo_inferencia_seg",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in outputs:
            writer.writerow(
                {
                    "sku": item.sku,
                    "image_file": item.image_file,
                    "estado_validacion": item.validacion.estado,
                    "requiere_revision_humana": item.validacion.requiere_revision_humana,
                    "severidad_maxima": _max_severity(item),
                    "num_inconsistencias": len(item.validacion.inconsistencias),
                    "resumen_validacion": item.validacion.resumen,
                    "nombre_comercial": item.catalogo.nombre_comercial,
                    "descripcion_corta": item.catalogo.descripcion_corta,
                    "atributos_destacados": " | ".join(item.catalogo.atributos_destacados),
                    "bullets": " | ".join(item.catalogo.bullets),
                    "tipo_prenda": item.metadata_enriquecida.tipo_prenda,
                    "linea": item.metadata_enriquecida.linea,
                    "estilo": item.metadata_enriquecida.estilo,
                    "ocasion_de_uso": item.metadata_enriquecida.ocasion_de_uso,
                    "temporada": item.metadata_enriquecida.temporada,
                    "color_dominante_vlm": item.metadata_enriquecida.color_dominante,
                    "colores_secundarios": " | ".join(item.metadata_enriquecida.colores_secundarios),
                    "sugerencia_combinacion": item.metadata_enriquecida.sugerencia_combinacion,
                    "color_cv_nombre": item.color_cv.nombre_aproximado,
                    "color_cv_hex": item.color_cv.hex,
                    "modelo_usado": item.modelo_usado,
                    "tiempo_inferencia_seg": item.tiempo_inferencia_seg,
                }
            )
    return path


def _escape_md(text: str) -> str:
    """Escapa pipes y saltos de línea para celdas de tabla Markdown."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def export_human_review_md(
    outputs: Sequence[PipelineOutput],
    output_path: str | Path,
    metadata_by_sku: Optional[Dict[str, ProductInputMetadata]] = None,
) -> Path:
    """Genera el reporte ejecutable en Markdown con la cola de revisión humana."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    total = len(outputs)
    to_review = [item for item in outputs if item.validacion.estado == "REVISAR"]
    approved = [item for item in outputs if item.validacion.estado == "OK"]
    avg_time = round(sum(item.tiempo_inferencia_seg for item in outputs) / total, 2) if total else 0.0
    approval_rate = round((len(approved) / total) * 100, 1) if total else 0.0
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = [
        "# Reporte de Validación y Revisión Humana — Catálogo OFFCORSS",
        "",
        f"> **Generado:** `{generated_at}` · **Pipeline:** Visión CV (K-Means/HSV) + VLM Local (Ollama)",
        "",
        "## Resumen Ejecutivo",
        "",
        "| Métrica | Valor |",
        "| :--- | :--- |",
        f"| Total prendas procesadas | **{total}** |",
        f"| Listas para catálogo (`OK`) | **{len(approved)}** ({approval_rate}%) |",
        f"| En cola de revisión humana (`REVISAR`) | **{len(to_review)}** |",
        f"| Tiempo promedio de inferencia VLM | **{avg_time} s** |",
        "",
        "---",
        "",
        "## 🚨 Cola de Revisión Humana (`REVISAR`)",
        "",
    ]

    if not to_review:
        lines.append("No se detectaron prendas que requieran revisión humana en este lote.")
        lines.append("")
    else:
        for item in to_review:
            meta = metadata_by_sku.get(item.sku) if metadata_by_sku else None
            ref_txt = f" · **Ref. ERP:** `{meta.referencia}`" if (meta and meta.referencia) else ""
            lines.extend(
                [
                    f"### `{item.sku}` — {item.image_file}",
                    "",
                    f"- **Estado:** `REVISAR` (Severidad máxima: **{_max_severity(item)}**){ref_txt}",
                    f"- **Color dominante CV:** {item.color_cv.nombre_aproximado} (`{item.color_cv.hex}`)",
                    f"- **Prenda detectada (VLM):** {item.metadata_enriquecida.tipo_prenda} · **Línea sugerida:** `{item.metadata_enriquecida.linea}`",
                    f"- **Resumen:** {item.validacion.resumen}",
                    "",
                    "| Campo | Metadata Base (ERP) | Detectado (CV / VLM) | Severidad | Motivo |",
                    "| :--- | :--- | :--- | :---: | :--- |",
                ]
            )
            for inc in item.validacion.inconsistencias:
                lines.append(
                    f"| `{_escape_md(inc.campo)}` | {_escape_md(inc.valor_metadata)} | "
                    f"{_escape_md(inc.valor_detectado)} | **{inc.severidad}** | {_escape_md(inc.motivo)} |"
                )
            lines.extend(
                [
                    "",
                    "**Acción recomendada:** Corregir la ficha en ERP/PIM o confirmar la imagen asociada antes de publicar en e-commerce.",
                    "",
                ]
            )

    lines.extend(
        [
            "---",
            "",
            "## ✅ Prendas Validadas Listas para Catálogo (`OK`)",
            "",
        ]
    )

    if not approved:
        lines.append("Ninguna prenda quedó en estado `OK` en este lote.")
        lines.append("")
    else:
        lines.extend(
            [
                "| SKU | Imagen | Nombre Comercial | Línea | Color CV | Estado | Tiempo (s) |",
                "| :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
            ]
        )
        for item in approved:
            lines.append(
                f"| `{_escape_md(item.sku)}` | `{_escape_md(item.image_file)}` | "
                f"{_escape_md(item.catalogo.nombre_comercial)} | {_escape_md(item.metadata_enriquecida.linea)} | "
                f"{_escape_md(item.color_cv.nombre_aproximado)} (`{item.color_cv.hex}`) | "
                f"`{item.validacion.estado}` | {item.tiempo_inferencia_seg} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_all(
    outputs: Sequence[PipelineOutput],
    output_dir: str | Path = "data/output",
    metadata_by_sku: Optional[Dict[str, ProductInputMetadata]] = None,
) -> Dict[str, Path]:
    """Genera los tres artefactos de salida del pipeline en `output_dir`."""
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    return {
        "json": export_json(outputs, base / "catalogo_output.json"),
        "csv": export_csv(outputs, base / "catalogo_output.csv"),
        "markdown": export_human_review_md(
            outputs,
            base / "revision_humana.md",
            metadata_by_sku=metadata_by_sku,
        ),
    }
