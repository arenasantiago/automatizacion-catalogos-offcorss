"""Módulo 5: Exportador de resultados de catálogo (JSON, CSV) y reporte Markdown."""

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


def _format_palette_csv(item: PipelineOutput) -> str:
    """Serializa la paleta cromática CV en una cadena legible para CSV."""
    if not item.color_cv.paleta:
        return f"{item.color_cv.nombre_aproximado} ({item.color_cv.hex}, {item.color_cv.porcentaje_dominante:.1f}%)"
    return " | ".join(
        f"{s.nombre_aproximado} ({s.hex}, {s.porcentaje:.1f}%)"
        for s in item.color_cv.paleta
    )


def export_json(outputs: Sequence[PipelineOutput], output_path: str | Path) -> Path:
    """Exporta la salida estructurada completa del pipeline a JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [item.model_dump() for item in outputs]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_csv(outputs: Sequence[PipelineOutput], output_path: str | Path) -> Path:
    """Exporta una tabla plana enriquecida lista para Excel / ERP / PIM (UTF-8 con BOM)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sku",
        "image_file",
        "modo_entrada",
        "estado_validacion",
        "requiere_revision_humana",
        "prioridad_revision",
        "severidad_maxima",
        "num_inconsistencias",
        "resumen_validacion",
        "auditoria_visual_coincide",
        "auditoria_visual_confianza",
        "contradicciones_sutiles_ia",
        "acciones_revision_humana",
        "modelo_auditor_visual",
        "modelo_detector_inconsistencias",
        "revision_automatica_nivel",
        "revision_automatica_resumen",
        "revision_automatica_errores",
        "nombre_comercial",
        "descripcion_corta",
        "atributos_destacados",
        "bullets",
        "palabras_clave_seo",
        "tipo_prenda",
        "linea",
        "es_conjunto",
        "piezas_detectadas",
        "genero_sugerido",
        "rango_edad_sugerido",
        "tipo_manga",
        "tipo_cuello",
        "silueta_fit",
        "estampado_patron",
        "detalles_visibles",
        "estilo",
        "ocasion_de_uso",
        "temporada",
        "color_dominante_vlm",
        "colores_secundarios",
        "sugerencia_combinacion",
        "color_cv_nombre",
        "color_cv_hex",
        "color_cv_pct",
        "paleta_cv",
        "calidad_foto_cv",
        "resolucion_foto",
        "fondo_uniforme_cv",
        "tipo_toma",
        "encuadre_foto",
        "calidad_foto_vlm",
        "observaciones_foto",
        "confianza_extraccion",
        "nivel_confianza_extraccion",
        "fallback_activado",
        "estrategia_extraccion",
        "submuestreos_zonas",
        "clip_prenda",
        "clip_confianza",
        "modelo_usado",
        "tiempo_inferencia_seg",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in outputs:
            enr = item.metadata_enriquecida
            cal_cv = item.calidad_cv
            ev_foto = item.evaluacion_foto
            photo_obs: List[str] = []
            if cal_cv is not None:
                photo_obs.extend(cal_cv.observaciones)
            if ev_foto is not None:
                photo_obs.extend(ev_foto.observaciones)

            aud_ia = item.validacion.auditoria_visual_ia
            inc_ia = item.validacion.analisis_inconsistencias_ia
            rev_auto = item.revision_automatica
            conf_ext = item.confianza_extraccion
            clip_vis = item.clasificacion_visual
            zonas_txt = " | ".join(
                f"{z.zona}:{z.color_dominante}({z.porcentaje_dominante:.0f}%)"
                for z in item.submuestreos_zonas
            )

            writer.writerow(
                {
                    "sku": item.sku,
                    "image_file": item.image_file,
                    "modo_entrada": item.modo_entrada,
                    "estado_validacion": item.validacion.estado,
                    "requiere_revision_humana": item.validacion.requiere_revision_humana,
                    "prioridad_revision": item.validacion.prioridad_revision,
                    "severidad_maxima": _max_severity(item),
                    "num_inconsistencias": len(item.validacion.inconsistencias),
                    "resumen_validacion": item.validacion.resumen,
                    "auditoria_visual_coincide": (
                        aud_ia.coincide_con_imagen if aud_ia is not None else ""
                    ),
                    "auditoria_visual_confianza": (
                        aud_ia.confianza if aud_ia is not None else ""
                    ),
                    "contradicciones_sutiles_ia": (
                        " | ".join(inc_ia.contradicciones_sutiles) if inc_ia is not None else ""
                    ),
                    "acciones_revision_humana": " | ".join(item.validacion.acciones_revision_humana),
                    "modelo_auditor_visual": aud_ia.modelo_usado if aud_ia is not None else "",
                    "modelo_detector_inconsistencias": (
                        inc_ia.modelo_usado if inc_ia is not None else ""
                    ),
                    "revision_automatica_nivel": rev_auto.nivel_alerta if rev_auto is not None else "",
                    "revision_automatica_resumen": rev_auto.resumen_alerta if rev_auto is not None else "",
                    "revision_automatica_errores": (
                        " | ".join(
                            f"{e.campo}: {e.valor_actual} -> {e.mejora_sugerida}"
                            for e in rev_auto.errores_detectados
                        )
                        if rev_auto is not None
                        else ""
                    ),
                    "nombre_comercial": item.catalogo.nombre_comercial,
                    "descripcion_corta": item.catalogo.descripcion_corta,
                    "atributos_destacados": " | ".join(item.catalogo.atributos_destacados),
                    "bullets": " | ".join(item.catalogo.bullets),
                    "palabras_clave_seo": " | ".join(item.catalogo.palabras_clave_seo),
                    "tipo_prenda": enr.tipo_prenda,
                    "linea": enr.linea,
                    "es_conjunto": enr.es_conjunto,
                    "piezas_detectadas": " | ".join(enr.piezas_detectadas),
                    "genero_sugerido": enr.genero_sugerido,
                    "rango_edad_sugerido": enr.rango_edad_sugerido,
                    "tipo_manga": enr.tipo_manga,
                    "tipo_cuello": enr.tipo_cuello,
                    "silueta_fit": enr.silueta_fit,
                    "estampado_patron": enr.estampado_patron,
                    "detalles_visibles": " | ".join(enr.detalles_visibles),
                    "estilo": enr.estilo,
                    "ocasion_de_uso": enr.ocasion_de_uso,
                    "temporada": enr.temporada,
                    "color_dominante_vlm": enr.color_dominante,
                    "colores_secundarios": " | ".join(enr.colores_secundarios),
                    "sugerencia_combinacion": enr.sugerencia_combinacion,
                    "color_cv_nombre": item.color_cv.nombre_aproximado,
                    "color_cv_hex": item.color_cv.hex,
                    "color_cv_pct": item.color_cv.porcentaje_dominante,
                    "paleta_cv": _format_palette_csv(item),
                    "calidad_foto_cv": cal_cv.nivel_calidad if cal_cv else "",
                    "resolucion_foto": cal_cv.resolucion if cal_cv else "",
                    "fondo_uniforme_cv": cal_cv.fondo_uniforme if cal_cv else "",
                    "tipo_toma": ev_foto.tipo_toma if ev_foto else "",
                    "encuadre_foto": ev_foto.encuadre if ev_foto else "",
                    "calidad_foto_vlm": ev_foto.calidad_ecommerce if ev_foto else "",
                    "observaciones_foto": " | ".join(photo_obs),
                    "confianza_extraccion": conf_ext.indice_confianza if conf_ext is not None else "",
                    "nivel_confianza_extraccion": conf_ext.nivel_confianza if conf_ext is not None else "",
                    "fallback_activado": conf_ext.fallback_activado if conf_ext is not None else "",
                    "estrategia_extraccion": conf_ext.estrategia_usada if conf_ext is not None else "",
                    "submuestreos_zonas": zonas_txt,
                    "clip_prenda": (
                        f"{clip_vis.tipo_prenda_top} ({clip_vis.linea_sugerida})"
                        if clip_vis is not None
                        else ""
                    ),
                    "clip_confianza": clip_vis.confianza_global if clip_vis is not None else "",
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
    """Genera el reporte ejecutable en Markdown (revisión humana + fichas desde foto)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    total = len(outputs)
    to_review = [item for item in outputs if item.validacion.estado == "REVISAR"]
    approved = [item for item in outputs if item.validacion.estado == "OK"]
    photo_only = [item for item in outputs if item.validacion.estado == "SIN_METADATA"]
    avg_time = round(sum(item.tiempo_inferencia_seg for item in outputs) / total, 2) if total else 0.0
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = [
        "# Reporte de Enriquecimiento y Validación — Catálogo OFFCORSS",
        "",
        f"> **Generado:** `{generated_at}` · **Pipeline:** Visión CV (Paleta K-Means + Calidad) + VLM Local (Ollama)",
        "",
        "## Resumen Ejecutivo",
        "",
        "| Métrica | Valor |",
        "| :--- | :--- |",
        f"| Total prendas procesadas | **{total}** |",
        f"| Extracción directa desde foto (`SIN_METADATA`) | **{len(photo_only)}** |",
        f"| Validadas contra ERP (`OK`) | **{len(approved)}** |",
        f"| En cola de revisión humana (`REVISAR`) | **{len(to_review)}** |",
        f"| Tiempo promedio de inferencia VLM | **{avg_time} s** |",
        "",
    ]

    if photo_only:
        lines.extend(
            [
                "---",
                "",
                "## 📸 Fichas Generadas Directamente desde Foto (`SIN_METADATA`)",
                "",
                "| SKU | Imagen | Título Comercial | Línea | Género / Edad | Paleta CV | Calidad Foto |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
            ]
        )
        for item in photo_only:
            enr = item.metadata_enriquecida
            cal_txt = item.calidad_cv.nivel_calidad if item.calidad_cv else (
                item.evaluacion_foto.calidad_ecommerce if item.evaluacion_foto else "—"
            )
            lines.append(
                f"| `{_escape_md(item.sku)}` | `{_escape_md(item.image_file)}` | "
                f"{_escape_md(item.catalogo.nombre_comercial)} | {_escape_md(enr.linea)} | "
                f"{_escape_md(enr.genero_sugerido)} ({_escape_md(enr.rango_edad_sugerido)}) | "
                f"{_escape_md(_format_palette_csv(item))} | `{cal_txt}` |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 🚨 Cola de Revisión Humana (`REVISAR`)",
            "",
        ]
    )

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
                    f"- **Estado:** `REVISAR` (Prioridad: **{item.validacion.prioridad_revision}** · Severidad máxima: **{_max_severity(item)}**){ref_txt}",
                    f"- **Paleta CV:** {_format_palette_csv(item)}",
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

            aud_ia = item.validacion.auditoria_visual_ia
            if aud_ia is not None and aud_ia.campos_verificados:
                lines.extend(
                    [
                        "",
                        f"**Auditoría Visual IA (`{aud_ia.modelo_usado}`, confianza {aud_ia.confianza:.0%}):** {aud_ia.resumen_visual}",
                        "",
                        "| Campo ERP | Valor ERP | Observado en Imagen | Estado | Explicación |",
                        "| :--- | :--- | :--- | :---: | :--- |",
                    ]
                )
                for chk in aud_ia.campos_verificados:
                    lines.append(
                        f"| `{_escape_md(chk.campo)}` | {_escape_md(chk.valor_metadata)} | "
                        f"{_escape_md(chk.observado_en_imagen)} | `{chk.estado}` | {_escape_md(chk.explicacion)} |"
                    )

            inc_ia = item.validacion.analisis_inconsistencias_ia
            if inc_ia is not None and inc_ia.contradicciones_sutiles:
                lines.append("")
                lines.append(f"**Contradicciones sutiles detectadas (`{inc_ia.modelo_usado}`):**")
                for sut in inc_ia.contradicciones_sutiles:
                    lines.append(f"- {sut}")

            if item.validacion.acciones_revision_humana:
                lines.append("")
                lines.append("**Acciones sugeridas para revisión humana:**")
                for acc in item.validacion.acciones_revision_humana:
                    lines.append(f"- {acc}")
                lines.append("")
            else:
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
            "## ✅ Prendas Validadas contra ERP (`OK`)",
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
