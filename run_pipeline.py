"""Ejecutable reproducible del pipeline multimodal local de catálogo OFFCORSS.

Orquesta los 5 módulos de punta a punta, tanto desde una o varias fotos puras
(sin necesidad de metadata ERP) como en modo auditoría con `metadata_input.json`:
    1. ingestion.py     -> Descubrimiento de imágenes, validación y normalización RGB
    2. vision_cv.py     -> Paleta cromática (K-Means + HSV) y calidad técnica de foto
    3. vlm_inference.py -> Inferencia multimodal local con Ollama (JSON Schema Pydantic)
    4. validator.py     -> Validación opcional ERP vs CV + VLM (o SIN_METADATA)
    5. exporter.py      -> Exportación a JSON, CSV enriquecido y reporte Markdown

Uso rápido:
    python run_pipeline.py --image data/input/imagen-camisa-polo.webp
    python run_pipeline.py --photo-only --input-dir data/input --plots
    python run_pipeline.py
    python run_pipeline.py --sku OFF-ESC03-CONJ-NINA-ERR
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.exporter import export_all
from src.hardware_selector import resolve_active_ollama_model
from src.ingestion import (
    build_photo_only_metadata,
    build_sku_from_filename,
    discover_images,
    ingest_image,
    load_metadata,
)
from src.review_models import (
    DEFAULT_INCONSISTENCY_MODEL,
    DEFAULT_VISUAL_AUDITOR_MODEL,
    combine_validation_with_ai_models,
    run_automatic_error_checker,
    run_inconsistency_detector,
    run_visual_metadata_audit,
)
from src.schemas import PipelineOutput, ProductInputMetadata
from src.validator import validate_product
from src.vision_cv import analyze_color_clusters, analyze_image_quality, plot_color_clusters
from src.visual_classifier import classify_garment_visual
from src.vlm_inference import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLM_IMAGE_MAX_SIZE,
    check_ollama_health,
    prepare_vlm_image_bundle,
    run_vlm_inference,
)


def process_image(
    image_path: str | Path,
    sku: Optional[str] = None,
    metadata: Optional[ProductInputMetadata] = None,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    save_plot: bool = False,
    output_dir: Optional[Path] = None,
    enable_ai_review: bool = False,
    auditor_model: str = DEFAULT_VISUAL_AUDITOR_MODEL,
    inconsistency_model: str = DEFAULT_INCONSISTENCY_MODEL,
    auto_verify_errors: bool = False,
    use_three_zone_subsamples: bool = True,
    use_visual_classifier: bool = True,
    fallback_model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    enable_confidence_fallback: bool = True,
) -> Tuple[PipelineOutput, Optional[Path]]:
    """Ejecuta el pipeline completo sobre una imagen, con o sin metadata ERP y auditoría multi-modelo."""
    img_path = Path(image_path)
    resolved_sku = (
        sku.strip()
        if sku and sku.strip()
        else (metadata.sku if metadata is not None else build_sku_from_filename(img_path))
    )
    has_erp = metadata is not None and metadata.has_erp_metadata()

    # 1. Ingesta para CV (máx. 768px, sin codificar Base64 redundante)
    ingested_cv = ingest_image(img_path, encode_base64=False)

    # 2. Visión determinista: paleta cromática completa (K-Means + HSV) + calidad de foto
    analysis = analyze_color_clusters(ingested_cv.image)
    color_cv = analysis.color_info
    calidad_cv = analyze_image_quality(
        img=ingested_cv.image,
        original_size=ingested_cv.original_size,
        analysis=analysis,
    )

    plot_path: Optional[Path] = None
    if save_plot and output_dir is not None:
        plot_path = plot_color_clusters(
            img=ingested_cv.image,
            analysis=analysis,
            title=f"{resolved_sku} — {img_path.name}",
            output_path=output_dir / f"clusters_{resolved_sku.lower()}.png",
        )

    # 2b. Clasificador visual zero-shot local en CPU (FashionCLIP en subproceso aislado para liberar 100% RAM antes de Ollama)
    visual_prior = (
        classify_garment_visual(ingested_cv.image, isolated=True)
        if use_visual_classifier
        else None
    )

    # 3. Preparación optimizada para VLM (recorte de fondo + 672px + CV de 3 zonas + señales FashionCLIP)
    resolved_fallback = fallback_model if fallback_model is not None else (DEFAULT_FALLBACK_MODEL or None)
    vlm_bundle = prepare_vlm_image_bundle(
        ingested_cv.image,
        max_size=DEFAULT_VLM_IMAGE_MAX_SIZE,
        include_three_zone_subsamples=bool(use_three_zone_subsamples and resolved_fallback),
        compute_zone_subsamples=use_three_zone_subsamples,
    )
    vlm_result = run_vlm_inference(
        image_base64=vlm_bundle.primary_base64,
        color_cv=color_cv,
        metadata=metadata if has_erp else None,
        calidad_cv=calidad_cv,
        visual_prior=visual_prior,
        model=model,
        ollama_url=ollama_url,
        subsample_collage_base64=vlm_bundle.subsample_collage_base64,
        zone_subsamples=vlm_bundle.zones_info if use_three_zone_subsamples else None,
        fallback_model=resolved_fallback,
        confidence_threshold=confidence_threshold,
        enable_confidence_fallback=enable_confidence_fallback,
    )

    # 4. Validación determinista + (opcional) doble modelo IA: Auditor Visual + Detector de Inconsistencias
    validation = validate_product(
        metadata=metadata if has_erp else None,
        color_cv=color_cv,
        enriched=vlm_result.metadata_enriquecida,
        catalog=vlm_result.catalogo,
    )
    if has_erp and enable_ai_review and metadata is not None:
        visual_audit = run_visual_metadata_audit(
            image_base64=vlm_bundle.primary_base64,
            metadata=metadata,
            color_cv=color_cv,
            model=auditor_model,
            ollama_url=ollama_url,
        )
        inconsistency_report = run_inconsistency_detector(
            metadata=metadata,
            color_cv=color_cv,
            enriched=vlm_result.metadata_enriquecida,
            catalog=vlm_result.catalogo,
            calidad_cv=calidad_cv,
            visual_audit=visual_audit,
            rule_validation=validation,
            model=inconsistency_model,
            ollama_url=ollama_url,
        )
        validation = combine_validation_with_ai_models(
            rule_validation=validation,
            visual_audit=visual_audit,
            inconsistency_report=inconsistency_report,
        )

    revision_automatica = None
    if auto_verify_errors:
        revision_automatica = run_automatic_error_checker(
            image_base64=vlm_bundle.primary_base64,
            color_cv=color_cv,
            catalogo=vlm_result.catalogo,
            enriched=vlm_result.metadata_enriquecida,
            model=model,
            ollama_url=ollama_url,
        )

    output = PipelineOutput(
        sku=resolved_sku,
        image_file=img_path.name,
        modo_entrada="foto_con_erp" if has_erp else "solo_foto",
        color_cv=color_cv,
        calidad_cv=calidad_cv,
        evaluacion_foto=vlm_result.evaluacion_foto,
        catalogo=vlm_result.catalogo,
        metadata_enriquecida=vlm_result.metadata_enriquecida,
        validacion=validation,
        revision_automatica=revision_automatica,
        submuestreos_zonas=vlm_bundle.zones_info,
        clasificacion_visual=visual_prior,
        confianza_extraccion=vlm_result.confianza_extraccion,
        modelo_usado=vlm_result.modelo_usado,
        tiempo_inferencia_seg=vlm_result.tiempo_inferencia_seg,
    )
    return output, plot_path


def _print_summary(
    outputs: Sequence[PipelineOutput],
    exported_paths: Dict[str, Path],
    plot_paths: Sequence[Path],
    total_elapsed_seg: float,
) -> None:
    """Imprime un resumen legible y accionable en consola."""
    total = len(outputs)
    ok_count = sum(1 for o in outputs if o.validacion.estado == "OK")
    review_count = sum(1 for o in outputs if o.validacion.estado == "REVISAR")
    photo_count = sum(1 for o in outputs if o.validacion.estado == "SIN_METADATA")
    avg_vlm = round(sum(o.tiempo_inferencia_seg for o in outputs) / total, 2) if total else 0.0

    print("\n" + "=" * 78, flush=True)
    print("RESUMEN DEL PIPELINE MULTIMODAL LOCAL — OFFCORSS", flush=True)
    print("=" * 78, flush=True)
    for item in outputs:
        estado = item.validacion.estado
        enr = item.metadata_enriquecida
        inc_count = len(item.validacion.inconsistencias)
        cal_txt = item.calidad_cv.nivel_calidad if item.calidad_cv else "-"
        print(
            f"  [{estado:^12}] {item.sku:<24} | "
            f"{enr.linea:<18} | {enr.genero_sugerido:<10} | "
            f"CV: {item.color_cv.nombre_aproximado} ({item.color_cv.hex}) | "
            f"Foto: {cal_txt} | Alertas: {inc_count} | {item.tiempo_inferencia_seg:.2f}s",
            flush=True,
        )
        for inc in item.validacion.inconsistencias:
            print(
                f"                 - ({inc.severidad}) {inc.campo}: "
                f"ERP={inc.valor_metadata!r} vs Detectado={inc.valor_detectado!r}",
                flush=True,
            )

    print("-" * 78, flush=True)
    print(
        f"Totales: {total} procesados | {photo_count} solo foto | {ok_count} OK | "
        f"{review_count} REVISAR | Tiempo total: {total_elapsed_seg:.2f}s (prom VLM: {avg_vlm:.2f}s)",
        flush=True,
    )
    print("\nArtefactos generados:", flush=True)
    for label, path in exported_paths.items():
        print(f"  - {label.upper():<8}: {path}", flush=True)
    for plot_path in plot_paths:
        print(f"  - PLOT    : {plot_path}", flush=True)
    print("=" * 78, flush=True)


def run_pipeline(
    input_dir: Path = Path("data/input"),
    metadata_path: Optional[Path] = None,
    output_dir: Path = Path("data/output"),
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    skus: Optional[Sequence[str]] = None,
    images: Optional[Sequence[Path]] = None,
    photo_only: bool = False,
    save_plots: bool = False,
    verify_ollama: bool = True,
    enable_ai_review: bool = False,
    auditor_model: str = DEFAULT_VISUAL_AUDITOR_MODEL,
    inconsistency_model: str = DEFAULT_INCONSISTENCY_MODEL,
    fallback_model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    use_three_zone_subsamples: bool = True,
    use_visual_classifier: bool = True,
) -> Tuple[List[PipelineOutput], Dict[str, Path]]:
    """Orquesta la ejecución completa del pipeline (solo foto o auditoría con metadata ERP)."""
    tasks: List[Tuple[Path, ProductInputMetadata]] = []
    mode_label = "SOLO FOTO"

    if images:
        resolved_images: List[Path] = []
        for entry in images:
            resolved_images.extend(discover_images(entry))
        for img_path in resolved_images:
            tasks.append((img_path, build_photo_only_metadata(img_path)))
    else:
        resolved_metadata = metadata_path or (input_dir / "metadata_input.json")
        use_erp = (not photo_only) and (
            metadata_path is not None or resolved_metadata.is_file()
        )
        if use_erp:
            mode_label = "AUDITORÍA ERP"
            productos = load_metadata(resolved_metadata)
            if skus:
                requested = set(skus)
                productos = [p for p in productos if p.sku in requested]
                if not productos:
                    raise ValueError(
                        f"No se encontraron los SKUs solicitados ({sorted(requested)}) "
                        f"en {resolved_metadata}."
                    )
            for prod in productos:
                tasks.append((input_dir / prod.image_file, prod))
        else:
            for img_path in discover_images(input_dir):
                tasks.append((img_path, build_photo_only_metadata(img_path)))

    if verify_ollama:
        models_to_check = [model]
        if enable_ai_review and mode_label == "AUDITORÍA ERP":
            for extra_m in (auditor_model, inconsistency_model):
                if extra_m not in models_to_check:
                    models_to_check.append(extra_m)
        for req_model in models_to_check:
            if not check_ollama_health(ollama_url=ollama_url, model=req_model):
                raise RuntimeError(
                    f"Ollama no responde en {ollama_url} o el modelo '{req_model}' no está instalado. "
                    f"Ejecuta `ollama serve` y `python setup_local_model.py` (o verifica con `ollama list`)."
                )

    metadata_by_sku = {
        meta.sku: meta for _, meta in tasks if meta.has_erp_metadata()
    }
    outputs: List[PipelineOutput] = []
    plot_paths: List[Path] = []
    pipeline_start = time.perf_counter()

    print(
        f"Iniciando pipeline local OFFCORSS [{mode_label}] | Imágenes: {len(tasks)} | "
        f"Modelo: {model} | Salida: {output_dir}",
        flush=True,
    )

    for idx, (img_path, meta) in enumerate(tasks, start=1):
        print(
            f"\n[{idx}/{len(tasks)}] Procesando {meta.sku} ({img_path.name})...",
            flush=True,
        )
        output, plot_path = process_image(
            image_path=img_path,
            sku=meta.sku,
            metadata=meta if meta.has_erp_metadata() else None,
            model=model,
            ollama_url=ollama_url,
            save_plot=save_plots,
            output_dir=output_dir,
            enable_ai_review=enable_ai_review,
            auditor_model=auditor_model,
            inconsistency_model=inconsistency_model,
            use_three_zone_subsamples=use_three_zone_subsamples,
            use_visual_classifier=use_visual_classifier,
            fallback_model=fallback_model,
            confidence_threshold=confidence_threshold,
        )
        outputs.append(output)
        if plot_path is not None:
            plot_paths.append(plot_path)
        print(
            f"  -> {output.validacion.estado} | {output.catalogo.nombre_comercial} | "
            f"CV: {output.color_cv.nombre_aproximado} ({output.color_cv.hex}) | "
            f"VLM: {output.tiempo_inferencia_seg:.2f}s",
            flush=True,
        )

    # 5. Exportación de catálogo (JSON, CSV enriquecido) y reporte Markdown
    exported_paths = export_all(
        outputs=outputs,
        output_dir=output_dir,
        metadata_by_sku=metadata_by_sku or None,
    )
    total_elapsed = round(time.perf_counter() - pipeline_start, 2)
    _print_summary(outputs, exported_paths, plot_paths, total_elapsed)
    return outputs, exported_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para `run_pipeline.py`."""
    parser = argparse.ArgumentParser(
        description="Pipeline multimodal local de catalogación OFFCORSS (foto directa o auditoría ERP)."
    )
    parser.add_argument(
        "--image",
        action="append",
        dest="images",
        type=Path,
        default=None,
        help="Imagen o carpeta puntual para extraer ficha sin metadata (puede repetirse).",
    )
    parser.add_argument(
        "--photo-only",
        action="store_true",
        help="Procesa todas las imágenes de --input-dir directamente sin leer metadata_input.json.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/input"),
        help="Directorio con las imágenes y opcionalmente metadata_input.json (default: data/input).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Ruta explícita a metadata_input.json (opcional; si no existe se corre en modo solo foto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output"),
        help="Directorio donde se guardarán JSON, CSV y reporte Markdown (default: data/output).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Modelo multimodal local en Ollama. Si se omite, lee `.offcorss_model.json` "
            f"(generado por `setup_local_model.py`) o usa `{DEFAULT_MODEL}`."
        ),
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"URL del servidor local de Ollama (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--sku",
        action="append",
        dest="skus",
        default=None,
        help="Filtra uno o más SKUs específicos en modo ERP (puede repetirse: --sku A --sku B).",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Genera también los gráficos de clústeres CV (clusters_<sku>.png) en output-dir.",
    )
    parser.add_argument(
        "--ai-review",
        action="store_true",
        help="Activa los dos modelos IA de revisión humana (Auditor Visual Imagen↔Metadata + Detector de Inconsistencias).",
    )
    parser.add_argument(
        "--auditor-model",
        type=str,
        default=DEFAULT_VISUAL_AUDITOR_MODEL,
        help=f"Modelo VLM local para auditar metadata ERP contra la imagen (default: {DEFAULT_VISUAL_AUDITOR_MODEL}).",
    )
    parser.add_argument(
        "--inconsistency-model",
        type=str,
        default=DEFAULT_INCONSISTENCY_MODEL,
        help=f"Modelo LLM local para detectar inconsistencias y triaje humano (default: {DEFAULT_INCONSISTENCY_MODEL}).",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL or None,
        help="Modelo VLM de respaldo opcional en Ollama (ej. qwen2.5vl:7b) cuando el índice de confianza cae bajo el umbral.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Umbral mínimo de confianza híbrida (0.0-1.0) antes de activar el fallback (default: {DEFAULT_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--no-subsamples",
        action="store_true",
        help="Desactiva el mosaico de 3 submuestreos de zona (superior/media/inferior).",
    )
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Desactiva el clasificador visual zero-shot local (FashionCLIP).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    resolved_model, cfg_fallback = resolve_active_ollama_model(
        fallback_default=DEFAULT_MODEL,
        ollama_url=args.ollama_url,
    )
    effective_model = args.model or resolved_model
    effective_fallback = args.fallback_model if args.fallback_model is not None else cfg_fallback
    try:
        run_pipeline(
            input_dir=args.input_dir,
            metadata_path=args.metadata,
            output_dir=args.output_dir,
            model=effective_model,
            ollama_url=args.ollama_url,
            skus=args.skus,
            images=args.images,
            photo_only=args.photo_only,
            save_plots=args.plots,
            enable_ai_review=args.ai_review,
            auditor_model=args.auditor_model,
            inconsistency_model=args.inconsistency_model,
            fallback_model=effective_fallback,
            confidence_threshold=args.confidence_threshold,
            use_three_zone_subsamples=not args.no_subsamples,
            use_visual_classifier=not args.no_clip,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
