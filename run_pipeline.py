"""Ejecutable reproducible del pipeline multimodal local de catálogo OFFCORSS.

Orquesta los 5 módulos de punta a punta:
    1. ingestion.py     -> Validación, normalización RGB y resize
    2. vision_cv.py     -> Color dominante determinista (K-Means + HSV)
    3. vlm_inference.py -> Inferencia multimodal local con Ollama (Pydantic)
    4. validator.py     -> Detección de inconsistencias (ERP vs CV + VLM)
    5. exporter.py      -> Exportación a JSON, CSV y reporte Markdown

Uso rápido:
    python run_pipeline.py
    python run_pipeline.py --plots
    python run_pipeline.py --sku OFF-ESC03-CONJ-NINA-ERR
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.exporter import export_all
from src.ingestion import ingest_image, load_metadata
from src.schemas import PipelineOutput, ProductInputMetadata
from src.validator import validate_product
from src.vision_cv import analyze_color_clusters, plot_color_clusters
from src.vlm_inference import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_VLM_IMAGE_MAX_SIZE,
    check_ollama_health,
    run_vlm_inference,
)


def process_single_product(
    producto: ProductInputMetadata,
    input_dir: Path,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    save_plot: bool = False,
    output_dir: Optional[Path] = None,
) -> Tuple[PipelineOutput, Optional[Path]]:
    """Ejecuta los módulos 1 a 4 sobre un único producto y opcionalmente guarda el gráfico CV."""
    image_path = input_dir / producto.image_file

    # 1. Ingesta para CV (máx. 768px)
    ingested_cv = ingest_image(image_path)

    # 2. Visión determinista (K-Means + HSV)
    analysis = analyze_color_clusters(ingested_cv.image)
    color_cv = analysis.color_info

    plot_path: Optional[Path] = None
    if save_plot and output_dir is not None:
        plot_path = plot_color_clusters(
            img=ingested_cv.image,
            analysis=analysis,
            title=f"{producto.sku} — {producto.image_file}",
            output_path=output_dir / f"clusters_{producto.sku.lower()}.png",
        )

    # 3. Ingesta compacta para VLM local + inferencia estructurada en Ollama
    ingested_vlm = ingest_image(image_path, max_size=DEFAULT_VLM_IMAGE_MAX_SIZE)
    vlm_result = run_vlm_inference(
        image_base64=ingested_vlm.base64_str,
        color_cv=color_cv,
        metadata=producto,
        model=model,
        ollama_url=ollama_url,
    )

    # 4. Validación de inconsistencias (ERP vs CV + VLM)
    validation = validate_product(
        metadata=producto,
        color_cv=color_cv,
        enriched=vlm_result.metadata_enriquecida,
        catalog=vlm_result.catalogo,
    )

    output = PipelineOutput(
        sku=producto.sku,
        image_file=producto.image_file,
        color_cv=color_cv,
        catalogo=vlm_result.catalogo,
        metadata_enriquecida=vlm_result.metadata_enriquecida,
        validacion=validation,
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
    review_count = total - ok_count
    avg_vlm = round(sum(o.tiempo_inferencia_seg for o in outputs) / total, 2) if total else 0.0

    print("\n" + "=" * 72, flush=True)
    print("RESUMEN DEL PIPELINE MULTIMODAL LOCAL — OFFCORSS", flush=True)
    print("=" * 72, flush=True)
    for item in outputs:
        estado = item.validacion.estado
        inc_count = len(item.validacion.inconsistencias)
        print(
            f"  [{estado:^7}] {item.sku:<24} | "
            f"Color CV: {item.color_cv.nombre_aproximado} ({item.color_cv.hex}) | "
            f"Línea: {item.metadata_enriquecida.linea:<18} | "
            f"Alertas: {inc_count} | {item.tiempo_inferencia_seg:.2f}s",
            flush=True,
        )
        for inc in item.validacion.inconsistencias:
            print(
                f"            - ({inc.severidad}) {inc.campo}: "
                f"ERP={inc.valor_metadata!r} vs Detectado={inc.valor_detectado!r}",
                flush=True,
            )

    print("-" * 72, flush=True)
    print(
        f"Totales: {total} procesados | {ok_count} OK | {review_count} REVISAR | "
        f"Tiempo total: {total_elapsed_seg:.2f}s (promedio VLM: {avg_vlm:.2f}s)",
        flush=True,
    )
    print("\nArtefactos generados:", flush=True)
    for label, path in exported_paths.items():
        print(f"  - {label.upper():<8}: {path}", flush=True)
    for plot_path in plot_paths:
        print(f"  - PLOT    : {plot_path}", flush=True)
    print("=" * 72, flush=True)


def run_pipeline(
    input_dir: Path = Path("data/input"),
    metadata_path: Optional[Path] = None,
    output_dir: Path = Path("data/output"),
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    skus: Optional[Sequence[str]] = None,
    save_plots: bool = False,
    verify_ollama: bool = True,
) -> Tuple[List[PipelineOutput], Dict[str, Path]]:
    """Orquesta la ejecución completa del pipeline sobre el dataset de entrada."""
    resolved_metadata = metadata_path or (input_dir / "metadata_input.json")

    if verify_ollama and not check_ollama_health(ollama_url=ollama_url, model=model):
        raise RuntimeError(
            f"Ollama no responde en {ollama_url} o el modelo '{model}' no está instalado. "
            f"Ejecuta `ollama serve` y verifica con `ollama list`."
        )

    productos = load_metadata(resolved_metadata)
    if skus:
        requested = set(skus)
        productos = [p for p in productos if p.sku in requested]
        if not productos:
            raise ValueError(
                f"No se encontraron los SKUs solicitados ({sorted(requested)}) "
                f"en {resolved_metadata}."
            )

    metadata_by_sku = {p.sku: p for p in productos}
    outputs: List[PipelineOutput] = []
    plot_paths: List[Path] = []
    pipeline_start = time.perf_counter()

    print(
        f"Iniciando pipeline local OFFCORSS | Productos: {len(productos)} | "
        f"Modelo: {model} | Salida: {output_dir}",
        flush=True,
    )

    for idx, producto in enumerate(productos, start=1):
        print(
            f"\n[{idx}/{len(productos)}] Procesando {producto.sku} ({producto.image_file})...",
            flush=True,
        )
        output, plot_path = process_single_product(
            producto=producto,
            input_dir=input_dir,
            model=model,
            ollama_url=ollama_url,
            save_plot=save_plots,
            output_dir=output_dir,
        )
        outputs.append(output)
        if plot_path is not None:
            plot_paths.append(plot_path)
        print(
            f"  -> {output.validacion.estado} | "
            f"CV: {output.color_cv.nombre_aproximado} ({output.color_cv.hex}) | "
            f"VLM: {output.tiempo_inferencia_seg:.2f}s",
            flush=True,
        )

    # 5. Exportación de catálogo (JSON, CSV) y reporte de revisión humana (Markdown)
    exported_paths = export_all(
        outputs=outputs,
        output_dir=output_dir,
        metadata_by_sku=metadata_by_sku,
    )
    total_elapsed = round(time.perf_counter() - pipeline_start, 2)
    _print_summary(outputs, exported_paths, plot_paths, total_elapsed)
    return outputs, exported_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para `run_pipeline.py`."""
    parser = argparse.ArgumentParser(
        description="Pipeline multimodal local de automatización de catálogos OFFCORSS."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/input"),
        help="Directorio con las imágenes y metadata_input.json (default: data/input).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Ruta explícita a metadata_input.json (por defecto <input-dir>/metadata_input.json).",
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
        default=DEFAULT_MODEL,
        help=f"Modelo multimodal local en Ollama (default: {DEFAULT_MODEL}).",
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
        help="Filtra uno o más SKUs específicos (puede repetirse: --sku A --sku B).",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Genera también los gráficos de clústeres CV (clusters_<sku>.png) en output-dir.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(
            input_dir=args.input_dir,
            metadata_path=args.metadata,
            output_dir=args.output_dir,
            model=args.model,
            ollama_url=args.ollama_url,
            skus=args.skus,
            save_plots=args.plots,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
