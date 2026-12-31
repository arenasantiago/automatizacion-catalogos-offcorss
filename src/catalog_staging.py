"""Módulo 9: Bandeja de staging y propuestas de alta al catálogo OFFCORSS (Piloto Interno).

Permite proponer prendas desde la Vista E-Commerce (`offcorss.com`) hacia un catálogo
staging local persistente (`catalogo_propuesto.json` + `catalogo_propuesto.csv` +
imágenes `800×1200` WebP en `ecommerce_cards/`), gestionar aprobación Human-in-the-Loop
(`PROPUESTO` -> `APROBADO` / `REQUIERE_AJUSTES`) y exportar el lote aprobado listo para VTEX.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from src.ecommerce_assets import FormattedAsset
from src.schemas import CatalogProposal, PipelineOutput, ProposalStatus

DEFAULT_STAGING_DIR = Path("data/output")
PROPOSALS_JSON_NAME = "catalogo_propuesto.json"
PROPOSALS_CSV_NAME = "catalogo_propuesto.csv"
CARDS_SUBDIR_NAME = "ecommerce_cards"


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _proposals_json_path(staging_dir: Path) -> Path:
    return staging_dir / PROPOSALS_JSON_NAME


def _proposals_csv_path(staging_dir: Path) -> Path:
    return staging_dir / PROPOSALS_CSV_NAME


def _cards_dir(staging_dir: Path) -> Path:
    return staging_dir / CARDS_SUBDIR_NAME


def load_proposals(staging_dir: Path = DEFAULT_STAGING_DIR) -> List[CatalogProposal]:
    """Carga todas las propuestas del catálogo staging local."""
    path = _proposals_json_path(staging_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [CatalogProposal(**item) for item in raw]
    except Exception:
        return []


def _save_proposals(proposals: Sequence[CatalogProposal], staging_dir: Path) -> Tuple[Path, Path]:
    """Persiste las propuestas en JSON y sincroniza el CSV listo para Excel / VTEX."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    json_path = _proposals_json_path(staging_dir)
    csv_path = _proposals_csv_path(staging_dir)

    json_path.write_text(
        json.dumps([p.model_dump() for p in proposals], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "sku",
        "estado_propuesta",
        "nombre_comercial",
        "eyebrow_coleccion",
        "linea",
        "genero_sugerido",
        "rango_edad_sugerido",
        "precio_regular_cop",
        "descuento_pct",
        "precio_final_cop",
        "tallas_sugeridas",
        "color_dominante",
        "color_cv_hex",
        "descripcion_corta",
        "bullets",
        "palabras_clave_seo",
        "card_image_file",
        "card_dimensions",
        "card_size_kb",
        "estado_validacion_erp",
        "nota_revisor",
        "creado_en",
        "actualizado_en",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in proposals:
            writer.writerow(
                {
                    "sku": p.sku,
                    "estado_propuesta": p.estado_propuesta,
                    "nombre_comercial": p.nombre_comercial,
                    "eyebrow_coleccion": p.eyebrow_coleccion,
                    "linea": p.linea,
                    "genero_sugerido": p.genero_sugerido,
                    "rango_edad_sugerido": p.rango_edad_sugerido,
                    "precio_regular_cop": p.precio_regular_cop,
                    "descuento_pct": p.descuento_pct,
                    "precio_final_cop": p.precio_final_cop,
                    "tallas_sugeridas": " | ".join(p.tallas_sugeridas),
                    "color_dominante": p.color_dominante,
                    "color_cv_hex": p.color_cv_hex,
                    "descripcion_corta": p.descripcion_corta,
                    "bullets": " | ".join(p.bullets),
                    "palabras_clave_seo": " | ".join(p.palabras_clave_seo),
                    "card_image_file": p.card_image_file,
                    "card_dimensions": p.card_dimensions,
                    "card_size_kb": p.card_size_kb,
                    "estado_validacion_erp": p.estado_validacion_erp,
                    "nota_revisor": p.nota_revisor,
                    "creado_en": p.creado_en,
                    "actualizado_en": p.actualizado_en,
                }
            )
    return json_path, csv_path


def propose_for_catalog(
    sku: str,
    nombre_comercial: str,
    eyebrow_coleccion: str,
    precio_regular_cop: int,
    descuento_pct: int,
    tallas_sugeridas: List[str],
    formatted_asset: FormattedAsset,
    pipeline_output: Optional[PipelineOutput] = None,
    nota_revisor: str = "",
    staging_dir: Path = DEFAULT_STAGING_DIR,
) -> CatalogProposal:
    """Guarda la card ajustada y registra/actualiza la propuesta de alta al catálogo."""
    cards_folder = _cards_dir(staging_dir)
    cards_folder.mkdir(parents=True, exist_ok=True)
    card_path = cards_folder / formatted_asset.filename
    card_path.write_bytes(formatted_asset.data)

    sale_price = (
        int(round(precio_regular_cop * (1.0 - descuento_pct / 100.0) / 10.0) * 10)
        if descuento_pct > 0
        else int(precio_regular_cop)
    )

    now = _now_iso()
    existing = load_proposals(staging_dir)
    previous = next((p for p in existing if p.sku == sku), None)

    enr = pipeline_output.metadata_enriquecida if pipeline_output is not None else None
    cat = pipeline_output.catalogo if pipeline_output is not None else None

    proposal = CatalogProposal(
        sku=sku,
        nombre_comercial=nombre_comercial.strip() or (cat.nombre_comercial if cat else sku),
        eyebrow_coleccion=eyebrow_coleccion.strip() or (enr.linea if enr else "MODA"),
        linea=enr.linea if enr else (eyebrow_coleccion.strip() or "Superiores"),
        genero_sugerido=enr.genero_sugerido if enr else "Unisex",
        rango_edad_sugerido=enr.rango_edad_sugerido if enr else "No determinable",
        precio_regular_cop=int(precio_regular_cop),
        descuento_pct=int(descuento_pct),
        precio_final_cop=sale_price,
        tallas_sugeridas=list(tallas_sugeridas),
        color_dominante=(
            enr.color_dominante
            if enr
            else (pipeline_output.color_cv.nombre_aproximado if pipeline_output else "")
        ),
        color_cv_hex=(
            pipeline_output.color_cv.hex if pipeline_output else formatted_asset.bg_hex
        ),
        descripcion_corta=cat.descripcion_corta if cat else "",
        bullets=list(cat.bullets) if cat else [],
        palabras_clave_seo=list(cat.palabras_clave_seo) if cat else [],
        card_image_file=f"{CARDS_SUBDIR_NAME}/{formatted_asset.filename}",
        card_dimensions=f"{formatted_asset.preset.width}x{formatted_asset.preset.height}",
        card_size_kb=formatted_asset.size_kb,
        estado_validacion_erp=(
            pipeline_output.validacion.estado if pipeline_output else "SIN_METADATA"
        ),
        estado_propuesta="PROPUESTO",
        nota_revisor=nota_revisor.strip(),
        creado_en=previous.creado_en if previous else now,
        actualizado_en=now,
    )

    updated_list = [p for p in existing if p.sku != sku]
    updated_list.insert(0, proposal)
    _save_proposals(updated_list, staging_dir=staging_dir)
    return proposal


def update_proposal_status(
    sku: str,
    estado: ProposalStatus,
    nota_revisor: Optional[str] = None,
    staging_dir: Path = DEFAULT_STAGING_DIR,
) -> CatalogProposal:
    """Actualiza el estado de aprobación (PROPUESTO / APROBADO / REQUIERE_AJUSTES) de un SKU."""
    proposals = load_proposals(staging_dir)
    updated_item: Optional[CatalogProposal] = None
    new_list: List[CatalogProposal] = []
    for item in proposals:
        if item.sku == sku:
            updated_item = item.model_copy(
                update={
                    "estado_propuesta": estado,
                    "nota_revisor": item.nota_revisor if nota_revisor is None else nota_revisor.strip(),
                    "actualizado_en": _now_iso(),
                }
            )
            new_list.append(updated_item)
        else:
            new_list.append(item)

    if updated_item is None:
        raise KeyError(f"No se encontró la propuesta para el SKU '{sku}'.")

    _save_proposals(new_list, staging_dir=staging_dir)
    return updated_item


def remove_proposal(sku: str, staging_dir: Path = DEFAULT_STAGING_DIR) -> bool:
    """Elimina una propuesta del catálogo staging."""
    proposals = load_proposals(staging_dir)
    filtered = [p for p in proposals if p.sku != sku]
    if len(filtered) == len(proposals):
        return False
    _save_proposals(filtered, staging_dir=staging_dir)
    return True


def export_proposals_zip(
    staging_dir: Path = DEFAULT_STAGING_DIR,
    only_approved: bool = False,
) -> Tuple[bytes, str]:
    """Empaqueta las propuestas (o solo las aprobadas) junto con sus cards ajustadas para VTEX."""
    all_proposals = load_proposals(staging_dir)
    selected = (
        [p for p in all_proposals if p.estado_propuesta == "APROBADO"]
        if only_approved
        else all_proposals
    )
    if not selected:
        raise ValueError(
            "No hay prendas aprobadas para exportar."
            if only_approved
            else "No hay prendas propuestas en el catálogo staging."
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "catalogo_vtex.json",
            json.dumps([p.model_dump() for p in selected], ensure_ascii=False, indent=2),
        )

        # Generar CSV filtrado solo con los ítems seleccionados
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            _, tmp_csv = _save_proposals(selected, Path(tmp_dir))
            zf.writestr("catalogo_vtex.csv", tmp_csv.read_bytes())

        for p in selected:
            img_path = staging_dir / p.card_image_file
            if img_path.is_file():
                zf.writestr(f"imagenes/{img_path.name}", img_path.read_bytes())

    filename = "catalogo_aprobado_vtex.zip" if only_approved else "catalogo_propuesto_piloto.zip"
    return buf.getvalue(), filename
