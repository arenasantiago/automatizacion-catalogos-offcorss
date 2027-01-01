"""Almacenamiento local persistente para prendas e imágenes analizadas.

Guarda automáticamente cada fotografía analizada junto con su ficha enriquecida,
revisión automática, ediciones manuales y decisión de catálogo dentro de
`data/output/analyzed_history/`, actualizando también `catalogo_output.json` y
`catalogo_output.csv`.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.exporter import export_csv, export_json
from src.schemas import PipelineOutput

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE_DIR = PROJECT_ROOT / "data" / "output" / "analyzed_history"
INDEX_FILENAME = "index.json"
IMAGES_SUBDIR = "images"


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._-")
    return slug or "prenda"


def _read_raw_records(store_dir: Path) -> List[Dict[str, object]]:
    index_path = store_dir / INDEX_FILENAME
    if not index_path.is_file():
        return []
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception as exc:
        logger.warning("No se pudo leer historial %s: %s", index_path, exc)
        return []


def _write_raw_records(records: List[Dict[str, object]], store_dir: Path) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    index_path = store_dir / INDEX_FILENAME
    index_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Sincronizar también salidas consolidadas en la carpeta padre (ej. data/output/)
    outputs: List[PipelineOutput] = []
    for rec in records:
        try:
            outputs.append(PipelineOutput(**rec["output"]))  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("Registro inválido omitido al sincronizar outputs: %s", exc)
            continue
    parent_out = store_dir.parent
    export_json(outputs, parent_out / "catalogo_output.json")
    export_csv(outputs, parent_out / "catalogo_output.csv")


def save_analyzed_item(
    output: PipelineOutput,
    image_bytes: bytes,
    plot_path: Optional[Path] = None,
    decision: str = "pendiente",
    decision_note: str = "",
    status_tag: str = "",
    original_output: Optional[PipelineOutput] = None,
    store_dir: Path = DEFAULT_STORE_DIR,
) -> Dict[str, object]:
    """Guarda o actualiza una prenda analizada y su imagen en disco."""
    images_dir = store_dir / IMAGES_SUBDIR
    images_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(output.image_file).suffix.lower()
    if ext not in {".webp", ".jpg", ".jpeg", ".png"}:
        ext = ".webp"
    img_filename = f"{_safe_slug(output.sku)}{ext}"
    img_path = images_dir / img_filename
    img_path.write_bytes(image_bytes)

    now_iso = datetime.now().isoformat(timespec="seconds")
    orig_model = original_output or output
    record: Dict[str, object] = {
        "id": _safe_slug(output.sku),
        "sku": output.sku,
        "image_rel_path": f"{IMAGES_SUBDIR}/{img_filename}",
        "plot_path": str(plot_path) if plot_path else None,
        "decision": decision,
        "decision_note": decision_note,
        "status_tag": status_tag,
        "analyzed_at": now_iso,
        "output": output.model_dump(),
        "original_output": orig_model.model_dump(),
    }

    records = _read_raw_records(store_dir)
    updated = False
    for idx, existing in enumerate(records):
        if str(existing.get("sku", "")).lower() == output.sku.lower():
            # Preservar la marca de tiempo original si solo se actualiza decisión/edición
            if existing.get("analyzed_at"):
                record["analyzed_at"] = existing["analyzed_at"]
            records[idx] = record
            updated = True
            break
    if not updated:
        records.insert(0, record)

    _write_raw_records(records, store_dir)

    return {
        "id": record["id"],
        "output": output,
        "original_output": orig_model.model_copy(deep=True),
        "image_bytes": image_bytes,
        "saved_image_path": img_path,
        "plot_path": plot_path,
        "decision": decision,
        "decision_note": decision_note,
        "status_tag": status_tag,
        "analyzed_at": record["analyzed_at"],
        "last_diff": [],
    }


def load_analyzed_items(store_dir: Path = DEFAULT_STORE_DIR) -> List[Dict[str, object]]:
    """Carga todas las prendas e imágenes analizadas guardadas en disco."""
    records = _read_raw_records(store_dir)
    items: List[Dict[str, object]] = []
    for rec in records:
        try:
            output = PipelineOutput(**rec["output"])  # type: ignore[arg-type]
            raw_orig = rec.get("original_output")
            original_output = (
                PipelineOutput(**raw_orig)  # type: ignore[arg-type]
                if isinstance(raw_orig, dict)
                else output.model_copy(deep=True)
            )
            rel_img = str(rec.get("image_rel_path", ""))
            img_path = store_dir / rel_img
            if not img_path.is_file():
                continue
            image_bytes = img_path.read_bytes()
            raw_plot = rec.get("plot_path")
            plot_path = Path(str(raw_plot)) if raw_plot else None
            if plot_path is not None and not plot_path.is_file():
                plot_path = None
            items.append(
                {
                    "id": str(rec.get("id") or _safe_slug(output.sku)),
                    "output": output,
                    "original_output": original_output,
                    "image_bytes": image_bytes,
                    "saved_image_path": img_path,
                    "plot_path": plot_path,
                    "decision": str(rec.get("decision", "pendiente")),
                    "decision_note": str(rec.get("decision_note", "")),
                    "status_tag": str(rec.get("status_tag", "")),
                    "analyzed_at": str(rec.get("analyzed_at", "")),
                    "last_diff": [],
                }
            )
        except Exception as exc:
            logger.warning("No se pudo cargar registro del historial: %s", exc)
            continue
    return items


def delete_analyzed_item(sku: str, store_dir: Path = DEFAULT_STORE_DIR) -> bool:
    """Elimina una prenda analizada y su imagen guardada del historial local."""
    records = _read_raw_records(store_dir)
    remaining: List[Dict[str, object]] = []
    removed = False
    for rec in records:
        if str(rec.get("sku", "")).lower() == sku.lower():
            removed = True
            rel_img = str(rec.get("image_rel_path", ""))
            if rel_img:
                img_path = store_dir / rel_img
                if img_path.is_file():
                    img_path.unlink(missing_ok=True)
        else:
            remaining.append(rec)

    if removed:
        _write_raw_records(remaining, store_dir)
    return removed
