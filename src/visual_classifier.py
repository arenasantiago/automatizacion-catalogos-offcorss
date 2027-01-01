"""Módulo 2b: Clasificador visual zero-shot 100% local en CPU (FashionCLIP).

Evalúa la imagen de prenda en <1s en CPU y entrega probabilidades matemáticas reales sobre:
- Tipo de prenda y línea de catálogo OFFCORSS (1 pieza vs conjunto)
- Tipo de manga (sin mangas, manga corta, manga larga, no aplica)
- Modalidad fotográfica (con modelo vs fondo plano / prenda sola)
- Rango de edad aproximado (bebé 0-24m vs infantil 2-7a vs junior 8-14a)

Si `torch`/`transformers` no están instalados o el modelo no está disponible offline,
degrada limpiamente devolviendo `None` sin interrumpir el pipeline.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.schemas import (
    LineaCatalogo,
    RangoEdadCatalogo,
    TipoManga,
    TipoTomaFoto,
    VisualClassifierPrior,
)

DEFAULT_CLIP_MODEL = os.getenv("OFFCORSS_CLIP_MODEL", "patrickjohncyh/fashion-clip")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_BOTTOM_ONLY_LINES = {
    "Jeans y pantalones",
    "Faldas y shorts",
    "Bermudas y pantalonetas",
    "Pantalón de sudadera",
    "Leggins y pantalón de sudadera",
    "Zapatos",
    "Accesorios",
}

# Especificación de candidatos por eje con ensamble multi-prompt (inglés, nativo de FashionCLIP)
# Cada entrada de prenda: (tipo_prenda_es, linea_catalogo, es_conjunto, prompts)
_GARMENT_SPECS: List[Tuple[str, LineaCatalogo, bool, Tuple[str, ...]]] = [
    (
        "Body tipo polo",
        "Body - one piece",
        False,
        (
            "a baby polo bodysuit onesie with collar and bottom snaps",
            "a short-sleeve polo baby romper one-piece garment",
            "an infant collared polo bodysuit flat lay",
        ),
    ),
    (
        "Body manga larga",
        "Body - one piece",
        False,
        (
            "a long-sleeve baby bodysuit onesie one-piece with leg openings",
            "a patterned long-sleeve infant bodysuit without pants",
            "a long-sleeve leotard bodysuit garment alone",
        ),
    ),
    (
        "Body",
        "Body - one piece",
        False,
        (
            "a baby bodysuit onesie one-piece garment with snap crotch",
            "an infant one-piece bodysuit alone",
        ),
    ),
    (
        "Conjunto de dos piezas",
        "Sets y conjuntos",
        True,
        (
            "a two-piece kids outfit set showing both a top and matching pants",
            "a matching shirt and pants two-piece clothing set",
            "a sleeveless top and wide-leg pants two-piece kids outfit",
            "a long-sleeve t-shirt paired with jogger pants two-piece set",
        ),
    ),
    (
        "Vestido",
        "Vestidos",
        False,
        (
            "a girl's dress one-piece garment with skirt",
            "a kids casual dress alone or worn by a girl",
        ),
    ),
    (
        "Enterizo",
        "Overalls",
        False,
        (
            "a one-piece jumpsuit or denim overalls with connected top and pants",
            "a kids one-piece dungarees or romper overalls",
        ),
    ),
    (
        "Camiseta",
        "Camisetas",
        False,
        (
            "a single standalone kids t-shirt only with no pants",
            "one casual t-shirt top alone",
        ),
    ),
    (
        "Camisa",
        "Camisas",
        False,
        (
            "a single standalone button-down collared shirt only",
            "one woven kids dress shirt with no pants",
        ),
    ),
    (
        "Buzo o chaqueta",
        "Buzos y chaquetas",
        False,
        (
            "a standalone kids sweatshirt hoodie or zip jacket only",
            "one pullover sweater or jacket with no pants",
        ),
    ),
    (
        "Pantalón o jean",
        "Jeans y pantalones",
        False,
        (
            "a standalone pair of kids jeans or trousers only with no shirt",
            "one pair of sweatpants or joggers alone",
        ),
    ),
    (
        "Falda o short",
        "Faldas y shorts",
        False,
        (
            "a standalone kids skirt or pair of shorts only with no top",
            "one denim short or casual skirt alone",
        ),
    ),
]

_SET_BINARY_SPECS: List[Tuple[bool, Tuple[str, ...]]] = [
    (
        False,
        (
            "a single one-piece clothing garment alone, such as one bodysuit, one dress, one shirt, or one pair of pants",
            "only one garment item in the photograph",
        ),
    ),
    (
        True,
        (
            "a two-piece clothing outfit combining a separate top and separate pants, joggers, shorts, or skirt",
            "two distinct garments shown together as a matching set",
        ),
    ),
]

_SLEEVE_SPECS: List[Tuple[TipoManga, Tuple[str, ...]]] = [
    (
        "sin mangas",
        (
            "a sleeveless top or sleeveless outfit with bare arms and no sleeves",
            "tank top or sleeveless garment showing shoulders and arms",
        ),
    ),
    (
        "manga corta",
        (
            "a short-sleeve shirt, polo, or bodysuit with short sleeves above the elbow",
            "clothing with short sleeves",
        ),
    ),
    (
        "manga larga",
        (
            "a long-sleeve bodysuit, t-shirt, or sweatshirt with full-length sleeves to the wrist",
            "clothing with long sleeves",
        ),
    ),
    (
        "no aplica",
        (
            "standalone pants, jeans, shorts, or skirt with no upper garment",
            "bottom-only clothing item",
        ),
    ),
]

_SHOT_SPECS: List[Tuple[TipoTomaFoto, Tuple[str, ...]]] = [
    (
        "con modelo",
        (
            "a real child, girl, or boy human model wearing the clothes and looking at the camera",
            "fashion catalog photo with a person wearing the outfit",
        ),
    ),
    (
        "fondo plano / prenda sola",
        (
            "flat lay product photography of clothing laid flat on a plain studio background with no human person",
            "isolated garment product photo without any model or person",
        ),
    ),
]

_AGE_SPECS: List[Tuple[RangoEdadCatalogo, Tuple[str, ...]]] = [
    (
        "0-24 meses",
        (
            "baby infant clothing for 0 to 24 months old, such as a baby bodysuit onesie or toddler set",
            "tiny infant baby garment",
        ),
    ),
    (
        "2-7 años",
        (
            "young child clothing for a 2 to 7 years old kid",
            "preschool or early childhood kids clothing",
        ),
    ),
    (
        "8-14 años",
        (
            "older kid or preteen youth fashion for an 8 to 14 years old girl or boy",
            "junior teen streetwear outfit",
        ),
    ),
]


@dataclass
class _CachedCLIPRuntime:
    """Modelo FashionCLIP + embeddings de texto precalculados para inferencia <0.5s en CPU."""

    model_id: str
    model: object
    processor: object
    torch_mod: object
    garment_text_embeds: object
    set_text_embeds: object
    sleeve_text_embeds: object
    shot_text_embeds: object
    age_text_embeds: object


_RUNTIME_CACHE: Dict[str, Optional[_CachedCLIPRuntime]] = {}


def _encode_prompt_groups(
    model: object,
    processor: object,
    torch_mod: object,
    groups: Sequence[Tuple[str, ...]],
) -> object:
    """Precalcula el centroide L2-normalizado por cada clase a partir de sus prompts."""
    centroids = []
    with torch_mod.no_grad():
        for prompts in groups:
            inputs = processor(text=list(prompts), return_tensors="pt", padding=True, truncation=True)
            feats = model.get_text_features(**inputs)
            if not isinstance(feats, torch_mod.Tensor):
                feats = getattr(feats, "pooler_output", feats[0])
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0, keepdim=True)
            mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
            centroids.append(mean_feat)
    return torch_mod.cat(centroids, dim=0)


def _get_clip_runtime(model_id: str = DEFAULT_CLIP_MODEL) -> Optional[_CachedCLIPRuntime]:
    """Carga y cachea FashionCLIP en CPU (una sola vez por proceso)."""
    if model_id in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[model_id]

    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except Exception:
        _RUNTIME_CACHE[model_id] = None
        return None

    try:
        try:
            processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
            model = CLIPModel.from_pretrained(model_id, local_files_only=True)
        except Exception:
            processor = CLIPProcessor.from_pretrained(model_id)
            model = CLIPModel.from_pretrained(model_id)
        model.eval()
        runtime = _CachedCLIPRuntime(
            model_id=model_id,
            model=model,
            processor=processor,
            torch_mod=torch,
            garment_text_embeds=_encode_prompt_groups(
                model, processor, torch, [spec[3] for spec in _GARMENT_SPECS]
            ),
            set_text_embeds=_encode_prompt_groups(
                model, processor, torch, [spec[1] for spec in _SET_BINARY_SPECS]
            ),
            sleeve_text_embeds=_encode_prompt_groups(
                model, processor, torch, [spec[1] for spec in _SLEEVE_SPECS]
            ),
            shot_text_embeds=_encode_prompt_groups(
                model, processor, torch, [spec[1] for spec in _SHOT_SPECS]
            ),
            age_text_embeds=_encode_prompt_groups(
                model, processor, torch, [spec[1] for spec in _AGE_SPECS]
            ),
        )
        _RUNTIME_CACHE[model_id] = runtime
        return runtime
    except Exception:
        _RUNTIME_CACHE[model_id] = None
        return None


def _score_axis(
    image_embed: object,
    text_embeds: object,
    logit_scale: object,
    torch_mod: object,
) -> List[float]:
    """Calcula distribución de probabilidades softmax entre la imagen y las clases de un eje."""
    logits = (image_embed @ text_embeds.T) * logit_scale
    probs = torch_mod.softmax(logits, dim=-1).squeeze(0)
    return [float(p) for p in probs.tolist()]


def classify_garment_visual(
    img: Image.Image,
    model_id: str = DEFAULT_CLIP_MODEL,
    isolated: bool = False,
    timeout: int = 90,
) -> Optional[VisualClassifierPrior]:
    """Clasifica la prenda localmente en CPU con FashionCLIP devolviendo probabilidades reales.

    Si `isolated=True`, ejecuta la clasificación en un subproceso corto para que Windows
    reclame el 100% de la RAM de PyTorch + FashionCLIP (~900 MB) antes de invocar a Ollama.
    """
    if isolated:
        return _classify_in_subprocess(img=img, model_id=model_id, timeout=timeout)

    runtime = _get_clip_runtime(model_id=model_id)
    if runtime is None:
        return None

    torch_mod = runtime.torch_mod
    start_time = time.perf_counter()
    rgb_img = img.convert("RGB")

    with torch_mod.no_grad():
        inputs = runtime.processor(images=rgb_img, return_tensors="pt")
        img_feats = runtime.model.get_image_features(**inputs)
        if not isinstance(img_feats, torch_mod.Tensor):
            img_feats = getattr(img_feats, "pooler_output", img_feats[0])
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        logit_scale = runtime.model.logit_scale.exp().clamp(max=100.0)

        garment_probs = _score_axis(img_feats, runtime.garment_text_embeds, logit_scale, torch_mod)
        set_probs = _score_axis(img_feats, runtime.set_text_embeds, logit_scale, torch_mod)
        sleeve_probs = _score_axis(img_feats, runtime.sleeve_text_embeds, logit_scale, torch_mod)
        shot_probs = _score_axis(img_feats, runtime.shot_text_embeds, logit_scale, torch_mod)
        age_probs = _score_axis(img_feats, runtime.age_text_embeds, logit_scale, torch_mod)

    # Top-3 de prenda
    ranked_garments = sorted(
        enumerate(garment_probs), key=lambda pair: pair[1], reverse=True
    )
    best_g_idx, best_g_prob = ranked_garments[0]
    tipo_prenda, linea_sug, g_is_set, _ = _GARMENT_SPECS[best_g_idx]

    top_candidatos = [
        {
            "tipo_prenda": _GARMENT_SPECS[i][0],
            "linea": _GARMENT_SPECS[i][1],
            "probabilidad": round(p, 3),
        }
        for i, p in ranked_garments[:3]
    ]

    # Eje binario conjunto vs pieza única (respaldado por el tipo de prenda ganador)
    best_set_idx = 0 if set_probs[0] >= set_probs[1] else 1
    es_conjunto_bin = _SET_BINARY_SPECS[best_set_idx][0]
    conf_conjunto = set_probs[best_set_idx]
    # Si ambos ejes coinciden, reforzamos coherencia; si discrepan, prevalece el más seguro
    if g_is_set != es_conjunto_bin:
        if best_g_prob >= conf_conjunto:
            es_conjunto = g_is_set
        else:
            es_conjunto = es_conjunto_bin
            if es_conjunto:
                tipo_prenda = "Conjunto de dos piezas"
                linea_sug = "Sets y conjuntos"
    else:
        es_conjunto = g_is_set

    # Si la prenda tiene parte superior (incluidos conjuntos), excluir 'no aplica' al elegir manga
    if linea_sug in _BOTTOM_ONLY_LINES:
        tipo_manga = "no aplica"
        conf_manga = max(sleeve_probs[3], best_g_prob)
    else:
        upper_probs = sleeve_probs[:3]
        upper_sum = sum(upper_probs) or 1.0
        upper_norm = [p / upper_sum for p in upper_probs]
        best_sleeve_idx = max(range(3), key=lambda i: upper_norm[i])
        tipo_manga = _SLEEVE_SPECS[best_sleeve_idx][0]
        conf_manga = upper_norm[best_sleeve_idx]
        if tipo_prenda == "Body manga larga" and best_g_prob >= 0.55 and tipo_manga != "manga larga":
            tipo_manga = "manga larga"

    best_shot_idx = max(range(len(shot_probs)), key=lambda i: shot_probs[i])
    tipo_toma = _SHOT_SPECS[best_shot_idx][0]
    conf_toma = shot_probs[best_shot_idx]

    best_age_idx = max(range(len(age_probs)), key=lambda i: age_probs[i])
    rango_edad = _AGE_SPECS[best_age_idx][0]
    conf_edad = age_probs[best_age_idx]
    if linea_sug == "Body - one piece" and (tipo_prenda == "Body tipo polo" or conf_edad < 0.55):
        rango_edad = "0-24 meses"
        conf_edad = max(conf_edad, best_g_prob)

    confianza_global = round(
        0.35 * best_g_prob
        + 0.25 * conf_conjunto
        + 0.20 * conf_manga
        + 0.20 * conf_toma,
        3,
    )
    elapsed = round(time.perf_counter() - start_time, 3)

    return VisualClassifierPrior(
        modelo_clasificador=model_id,
        tipo_prenda_top=tipo_prenda,
        linea_sugerida=linea_sug,
        confianza_prenda=round(best_g_prob, 3),
        es_conjunto=es_conjunto,
        confianza_conjunto=round(conf_conjunto, 3),
        tipo_manga=tipo_manga,
        confianza_manga=round(conf_manga, 3),
        tipo_toma=tipo_toma,
        confianza_toma=round(conf_toma, 3),
        rango_edad_sugerido=rango_edad,
        confianza_edad=round(conf_edad, 3),
        confianza_global=confianza_global,
        top_candidatos=top_candidatos,
        tiempo_clasificacion_seg=elapsed,
    )


def _classify_in_subprocess(
    img: Image.Image,
    model_id: str = DEFAULT_CLIP_MODEL,
    timeout: int = 90,
) -> Optional[VisualClassifierPrior]:
    """Ejecuta FashionCLIP en un proceso hijo efímero y libera 100% de la RAM al terminar."""
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "garment.jpg"
            img.convert("RGB").save(tmp_path, format="JPEG", quality=92)
            project_root = str(Path(__file__).resolve().parent.parent)
            proc = subprocess.run(
                [sys.executable, "-m", "src.visual_classifier", str(tmp_path), "--model", model_id],
                cwd=project_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                import logging

                logging.getLogger(__name__).warning(
                    "FashionCLIP subproceso finalizó sin salida (rc=%s): %s",
                    proc.returncode,
                    (proc.stderr or "").strip()[:200],
                )
                return None
            # Leer la última línea JSON válida emitida por el subproceso
            for line in reversed(proc.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    return VisualClassifierPrior.model_validate_json(line)
            return None
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("FashionCLIP no disponible en subproceso: %s", exc)
        return None
    finally:
        gc.collect()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clasificador visual FashionCLIP en subproceso aislado")
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--model", type=str, default=DEFAULT_CLIP_MODEL)
    args = parser.parse_args()

    with Image.open(args.image_path) as raw_img:
        raw_img.load()
        result = classify_garment_visual(raw_img, model_id=args.model, isolated=False)
    if result is not None:
        print(json.dumps(result.model_dump(), ensure_ascii=False))

