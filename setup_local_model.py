"""Asistente interactivo de instalación del modelo Ollama óptimo según el hardware del PC.

Uso:
    python setup_local_model.py              # Detecta hardware, recomienda y pregunta antes de instalar
    python setup_local_model.py --yes        # Instala automáticamente sin preguntar
    python setup_local_model.py --dry-run    # Solo muestra el diagnóstico y recomendación
"""

from __future__ import annotations

import argparse
import sys

from src.hardware_selector import (
    detect_hardware_profile,
    install_recommended_model,
    recommend_model_for_hardware,
)
from src.vlm_inference import DEFAULT_OLLAMA_URL, check_ollama_health


def _cli_progress(status: str, pct: float) -> None:
    if pct > 0:
        print(f"  [{pct * 100:5.1f}%] {status}", flush=True)
    elif status:
        print(f"  ... {status}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detecta CPU/RAM/GPU e instala el modelo multimodal Ollama ideal para este equipo."
    )
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--yes", "-y", action="store_true", help="Confirma instalación sin prompt interactivo.")
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra el diagnóstico sin instalar.")
    parser.add_argument(
        "--with-fallback",
        action="store_true",
        help="Descarga también el modelo de respaldo si el hardware lo soporta.",
    )
    args = parser.parse_args()

    profile = detect_hardware_profile()
    rec = recommend_model_for_hardware(profile)
    installed = check_ollama_health(ollama_url=args.ollama_url, model=rec.base_model)

    print("=" * 72)
    print("OFFCORSS — AUTO-SELECTOR DE MODELO MULTIMODAL POR HARDWARE")
    print("=" * 72)
    print(f"  SO / Arquitectura : {profile.os_name} ({profile.arch})")
    print(f"  CPU               : {profile.cpu_cores} hilos lógicos")
    print(f"  RAM total         : {profile.ram_gb:.1f} GB")
    print(f"  GPU / VRAM        : {profile.gpu_name} ({profile.vram_gb:.1f} GB)")
    print("-" * 72)
    print(f"  Perfil detectado  : {rec.tier}")
    print(f"  Modelo recomendado: {rec.base_model} (instalado: {'SÍ' if installed else 'NO'})")
    print(f"  Instancia derivada: {rec.derived_model} (num_ctx={rec.num_ctx})")
    print(f"  Modelo respaldo   : {rec.fallback_model or 'Ninguno (optimizado para no duplicar tiempo)'}")
    print(f"  Latencia estimada : {rec.estimated_latency}")
    print(f"  Motivo            : {rec.reason}")
    print("=" * 72)

    if args.dry_run:
        return 0

    if not args.yes:
        ans = input(
            f"\n¿Deseas instalar/configurar '{rec.base_model}' y actualizar '{rec.derived_model}' en Ollama? [S/n]: "
        ).strip().lower()
        if ans not in {"", "s", "si", "sí", "y", "yes"}:
            print("Instalación cancelada por el usuario.")
            return 0

    try:
        result = install_recommended_model(
            ollama_url=args.ollama_url,
            include_fallback=args.with_fallback,
            progress_callback=_cli_progress,
        )
        print(
            f"\nListo: modelo '{rec.base_model}' verificado y derivado '{rec.derived_model}' "
            f"actualizado ({result['config_path']})."
        )
        print("Ya puedes ejecutar: streamlit run app.py")
        return 0
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
