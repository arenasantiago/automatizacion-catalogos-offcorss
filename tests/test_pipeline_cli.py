"""Pruebas de integración rápida del CLI `run_pipeline.py` (CV + ingesta reales, VLM simulado)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_pipeline as cli
from src.schemas import CatalogCopy, EnrichedMetadata, ProductInputMetadata
from src.vlm_inference import VLMInferenceResult


def _fake_vlm_response(
    image_base64: str,
    color_cv,
    metadata: ProductInputMetadata | None = None,
    model: str = "qwen2.5vl:3b",
    ollama_url: str = "http://localhost:11434",
) -> VLMInferenceResult:
    sku = metadata.sku if metadata else ""
    if sku == "OFF-ESC01-BODY-POLO":
        return VLMInferenceResult(
            catalogo=CatalogCopy(
                nombre_comercial="Body Polo Tricolor Bebé Niño",
                descripcion_corta="Body manga corta tipo polo en azul marino, blanco y rojo.",
                atributos_destacados=["Body", "Cuello polo", "Manga corta"],
                bullets=["Diseño tricolor", "Manga corta", "100% Algodón"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body tipo polo",
                linea="Body - one piece",
                estilo="Casual clásico",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Blanco", "Rojo"],
                sugerencia_combinacion="Bermuda beige",
            ),
            modelo_usado=model,
            tiempo_inferencia_seg=1.2,
        )
    if sku == "OFF-ESC02-CONJ-NINO":
        return VLMInferenceResult(
            catalogo=CatalogCopy(
                nombre_comercial="Conjunto Estampado Manga Larga Bebé Niño",
                descripcion_corta="Conjunto de camiseta manga larga estampada y jogger azul marino.",
                atributos_destacados=["Conjunto 2 piezas", "Manga larga", "Jogger"],
                bullets=["Camiseta manga larga", "Jogger cómodo", "100% Algodón"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Conjunto camiseta manga larga y jogger",
                linea="Sets y conjuntos",
                estilo="Casual cómodo",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Blanco hueso"],
                sugerencia_combinacion="Tenis blancos",
            ),
            modelo_usado=model,
            tiempo_inferencia_seg=1.4,
        )
    return VLMInferenceResult(
        catalogo=CatalogCopy(
            nombre_comercial="Conjunto Negro Winter League Niña",
            descripcion_corta="Conjunto de dos piezas negro con top sin mangas y pantalón ancho.",
            atributos_destacados=["Sin mangas", "Dos piezas", "Estampado frontal"],
            bullets=["Top sin mangas", "Pantalón largo", "Color negro"],
        ),
        metadata_enriquecida=EnrichedMetadata(
            tipo_prenda="Conjunto top sin mangas y pantalón",
            linea="Sets y conjuntos",
            estilo="Urbano",
            ocasion_de_uso="Casual",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=["Blanco"],
            sugerencia_combinacion="Tenis blancos",
        ),
        modelo_usado=model,
        tiempo_inferencia_seg=1.1,
    )


class TestRunPipelineCLI(unittest.TestCase):
    def test_pipeline_completo_sobre_imagenes_reales(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with (
                patch("run_pipeline.check_ollama_health", return_value=True),
                patch("run_pipeline.run_vlm_inference", side_effect=_fake_vlm_response),
            ):
                exit_code = cli.main(["--output-dir", str(out_dir)])

            self.assertEqual(exit_code, 0)
            json_path = out_dir / "catalogo_output.json"
            csv_path = out_dir / "catalogo_output.csv"
            md_path = out_dir / "revision_humana.md"

            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())
            self.assertTrue(md_path.is_file())

            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 3)
            by_sku = {item["sku"]: item for item in data}
            self.assertEqual(by_sku["OFF-ESC01-BODY-POLO"]["validacion"]["estado"], "OK")
            self.assertEqual(by_sku["OFF-ESC02-CONJ-NINO"]["validacion"]["estado"], "OK")
            self.assertEqual(by_sku["OFF-ESC03-CONJ-NINA-ERR"]["validacion"]["estado"], "REVISAR")

    def test_pipeline_falla_limpiamente_si_ollama_no_responde(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("run_pipeline.check_ollama_health", return_value=False):
                exit_code = cli.main(["--output-dir", tmp_dir])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
