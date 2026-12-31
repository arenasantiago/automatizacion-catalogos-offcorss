"""Pruebas de integración rápida del CLI `run_pipeline.py` (CV + ingesta reales, VLM simulado)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_pipeline as cli
from src.schemas import CatalogCopy, EnrichedMetadata, PhotoAssessment, ProductInputMetadata
from src.vlm_inference import VLMInferenceResult


def _fake_vlm_response(
    image_base64: str,
    color_cv,
    metadata: ProductInputMetadata | None = None,
    calidad_cv=None,
    model: str = "qwen2.5vl:3b",
    ollama_url: str = "http://localhost:11434",
    **_kwargs,
) -> VLMInferenceResult:
    sku = metadata.sku if metadata else ""
    photo_eval = PhotoAssessment(
        tipo_toma="fondo plano / prenda sola",
        encuadre="prenda completa centrada",
        fondo_limpio=True,
        calidad_ecommerce="ALTA",
        observaciones=["Foto clara apta para e-commerce."],
    )
    if sku == "OFF-ESC01-BODY-POLO" or (metadata is None and color_cv.nombre_aproximado == "Azul marino"):
        return VLMInferenceResult(
            catalogo=CatalogCopy(
                nombre_comercial="Body Polo Tricolor Bebé Niño",
                descripcion_corta="Body manga corta tipo polo en azul marino, blanco y rojo.",
                atributos_destacados=["Body", "Cuello polo", "Manga corta"],
                bullets=["Diseño tricolor", "Manga corta", "Broches inferiores"],
                palabras_clave_seo=["body polo", "bebe niño", "body tricolor"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body tipo polo",
                linea="Body - one piece",
                es_conjunto=False,
                piezas_detectadas=["Body tipo polo manga corta"],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga corta",
                tipo_cuello="cuello polo",
                silueta_fit="regular",
                estampado_patron="bloques de color",
                detalles_visibles=["broches inferiores", "botones en pechera"],
                estilo="Casual clásico",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Blanco", "Rojo"],
                sugerencia_combinacion="Bermuda beige",
            ),
            evaluacion_foto=photo_eval,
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
                palabras_clave_seo=["conjunto bebe", "camiseta y jogger", "manga larga"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Conjunto camiseta manga larga y jogger",
                linea="Sets y conjuntos",
                es_conjunto=True,
                piezas_detectadas=["Camiseta manga larga", "Jogger"],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga larga",
                tipo_cuello="cuello redondo",
                silueta_fit="regular",
                estampado_patron="estampado gráfico",
                detalles_visibles=["cintura elástica", "puños en tobillo"],
                estilo="Casual cómodo",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                colores_secundarios=["Blanco hueso"],
                sugerencia_combinacion="Tenis blancos",
            ),
            evaluacion_foto=photo_eval,
            modelo_usado=model,
            tiempo_inferencia_seg=1.4,
        )
    return VLMInferenceResult(
        catalogo=CatalogCopy(
            nombre_comercial="Conjunto Negro Winter League Niña",
            descripcion_corta="Conjunto de dos piezas negro con top sin mangas y pantalón ancho.",
            atributos_destacados=["Sin mangas", "Dos piezas", "Estampado frontal"],
            bullets=["Top sin mangas", "Pantalón largo", "Color negro"],
            palabras_clave_seo=["conjunto niña", "conjunto negro", "top sin mangas"],
        ),
        metadata_enriquecida=EnrichedMetadata(
            tipo_prenda="Conjunto top sin mangas y pantalón",
            linea="Sets y conjuntos",
            es_conjunto=True,
            piezas_detectadas=["Top sin mangas", "Pantalón largo"],
            genero_sugerido="Niña",
            rango_edad_sugerido="8-14 años",
            tipo_manga="sin mangas",
            tipo_cuello="cuello redondo",
            silueta_fit="pierna ancha",
            estampado_patron="estampado tipográfico",
            detalles_visibles=["bolero en hombros", "cintura elástica"],
            estilo="Urbano",
            ocasion_de_uso="Casual",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=["Blanco"],
            sugerencia_combinacion="Tenis blancos",
        ),
        evaluacion_foto=photo_eval,
        modelo_usado=model,
        tiempo_inferencia_seg=1.1,
    )


class TestRunPipelineCLI(unittest.TestCase):
    def test_pipeline_completo_sobre_imagenes_reales_erp(self) -> None:
        sample_metadata = [
            {
                "sku": "OFF-ESC01-BODY-POLO",
                "referencia": "3111856",
                "image_file": "imagen-camisa-polo.webp",
                "nombre_base": "Body manga corta tipo polo tricolor",
                "tipo_prenda_base": "Body tipo polo",
                "es_conjunto": False,
                "tipo_manga_base": "manga corta",
                "color_base": "Blanco, rojo y azul oscuro",
                "genero_base": "Bebé niño",
                "rango_edad_base": "0-24 meses",
                "linea_base": "Body - one piece",
                "composicion_base": "100% Algodón",
                "temporada_base": "Cálido / Todo el año",
            },
            {
                "sku": "OFF-ESC02-CONJ-NINO",
                "referencia": "41092891",
                "image_file": "conjunto-niñowebp.webp",
                "nombre_base": "Conjunto camiseta manga larga estampada y jogger",
                "tipo_prenda_base": "Conjunto (camiseta manga larga y jogger)",
                "es_conjunto": True,
                "tipo_manga_base": "manga larga",
                "color_base": "Blanco hueso y azul oscuro",
                "genero_base": "Bebé niño",
                "rango_edad_base": "0-24 meses",
                "linea_base": "Sets y conjuntos",
                "composicion_base": "100% Algodón",
                "temporada_base": "Templado / Todo el año",
            },
            {
                "sku": "OFF-ESC03-CONJ-NINA-ERR",
                "referencia": "52170851",
                "image_file": "conjunto-niñas.webp",
                "nombre_base": "Vestido manga larga rosado básico",
                "tipo_prenda_base": "Vestido manga larga",
                "es_conjunto": False,
                "tipo_manga_base": "manga larga",
                "color_base": "Rosado pastel",
                "genero_base": "Niña",
                "rango_edad_base": "8-14 años",
                "linea_base": "Vestidos",
                "composicion_base": "95% Algodón, 5% Elastano",
                "temporada_base": "Verano",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            meta_file = out_dir / "metadata_test.json"
            meta_file.write_text(json.dumps(sample_metadata, ensure_ascii=False), encoding="utf-8")
            with (
                patch("run_pipeline.check_ollama_health", return_value=True),
                patch("run_pipeline.classify_garment_visual", return_value=None),
                patch("run_pipeline.run_vlm_inference", side_effect=_fake_vlm_response),
            ):
                exit_code = cli.main(
                    ["--metadata", str(meta_file), "--output-dir", str(out_dir)]
                )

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
            self.assertIsNotNone(by_sku["OFF-ESC01-BODY-POLO"]["calidad_cv"])
            self.assertTrue(len(by_sku["OFF-ESC01-BODY-POLO"]["color_cv"]["paleta"]) >= 1)

    def test_pipeline_modo_solo_foto_imagen_individual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with (
                patch("run_pipeline.check_ollama_health", return_value=True),
                patch("run_pipeline.classify_garment_visual", return_value=None),
                patch("run_pipeline.run_vlm_inference", side_effect=_fake_vlm_response),
            ):
                exit_code = cli.main(
                    [
                        "--image",
                        "data/input/imagen-camisa-polo.webp",
                        "--output-dir",
                        str(out_dir),
                    ]
                )

            self.assertEqual(exit_code, 0)
            data = json.loads((out_dir / "catalogo_output.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data), 1)
            item = data[0]
            self.assertEqual(item["modo_entrada"], "solo_foto")
            self.assertEqual(item["validacion"]["estado"], "SIN_METADATA")
            self.assertEqual(item["sku"], "FOTO-IMAGEN-CAMISA-POLO")
            self.assertIsNotNone(item["calidad_cv"])
            self.assertIsNotNone(item["evaluacion_foto"])
            self.assertTrue(len(item["color_cv"]["paleta"]) >= 1)
            self.assertEqual(len(item["submuestreos_zonas"]), 3)
            self.assertEqual(
                [z["zona"] for z in item["submuestreos_zonas"]],
                ["superior", "media", "inferior"],
            )

    def test_pipeline_modo_photo_only_carpeta(self) -> None:
        from src.ingestion import discover_images

        expected_count = len(discover_images(Path("data/input")))
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with (
                patch("run_pipeline.check_ollama_health", return_value=True),
                patch("run_pipeline.classify_garment_visual", return_value=None),
                patch("run_pipeline.run_vlm_inference", side_effect=_fake_vlm_response),
            ):
                exit_code = cli.main(["--photo-only", "--output-dir", str(out_dir)])

            self.assertEqual(exit_code, 0)
            data = json.loads((out_dir / "catalogo_output.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data), expected_count)
            for item in data:
                self.assertEqual(item["modo_entrada"], "solo_foto")
                self.assertEqual(item["validacion"]["estado"], "SIN_METADATA")

    def test_pipeline_falla_limpiamente_si_ollama_no_responde(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("run_pipeline.check_ollama_health", return_value=False):
                exit_code = cli.main(["--output-dir", tmp_dir])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
