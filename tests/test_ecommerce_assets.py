"""Pruebas unitarias para el formateador de assets e-commerce OFFCORSS (VTEX)."""

from __future__ import annotations

import io
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from src.ecommerce_assets import (
    build_ecommerce_zip_bundle,
    estimate_sizes_for_age,
    evaluate_visual_model_risks,
    format_cop_price,
    format_image_for_offcorss,
    generate_controlled_visual_variations,
)
from src.schemas import (
    CatalogCopy,
    ColorInfo,
    EnrichedMetadata,
    PhotoAssessment,
    PipelineOutput,
    ValidationResult,
)


class TestEcommerceAssets(unittest.TestCase):
    def test_ajusta_imagen_cuadrada_a_card_offcorss_800x1200_webp(self) -> None:
        sample = Path("data/input/imagen-camisa-polo.webp")
        asset = format_image_for_offcorss(
            image_source=sample,
            sku="FOTO-POLO",
            preset_key="card_standard",
            fit_mode="contain",
            bg_mode="auto",
            output_format="WEBP",
        )
        self.assertEqual(asset.image.size, (800, 1200))
        self.assertTrue(asset.filename.endswith("_offcorss_800x1200.webp"))
        self.assertTrue(asset.data_uri.startswith("data:image/webp;base64,"))
        self.assertTrue(asset.meets_vtex_weight)
        self.assertLessEqual(asset.size_kb, 300.0)

        with Image.open(io.BytesIO(asset.data)) as decoded:
            self.assertEqual(decoded.size, (800, 1200))

    def test_modo_cover_y_preset_pdp_hd_y_cuadrado(self) -> None:
        sample = Path("data/input/conjunto-niñas.webp")
        hd = format_image_for_offcorss(
            image_source=sample,
            sku="CONJ-NINA",
            preset_key="pdp_hd",
            fit_mode="cover",
            focal_y=0.35,
            output_format="JPEG",
        )
        self.assertEqual(hd.image.size, (1600, 2400))
        self.assertTrue(hd.filename.endswith("_offcorss_1600x2400.jpg"))

        sq = format_image_for_offcorss(
            image_source=sample,
            sku="CONJ-NINA",
            preset_key="square_catalog",
            fit_mode="contain",
            bg_mode="offcorss_gray",
            output_format="PNG",
        )
        self.assertEqual(sq.image.size, (1200, 1200))
        self.assertEqual(sq.bg_hex, "#F1F1F3")

    def test_paquete_zip_incluye_imagenes_y_fichas(self) -> None:
        sample = Path("data/input/imagen-camisa-polo.webp")
        dummy_out = PipelineOutput(
            sku="FOTO-POLO",
            image_file="imagen-camisa-polo.webp",
            modo_entrada="solo_foto",
            color_cv=ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40]),
            catalogo=CatalogCopy(
                nombre_comercial="Body Polo Tricolor Bebé Niño",
                descripcion_corta="Body tipo polo en bloques de color.",
                atributos_destacados=["Cuello polo", "Manga corta"],
                bullets=["Diseño tricolor", "Broches inferiores"],
                palabras_clave_seo=["body polo", "bebe niño"],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Body tipo polo",
                linea="Body - one piece",
                estilo="Casual",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="Azul marino",
                sugerencia_combinacion="Bermuda beige",
            ),
            validacion=ValidationResult(
                estado="SIN_METADATA",
                requiere_revision_humana=False,
                resumen="Extracción directa desde foto.",
            ),
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=1.0,
        )

        zip_bytes, zip_name = build_ecommerce_zip_bundle(
            image_source=sample,
            sku="FOTO-POLO",
            pipeline_output=dummy_out,
        )
        self.assertEqual(zip_name, "foto-polo_pack_offcorss.zip")

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
        self.assertIn("imagenes/foto-polo_offcorss_800x1200.webp", names)
        self.assertIn("imagenes/foto-polo_offcorss_800x1200.jpg", names)
        self.assertIn("imagenes/foto-polo_offcorss_1600x2400.webp", names)
        self.assertIn("ficha/foto-polo_catalogo.json", names)
        self.assertIn("ficha/foto-polo_catalogo.csv", names)

    def test_helpers_precio_y_tallas(self) -> None:
        self.assertEqual(format_cop_price(79990), "$ 79.990")
        self.assertEqual(format_cop_price(129900), "$ 129.900")
        self.assertIn("12M", estimate_sizes_for_age("0-24 meses"))
        self.assertIn("10", estimate_sizes_for_age("8-14 años"))
        self.assertIn("4T", estimate_sizes_for_age("2-7 años"))

    def test_genera_tres_variaciones_controladas_deterministas(self) -> None:
        sample = Path("data/input/imagen-camisa-polo.webp")
        variations = generate_controlled_visual_variations(
            image_source=sample,
            sku="FOTO-POLO",
            dominant_rgb=(14, 24, 40),
        )
        self.assertEqual(len(variations), 3)
        bgs = [asset.bg_hex for _, _, asset in variations]
        self.assertEqual(bgs[0], "#F1F1F3")
        self.assertEqual(bgs[1], "#FFFFFF")
        self.assertNotEqual(bgs[2], "#FFFFFF")
        for _, _, asset in variations:
            self.assertTrue(asset.meets_vtex_weight)

    def test_evaluacion_riesgos_politica_creativa_por_tipo_de_prenda(self) -> None:
        def _make_out(tipo_toma: str, estampado: str, color: str) -> PipelineOutput:
            return PipelineOutput(
                sku="TEST-RISK",
                image_file="test.webp",
                modo_entrada="solo_foto",
                color_cv=ColorInfo(hex="#6E482D", nombre_aproximado=color, rgb=[110, 72, 45]),
                evaluacion_foto=PhotoAssessment(tipo_toma=tipo_toma),  # type: ignore[arg-type]
                catalogo=CatalogCopy(
                    nombre_comercial="Prenda de prueba infantil",
                    descripcion_corta="Prenda infantil para prueba de riesgos.",
                    atributos_destacados=["A", "B", "C"],
                    bullets=["A", "B", "C"],
                    palabras_clave_seo=["prenda", "infantil", "offcorss", "moda"],
                ),
                metadata_enriquecida=EnrichedMetadata(
                    tipo_prenda="Pantalón",
                    linea="Jeans y pantalones",
                    estampado_patron=estampado,
                    estilo="Casual",
                    ocasion_de_uso="Diario",
                    temporada="Todo el año",
                    color_dominante=color,
                    sugerencia_combinacion="Camiseta básica",
                ),
                validacion=ValidationResult(
                    estado="SIN_METADATA",
                    requiere_revision_humana=False,
                    resumen="Solo foto",
                ),
                modelo_usado="qwen2.5vl:3b",
                tiempo_inferencia_seg=1.0,
            )

        # 1. Foto con menor -> bloquea IA generativa
        r_minor = evaluate_visual_model_risks(_make_out("con modelo", "liso", "Café"))
        self.assertEqual(r_minor.politica_creativa, "BLOQUEADO_IA_GENERATIVA")
        self.assertTrue(any("menores" in item.categoria.lower() for item in r_minor.riesgos_detectados))

        # 2. Prenda estampada en fondo plano -> solo edición determinista
        r_print = evaluate_visual_model_risks(_make_out("fondo plano / prenda sola", "estampado tipográfico", "Café"))
        self.assertEqual(r_print.politica_creativa, "SOLO_EDICION_DETERMINISTA")

        # 3. Prenda lisa en fondo plano de tono medio -> variación de fondo controlada
        r_plain = evaluate_visual_model_risks(_make_out("fondo plano / prenda sola", "liso", "Café"))
        self.assertEqual(r_plain.politica_creativa, "VARIACION_FONDO_CONTROLADA")
        self.assertTrue(len(r_plain.limites_modelo_vision) >= 3)


if __name__ == "__main__":
    unittest.main()
