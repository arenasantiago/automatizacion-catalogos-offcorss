"""Pruebas unitarias deterministas para validator.py, exporter.py y saneamiento VLM (sin Ollama)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.exporter import export_all
from src.schemas import (
    CatalogCopy,
    ColorInfo,
    ColorSwatch,
    EnrichedMetadata,
    ImageQualityCV,
    PhotoAssessment,
    PipelineOutput,
    ProductInputMetadata,
)
from src.validator import validate_product
from src.vlm_inference import VLMCombinedOutput, _sanitize_vlm_output


def _make_catalog(
    nombre: str,
    desc: str,
    bullets: list[str],
    seo: list[str] | None = None,
) -> CatalogCopy:
    return CatalogCopy(
        nombre_comercial=nombre,
        descripcion_corta=desc,
        atributos_destacados=["Diseño infantil", "Fácil de combinar"],
        bullets=bullets,
        palabras_clave_seo=seo or ["moda infantil", "offcorss"],
    )


class TestValidatorAndExporter(unittest.TestCase):
    def test_modo_solo_foto_sin_metadata(self) -> None:
        color_cv = ColorInfo(
            hex="#0E1828",
            nombre_aproximado="Azul marino",
            rgb=[14, 24, 40],
            porcentaje_dominante=64.0,
            paleta=[
                ColorSwatch(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40], porcentaje=64.0),
                ColorSwatch(hex="#EBE6DA", nombre_aproximado="Blanco hueso", rgb=[235, 230, 218], porcentaje=36.0),
            ],
        )
        enriched = EnrichedMetadata(
            tipo_prenda="Body tipo polo manga corta",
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
            sugerencia_combinacion="Ideal con bermuda beige.",
        )

        # Tanto None como ProductInputMetadata solo con SKU/imagen deben devolver SIN_METADATA
        res_none = validate_product(None, color_cv=color_cv, enriched=enriched)
        self.assertEqual(res_none.estado, "SIN_METADATA")
        self.assertFalse(res_none.requiere_revision_humana)
        self.assertEqual(res_none.inconsistencias, [])

        minimal_meta = ProductInputMetadata(sku="FOTO-POLO", image_file="imagen-camisa-polo.webp")
        self.assertFalse(minimal_meta.has_erp_metadata())
        res_min = validate_product(minimal_meta, color_cv=color_cv, enriched=enriched)
        self.assertEqual(res_min.estado, "SIN_METADATA")

    def test_escenario_1_ok_sin_falsos_positivos(self) -> None:
        meta = ProductInputMetadata(
            sku="OFF-ESC01-BODY-POLO",
            referencia="3111856",
            image_file="imagen-camisa-polo.webp",
            nombre_base="Body manga corta tipo polo tricolor",
            tipo_prenda_base="Body tipo polo",
            es_conjunto=False,
            tipo_manga_base="manga corta",
            color_base="Blanco, rojo y azul oscuro",
            genero_base="Bebé niño",
            rango_edad_base="0-24 meses",
            linea_base="Body - one piece",
            composicion_base="100% Algodón",
            temporada_base="Cálido / Todo el año",
        )
        color_cv = ColorInfo(hex="#0E1828", nombre_aproximado="Azul marino", rgb=[14, 24, 40])
        enriched = EnrichedMetadata(
            tipo_prenda="Body tipo polo manga corta",
            linea="Body - one piece",
            es_conjunto=False,
            piezas_detectadas=["Body tipo polo manga corta"],
            genero_sugerido="Bebé niño",
            rango_edad_sugerido="0-24 meses",
            tipo_manga="manga corta",
            tipo_cuello="cuello polo",
            estilo="Casual clásico",
            ocasion_de_uso="Diario",
            temporada="Todo el año",
            color_dominante="Azul marino",
            colores_secundarios=["Blanco", "Rojo"],
            sugerencia_combinacion="Ideal con jean o bermuda beige.",
        )
        catalog = _make_catalog(
            "Body Polo Tricolor Bebé Niño",
            "Body manga corta tipo polo en bloques blanco, rojo y azul marino.",
            ["Cuello polo clásico", "Manga corta fresca", "Broches inferiores prácticos"],
        )

        result = validate_product(meta, color_cv=color_cv, enriched=enriched, catalog=catalog)
        self.assertEqual(result.estado, "OK")
        self.assertFalse(result.requiere_revision_humana)
        self.assertEqual(result.inconsistencias, [])

    def test_escenario_2_conjunto_ok(self) -> None:
        meta = ProductInputMetadata(
            sku="OFF-ESC02-CONJ-NINO",
            referencia="41092891",
            image_file="conjunto-niñowebp.webp",
            nombre_base="Conjunto camiseta manga larga estampada y jogger",
            tipo_prenda_base="Conjunto (camiseta manga larga y jogger)",
            es_conjunto=True,
            tipo_manga_base="manga larga",
            color_base="Blanco hueso y azul oscuro",
            genero_base="Bebé niño",
            rango_edad_base="0-24 meses",
            linea_base="Sets y conjuntos",
            composicion_base="100% Algodón",
            temporada_base="Templado / Todo el año",
        )
        color_cv = ColorInfo(hex="#272C46", nombre_aproximado="Azul marino", rgb=[39, 44, 70])
        enriched = EnrichedMetadata(
            tipo_prenda="Conjunto camiseta manga larga y jogger",
            linea="Sets y conjuntos",
            es_conjunto=True,
            piezas_detectadas=["Camiseta manga larga estampada", "Pantalón jogger"],
            genero_sugerido="Bebé niño",
            rango_edad_sugerido="0-24 meses",
            tipo_manga="manga larga",
            estilo="Casual cómodo",
            ocasion_de_uso="Diario",
            temporada="Todo el año",
            color_dominante="Azul marino",
            colores_secundarios=["Blanco hueso"],
            sugerencia_combinacion="Ideal con tenis blancos.",
        )
        catalog = _make_catalog(
            "Conjunto Estampado Manga Larga Bebé Niño",
            "Conjunto de camiseta manga larga y jogger azul marino cómodo.",
            ["Camiseta manga larga", "Jogger con cintura elástica", "100% algodón"],
        )

        result = validate_product(meta, color_cv=color_cv, enriched=enriched, catalog=catalog)
        self.assertEqual(result.estado, "OK")
        self.assertFalse(result.requiere_revision_humana)
        self.assertEqual(result.inconsistencias, [])

    def test_escenario_3_dispara_revisar_con_multiples_alertas(self) -> None:
        meta = ProductInputMetadata(
            sku="OFF-ESC03-CONJ-NINA-ERR",
            referencia="52170851",
            image_file="conjunto-niñas.webp",
            nombre_base="Vestido manga larga rosado básico",
            tipo_prenda_base="Vestido manga larga",
            es_conjunto=False,
            tipo_manga_base="manga larga",
            color_base="Rosado pastel",
            genero_base="Niña",
            rango_edad_base="8-14 años",
            linea_base="Vestidos",
            composicion_base="95% Algodón, 5% Elastano",
            temporada_base="Verano",
        )
        color_cv = ColorInfo(hex="#151114", nombre_aproximado="Negro", rgb=[21, 17, 20])
        enriched = EnrichedMetadata(
            tipo_prenda="Conjunto top sin mangas y pantalón largo",
            linea="Sets y conjuntos",
            es_conjunto=True,
            piezas_detectadas=["Top sin mangas", "Pantalón largo ancho"],
            genero_sugerido="Niña",
            rango_edad_sugerido="8-14 años",
            tipo_manga="sin mangas",
            estilo="Urbano deportivo",
            ocasion_de_uso="Salidas casuales",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=["Blanco"],
            sugerencia_combinacion="Combina con tenis blancos.",
        )
        catalog = _make_catalog(
            "Conjunto Negro Winter League Niña",
            "Conjunto de dos piezas en color negro con top sin mangas estampado y pantalón ancho.",
            [
                "Top sin mangas con bolero",
                "Pantalón largo de tiro cómodo",
                "Estampado frontal en contraste",
            ],
        )

        result = validate_product(meta, color_cv=color_cv, enriched=enriched, catalog=catalog)
        self.assertEqual(result.estado, "REVISAR")
        self.assertTrue(result.requiere_revision_humana)
        campos = {inc.campo for inc in result.inconsistencias}
        self.assertTrue({"color", "linea", "es_conjunto", "tipo_prenda", "tipo_manga"}.issubset(campos))
        self.assertEqual(result.inconsistencias[0].severidad, "ALTA")

    def test_vlm_sanitizer_corrige_titulo_generico_y_colores_hex(self) -> None:
        color_cv = ColorInfo(
            hex="#272C46",
            nombre_aproximado="Azul marino",
            rgb=[39, 44, 70],
            porcentaje_dominante=68.0,
            paleta=[
                ColorSwatch(hex="#272C46", nombre_aproximado="Azul marino", rgb=[39, 44, 70], porcentaje=68.0),
                ColorSwatch(hex="#EBE6DA", nombre_aproximado="Blanco hueso", rgb=[235, 230, 218], porcentaje=32.0),
            ],
        )
        raw = VLMCombinedOutput(
            catalogo=CatalogCopy(
                nombre_comercial="OFFCORSS",
                descripcion_corta="Conjunto infantil cómodo.",
                atributos_destacados=["Conjunto", "Conjunto"],
                bullets=["Dos piezas"],
                palabras_clave_seo=[],
            ),
            metadata_enriquecida=EnrichedMetadata(
                tipo_prenda="Conjunto camiseta y jogger",
                linea="Sets y conjuntos",
                es_conjunto=False,
                piezas_detectadas=[],
                genero_sugerido="Bebé niño",
                rango_edad_sugerido="0-24 meses",
                tipo_manga="manga larga",
                estilo="Casual",
                ocasion_de_uso="Diario",
                temporada="Todo el año",
                color_dominante="#272C46",
                colores_secundarios=["#FFFFFF", "#272C46"],
                sugerencia_combinacion="Tenis blancos",
            ),
            evaluacion_foto=PhotoAssessment(tipo_toma="fondo plano / prenda sola", encuadre="completo"),
        )
        sanitized = _sanitize_vlm_output(raw, color_cv=color_cv)
        self.assertNotEqual(sanitized.catalogo.nombre_comercial.upper(), "OFFCORSS")
        self.assertIn("Conjunto", sanitized.catalogo.nombre_comercial)
        self.assertEqual(sanitized.metadata_enriquecida.color_dominante, "Azul marino")
        self.assertIn("Blanco", sanitized.metadata_enriquecida.colores_secundarios)
        self.assertNotIn("Azul marino", sanitized.metadata_enriquecida.colores_secundarios)
        self.assertTrue(sanitized.metadata_enriquecida.es_conjunto)
        self.assertTrue(len(sanitized.catalogo.palabras_clave_seo) >= 3)

    def test_exporter_genera_tres_artefactos_enriquecidos(self) -> None:
        color_cv = ColorInfo(
            hex="#151114",
            nombre_aproximado="Negro",
            rgb=[21, 17, 20],
            porcentaje_dominante=82.5,
            paleta=[
                ColorSwatch(hex="#151114", nombre_aproximado="Negro", rgb=[21, 17, 20], porcentaje=82.5),
                ColorSwatch(hex="#F2F2F2", nombre_aproximado="Blanco", rgb=[242, 242, 242], porcentaje=17.5),
            ],
        )
        calidad_cv = ImageQualityCV(
            resolucion="1000x1250",
            relacion_aspecto="4:5",
            nitidez_score=142.3,
            brillo_promedio=74.0,
            fondo_uniforme=True,
            color_fondo_hex="#FAFAFA",
            ocupacion_prenda_pct=52.1,
            nivel_calidad="ALTA",
            observaciones=["Buena resolución (1000x1250px) apta para e-commerce."],
        )
        ev_foto = PhotoAssessment(
            tipo_toma="con modelo",
            encuadre="cuerpo completo",
            fondo_limpio=True,
            calidad_ecommerce="ALTA",
            observaciones=["Sugerir foto trasera para completar la ficha."],
        )
        enriched = EnrichedMetadata(
            tipo_prenda="Conjunto de dos piezas",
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
            ocasion_de_uso="Diario",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=["Blanco"],
            sugerencia_combinacion="Tenis blancos",
        )
        catalog = _make_catalog(
            "Conjunto Urbano Negro Sin Mangas Niña",
            "Conjunto moderno de dos piezas en color negro con top sin mangas y pantalón ancho.",
            ["Dos piezas coordinadas", "Estampado frontal", "Pantalón cómodo"],
            seo=["conjunto niña", "conjunto negro", "moda urbana infantil"],
        )
        val = validate_product(None, color_cv=color_cv, enriched=enriched, catalog=catalog)
        output = PipelineOutput(
            sku="FOTO-CONJUNTO-NINAS",
            image_file="conjunto-niñas.webp",
            modo_entrada="solo_foto",
            color_cv=color_cv,
            calidad_cv=calidad_cv,
            evaluacion_foto=ev_foto,
            catalogo=catalog,
            metadata_enriquecida=enriched,
            validacion=val,
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=12.5,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = export_all([output], output_dir=Path(tmp_dir))
            self.assertTrue(paths["json"].is_file())
            self.assertTrue(paths["csv"].is_file())
            self.assertTrue(paths["markdown"].is_file())

            data_json = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(len(data_json), 1)
            self.assertEqual(data_json[0]["validacion"]["estado"], "SIN_METADATA")
            self.assertEqual(data_json[0]["modo_entrada"], "solo_foto")

            with paths["csv"].open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["estado_validacion"], "SIN_METADATA")
            self.assertEqual(rows[0]["color_cv_hex"], "#151114")
            self.assertEqual(rows[0]["genero_sugerido"], "Niña")
            self.assertEqual(rows[0]["tipo_manga"], "sin mangas")
            self.assertIn("conjunto niña", rows[0]["palabras_clave_seo"])
            self.assertEqual(rows[0]["calidad_foto_cv"], "ALTA")
            self.assertEqual(rows[0]["tipo_toma"], "con modelo")

            md_text = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("FOTO-CONJUNTO-NINAS", md_text)
            self.assertIn("SIN_METADATA", md_text)

    def test_camiseta_con_sugerencia_pantalon_no_dispara_falso_conjunto_y_falda_separa_de_short(self) -> None:
        meta_camiseta = ProductInputMetadata(
            sku="OFF-CAM-01",
            image_file="camiseta.webp",
            linea_base="Camisetas",
            genero_base="Niño",
            rango_edad_base="2-7 años",
            color_base="Blanco",
            tipo_prenda_base="Camiseta manga corta",
            es_conjunto=False,
            temporada_base="Todo el año",
        )
        enr_camiseta = EnrichedMetadata(
            tipo_prenda="Camiseta estampada",
            linea="Camisetas",
            es_conjunto=False,
            piezas_detectadas=["Camiseta manga corta"],
            genero_sugerido="Niño",
            rango_edad_sugerido="2-7 años",
            tipo_manga="manga corta",
            tipo_cuello="cuello redondo",
            silueta_fit="regular",
            estampado_patron="liso",
            detalles_visibles=[],
            estilo="Casual",
            ocasion_de_uso="Uso diario",
            temporada="Todo el año",
            color_dominante="Blanco",
            colores_secundarios=[],
            sugerencia_combinacion="Ideal con jean o pantalón",
        )
        cat_camiseta = _make_catalog(
            "Camiseta Blanca Niño",
            "Camiseta fresca ideal para combinar con pantalón o jean.",
            ["Algodón suave", "Fácil de combinar con jean o short", "Cuello redondo"],
        )
        val_cam = validate_product(
            meta_camiseta,
            color_cv=ColorInfo(hex="#F5F5F5", nombre_aproximado="Blanco", rgb=[245, 245, 245], porcentaje_dominante=90.0),
            enriched=enr_camiseta,
            catalog=cat_camiseta,
        )
        self.assertEqual(val_cam.estado, "OK")

        meta_falda = ProductInputMetadata(
            sku="OFF-FALDA-01",
            image_file="falda.webp",
            linea_base="Bermudas y pantalonetas",
            genero_base="Niña",
            rango_edad_base="2-7 años",
            color_base="Azul",
            tipo_prenda_base="Short denim",
            es_conjunto=False,
            temporada_base="Todo el año",
        )
        enr_falda = EnrichedMetadata(
            tipo_prenda="Falda denim",
            linea="Faldas y shorts",
            es_conjunto=False,
            piezas_detectadas=["Falda denim"],
            genero_sugerido="Niña",
            rango_edad_sugerido="2-7 años",
            tipo_manga="no aplica",
            tipo_cuello="no aplica",
            silueta_fit="regular",
            estampado_patron="liso",
            detalles_visibles=[],
            estilo="Casual",
            ocasion_de_uso="Uso diario",
            temporada="Todo el año",
            color_dominante="Azul",
            colores_secundarios=[],
            sugerencia_combinacion="Camiseta básica",
        )
        val_falda = validate_product(
            meta_falda,
            color_cv=ColorInfo(hex="#1E50B9", nombre_aproximado="Azul rey", rgb=[30, 80, 185], porcentaje_dominante=85.0),
            enriched=enr_falda,
            catalog=_make_catalog("Falda Denim Niña", "Falda infantil.", ["Denim", "Cómoda", "Versátil"]),
        )
        self.assertIn("tipo_prenda", {i.campo for i in val_falda.inconsistencias})

    def test_vision_cv_no_clasifica_cafe_oscuro_como_azul_marino(self) -> None:
        from src.vision_cv import rgb_to_spanish_color_name

        # #211816 (cabello castaño oscuro) no debe caer en la trampa de Azul marino
        self.assertEqual(rgb_to_spanish_color_name((33, 24, 22)), "Café oscuro")
        # #0E1828 (azul marino real del body polo) sigue siendo Azul marino
        self.assertEqual(rgb_to_spanish_color_name((14, 24, 40)), "Azul marino")


if __name__ == "__main__":
    unittest.main()
