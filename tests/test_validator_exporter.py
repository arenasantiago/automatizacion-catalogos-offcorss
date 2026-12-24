"""Pruebas unitarias deterministas para validator.py y exporter.py (sin depender de Ollama)."""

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
    EnrichedMetadata,
    PipelineOutput,
    ProductInputMetadata,
)
from src.validator import validate_product


def _make_catalog(nombre: str, desc: str, bullets: list[str]) -> CatalogCopy:
    return CatalogCopy(
        nombre_comercial=nombre,
        descripcion_corta=desc,
        atributos_destacados=["Algodón suave", "Diseño infantil"],
        bullets=bullets,
    )


class TestValidatorAndExporter(unittest.TestCase):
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

    def test_exporter_genera_tres_artefactos(self) -> None:
        meta = ProductInputMetadata(
            sku="OFF-ESC03-CONJ-NINA-ERR",
            referencia="52170851",
            image_file="conjunto-niñas.webp",
            tipo_prenda_base="Vestido manga larga",
            es_conjunto=False,
            color_base="Rosado pastel",
            linea_base="Vestidos",
        )
        color_cv = ColorInfo(hex="#151114", nombre_aproximado="Negro", rgb=[21, 17, 20])
        enriched = EnrichedMetadata(
            tipo_prenda="Conjunto de dos piezas",
            linea="Sets y conjuntos",
            estilo="Urbano",
            ocasion_de_uso="Diario",
            temporada="Todo el año",
            color_dominante="Negro",
            colores_secundarios=["Blanco"],
            sugerencia_combinacion="Tenis blancos",
        )
        catalog = _make_catalog(
            "Conjunto Negro Niña",
            "Conjunto moderno de dos piezas en color negro.",
            ["Dos piezas", "Estampado frontal", "Tela cómoda"],
        )
        val = validate_product(meta, color_cv=color_cv, enriched=enriched, catalog=catalog)
        output = PipelineOutput(
            sku=meta.sku,
            image_file=meta.image_file,
            color_cv=color_cv,
            catalogo=catalog,
            metadata_enriquecida=enriched,
            validacion=val,
            modelo_usado="qwen2.5vl:3b",
            tiempo_inferencia_seg=12.5,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = export_all([output], output_dir=Path(tmp_dir), metadata_by_sku={meta.sku: meta})
            self.assertTrue(paths["json"].is_file())
            self.assertTrue(paths["csv"].is_file())
            self.assertTrue(paths["markdown"].is_file())

            data_json = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(len(data_json), 1)
            self.assertEqual(data_json[0]["validacion"]["estado"], "REVISAR")

            with paths["csv"].open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["estado_validacion"], "REVISAR")
            self.assertEqual(rows[0]["color_cv_hex"], "#151114")

            md_text = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("OFF-ESC03-CONJ-NINA-ERR", md_text)
            self.assertIn("REVISAR", md_text)


if __name__ == "__main__":
    unittest.main()
