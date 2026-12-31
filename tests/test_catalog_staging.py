"""Pruebas unitarias para la bandeja de propuestas al catálogo (Piloto Interno)."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.catalog_staging import (
    export_proposals_zip,
    load_proposals,
    propose_for_catalog,
    remove_proposal,
    update_proposal_status,
)
from src.ecommerce_assets import format_image_for_offcorss


class TestCatalogStaging(unittest.TestCase):
    def test_flujo_completo_proponer_aprobar_exportar_y_quitar(self) -> None:
        sample = Path("data/input/imagen-camisa-polo.webp")
        asset = format_image_for_offcorss(
            image_source=sample,
            sku="FOTO-POLO-PILOTO",
            preset_key="card_standard",
            output_format="WEBP",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            staging = Path(tmp_dir)

            # 1. Proponer prenda desde Vista E-Commerce
            prop = propose_for_catalog(
                sku="FOTO-POLO-PILOTO",
                nombre_comercial="Body Tipo Polo Tricolor Bebé Niño",
                eyebrow_coleccion="BODY - ONE PIECE",
                precio_regular_cop=79990,
                descuento_pct=20,
                tallas_sugeridas=["6M", "12M", "18M"],
                formatted_asset=asset,
                nota_revisor="Lista para piloto semana 2",
                staging_dir=staging,
            )
            self.assertEqual(prop.estado_propuesta, "PROPUESTO")
            self.assertEqual(prop.precio_final_cop, 63990)
            self.assertTrue((staging / prop.card_image_file).is_file())
            self.assertTrue((staging / "catalogo_propuesto.json").is_file())
            self.assertTrue((staging / "catalogo_propuesto.csv").is_file())

            # 2. Aprobar para VTEX
            approved = update_proposal_status(
                sku="FOTO-POLO-PILOTO",
                estado="APROBADO",
                staging_dir=staging,
            )
            self.assertEqual(approved.estado_propuesta, "APROBADO")

            with (staging / "catalogo_propuesto.csv").open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["estado_propuesta"], "APROBADO")
            self.assertEqual(rows[0]["precio_final_cop"], "63990")

            # 3. Exportar ZIP aprobado VTEX
            zip_bytes, zip_name = export_proposals_zip(staging_dir=staging, only_approved=True)
            self.assertEqual(zip_name, "catalogo_aprobado_vtex.zip")
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = set(zf.namelist())
            self.assertIn("catalogo_vtex.json", names)
            self.assertIn("catalogo_vtex.csv", names)
            self.assertTrue(any(n.startswith("imagenes/") and n.endswith(".webp") for n in names))

            # 4. Eliminar propuesta
            self.assertTrue(remove_proposal("FOTO-POLO-PILOTO", staging_dir=staging))
            self.assertEqual(load_proposals(staging), [])


if __name__ == "__main__":
    unittest.main()
