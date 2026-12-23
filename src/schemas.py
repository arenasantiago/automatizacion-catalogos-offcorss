from typing import List, Literal, Optional
from pydantic import BaseModel, Field

GeneroCatalogo = Literal["Bebé niño", "Bebé niña", "Niño", "Niña", "Unisex"]

LineaCatalogo = Literal[
    "Accesorios", "Bermudas y pantalonetas", "Body - one piece", "Buzos y chaquetas",
    "Camisas", "Camisetas", "Faldas y shorts", "Inferiores", "Jeans y pantalones",
    "Leggins y pantalón de sudadera", "Overalls", "Pantalón de sudadera", "Pijamas",
    "Ropa interior", "Sets y conjuntos", "Superiores", "Trajes de baño", "Vestidos",
    "Vestidos de baño", "Zapatos", "Denim", "Escolar", "Licencias", "Línea Deportiva",
    "Uniformes", "Cuidado personal", "Mascotas",
]
class ProductInputMetadata(BaseModel):
    """Metadata base que llega desde el equipo de catálogo o ERP."""

    sku: str = Field(..., description="Identificador único del producto o escenario")
    referencia: Optional[str] = Field(None, description="Referencia numérica interna de Offcorss (ej. 3111856)")
    image_file: str = Field(..., description="Nombre del archivo de imagen en data/input/")
    nombre_base: Optional[str] = Field(None, description="Nombre registrado actualmente en sistema")
    tipo_prenda_base: Optional[str] = Field(None, description="Tipo de prenda registrado (ej. Body tipo polo, Conjunto)")
    es_conjunto: Optional[bool] = Field(None, description="Indica si corresponde a un set/conjunto de 2 o más piezas")
    tipo_manga_base: Optional[str] = Field(None, description="Tipo de manga registrado (sin mangas, manga corta, manga larga)")
    color_base: Optional[str] = Field(None, description="Color principal o combinación registrada en metadata")
    genero_base: Optional[GeneroCatalogo] = Field(None, description="Segmento de género estandarizado según catálogo Offcorss")
    rango_edad_base: Optional[str] = Field(None, description="Etapa o rango de edad (ej. 0-24 meses, 2-7 años, 8-14 años)")
    linea_base: Optional[LineaCatalogo] = Field(None, description="Línea o categoría navegable del catálogo Offcorss para ubicar el producto")
    composicion_base: Optional[str] = Field(None, description="Composición de materiales desde ERP (ej. 100% Algodón)")
    temporada_base: Optional[str] = Field(None, description="Temporada o clima esperado")


class ColorInfo(BaseModel):
    """Color dominante extraído de forma determinista por visión por computador."""
    hex: str
    nombre_aproximado: str
    rgb: List[int]


class CatalogCopy(BaseModel):
    """Función 1: Texto comercial listo para catálogo digital."""
    nombre_comercial: str = Field(..., description="Nombre atractivo y claro para e-commerce")
    descripcion_corta: str = Field(..., description="Descripción concisa de 1 a 2 frases")
    atributos_destacados: List[str] = Field(default_factory=list)
    bullets: List[str] = Field(default_factory=list, description="3 a 5 bullets clave del producto")


class EnrichedMetadata(BaseModel):
    """Función 2: Etiquetas y metadata enriquecida inferida desde la imagen."""
    tipo_prenda: str = Field(..., description="Tipo específico de prenda detectada en la imagen")
    linea: LineaCatalogo = Field(
        ..., description="Línea o categoría navegable del catálogo sugerida para ubicar la prenda"
    )
    estilo: str
    ocasion_de_uso: str
    temporada: str
    color_dominante: str
    colores_secundarios: List[str] = Field(default_factory=list)
    sugerencia_combinacion: str


class InconsistencyItem(BaseModel):
    """Detalle de una discrepancia detectada entre imagen y metadata base."""
    campo: str
    valor_metadata: str
    valor_detectado: str
    severidad: Literal["BAJA", "MEDIA", "ALTA"]
    motivo: str


class ValidationResult(BaseModel):
    """Función 3: Resultado de validación para revisión humana."""
    estado: Literal["OK", "REVISAR"]
    requiere_revision_humana: bool
    inconsistencias: List[InconsistencyItem] = Field(default_factory=list)
    resumen: str


class PipelineOutput(BaseModel):
    """Salida completa del pipeline por cada producto procesado."""
    sku: str
    image_file: str
    color_cv: ColorInfo
    catalogo: CatalogCopy
    metadata_enriquecida: EnrichedMetadata
    validacion: ValidationResult
    modelo_usado: str
    tiempo_inferencia_seg: float
