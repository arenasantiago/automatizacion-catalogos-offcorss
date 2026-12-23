from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ProductInputMetadata(BaseModel):
    """Metadata base que llega desde el equipo de catálogo o ERP."""
    sku: str = Field(..., description="Identificador único del producto o escenario")
    image_file: str = Field(..., description="Nombre del archivo de imagen en data/input/")
    nombre_base: Optional[str] = Field(None, description="Nombre registrado actualmente en sistema")
    tipo_prenda_base: Optional[str] = Field(None, description="Tipo de prenda registrado")
    color_base: Optional[str] = Field(None, description="Color registrado en metadata")
    categoria_base: Optional[str] = Field(None, description="Categoría / género / segmento")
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
    tipo_prenda: str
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
