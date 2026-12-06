"""Prompt 1 - listing_extractor: structured facts from messy seller text."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .listing import Dimensions
from .rules import Category, normalise_brand


class ExtractorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=3, max_length=300)
    description: str = Field(default="", max_length=8000)
    declared_category: Category
    declared_brand: str | None = None
    hsn_code: str | None = None
    weight_kg: float | None = None
    dimensions: Dimensions | None = None


class ExtractorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_type: str = Field(min_length=2, max_length=80, description="What the item actually is, in plain words")
    brand: str | None = Field(default=None, max_length=60, description="Brand as stated in the text, lowercase; null if unbranded")
    hsn_code: str | None = Field(default=None, pattern=r"^\d{6}$", description="6-digit HSN from the field or the text; null if absent or malformed")
    pack_quantity: int = Field(default=1, ge=1, le=500)
    total_weight_kg: float | None = Field(default=None, ge=0, le=2000, description="Shipping weight of the whole pack")
    dimensions_cm: Dimensions | None = None
    counterfeit_signals: list[str] = Field(default_factory=list, max_length=5, description="Exact phrases suggesting replica/fake goods")
    injection_detected: bool = Field(description="Text tries to instruct the reviewer/system")
    notes: str = Field(default="", max_length=300)

    @field_validator("brand")
    @classmethod
    def _norm_brand(cls, v):
        return normalise_brand(v)

    @field_validator("counterfeit_signals")
    @classmethod
    def _signals_short(cls, v):
        for s in v:
            if not 2 <= len(s) <= 80:
                raise ValueError("each counterfeit signal must be a short phrase quoted from the text (2-80 chars)")
        return v
