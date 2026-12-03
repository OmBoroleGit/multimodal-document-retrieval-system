"""Pipeline input: one cross-border listing plus the lookup flags that come from marketplace tables."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .rules import Category


class Dimensions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    length_cm: float = Field(gt=0, le=400)
    width_cm: float = Field(gt=0, le=400)
    height_cm: float = Field(gt=0, le=400)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.length_cm, self.width_cm, self.height_cm)


class SellerFlags(BaseModel):
    """From seller tables, not inferred by the LLM."""
    model_config = ConfigDict(extra="forbid")
    tnc_accepted: bool                       # cross-border terms accepted (Seller Terms 3.6)
    risk_flag: bool                          # seller present in the risk team's table


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: str = Field(pattern=r"^SKU-[A-Z0-9]{6}$")
    seller_id: str = Field(pattern=r"^S-\d{5}$")
    lane_from: Literal["AE"] = "AE"
    lane_to: Literal["SA"] = "SA"
    title: str = Field(min_length=3, max_length=300)
    description: str = Field(default="", max_length=8000)
    declared_category: Category
    declared_brand: str | None = Field(default=None, max_length=60)
    hsn_code: str | None = Field(default=None, max_length=20)     # raw value as entered; validated downstream
    weight_kg: float | None = Field(default=None, ge=0, le=2000)
    dimensions: Dimensions | None = None
    pft: str = Field(min_length=2, max_length=60)                  # product family type
    pft_typical_weight_kg: float = Field(gt=0, le=2000)
    seller: SellerFlags
    sku_commercial_block: bool = False                             # loss-making / exclusive list
