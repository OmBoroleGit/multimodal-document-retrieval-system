"""Loads config/rules.yaml once and exposes the rules as typed helpers."""
from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def rules() -> dict:
    return yaml.safe_load((ROOT / "config" / "rules.yaml").read_text(encoding="utf-8"))


R = rules()

Category = Enum("Category", {c.upper(): c for c in R["categories"]}, type=str)
ReasonCode = Enum("ReasonCode", {c: c for c in R["reason_codes"]}, type=str)


class Owner(str, Enum):
    SELLER = "SELLER"
    REGULATORY = "REGULATORY"
    MARKETPLACE = "MARKETPLACE"


class Decision(str, Enum):
    GO_LIVE = "GO_LIVE"
    NEEDS_FIX = "NEEDS_FIX"
    HOLD_FOR_REVIEW = "HOLD_FOR_REVIEW"     # uncertain classification: a human decides
    BLOCK = "BLOCK"


def owner_of(code: str) -> Owner:
    return Owner(R["reason_codes"][str(getattr(code, "value", code))]["owner"])


def is_fixable(code: str) -> bool:
    return bool(R["reason_codes"][str(getattr(code, "value", code))]["fixable"])


def normalise_brand(brand: str | None) -> str | None:
    if not brand:
        return None
    b = re.sub(r"\s+", " ", brand.strip().lower())
    for canonical, aliases in R.get("brand_aliases", {}).items():
        if b == canonical or b in aliases:
            return canonical
    return b.replace(" ", "_")


def is_restricted_category(category: str) -> bool:
    return str(getattr(category, "value", category)) in R["restricted_categories_sa"]


def is_restricted_brand(category: str, brand: str | None) -> bool:
    cat = str(getattr(category, "value", category))
    return normalise_brand(brand) in R["restricted_brands_sa"].get(cat, [])


def chargeable_weight_kg(actual_kg: float | None, dims_cm: tuple[float, float, float] | None,
                         pft_typical_kg: float) -> float:
    """Larger of actual and volumetric weight; PFT typical weight when both are missing."""
    cands = []
    if actual_kg:
        cands.append(actual_kg)
    if dims_cm and all(dims_cm):
        l, w, h = dims_cm
        cands.append(l * w * h / R["weight"]["volumetric_divisor"])
    return round(max(cands) if cands else pft_typical_kg, 2)


def is_overweight(weight_kg: float) -> bool:
    return weight_kg >= R["weight"]["block_at_or_above_kg"]


HSN_RE = re.compile(R["hsn"]["pattern"])
