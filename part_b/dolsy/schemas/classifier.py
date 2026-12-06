"""Prompt 2 - compliance_classifier: true category and SA restriction flags.

Business rules enforced (validation context = {"declared_category", "brand"}):
  * category_mismatch must equal (inferred_category != declared_category)
  * sa_restricted_category must match the SA restricted-category list
  * restricted_brand must match the SA category-brand list for the extracted brand
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from .extractor import ExtractorOutput
from .rules import Category, is_restricted_brand, is_restricted_category


class ClassifierInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    description: str = ""
    declared_category: Category
    extracted: ExtractorOutput


class ClassifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inferred_category: Category
    category_mismatch: bool
    sa_restricted_category: bool
    restricted_brand: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(min_length=10, max_length=300, description="Phrase(s) from the listing that drove the category")

    @model_validator(mode="after")
    def _rules(self, info: ValidationInfo):
        if self.sa_restricted_category != is_restricted_category(self.inferred_category):
            raise ValueError("sa_restricted_category contradicts the SA restricted-category list for inferred_category")
        ctx = info.context or {}
        if "declared_category" in ctx:
            declared = getattr(ctx["declared_category"], "value", ctx["declared_category"])
            if self.category_mismatch != (self.inferred_category.value != declared):
                raise ValueError("category_mismatch must be true exactly when inferred_category differs from declared_category")
        if "brand" in ctx and self.restricted_brand != is_restricted_brand(self.inferred_category, ctx["brand"]):
            raise ValueError("restricted_brand contradicts the SA category-brand list")
        return self
