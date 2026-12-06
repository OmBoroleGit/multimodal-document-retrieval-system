"""Prompt 3 - golive_decision: GO_LIVE / NEEDS_FIX / BLOCK with reason codes and owners.

Business rules (all from config/rules.yaml):
  1. GO_LIVE has no reasons; BLOCK has at least one non-fixable reason;
     NEEDS_FIX has reasons and every one is seller-fixable.
  2. Each reason's owner must be the owner defined for that code.
  3. chargeable_weight_kg >= 25 <=> OVERWEIGHT is present.
  4. MISCLASSIFIED_RESTRICTED => escalate_to_trust_safety.
  5. COUNTERFEIT_SUSPECTED => manual_review.
  6. manual_review => decision is not GO_LIVE.
  7. No duplicate reason codes.
  8. HOLD_FOR_REVIEW => manual_review, and only seller-fixable reasons (otherwise BLOCK).
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .classifier import ClassifierOutput
from .extractor import ExtractorOutput
from .listing import ListingInput
from .rules import Decision, Owner, ReasonCode, is_fixable, is_overweight, owner_of


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    listing: ListingInput
    extracted: ExtractorOutput
    classification: ClassifierOutput
    computed_chargeable_weight_kg: float = Field(ge=0)


class ReasonItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: ReasonCode
    owner: Owner
    evidence: str = Field(min_length=5, max_length=200)


class DecisionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Decision
    reasons: list[ReasonItem] = Field(default_factory=list, max_length=9)
    chargeable_weight_kg: float = Field(ge=0, le=2000)
    manual_review: bool = False
    escalate_to_trust_safety: bool = False
    rationale: str = Field(min_length=20, max_length=500)

    @model_validator(mode="after")
    def _rules(self):
        codes = [r.code.value for r in self.reasons]
        if len(codes) != len(set(codes)):
            raise ValueError("duplicate reason codes")
        for r in self.reasons:
            if r.owner != owner_of(r.code):
                raise ValueError(f"{r.code.value} must be owned by {owner_of(r.code).value}, not {r.owner.value}")
        fixable = [is_fixable(c) for c in codes]
        if self.decision == Decision.GO_LIVE and codes:
            raise ValueError("GO_LIVE must have no reasons")
        if self.decision == Decision.BLOCK and (not codes or all(fixable)):
            raise ValueError("BLOCK needs at least one non-fixable reason")
        if self.decision == Decision.NEEDS_FIX and (not codes or not all(fixable)):
            raise ValueError("NEEDS_FIX needs reasons that are all seller-fixable; any non-fixable reason means BLOCK")
        if is_overweight(self.chargeable_weight_kg) != ("OVERWEIGHT" in codes):
            raise ValueError("OVERWEIGHT must be present exactly when chargeable_weight_kg >= 25")
        if "MISCLASSIFIED_RESTRICTED" in codes and not self.escalate_to_trust_safety:
            raise ValueError("MISCLASSIFIED_RESTRICTED requires escalate_to_trust_safety = true")
        if "COUNTERFEIT_SUSPECTED" in codes and not self.manual_review:
            raise ValueError("COUNTERFEIT_SUSPECTED requires manual_review = true")
        if self.manual_review and self.decision == Decision.GO_LIVE:
            raise ValueError("a listing sent to manual review cannot be GO_LIVE")
        if self.decision == Decision.HOLD_FOR_REVIEW:
            if not self.manual_review:
                raise ValueError("HOLD_FOR_REVIEW requires manual_review = true")
            if not all(fixable):
                raise ValueError("a non-fixable reason means BLOCK, not HOLD_FOR_REVIEW")
        return self
