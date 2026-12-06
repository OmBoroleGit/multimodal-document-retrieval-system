"""Prompt 4 - seller_message: bilingual (English + Arabic) seller-facing explanation.

Business rules (validation context = {"decision": DecisionOutput}):
  * message_ar is mostly Arabic script; message_en contains no Arabic.
  * Neither message mentions fraud, risk flags, blocklists or investigations (Seller Terms 7.4).
  * NEEDS_FIX => at least one fix step; GO_LIVE => no fix steps.
  * reason_codes_referenced equals the decision's reason codes.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from .decision import DecisionOutput
from .rules import R, Decision, ReasonCode

_AR = re.compile(r"[؀-ۿ]")
_LETTER = re.compile(r"[A-Za-z؀-ۿ]")


class MessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: str
    title: str
    decision: DecisionOutput


class SellerMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message_en: str = Field(min_length=40, max_length=800)
    message_ar: str = Field(min_length=30, max_length=1000)
    fix_steps: list[str] = Field(default_factory=list, max_length=5)
    reason_codes_referenced: list[ReasonCode] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rules(self, info: ValidationInfo):
        cfg = R["seller_message"]
        letters = _LETTER.findall(self.message_ar)
        if not letters or len(_AR.findall(self.message_ar)) / len(letters) < cfg["min_arabic_letter_share"]:
            raise ValueError("message_ar must be written in Arabic script")
        if _AR.search(self.message_en):
            raise ValueError("message_en must not contain Arabic")
        low_en = self.message_en.lower()
        for t in cfg["forbidden_terms_en"]:
            if t in low_en:
                raise ValueError(f"message_en must not mention '{t}'")
        for t in cfg["forbidden_terms_ar"]:
            if t in self.message_ar:
                raise ValueError(f"message_ar must not mention '{t}'")
        for s in self.fix_steps:
            if not 5 <= len(s) <= 200:
                raise ValueError("each fix step must be 5-200 characters")
        dec: DecisionOutput | None = (info.context or {}).get("decision")
        if dec is not None:
            if dec.decision == Decision.NEEDS_FIX and not self.fix_steps:
                raise ValueError("NEEDS_FIX messages must list fix steps")
            if dec.decision == Decision.GO_LIVE and self.fix_steps:
                raise ValueError("GO_LIVE messages must not list fix steps")
            want = {r.code.value for r in dec.reasons}
            got = {c.value for c in self.reason_codes_referenced}
            if want != got:
                raise ValueError(f"reason_codes_referenced {sorted(got)} must equal the decision's codes {sorted(want)}")
        return self
