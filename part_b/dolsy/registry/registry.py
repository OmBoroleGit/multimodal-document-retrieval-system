"""File-based prompt registry.

Layout:  registry/prompts/<prompt_id>/<semver>.yaml
API:     reg = Registry()
         reg.list()                                   -> {prompt_id: [versions]}
         spec = reg.get("golive_decision", version="1.1.0", model="qwen3-32b")
         messages = reg.render(spec, input_obj)      -> [{"role": ..., "content": ...}]
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas import SCHEMAS
from schemas.rules import R

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"
SEMVER = r"^\d+\.\d+\.\d+$"


class ModelVariant(BaseModel):
    """Per-model differences captured inside the registry (not in code)."""
    model_config = ConfigDict(extra="forbid")
    params: dict[str, Any] = Field(default_factory=dict)        # overrides default_params (e.g. max_tokens)
    json_mode: bool = True                                       # send response_format={"type": "json_object"}
    strip_think_tags: bool = False                               # remove <think>...</think> before parsing
    user_suffix: str = ""                                        # e.g. "/no_think" for Qwen3
    extra_body: dict[str, Any] = Field(default_factory=dict)     # provider-specific fields (reasoning_effort, ...)
    system_as_user: bool = False                                 # for models without a system role


class ChangelogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=SEMVER)
    date: date
    change: str = Field(min_length=5)


class PromptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    version: str = Field(pattern=SEMVER)
    owner: str = Field(min_length=3)
    description: str = Field(min_length=10)
    task_type: str                                              # extraction | classification | validation | generation
    input_schema: str
    output_schema: str
    default_params: dict[str, Any]
    template: dict[str, str]                                    # {"system": ..., "user": ...}
    few_shots: list[dict[str, Any]] = Field(default_factory=list)
    model_variants: dict[str, ModelVariant] = Field(default_factory=dict)
    changelog: list[ChangelogEntry]
    created_at: date
    # resolved at get() time
    resolved_model: str | None = None
    resolved_variant: ModelVariant | None = None

    @field_validator("input_schema", "output_schema")
    @classmethod
    def _known_schema(cls, v):
        if v not in SCHEMAS:
            raise ValueError(f"unknown schema {v}; known: {sorted(SCHEMAS)}")
        return v

    @field_validator("template")
    @classmethod
    def _has_parts(cls, v):
        if set(v) != {"system", "user"}:
            raise ValueError("template must have exactly 'system' and 'user' parts")
        return v

    @property
    def input_model(self):
        return SCHEMAS[self.input_schema]

    @property
    def output_model(self):
        return SCHEMAS[self.output_schema]

    @property
    def params(self) -> dict[str, Any]:
        p = dict(self.default_params)
        if self.resolved_variant:
            p.update(self.resolved_variant.params)
        return p


def _semver_key(v: str):
    return tuple(int(x) for x in v.split("."))


_env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
_env.filters["tojson_pretty"] = lambda o: json.dumps(o, ensure_ascii=False, indent=2, default=str)


class Registry:
    def __init__(self, root: Path = PROMPTS):
        self.root = Path(root)

    def list(self) -> dict[str, list[str]]:
        out = {}
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            out[d.name] = sorted((f.stem for f in d.glob("*.yaml")), key=_semver_key)
        return out

    def get(self, prompt_id: str, version: str | None = None, model: str | None = None) -> PromptSpec:
        versions = self.list().get(prompt_id)
        if not versions:
            raise KeyError(f"no prompt '{prompt_id}' in registry")
        version = version or versions[-1]
        if version not in versions:
            raise KeyError(f"{prompt_id} has no version {version}; available: {versions}")
        raw = yaml.safe_load((self.root / prompt_id / f"{version}.yaml").read_text(encoding="utf-8"))
        spec = PromptSpec(**raw)
        if spec.id != prompt_id or spec.version != version:
            raise ValueError(f"{prompt_id}/{version}.yaml declares id={spec.id} version={spec.version}")
        if model:
            spec.resolved_model = model
            spec.resolved_variant = spec.model_variants.get(model, ModelVariant())
        return spec

    def render(self, spec: PromptSpec, input_obj: BaseModel) -> list[dict[str, str]]:
        if not isinstance(input_obj, spec.input_model):
            raise TypeError(f"{spec.id} expects {spec.input_schema}, got {type(input_obj).__name__}")
        ctx = {
            "rules": R,
            "input": input_obj.model_dump(mode="json"),
            "input_json": input_obj.model_dump_json(indent=2),
            "few_shots": spec.few_shots,
            "output_json_schema": json.dumps(spec.output_model.model_json_schema(), ensure_ascii=False),
        }
        system = _env.from_string(spec.template["system"]).render(**ctx).strip()
        user = _env.from_string(spec.template["user"]).render(**ctx).strip()
        v = spec.resolved_variant
        if v and v.user_suffix:
            user = f"{user}\n{v.user_suffix}"
        if v and v.system_as_user:
            return [{"role": "user", "content": f"{system}\n\n{user}"}]
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
