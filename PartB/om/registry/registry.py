"""File-based, versioned, model-aware prompt registry.

    from registry.registry import Registry
    reg = Registry()
    p = reg.get("category_classifier", version="1.1.0", model="qwen3-14b")
    rendered = p.render({...ClassifierInput fields...})   # validates the input first
    rendered.messages, rendered.params, rendered.response_format

Each prompt version is one YAML file in registry/prompts/. Prompt text is composed from separate
parts: system_prompt, template (task instruction + few-shots + input + output contract), variables
(typed, with defaults), and model_variants (per-model adjustments).
"""
from __future__ import annotations

import importlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schemas.business_rules import RULES  # noqa: E402
from schemas.taxonomy import TAXONOMY  # noqa: E402

SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def _semver_key(v: str) -> tuple[int, int, int]:
    m = SEMVER.match(v)
    if not m:
        raise ValueError(f"not a semantic version: {v!r}")
    return tuple(int(x) for x in m.groups())  # type: ignore[return-value]


class PromptSpec(BaseModel):
    """The metadata contract every registry entry must satisfy."""
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    version: str
    owner: str = Field(min_length=3)
    description: str = Field(min_length=10)
    task_type: Literal["extraction", "classification", "validation", "generation"]
    tags: list[str] = Field(default_factory=list, description="free labels for search and governance")
    input_schema: str = Field(description="dotted path to a Pydantic model")
    output_schema: str = Field(description="dotted path to a Pydantic model")
    system_prompt: str
    template: str
    few_shots: list[dict[str, Any]] = Field(default_factory=list)
    variables: dict[str, Any] = Field(default_factory=dict)
    model_variants: dict[str, dict[str, Any]] = Field(default_factory=dict)
    default_params: dict[str, Any]
    changelog: list[dict[str, str]]
    created_at: date

    @field_validator("version")
    @classmethod
    def _semver(cls, v: str) -> str:
        _semver_key(v)
        return v

    @field_validator("changelog")
    @classmethod
    def _changelog_nonempty(cls, v: list[dict[str, str]]) -> list[dict[str, str]]:
        if not v or any(len(e) != 1 for e in v):
            raise ValueError("changelog must be a non-empty list of single-entry {version: note} maps")
        return v


@dataclass
class RenderedPrompt:
    prompt_id: str
    version: str
    model: str | None
    messages: list[dict[str, str]]
    params: dict[str, Any]
    variant: dict[str, Any]
    response_format: dict[str, Any] | None
    output_model: type[BaseModel]


def _import_model(dotted: str) -> type[BaseModel]:
    mod, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(mod), name)


def _json_filter(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _make_env() -> Environment:
    env = Environment(undefined=StrictUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True,
                      keep_trailing_newline=False)
    env.filters["json"] = _json_filter
    return env


class ResolvedPrompt:
    """A prompt version bound to a model: renders messages, params and response format."""

    def __init__(self, spec: PromptSpec, model: str | None, variant: dict[str, Any], env: Environment):
        self.spec = spec
        self.model = model
        self.variant = variant
        self._env = env
        self.input_model = _import_model(spec.input_schema)
        self.output_model = _import_model(spec.output_schema)

    @property
    def params(self) -> dict[str, Any]:
        return {**self.spec.default_params, **self.variant.get("params", {})}

    @property
    def output_json_schema(self) -> dict[str, Any]:
        return self.output_model.model_json_schema()

    def _context(self, inputs: dict[str, Any]) -> dict[str, Any]:
        for k, default in self.spec.variables.items():
            if k in inputs and type(inputs[k]) is not type(default):
                raise TypeError(f"variable {k!r} must be {type(default).__name__}")
        return {
            **self.spec.variables,
            **inputs,
            "few_shots": self.spec.few_shots,
            "taxonomy": TAXONOMY,
            "rules": RULES,
            "output_json_schema": json.dumps(self.output_json_schema, separators=(",", ":")),
        }

    def render(self, inputs: dict[str, Any] | BaseModel) -> RenderedPrompt:
        """Validate inputs against the input schema, then render system + user messages."""
        data = inputs.model_dump(mode="json") if isinstance(inputs, BaseModel) else inputs
        validated = self.input_model.model_validate(data)  # raises ValidationError on bad input
        ctx = self._context(validated.model_dump(mode="json"))
        system = self._env.from_string(self.spec.system_prompt).render(**ctx).strip()
        user = self._env.from_string(self.spec.template).render(**ctx).strip()
        system += self.variant.get("system_suffix", "")
        user += self.variant.get("user_suffix", "")
        rf = self.variant.get("response_format")
        response_format = None
        if rf == "json_object":
            response_format = {"type": "json_object"}
        elif rf == "json_schema":
            response_format = {"type": "json_schema",
                               "json_schema": {"name": self.spec.id, "schema": self.output_json_schema}}
        return RenderedPrompt(
            prompt_id=self.spec.id, version=self.spec.version, model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            params=self.params, variant=self.variant, response_format=response_format,
            output_model=self.output_model,
        )


class Registry:
    def __init__(self, prompts_dir: str | Path | None = None):
        self.dir = Path(prompts_dir) if prompts_dir else ROOT / "registry" / "prompts"
        self._env = _make_env()
        self._specs: dict[str, dict[str, PromptSpec]] = {}
        self._files: dict[tuple[str, str], Path] = {}
        self.load()

    def load(self) -> None:
        self._specs.clear()
        for path in sorted(self.dir.glob("*.yaml")):
            spec = PromptSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            if spec.version in self._specs.setdefault(spec.id, {}):
                raise ValueError(f"duplicate {spec.id}@{spec.version} in {path.name}")
            self._specs[spec.id][spec.version] = spec
            self._files[(spec.id, spec.version)] = path

    # ---- query API
    def ids(self) -> list[str]:
        return sorted(self._specs)

    def versions(self, prompt_id: str) -> list[str]:
        return sorted(self._specs[prompt_id], key=_semver_key)

    def list(self) -> list[PromptSpec]:
        return [self._specs[i][v] for i in self.ids() for v in self.versions(i)]

    def find(self, tag: str | None = None, task_type: str | None = None, owner: str | None = None) -> list[PromptSpec]:
        """Search the registry by tag, task type and/or owner (substring match for owner)."""
        return [s for s in self.list()
                if (tag is None or tag in s.tags) and (task_type is None or s.task_type == task_type)
                and (owner is None or owner in s.owner)]

    def latest(self, prompt_id: str) -> str:
        return self.versions(prompt_id)[-1]

    def spec(self, prompt_id: str, version: str | None = None) -> PromptSpec:
        if prompt_id not in self._specs:
            raise KeyError(f"unknown prompt id {prompt_id!r}; known: {self.ids()}")
        version = self.latest(prompt_id) if version in (None, "latest") else version
        if version not in self._specs[prompt_id]:
            raise KeyError(f"{prompt_id} has no version {version!r}; known: {self.versions(prompt_id)}")
        return self._specs[prompt_id][version]

    def get(self, prompt_id: str, version: str | None = "latest", model: str | None = None) -> ResolvedPrompt:
        spec = self.spec(prompt_id, version)
        return ResolvedPrompt(spec, model, self.resolve_variant(spec, model), self._env)

    @staticmethod
    def resolve_variant(spec: PromptSpec, model: str | None) -> dict[str, Any]:
        """Exact key wins, then the longest key that prefixes the model name, then 'default', else {}."""
        if model:
            variants = {k.lower(): v for k, v in spec.model_variants.items()}
            m = model.lower()
            if m in variants:
                return variants[m]
            prefixes = [k for k in variants if k != "default" and m.startswith(k)]
            if prefixes:
                return variants[max(prefixes, key=len)]
        return {k.lower(): v for k, v in spec.model_variants.items()}.get("default", {})

    # ---- quality gate
    def lint(self) -> list[str]:
        """Static checks: few-shots validate against the schemas, templates render, metadata is consistent."""
        problems: list[str] = []
        for spec in self.list():
            tag = f"{spec.id}@{spec.version}"
            path = self._files[(spec.id, spec.version)]
            if path.stem != f"{spec.id}_{spec.version}":
                problems.append(f"{tag}: file name {path.name} should be {spec.id}_{spec.version}.yaml")
            if next(iter(spec.changelog[0])) != spec.version:
                problems.append(f"{tag}: newest changelog entry is not {spec.version}")
            try:
                handle = ResolvedPrompt(spec, None, {}, self._env)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{tag}: cannot import schemas: {e}")
                continue
            for i, ex in enumerate(spec.few_shots, 1):
                for part, model in (("input", handle.input_model), ("output", handle.output_model)):
                    try:
                        model.model_validate(ex[part])
                    except (ValidationError, KeyError) as e:
                        problems.append(f"{tag}: few_shot {i} {part} invalid: {str(e).splitlines()[0]}")
            if spec.few_shots:
                try:
                    handle.render(spec.few_shots[0]["input"])
                except Exception as e:  # noqa: BLE001
                    problems.append(f"{tag}: template does not render: {e}")
        return problems
