from registry.registry import PromptSpec, Registry, RenderedPrompt, ResolvedPrompt

_default: Registry | None = None


def _reg() -> Registry:
    global _default
    if _default is None:
        _default = Registry()
    return _default


def get(prompt_id: str, version: str | None = "latest", model: str | None = None) -> ResolvedPrompt:
    """registry.get("category_classifier", version="1.1.0", model="qwen3-14b") using the default prompts folder."""
    return _reg().get(prompt_id, version=version, model=model)


def list_prompts() -> list[PromptSpec]:
    return _reg().list()


def find(**kwargs) -> list[PromptSpec]:
    return _reg().find(**kwargs)


__all__ = ["PromptSpec", "Registry", "RenderedPrompt", "ResolvedPrompt", "get", "list_prompts", "find"]
