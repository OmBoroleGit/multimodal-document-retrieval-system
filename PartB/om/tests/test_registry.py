import pytest
from pydantic import ValidationError

from registry.registry import Registry

REQUIRED_FIELDS = ["id", "version", "owner", "description", "task_type", "input_schema", "output_schema",
                   "template", "model_variants", "default_params", "changelog", "created_at"]


@pytest.fixture(scope="module")
def reg():
    return Registry()


def test_lint_is_clean(reg):
    assert reg.lint() == []


def test_at_least_four_distinct_prompts_and_one_with_two_versions(reg):
    assert len(reg.ids()) >= 4
    assert len({reg.spec(i).task_type for i in reg.ids()}) >= 4
    assert any(len(reg.versions(i)) >= 2 for i in reg.ids())


def test_every_entry_has_required_metadata(reg):
    for spec in reg.list():
        d = spec.model_dump()
        for f in REQUIRED_FIELDS:
            assert d.get(f) not in (None, "", [], {}), f"{spec.id}@{spec.version} missing {f}"
        assert "temperature" in spec.default_params and "max_tokens" in spec.default_params


def test_get_by_version_and_latest(reg):
    assert reg.get("category_classifier", version="1.0.0").spec.version == "1.0.0"
    assert reg.get("category_classifier").spec.version == "1.1.0"
    with pytest.raises(KeyError):
        reg.get("category_classifier", version="9.9.9")
    with pytest.raises(KeyError):
        reg.get("nope")


def test_model_variant_resolution(reg):
    assert reg.get("attribute_extractor", model="qwen3-14b").variant["strip_think_tags"] is True
    assert reg.get("attribute_extractor", model="gpt-oss-20b").variant["reasoning_effort"] == "low"
    assert reg.get("attribute_extractor", model="qwen3-14b-instruct").variant == reg.get("attribute_extractor", model="qwen3-14b").variant
    assert reg.get("attribute_extractor", model="something-else").variant == {}


def test_render_produces_system_and_user_and_applies_variant(reg):
    spec = reg.spec("attribute_extractor")
    r = reg.get("attribute_extractor", model="qwen3-14b").render(spec.few_shots[0]["input"])
    assert [m["role"] for m in r.messages] == ["system", "user"]
    assert r.messages[1]["content"].endswith("/no_think")
    assert "Tinytrail" in r.messages[1]["content"]
    assert r.params["temperature"] == 0.0


def test_render_rejects_invalid_input(reg):
    bad = {**reg.spec("attribute_extractor").few_shots[0]["input"], "listing_id": "bad-id"}
    with pytest.raises(ValidationError):
        reg.get("attribute_extractor").render(bad)


def test_classifier_versions_differ(reg):
    inp = reg.spec("category_classifier", "1.1.0").few_shots[0]["input"]
    v1 = reg.get("category_classifier", "1.0.0").render(inp).messages[1]["content"]
    v2 = reg.get("category_classifier", "1.1.0").render(inp).messages[1]["content"]
    assert "Disambiguation rules" in v2 and "Disambiguation rules" not in v1


def test_tags_find_and_module_level_api(reg):
    import registry
    assert all(s.tags for s in reg.list())
    assert {s.id for s in reg.find(tag="validation")} == {"catalogue_validator"}
    assert {s.id for s in reg.find(task_type="classification")} == {"category_classifier"}
    assert registry.get("category_classifier", version="1.1.0", model="qwen3-14b").spec.version == "1.1.0"
    assert len(registry.list_prompts()) == len(reg.list())
