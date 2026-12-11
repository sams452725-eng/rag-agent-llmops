import pytest

from rag_agent.prompts import PromptNotFoundError, PromptRegistry


def test_bundled_prompts_load(prompts):
    listed = prompts.list()
    assert {
        "router",
        "rag_answer",
        "grounding_check",
        "judge_faithfulness",
        "judge_relevance",
    } <= listed.keys()
    assert prompts.versions("rag_answer") == ["v1", "v2"]
    assert prompts.default_version("rag_answer") == "v2"


def test_render_and_variables(prompts):
    spec = prompts.get("rag_answer", "v1")
    assert spec.input_variables == {"history", "context", "question"}
    text = spec.render(history="h", context="ctx", question="q?", unused="ignored")
    assert "ctx" in text and "q?" in text


def test_escaped_braces_are_not_variables(prompts):
    spec = prompts.get("grounding_check")
    assert spec.input_variables == {"context", "answer"}
    assert '{"grounded"' in spec.render(context="c", answer="a")


def test_missing_variable_raises(prompts):
    with pytest.raises(ValueError, match="missing variables"):
        prompts.get("router").render()


def test_unknown_prompt_or_version(prompts):
    with pytest.raises(PromptNotFoundError):
        prompts.get("nope")
    with pytest.raises(PromptNotFoundError):
        prompts.get("rag_answer", "v99")


def test_custom_dir_and_default_resolution(tmp_path):
    (tmp_path / "greet.yaml").write_text(
        "name: greet\nversions:\n  v1:\n    template: 'hi {name}'\n  v2:\n    template: 'hello {name}'\n",
        encoding="utf-8",
    )
    reg = PromptRegistry(tmp_path)
    assert reg.get("greet").render(name="kim") == "hello kim"  # latest version when no default
    assert reg.get("greet", "v1").render(name="kim") == "hi kim"
