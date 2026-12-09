import os

import pytest

from rag_lab.generation.env import load_env
from rag_lab.generation.llm import make_generator


def test_env_file_sets_variables_and_skips_comments(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_KEY", raising=False)
    monkeypatch.delenv("DEMO_OTHER", raising=False)
    file = tmp_path / ".env"
    file.write_text('# comment\n\nDEMO_KEY="abc"\nDEMO_OTHER = x=y\n', "utf-8")

    load_env(file)

    assert os.environ["DEMO_KEY"] == "abc"  # quotes removed
    assert os.environ["DEMO_OTHER"] == "x=y"  # only the first = splits
    monkeypatch.delenv("DEMO_KEY")
    monkeypatch.delenv("DEMO_OTHER")


def test_env_file_does_not_overwrite_existing_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_KEY", "from-shell")
    file = tmp_path / ".env"
    file.write_text("DEMO_KEY=from-file\n", "utf-8")
    load_env(file)
    assert os.environ["DEMO_KEY"] == "from-shell"


def test_missing_env_file_is_fine(tmp_path):
    load_env(tmp_path / "nope.env")


def test_unknown_provider_is_rejected_with_the_choices():
    with pytest.raises(ValueError, match="gemini, claude, openai"):
        make_generator({"LLM_PROVIDER": "banana"})


def test_missing_provider_is_rejected():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        make_generator({})


def test_missing_key_names_the_variable_to_set():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        make_generator({"LLM_PROVIDER": "gemini"})
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        make_generator({"LLM_PROVIDER": "claude"})
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_generator({"LLM_PROVIDER": "openai"})
