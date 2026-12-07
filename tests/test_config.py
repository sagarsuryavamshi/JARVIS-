"""Tests for J.A.R.V.I.S. configuration and 16 GB memory defaults."""

import pytest
from pydantic import ValidationError

from jarvis.config import Settings


def test_default_settings_are_local_and_16gb_tuned() -> None:
    settings = Settings()
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.ollama_num_ctx == 8192
    assert settings.max_history_tokens == 6000
    assert settings.think is False


def test_external_ollama_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(ollama_base_url="https://api.openai.com/v1")


def test_ollama_options_overrides() -> None:
    settings = Settings()
    opts = settings.ollama_options({"temperature": 0.2, "num_predict": 256, "unknown": 999})
    assert opts["temperature"] == 0.2
    assert opts["num_predict"] == 256
    assert "unknown" not in opts
