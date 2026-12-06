import pytest

from config import Settings


def test_settings_uses_safe_defaults(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-only-key")
    for name in (
        "LLM_MODEL",
        "WHISPER_MODEL",
        "MAX_HISTORY_MESSAGES",
        "MAX_UTTERANCE_SECONDS",
        "MAX_AUDIO_MESSAGE_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_env()

    assert settings.dashscope_api_key == "test-only-key"
    assert settings.llm_model == "qwen-turbo"
    assert settings.whisper_model == "small"
    assert settings.max_history_messages == 12
    assert settings.max_utterance_seconds == 30
    assert settings.max_audio_message_bytes == 65536


def test_positive_integer_settings_are_validated(monkeypatch):
    monkeypatch.setenv("MAX_UTTERANCE_SECONDS", "0")

    with pytest.raises(RuntimeError, match="greater than zero"):
        Settings.from_env()
