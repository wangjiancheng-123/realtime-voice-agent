import os
from dataclasses import dataclass


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True)
class Settings:
    dashscope_api_key: str | None
    llm_model: str
    whisper_model: str
    max_history_messages: int
    max_utterance_seconds: int
    max_audio_message_bytes: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
            llm_model=os.getenv("LLM_MODEL", "qwen-turbo"),
            whisper_model=os.getenv("WHISPER_MODEL", "small"),
            max_history_messages=_positive_int("MAX_HISTORY_MESSAGES", 12),
            max_utterance_seconds=_positive_int("MAX_UTTERANCE_SECONDS", 30),
            max_audio_message_bytes=_positive_int("MAX_AUDIO_MESSAGE_BYTES", 65536),
        )
