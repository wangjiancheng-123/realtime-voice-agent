from conversation.service import ConversationService
from conversation.session import SessionState


def test_history_is_bounded_to_configured_message_count():
    session = SessionState("test", max_history_messages=3)
    service = ConversationService()

    service.add_user_message(session, "一")
    service.add_assistant_message(session, "二")
    service.add_user_message(session, "三")
    service.add_assistant_message(session, "四")

    assert [item["content"] for item in session.history] == ["二", "三", "四"]


def test_reset_turn_preserves_history_and_clears_audio_state():
    session = SessionState("test")
    session.history.append({"role": "user", "content": "保留"})
    session.speech_buffer.extend(b"audio")
    session.speech_count = 2
    session.silence_count = 3

    session.reset_turn()

    assert session.history == [{"role": "user", "content": "保留"}]
    assert session.speech_buffer == bytearray()
    assert session.speech_count == 0
    assert session.silence_count == 0
