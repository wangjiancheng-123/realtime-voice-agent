from app import pop_tts_segment


def test_strong_punctuation_splits_after_minimum_length():
    segment, remaining = pop_tts_segment("今天天气真的非常不错。我们出去走走。")

    assert segment == "今天天气真的非常不错。"
    assert remaining == "我们出去走走。"


def test_short_sentence_waits_for_more_text():
    segment, remaining = pop_tts_segment("好的。")

    assert segment is None
    assert remaining == "好的。"


def test_long_unpunctuated_text_is_forced_to_split():
    text = "这" * 40

    segment, remaining = pop_tts_segment(text)

    assert segment == "这" * 35
    assert remaining == "这" * 5
