"""Reply streaming, so TTS starts before the LLM has finished writing."""

from calling_agent.agent import _pop_sentence


def test_splits_a_finished_sentence() -> None:
    sentence, rest = _pop_sentence("Sure sir, we can do that. How much can you pay? ")
    assert sentence is not None and sentence.strip() == "Sure sir, we can do that."
    # The trailing space is kept so the TTS tokenizer sees the boundary.
    assert sentence.endswith(" ")
    assert rest.startswith("How much")


def test_keeps_short_partial_sentence() -> None:
    sentence, rest = _pop_sentence("I can help")
    assert sentence is None
    assert rest == "I can help"


def test_does_not_split_rupee_abbreviation() -> None:
    sentence, rest = _pop_sentence("The amount is Rs. 5000 this month. Shall I send it?")
    assert sentence is not None and sentence.strip() == "The amount is Rs. 5000 this month."
    assert rest.startswith("Shall I")


def test_splits_indic_danda() -> None:
    sentence, rest = _pop_sentence("जी, हम छोटी किस्त कर सकते हैं। आप कितना दे सकते हैं?")
    assert sentence is not None and sentence.strip() == "जी, हम छोटी किस्त कर सकते हैं।"
    assert rest.startswith("आप")


def test_fish_without_key_falls_back_to_keyless_edge() -> None:
    from calling_agent.config import FishSettings, TTSProviderSettings
    from calling_agent.plugins import build_tts
    from calling_agent.tts_edge import EdgeTTS

    tts = build_tts(
        TTSProviderSettings(),
        provider="fish",
        fish=FishSettings(api_key=""),
    )
    assert isinstance(tts, EdgeTTS)


def test_fish_reference_id_is_optional() -> None:
    from calling_agent.config import FishSettings
    from calling_agent.tts_fish import FishTTS

    tts = FishTTS(api_key="k", model="s3-pro-free")
    assert tts.provider == "fish"
    assert tts.model == "s3-pro-free"
    assert FishSettings(api_key="k", reference_id=None).reference_id is None
