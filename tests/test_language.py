"""Tests for explicit language locking.

Background: Whisper's audio language ID confuses Indian languages on short
phone turns (a 1.5 s Kannada clip is transcribed as Telugu, and per-segment
log-probabilities rank the wrong language almost as high), so the agent locks
the caller's language from their own words and then forces STT, LLM and TTS
into it. These tests pin that behaviour.
"""

from __future__ import annotations

import unittest

from calling_agent.language import (
    detect_language_request,
    language_instruction,
    reply_language_ok,
    script_language,
    should_lock_language,
)

KANNADA = "ನಮಸ್ಕಾರ, ನಾನು ರಮೇಶ್, ಕಳೆದ ತಿಂಗಳು ನನ್ನ ಉದ್ಯೋಗ ಹೋಗಿಬಿಟ್ಟಿದೆ"
TELUGU = "నమస్కారం, నేను రమేష్, గత నెలలో నా ఉద్యోగం పోయింది"
TAMIL = "வணக்கம், நான் ரமேஷ், கடந்த மாதம் என் வேலை போய்விட்டது"
HINDI = "नमस्ते, मैं रमेश हूँ, पिछले महीने मेरी नौकरी चली गई"


class TestLanguageRequest(unittest.TestCase):
    """A caller's explicit choice must always be understood."""

    def test_bare_answer_to_the_greeting(self) -> None:
        for text, expected in (
            ("Kannada", "kn"),
            ("kannada please", "kn"),
            ("Telugu", "te"),
            ("Tamil", "ta"),
            ("Hindi.", "hi"),
            ("English", "en"),
            ("Malayalam", "ml"),
        ):
            with self.subTest(text=text):
                self.assertEqual(detect_language_request(text), expected)

    def test_native_script_names(self) -> None:
        for text, expected in (
            ("ಕನ್ನಡ", "kn"),
            ("తెలుగు", "te"),
            ("தமிழ்", "ta"),
            ("हिंदी", "hi"),
            ("മലയാളം", "ml"),
        ):
            with self.subTest(text=text):
                self.assertEqual(detect_language_request(text), expected)

    def test_mid_call_switch(self) -> None:
        self.assertEqual(detect_language_request("can you speak in Kannada"), "kn")
        self.assertEqual(detect_language_request("hindi mein baat karo"), "hi")
        self.assertEqual(detect_language_request("switch to Tamil please"), "ta")
        self.assertEqual(detect_language_request("ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ"), "kn")

    def test_incidental_mention_is_not_a_request(self) -> None:
        # A long sentence that merely mentions a language must not switch the
        # call away from the language the caller is actually speaking.
        self.assertIsNone(
            detect_language_request("I do not know Hindi, my friend only speaks it")
        )
        self.assertIsNone(detect_language_request("ನನಗೆ ಹಿಂದಿ ಗೊತ್ತಿಲ್ಲ"))

    def test_truncated_answer_is_still_understood(self) -> None:
        # Whisper cut a one-word Kannada answer down to "Kann"; that is still a
        # clear choice and must lock the call.
        self.assertEqual(detect_language_request("Kann"), "kn")
        self.assertEqual(detect_language_request("telu"), "te")
        self.assertEqual(detect_language_request("hind"), "hi")
        self.assertEqual(detect_language_request("ಕನ್ನ"), "kn")

    def test_misspelled_answer_is_still_understood(self) -> None:
        # Whisper renders "Kannada" as "Canada" often enough to matter.
        self.assertEqual(detect_language_request("Canada"), "kn")
        self.assertEqual(detect_language_request("Kanada."), "kn")

    def test_ordinary_speech_is_not_a_request(self) -> None:
        self.assertIsNone(detect_language_request("I lost my job last month"))
        self.assertIsNone(detect_language_request(KANNADA))


class TestScriptEvidence(unittest.TestCase):
    """Script evidence must identify the language and its strength."""

    def test_dominant_language(self) -> None:
        self.assertEqual(script_language(KANNADA)[0], "kn")
        self.assertEqual(script_language(TELUGU)[0], "te")
        self.assertEqual(script_language(TAMIL)[0], "ta")
        self.assertEqual(script_language(HINDI)[0], "hi")

    def test_latin_text_has_no_script_evidence(self) -> None:
        self.assertEqual(script_language("namaskara"), (None, 0))


class TestAutoLock(unittest.TestCase):
    """A single short, mis-transcribed clip must not decide the whole call."""

    def test_real_sentence_locks_immediately(self) -> None:
        language, evidence = script_language(KANNADA)
        self.assertTrue(should_lock_language(language, evidence, votes=1))

    def test_one_short_clip_does_not_lock(self) -> None:
        # Whisper writes ~1.5 s of Kannada as Telugu: around 18 characters.
        language, evidence = script_language("నముస్కారా నాను రమేస్తు")
        self.assertFalse(should_lock_language(language, evidence, votes=1))

    def test_two_agreeing_short_turns_lock(self) -> None:
        language, evidence = script_language("నముస్కారా నాను రమేస్తు")
        self.assertTrue(should_lock_language(language, evidence, votes=2))

    def test_tiny_fragment_never_locks(self) -> None:
        language, evidence = script_language("సరీ")
        self.assertFalse(should_lock_language(language, evidence, votes=9))

    def test_no_language_never_locks(self) -> None:
        self.assertFalse(should_lock_language(None, 0, votes=9))


class TestReplyLanguageCheck(unittest.TestCase):
    """A reply in the wrong language must be caught, not spoken."""

    def test_english_answer_to_indic_caller_is_rejected(self) -> None:
        english = "I am really sorry to hear that, let me help you with a plan."
        for language in ("kn", "te", "ta", "hi", "ml"):
            with self.subTest(language=language):
                self.assertFalse(reply_language_ok(english, language))

    def test_wrong_indic_language_is_rejected(self) -> None:
        self.assertFalse(reply_language_ok(TELUGU, "kn"))
        self.assertFalse(reply_language_ok(KANNADA, "te"))
        self.assertFalse(reply_language_ok(HINDI, "ta"))

    def test_correct_reply_passes(self) -> None:
        self.assertTrue(reply_language_ok(KANNADA, "kn"))
        self.assertTrue(reply_language_ok(TELUGU, "te"))
        self.assertTrue(reply_language_ok(TAMIL, "ta"))
        self.assertTrue(reply_language_ok(HINDI, "hi"))
        self.assertTrue(reply_language_ok("Yes, that works well for you.", "en"))

    def test_loanwords_do_not_fail_a_good_reply(self) -> None:
        # Indians say "EMI" and "account" in English inside a Kannada sentence.
        mixed = "ಸರಿ, ನಿಮ್ಮ EMI payment plan ನಾನು ನೋಡುತ್ತೇನೆ."
        self.assertTrue(reply_language_ok(mixed, "kn"))

    def test_short_acknowledgement_is_allowed(self) -> None:
        self.assertTrue(reply_language_ok("ಸರಿ.", "kn"))
        self.assertTrue(reply_language_ok("OK.", "kn"))


class TestInstruction(unittest.TestCase):
    def test_locked_instruction_names_the_language(self) -> None:
        text = language_instruction("kn", locked=True)
        self.assertIn("Kannada", text)
        self.assertIn("native script", text)
        self.assertIn("chosen", text)

    def test_unlocked_instruction_still_names_the_language(self) -> None:
        self.assertIn("Telugu", language_instruction("te", locked=False))


if __name__ == "__main__":
    unittest.main()
