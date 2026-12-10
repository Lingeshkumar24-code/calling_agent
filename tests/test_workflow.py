"""Production unit tests for Global + Indian Multilingual Calling Agent."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")),
)

from calling_agent.dialogue import (  # noqa: E402
    AgentWhisperCard,
    DialogueManager,
    FloorController,
    FloorState,
    JSONLEventStore,
    PolicyKB,
    ReplyGuardrail,
    SimpleNLPAnalyzer,
    StreamBus,
    build_whisper_card,
    detect_script_language,
    enforce_reply_guardrail,
    generate_post_call_report,
)
from calling_agent.evaluation import (  # noqa: E402
    DemographicRecord,
    concordance_correlation_coefficient,
    content_invariance_test,
    demographic_parity_report,
    unweighted_average_recall,
)
from calling_agent.paralinguistics import (  # noqa: E402
    AcousticAffectPrediction,
    AcousticFrame,
    AffectSmoother,
    BaselineAcousticAffectModel,
    EmotionalState,
    NonSpeechDistressDetector,
    NonSpeechDistressResult,
    SafetyAction,
    SafetyEngine,
    preprocess_8khz_telephony,
)
from calling_agent.phone import validate_e164  # noqa: E402
from calling_agent.agent import _reply_has_foreign_indic_script  # noqa: E402


class TestProductionVoiceAwareWorkflow(unittest.TestCase):
    def test_content_invariance_audio_only(self) -> None:
        model = BaselineAcousticAffectModel()
        frame = AcousticFrame(pcm_bytes=struct.pack("<160h", *([-2000] * 160)))
        self.assertEqual(model.predict(frame), model.predict(frame))

    def test_safety_engine_latches_on_distress_and_never_unlatches(self) -> None:
        smoother = AffectSmoother(alpha=1.0)
        safety = SafetyEngine(distress_threshold=0.70)

        distressed = smoother.update(
            AcousticAffectPrediction(0.8, -0.8, EmotionalState.DISTRESSED, 0.85, 0.1)
        )
        d1 = safety.evaluate(distressed)
        self.assertTrue(d1.distress_latched)
        self.assertEqual(d1.action, SafetyAction.HAND_OFF)
        self.assertFalse(d1.allow_pressure_wording)

        calm = smoother.update(
            AcousticAffectPrediction(0.0, 0.2, EmotionalState.CALM, 0.05, 0.1)
        )
        d2 = safety.evaluate(calm)
        self.assertTrue(d2.distress_latched)
        self.assertEqual(d2.action, SafetyAction.HAND_OFF)

    def test_indian_multilingual_nlp_and_script_detection(self) -> None:
        analyzer = SimpleNLPAnalyzer()

        # Hindi Devanagari human request
        hi_human = analyzer.analyze("मुझे मैनेजर से बात करनी है")
        self.assertEqual(hi_human.language_id, "hi")
        self.assertTrue(hi_human.request_for_human)

        # Hinglish hardship
        hinglish = analyzer.analyze("meri naukri chali gayi paise nahi hai")
        self.assertEqual(hinglish.language_id, "hi")
        self.assertTrue(hinglish.hardship_disclosure)

        # Kannada hardship
        kn_hardship = analyzer.analyze("ನನಗೆ ಕೆಲಸ ಇಲ್ಲ ಕಷ್ಟ ಇದೆ")
        self.assertEqual(kn_hardship.language_id, "kn")
        self.assertTrue(kn_hardship.hardship_disclosure)

        # Tamil script detection
        self.assertEqual(detect_script_language("நான் நாளை தருகிறேன்"), "ta")
        # Telugu script detection
        self.assertEqual(detect_script_language("నేను రేపు ఇస్తాను"), "te")
        # Mixed scripts choose the language with the most native-script text.
        self.assertEqual(detect_script_language("ನమస్తే తెలుగు తెలుగు"), "te")
        # Latin transliteration can use the recognizer's detected language.
        self.assertEqual(detect_script_language("namaskara", stt_language="kn-IN"), "kn")
        self.assertEqual(detect_script_language("namaskara", stt_language="te"), "te")
        # Whisper's own language ID must NOT override the script the transcript
        # was written in. Measured on the Groq endpoint, a 1.5 s Kannada clip is
        # labelled "te" and written in Telugu script, while a full Kannada
        # sentence scores kn -0.068 vs te -0.079 - i.e. the wrong language looks
        # almost as likely. The script is the only trustworthy signal, so the
        # Telugu transcript below stays Telugu even when the detector says "kn".
        self.assertEqual(detect_script_language("మీరు చెప్పింది", stt_language="kn"), "te")

    def test_reply_script_guard_rejects_wrong_or_mixed_language(self) -> None:
        telugu = "మీరు చెప్పిన విషయం నాకు అర్థమైంది. నేను సహాయం చేస్తాను."
        tamil_with_hindi = "உங்கள் கேள்வி புரிகிறது। मैं आपकी मदद करूँगा।"
        tamil = "உங்கள் கேள்வி புரிகிறது. நான் உதவி செய்கிறேன்."
        self.assertTrue(_reply_has_foreign_indic_script(telugu, "kn"))
        self.assertTrue(_reply_has_foreign_indic_script(tamil_with_hindi, "ta"))
        self.assertFalse(_reply_has_foreign_indic_script(tamil, "ta"))

    def test_multilingual_policy_kb_and_pre_tts_guardrail(self) -> None:
        kb = PolicyKB()
        hi_clauses = kb.hybrid_search("तनाव या मानव प्रतिनिधि", language="hi", min_confidence=0.1)
        self.assertTrue(any(c.clause_id == "POL-HANDOFF-03-HI" for c in hi_clauses))

        smoother = AffectSmoother(alpha=1.0)
        calm = smoother.update(
            AcousticAffectPrediction(0.0, 0.0, EmotionalState.CALM, 0.1, 0.1)
        )
        safety = SafetyEngine().evaluate(calm)
        reply, allowed, _ = enforce_reply_guardrail(
            "Pay now or we will take legal action!", ["POL-PTP-04"], safety
        )
        self.assertFalse(allowed)
        self.assertNotIn("legal action", reply.lower())

        # Safe substitutions must retain the caller's language.
        reply, allowed, _ = enforce_reply_guardrail(
            "Pay now or face legal action!", [], safety, language="kn"
        )
        self.assertFalse(allowed)
        self.assertIn("ನಿಮ್ಮ", reply)

    def test_durable_jsonl_event_store_and_post_call_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = JSONLEventStore(base_dir=tmpdir)
            bus = StreamBus(call_id="call-in-9198", store=store)
            dm = DialogueManager(kb=PolicyKB(), bus=bus)

            nlp = SimpleNLPAnalyzer().analyze("Please transfer me to a human representative.")
            smoother = AffectSmoother(alpha=1.0)
            affect = smoother.update(
                AcousticAffectPrediction(0.2, -0.2, EmotionalState.CALM, 0.2, 0.1)
            )
            safety = SafetyEngine().evaluate(affect, request_for_human=nlp.request_for_human)
            dm.process_turn(nlp, affect, safety)

            loaded = store.load("call-in-9198")
            self.assertGreaterEqual(len(loaded), 1)
            bus.publish(
                "reply_guardrail.out",
                {"passed": False, "reason": "Blocked: missing citation", "cited_clauses": []},
            )
            report = generate_post_call_report(bus)
            self.assertTrue(report["handoff_triggered"])
            self.assertIn("en", report["languages_detected"])
            self.assertEqual(report["guardrail_blocks"], 1)

    def test_floor_controller_and_e164_validation(self) -> None:
        floor = FloorController(default_silence_s=0.7, distress_silence_s=1.8)
        floor.state = FloorState.SPEAKING
        floor.on_barge_in()
        self.assertEqual(floor.state, FloorState.LISTENING)
        self.assertEqual(floor.barge_in_count, 1)

        self.assertEqual(validate_e164("+919876543210"), "+919876543210")
        self.assertEqual(validate_e164("+14155550100"), "+14155550100")
        with self.assertRaises(ValueError):
            validate_e164("9876543210")

    def test_8khz_preprocessing_and_non_speech_distress(self) -> None:
        # LiveKit delivers signed 16-bit PCM; digital silence is all-zero samples.
        silent_frame = AcousticFrame(
            pcm_bytes=struct.pack("<160h", *([0] * 160)), sample_rate_hz=16000
        )
        norm_silent, q_silent = preprocess_8khz_telephony(silent_frame)
        self.assertEqual(norm_silent.sample_rate_hz, 8000)
        self.assertFalse(q_silent.is_usable)

        # Bursty/trembling waveform across sub-windows triggers non-speech distress.
        bursty_samples: list[int] = []
        for block in range(8):
            amplitude = 24576 if block % 2 == 0 else 0
            bursty_samples.extend([amplitude] * 40)
        bursty = struct.pack("<320h", *bursty_samples)
        ns = NonSpeechDistressDetector().detect(AcousticFrame(pcm_bytes=bursty))
        self.assertGreater(ns.score, 0.4)
        self.assertTrue(ns.trembling_breath)

    def test_whisper_card_and_section6_evaluation_metrics(self) -> None:
        nlp = SimpleNLPAnalyzer().analyze("meri naukri chali gayi", language_id="hi")
        smoother = AffectSmoother(alpha=1.0)
        affect = smoother.update(
            AcousticAffectPrediction(
                0.7,
                -0.7,
                EmotionalState.DISTRESSED,
                0.8,
                0.1,
                non_speech=NonSpeechDistressResult(sobbing=True, score=0.8),
            )
        )
        safety = SafetyEngine().evaluate(affect, hardship_disclosure=nlp.hardship_disclosure)
        card = build_whisper_card("call-99", nlp, affect, safety, ["POL-HANDOFF-03"])
        self.assertIsInstance(card, AgentWhisperCard)
        self.assertEqual(card.borrower_language, "hi")
        self.assertIn("sobbing", card.distress_indicators)

        # CCC & UAR & Content-Invariance & Demographic Parity
        self.assertAlmostEqual(
            concordance_correlation_coefficient([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]), 1.0
        )
        self.assertAlmostEqual(
            unweighted_average_recall(["calm", "distressed"], ["calm", "distressed"]), 1.0
        )
        parity = demographic_parity_report(
            [
                DemographicRecord("hi", "calm", "calm"),
                DemographicRecord("kn", "distressed", "distressed"),
            ]
        )
        self.assertEqual(parity, {"hi": 1.0, "kn": 1.0})

        calm_f = AcousticFrame(pcm_bytes=struct.pack("<160h", *([800] * 160)))
        dist_samples: list[int] = []
        for block in range(8):
            amplitude = 24000 if block % 2 == 0 else 0
            dist_samples.extend([amplitude] * 20)
        dist_f = AcousticFrame(pcm_bytes=struct.pack("<160h", *dist_samples))
        ci = content_invariance_test(BaselineAcousticAffectModel(), calm_f, dist_f, min_delta=0.1)
        self.assertTrue(ci.passed)


if __name__ == "__main__":
    unittest.main()
