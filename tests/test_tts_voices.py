"""Script-aware Indian voice selection (no network calls)."""

from calling_agent.tts_edge import EdgeTTS, _script_of


def test_script_detection():
    assert _script_of("Hello, how can I help you?") == "latin"
    assert _script_of("आपका भुगतान बाकी है") == "deva"
    assert _script_of("இந்த மாதம் பணம் கட்ட முடியாது") == "taml"
    assert _script_of("ಈ ತಿಂಗಳು ಹಣ ಕೊಡಲು ಆಗುವುದಿಲ್ಲ") == "knda"
    assert _script_of("ఈ నెల డబ్బు చెల్లించలేను") == "telu"
    # Mixed Hinglish keeps the dominant script.
    assert _script_of("Sir, मैं इस महीने पूरा पैसा नहीं दे पाऊंगा") == "deva"


def test_voice_switches_with_script_and_keeps_gender():
    female = EdgeTTS(voice="en-IN-NeerjaExpressiveNeural")
    assert female.voice_for("Sure, I can help with that.") == "en-IN-NeerjaExpressiveNeural"
    assert female.voice_for("मैं आपकी मदद कर सकती हूँ।") == "hi-IN-SwaraNeural"
    assert female.voice_for("நான் உதவுகிறேன்") == "ta-IN-PallaviNeural"

    male = EdgeTTS(voice="en-IN-PrabhatNeural")
    assert male.voice_for("Sure, I can help with that.") == "en-IN-PrabhatNeural"
    assert male.voice_for("मैं आपकी मदद कर सकता हूँ।") == "hi-IN-MadhurNeural"


def test_default_voice_is_indian():
    assert EdgeTTS().voice.startswith("en-IN-")
