"""Language identification and enforcement for the voice agent.

Why this module exists
----------------------
Whisper's built-in language detector cannot tell Indian languages apart on the
short turns a phone call produces. Measured against the Groq endpoint with the
same Edge neural voices this bot speaks, a 1.5 s Kannada clip is transcribed as
*Telugu* (and an 0.8 s clip as English), and the per-segment log-probabilities
do not separate the languages at all:

    Kannada audio  ->  kn -0.068   te -0.079   hi -0.094   ta -0.153
    Tamil   audio  ->  ml -0.069   ta -0.103   kn -0.100   hi -0.127

So the wrong language can look *more* likely than the right one, and no amount
of post-processing on the transcript can recover it. Picking a language by
scoring hypotheses is therefore not viable, and guessing from the transcript
alone is how a Kannada caller used to hear Telugu.

The reliable approach, used here, is to *lock* the language once and then force
every stage into it:

* the caller names a language ("Kannada", "ಕನ್ನಡ", "speak in Tamil"), or a long
  enough first utterance establishes it unambiguously;
* Whisper is then called with ``language=<lock>`` so its output is written in
  the right script (forcing the language is accurate, only *choosing* it is not);
* the chat model is told, every turn, to answer only in that language;
* the TTS voice is pinned to that language so it cannot flap mid-reply.

Everything in this module is pure text handling, so it is cheap to test.
"""

from __future__ import annotations

import difflib
import re

# Human-readable names used in prompts.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "gu": "Gujarati",
    "mr": "Marathi",
}

# Languages whose script maps one-to-one onto a TTS voice / script range.
LANGUAGE_SCRIPT: dict[str, str] = {
    "en": "latin",
    "hi": "deva",
    "mr": "deva",
    "bn": "beng",
    "gu": "gujr",
    "ta": "taml",
    "te": "telu",
    "kn": "knda",
    "ml": "mlym",
}

# Unicode blocks we can recognise, in the order they are checked.
SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("arab", 0x0600, 0x06FF),
    ("deva", 0x0900, 0x097F),
    ("beng", 0x0980, 0x09FF),
    ("guru", 0x0A00, 0x0A7F),
    ("gujr", 0x0A80, 0x0AFF),
    ("orya", 0x0B00, 0x0B7F),
    ("taml", 0x0B80, 0x0BFF),
    ("telu", 0x0C00, 0x0C7F),
    ("knda", 0x0C80, 0x0CFF),
    ("mlym", 0x0D00, 0x0D7F),
)

# Language names as a caller would actually say or write them, including the
# native script, common English misspellings and the Hindi transliterations
# that Whisper produces for Indic speech.
_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "en": (
        "english", "inglish", "angrezi", "angreji", "अंग्रेज़ी", "अंग्रेजी",
        "ஆங்கிலம்", "ಇಂಗ್ಲಿಷ್", "ఆంగ్లం", "ഇംഗ്ലീഷ്", "ইংরেজি",
    ),
    "hi": (
        "hindi", "hindhi", "हिंदी", "हिन्दी", "இந்தி", "ಹಿಂದಿ", "హిందీ",
        "ഹിന്ദി", "হিন্দি",
    ),
    "ta": (
        "tamil", "tamizh", "thamil", "tamill", "தமிழ்", "தமிழ", "तमिल",
        "ತಮಿಳು", "తమిళం", "തമിഴ്", "তামিল",
    ),
    "te": (
        "telugu", "telgu", "telungu", "తెలుగు", "तेलुगु", "தெலுங்கு",
        "ತೆಲುಗು", "തെലുങ്ക്", "তেলুগু",
    ),
    "kn": (
        "kannada", "kanada", "kannad", "kannadda", "kanaada", "ಕನ್ನಡ",
        "कन्नड़", "कन्नड", "கன்னடம்", "కన్నడ", "കന്നഡ", "কন্নড়",
    ),
    "ml": (
        "malayalam", "malyalam", "malaylam", "മലയാളം", "मलयालम", "மலையாளம்",
        "ಮಲಯಾಳಂ", "మలయాళం", "মালায়ালাম",
    ),
    "bn": ("bengali", "bangla", "বাংলা", "बंगाली", "ಬಂಗಾಳಿ", "బెంగాలీ"),
    "gu": ("gujarati", "gujarathi", "ગુજરાતી", "गुजराती", "ಗುಜರಾತಿ", "గుజరాతీ"),
    "mr": ("marathi", "मराठी", "மராத்தி", "ಮರಾಠಿ", "మరాఠీ"),
}

_ALIAS_TO_CODE: dict[str, str] = {
    alias: code for code, aliases in _NAME_ALIASES.items() for alias in aliases
}

# Words that turn a bare language mention into a request ("speak in Tamil",
# "kannada mein baat karo", "ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ"). A sentence that merely
# mentions a language ("I don't know Hindi") has none of these and is ignored.
_REQUEST_CUES = re.compile(
    r"(speak|talk|reply|answer|switch|change|prefer|choose|use|continue|"
    r"baat|baat\s*karo|bol|bolo|karo|kari|kijiye|chahiye|chahta|"
    r"maat|matlad|matladu|maatadi|pesu|pesunga|"
    r"बात|बोल|चाहिए|चाहता|करो|करिए|"
    r"ಮಾತನಾಡ|ಮಾಡಿ|ಬೇಕು|"
    r"మాట్లాడ|కావాలి|చెయ్యి|"
    r"பேச|வேண்டும்|"
    r"സംസാര|വേണം|"
    r"में|mein|\blo\b|\bla\b|alli|ದಲ್ಲಿ|లో|இல்|യിൽ)",
    re.IGNORECASE,
)

# Minimum Indic characters before a transcript counts as a language vote, and
# before it is trusted on its own. Short clips are exactly where Whisper mixes
# up scripts (a 1.5 s Kannada clip comes back as Telugu), so one short turn can
# never lock the call; either a real sentence or two agreeing short turns can.
_MIN_SCRIPT_EVIDENCE = 10
_LOCK_EVIDENCE = 24
_LOCK_VOTES = 2

# "I don't know Hindi" is not a request to switch to Hindi.
_NEGATION = re.compile(
    r"(don'?t\s+know|do\s+not\s+know|not\s+speak|no\s+hindi|no\s+tamil|"
    r"nahi\s+aata|nahi\s+bol|नहीं\s+आता|नहीं\s+बोल|गೊತ್ತಿಲ್ಲ|ಗೊತ್ತಿಲ್ಲ|"
    r"தெரியாது|తెలియదు|അറിയില്ല)",
    re.IGNORECASE,
)

_LATIN_RE = re.compile(r"[A-Za-z]")


def script_counts(text: str) -> dict[str, int]:
    """Count characters per recognised script (Latin is not counted)."""
    counts: dict[str, int] = {}
    for char in text:
        code = ord(char)
        for name, low, high in SCRIPT_RANGES:
            if low <= code <= high:
                counts[name] = counts.get(name, 0) + 1
                break
    return counts


def script_language(text: str) -> tuple[str | None, int]:
    """Return the dominant Indic language of ``text`` and how many chars it has.

    ``(None, 0)`` means the text carries no Indic script at all (Latin or
    numbers only), which is the ambiguous case Whisper gets wrong most often.
    """
    counts = script_counts(text)
    if not counts:
        return None, 0
    script = max(counts, key=lambda key: counts[key])
    code = next(
        (lang for lang, mapped in LANGUAGE_SCRIPT.items() if mapped == script and lang != "en"),
        None,
    )
    return code, counts[script]


def _normalize(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u0DFF\s]", " ", text.lower())


def detect_language_request(text: str) -> str | None:
    """Return the language the caller explicitly asked for, if any.

    Handles a bare answer to the greeting's language question ("Kannada",
    "ಕನ್ನಡ") as well as mid-call switches ("speak in Tamil", "hindi mein baat
    karo"), while ignoring incidental mentions such as "I don't know Hindi".
    """
    if not text or not text.strip():
        return None
    lowered = _normalize(text)
    found: list[tuple[int, str]] = []
    for alias, code in _ALIAS_TO_CODE.items():
        if alias.isascii():
            pattern = r"\b" + re.escape(alias) + r"\b"
            match = re.search(pattern, lowered)
        else:
            match = re.search(re.escape(alias.lower()), lowered)
        if match:
            found.append((match.start(), code))
    if not found:
        # Whisper truncates or mangles one-word answers ("ಕನ್ನಡ" -> "Kann",
        # "Kannada" -> "Canada"), so accept a distinctive prefix or a close
        # spelling. Four-character words are the floor to avoid matching "can",
        # "tel" and other ordinary fragments.
        for word in re.findall(r"[a-z]{4,}|[\u0900-\u0DFF]{3,}", lowered):
            for alias, code in _ALIAS_TO_CODE.items():
                if word == alias:
                    continue
                if alias.startswith(word) and (len(word) >= 4 or len(word) >= 3 and not word.isascii()):
                    found.append((0, code))
                    break
                if word.isascii() and len(word) >= 5 and alias.isascii():
                    if difflib.SequenceMatcher(None, word, alias).ratio() >= 0.75:
                        found.append((0, code))
                        break
    if not found:
        return None
    if _NEGATION.search(text):
        return None

    words = [word for word in lowered.split() if word]
    cues = bool(_REQUEST_CUES.search(lowered))
    # A short utterance that is basically the language name is a choice.
    if len(words) <= 4:
        return found[0][1]
    if cues:
        return found[0][1]
    return None


def should_lock_language(
    language: str | None, evidence: int, votes: int
) -> bool:
    """Whether this turn's script evidence is strong enough to lock the call.

    ``votes`` is how many turns in a row have produced this language. A real
    sentence (24+ script characters) locks at once; two agreeing short turns
    also lock, which keeps a single mis-transcribed fragment from deciding the
    language for the whole call.
    """
    if not language:
        return False
    if evidence >= _LOCK_EVIDENCE:
        return True
    return evidence >= _MIN_SCRIPT_EVIDENCE and votes >= _LOCK_VOTES


def reply_language_ok(text: str, language: str) -> bool:
    """Whether ``text`` is actually written in ``language``.

    The old check only compared Indian scripts against each other, so a fully
    English answer to a Kannada caller passed straight through. This version
    also rejects an English answer when an Indian language was requested, and a
    single stray script character cannot fail a good reply.
    """
    if not text or not text.strip():
        return False
    counts = script_counts(text)
    indic_total = sum(counts.values())
    latin = len(_LATIN_RE.findall(text))

    if language == "en":
        letters = indic_total + latin
        if letters == 0:
            return True
        return latin / letters >= 0.55

    target_script = LANGUAGE_SCRIPT.get(language)
    if target_script is None:
        return True
    target = counts.get(target_script, 0)

    if indic_total == 0:
        # No Indic script at all: fine for a token like "OK", a failure for a
        # real sentence, which means the model answered in English.
        return latin < 6
    if target < 3:
        return False
    return target / indic_total >= 0.7


def is_confusable_language(language: str | None) -> bool:
    """Languages Whisper routinely confuses with a neighbouring one."""
    return language in {"ta", "te", "kn", "ml", "hi", "bn", "gu"}


def language_instruction(language: str, *, locked: bool) -> str:
    """Directive appended to the system prompt for the current turn."""
    name = LANGUAGE_NAMES.get(language, "English")
    if language == "en":
        base = (
            "CURRENT TURN LANGUAGE: English (en). Reply in natural spoken English. "
            "If the caller switches to an Indian language, switch with them."
        )
    else:
        base = (
            f"CURRENT TURN LANGUAGE: {name} ({language}). "
            f"Write every word of the reply in {name}, in its own native script. "
            f"Do not answer in English and do not use any other Indian language, "
            f"not even for one sentence. Loanwords that Indians normally say in "
            f"English (EMI, account, payment plan) may stay as they are, but the "
            f"grammar and the rest of the sentence must be {name}."
        )
    if locked:
        base += (
            f" The caller has chosen {name} for this call, so stay in {name} "
            "until they ask for something else."
        )
    return base
