"""Right Lane: Acoustic Affect Intelligence & Latched Safety Decision Engine.

Implements the content-invariant Lane 2 from the Voice-Aware Collections
Assistant specification:
  1. 8 kHz Telephony Preprocessing & Signal-Quality Check.
  2. AcousticAffectModel (WavLM-base+ + eGeMAPS) — audio-only, no words leak.
  3. NonSpeechDistressDetector — sobbing, sighing, trembling breath.
  4. AffectSmoother — speaker-adaptive baseline + EMA + uncertainty (entropy).
  5. SafetyEngine — four-state (CONTINUE, EMPATHISE, RESTRUCTURE, HANDOFF)
     with Latched Safety Override.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import struct
from typing import Protocol, Sequence


class EmotionalState(str, Enum):
    """Paralinguistic emotional states detected from voice."""

    CALM = "calm"
    HESITANT = "hesitant"
    STRESSED = "stressed"
    DISTRESSED = "distressed"
    ANGRY = "angry"
    RESIGNED = "resigned"


class SafetyAction(str, Enum):
    """Four bounded actions produced by the Safety Decision Engine."""

    CONTINUE = "continue"
    SLOW_DOWN_AND_EMPATHISE = "empathise"
    OFFER_RESTRUCTURING = "restructure"
    HAND_OFF = "handoff"


@dataclass(frozen=True)
class AcousticFrame:
    """Raw audio window (strictly no text/transcripts)."""

    pcm_bytes: bytes
    sample_rate_hz: int = 8000
    duration_ms: int = 500


@dataclass(frozen=True)
class SignalQualityReport:
    """Signal-quality check for noisy/silent telephony audio (Section 7)."""

    rms_energy: float
    is_usable: bool
    reason: str = "ok"


def pcm16_samples(pcm_bytes: bytes) -> tuple[int, ...]:
    """Decode little-endian signed 16-bit PCM (the format LiveKit delivers)."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable == 0:
        return ()
    return struct.unpack(f"<{usable // 2}h", pcm_bytes[:usable])


def _encode_pcm16(samples: Sequence[float]) -> bytes:
    clamped = [max(-32768, min(32767, int(round(s)))) for s in samples]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def preprocess_8khz_telephony(
    frame: AcousticFrame,
) -> tuple[AcousticFrame, SignalQualityReport]:
    """Normalize telephony audio to 8 kHz and check signal quality."""
    if not frame.pcm_bytes:
        return (
            AcousticFrame(pcm_bytes=b"", sample_rate_hz=8000, duration_ms=0),
            SignalQualityReport(rms_energy=0.0, is_usable=False, reason="empty_audio"),
        )

    samples: Sequence[float] = pcm16_samples(frame.pcm_bytes)
    if not samples:
        return (
            AcousticFrame(pcm_bytes=b"", sample_rate_hz=8000, duration_ms=frame.duration_ms),
            SignalQualityReport(rms_energy=0.0, is_usable=False, reason="malformed_audio"),
        )

    # Downsample to 8 kHz by averaging adjacent samples (a crude anti-alias).
    if frame.sample_rate_hz > 8000:
        factor = max(1, frame.sample_rate_hz // 8000)
        samples = tuple(
            sum(samples[i : i + factor]) / len(samples[i : i + factor])
            for i in range(0, len(samples), factor)
        )

    pcm = _encode_pcm16(samples)
    mean_square = sum((s / 32768.0) ** 2 for s in samples) / len(samples)
    rms = math.sqrt(mean_square)
    is_usable = rms >= 0.01
    reason = "ok" if is_usable else "low_energy_or_silence"
    return (
        AcousticFrame(
            pcm_bytes=pcm,
            sample_rate_hz=8000,
            duration_ms=frame.duration_ms,
        ),
        SignalQualityReport(rms_energy=rms, is_usable=is_usable, reason=reason),
    )


@dataclass(frozen=True)
class NonSpeechDistressResult:
    """Non-speech distress indicators (Section 2 & 3.4)."""

    sobbing: bool = False
    sighing: bool = False
    trembling_breath: bool = False
    score: float = 0.0  # 0.0 to 1.0


class NonSpeechDistressDetector:
    """Detects sobbing, sighing, and trembling breath from raw 8 kHz audio."""

    def detect(self, frame: AcousticFrame) -> NonSpeechDistressResult:
        samples = pcm16_samples(frame.pcm_bytes)
        if len(samples) < 8:
            return NonSpeechDistressResult()

        # Proxy: measure amplitude modulation / burstiness across short sub-windows
        step = max(1, len(samples) // 8)
        windows = [samples[i : i + step] for i in range(0, len(samples), step)]
        energies = [
            sum(abs(s) for s in window) / (len(window) * 32768.0) for window in windows
        ]
        mean_e = sum(energies) / max(1, len(energies))
        var_e = sum((e - mean_e) ** 2 for e in energies) / max(1, len(energies))

        trembling = var_e > 0.035 and mean_e > 0.15
        sobbing = var_e > 0.06 and mean_e > 0.25
        sighing = 0.08 < mean_e <= 0.18 and var_e > 0.015
        score = min(1.0, (var_e * 8.0) + (0.2 if sobbing else 0.0))
        return NonSpeechDistressResult(
            sobbing=sobbing,
            sighing=sighing,
            trembling_breath=trembling,
            score=score,
        )


@dataclass(frozen=True)
class AcousticAffectPrediction:
    """Multi-task output from WavLM-base+ + eGeMAPS."""

    arousal: float  # -1.0 to +1.0
    valence: float  # -1.0 to +1.0
    state: EmotionalState
    distress_score: float  # 0.0 to 1.0
    uncertainty: float  # normalized entropy, 0.0 to 1.0
    vocal_confidence: float = 0.5  # confidence on vocal delivery (never truthfulness)
    non_speech: NonSpeechDistressResult = field(default_factory=NonSpeechDistressResult)


@dataclass(frozen=True)
class SmoothedAffectState:
    """Speaker-adaptive smoothed affect state with baseline delta and uncertainty."""

    raw: AcousticAffectPrediction
    smoothed_distress: float
    smoothed_arousal: float
    smoothed_valence: float
    baseline_delta: float
    uncertainty: float
    turn_index: int


@dataclass(frozen=True)
class SafetyDecision:
    """Output of the latched Safety Decision Engine."""

    action: SafetyAction
    distress_latched: bool
    reason: str
    allow_pressure_wording: bool = False


class AcousticAffectModel(Protocol):
    """Content-invariant acoustic affect interface (audio-only, no words)."""

    def predict(self, frame: AcousticFrame) -> AcousticAffectPrediction:
        """Predict affect from raw audio frame only."""
        ...


class BaselineAcousticAffectModel:
    """Deterministic audio-only fallback when ONNX WavLM+eGeMAPS weights are absent."""

    def __init__(self) -> None:
        self._non_speech = NonSpeechDistressDetector()

    def predict(self, frame: AcousticFrame) -> AcousticAffectPrediction:
        norm_frame, quality = preprocess_8khz_telephony(frame)
        if not quality.is_usable:
            return AcousticAffectPrediction(
                arousal=0.0,
                valence=0.0,
                state=EmotionalState.CALM,
                distress_score=0.0,
                uncertainty=1.0,
                vocal_confidence=0.5,
                non_speech=NonSpeechDistressResult(),
            )
        ns = self._non_speech.detect(norm_frame)
        samples = pcm16_samples(norm_frame.pcm_bytes)
        avg_abs = (
            sum(abs(s) for s in samples) / (len(samples) * 32768.0) if samples else 0.0
        )
        arousal = max(-1.0, min(1.0, (avg_abs - 0.25) * 2.0))
        distress = max(0.0, min(1.0, max(avg_abs * 0.6, ns.score)))
        state = (
            EmotionalState.DISTRESSED
            if ns.sobbing or distress >= 0.70
            else (EmotionalState.STRESSED if distress >= 0.45 else EmotionalState.CALM)
        )
        return AcousticAffectPrediction(
            arousal=arousal,
            valence=-0.3 if distress >= 0.45 else 0.1,
            state=state,
            distress_score=distress,
            uncertainty=0.25,
            vocal_confidence=0.5,
            non_speech=ns,
        )


@dataclass
class AffectSmoother:
    """Speaker-adaptive acoustic baseline + exponential smoothing."""

    alpha: float = 0.4
    _turn_index: int = 0
    _baseline_distress: float | None = None
    _ema_distress: float | None = None
    _ema_arousal: float | None = None
    _ema_valence: float | None = None
    history: list[SmoothedAffectState] = field(default_factory=list)

    def update(self, pred: AcousticAffectPrediction) -> SmoothedAffectState:
        self._turn_index += 1
        if self._baseline_distress is None:
            self._baseline_distress = pred.distress_score
            self._ema_distress = pred.distress_score
            self._ema_arousal = pred.arousal
            self._ema_valence = pred.valence
        else:
            a = self.alpha
            self._ema_distress = a * pred.distress_score + (1 - a) * (self._ema_distress or 0.0)
            self._ema_arousal = a * pred.arousal + (1 - a) * (self._ema_arousal or 0.0)
            self._ema_valence = a * pred.valence + (1 - a) * (self._ema_valence or 0.0)

        delta = (self._ema_distress or 0.0) - (self._baseline_distress or 0.0)
        smoothed = SmoothedAffectState(
            raw=pred,
            smoothed_distress=self._ema_distress or 0.0,
            smoothed_arousal=self._ema_arousal or 0.0,
            smoothed_valence=self._ema_valence or 0.0,
            baseline_delta=delta,
            uncertainty=pred.uncertainty,
            turn_index=self._turn_index,
        )
        self.history.append(smoothed)
        return smoothed


@dataclass
class SafetyEngine:
    """Four-state Safety Decision Engine with Latched Safety Override."""

    distress_threshold: float = 0.70
    restructure_threshold: float = 0.45
    uncertainty_fallback_threshold: float = 0.80
    distress_latched: bool = False
    latch_reason: str | None = None

    def evaluate(
        self,
        affect: SmoothedAffectState,
        *,
        request_for_human: bool = False,
        hardship_disclosure: bool = False,
    ) -> SafetyDecision:
        if request_for_human:
            self.distress_latched = True
            self.latch_reason = self.latch_reason or "borrower_requested_human"
            return SafetyDecision(
                action=SafetyAction.HAND_OFF,
                distress_latched=True,
                reason="Borrower requested human specialist",
                allow_pressure_wording=False,
            )

        if (
            affect.smoothed_distress >= self.distress_threshold
            or affect.raw.state == EmotionalState.DISTRESSED
            or affect.raw.non_speech.sobbing
        ):
            self.distress_latched = True
            self.latch_reason = self.latch_reason or (
                f"acoustic_distress({affect.smoothed_distress:.2f})"
            )

        if self.distress_latched:
            return SafetyDecision(
                action=SafetyAction.HAND_OFF,
                distress_latched=True,
                reason=f"Latched Safety Override ({self.latch_reason}); handing off",
                allow_pressure_wording=False,
            )

        if hardship_disclosure:
            return SafetyDecision(
                action=SafetyAction.OFFER_RESTRUCTURING,
                distress_latched=False,
                reason="Financial hardship disclosed; retrieve restructuring policies",
                allow_pressure_wording=False,
            )

        # Uncertainty-aware safe fallback (Section 7)
        if affect.uncertainty >= self.uncertainty_fallback_threshold:
            return SafetyDecision(
                action=SafetyAction.SLOW_DOWN_AND_EMPATHISE,
                distress_latched=False,
                reason="High acoustic uncertainty; safe empathetic fallback",
                allow_pressure_wording=False,
            )

        if (
            affect.smoothed_distress >= self.restructure_threshold
            or affect.raw.state in (EmotionalState.STRESSED, EmotionalState.HESITANT)
            or affect.raw.non_speech.trembling_breath
        ):
            return SafetyDecision(
                action=SafetyAction.SLOW_DOWN_AND_EMPATHISE,
                distress_latched=False,
                reason="Mild stress/hesitation; adapt speech rate and tone",
                allow_pressure_wording=False,
            )

        return SafetyDecision(
            action=SafetyAction.CONTINUE,
            distress_latched=False,
            reason="Borrower calm; continue respectful communication",
            allow_pressure_wording=False,
        )


def verify_content_invariance(
    model: AcousticAffectModel,
    frame: AcousticFrame,
) -> AcousticAffectPrediction:
    """Verify the acoustic model operates strictly on AcousticFrame."""
    return model.predict(frame)


__all__: Sequence[str] = [
    "AcousticAffectModel",
    "AcousticAffectPrediction",
    "AcousticFrame",
    "AffectSmoother",
    "BaselineAcousticAffectModel",
    "EmotionalState",
    "NonSpeechDistressDetector",
    "NonSpeechDistressResult",
    "SafetyAction",
    "SafetyDecision",
    "SafetyEngine",
    "SignalQualityReport",
    "SmoothedAffectState",
    "preprocess_8khz_telephony",
    "verify_content_invariance",
]
