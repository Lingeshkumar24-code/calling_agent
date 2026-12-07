"""Section 6 Evaluation Plan Metrics: CCC, UAR, Content-Invariance, Demographic Parity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .paralinguistics import AcousticAffectModel, AcousticFrame


def concordance_correlation_coefficient(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> float:
    """Compute Lin's Concordance Correlation Coefficient (CCC) for arousal/valence."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    mean_t = sum(y_true) / n
    mean_p = sum(y_pred) / n
    var_t = sum((t - mean_t) ** 2 for t in y_true) / n
    var_p = sum((p - mean_p) ** 2 for p in y_pred) / n
    cov = sum((t - mean_t) * (p - mean_p) for t, p in zip(y_true, y_pred)) / n

    denom = var_t + var_p + (mean_t - mean_p) ** 2
    if denom == 0.0:
        return 1.0
    return (2.0 * cov) / denom


def unweighted_average_recall(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> float:
    """Compute Unweighted Average Recall (UAR) across emotion categories."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    labels = sorted(set(y_true))
    recalls: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        total = sum(1 for t in y_true if t == label)
        recalls.append(tp / total if total > 0 else 0.0)
    return sum(recalls) / len(recalls)


@dataclass(frozen=True)
class ContentInvarianceResult:
    """Compares identical sentences spoken calmly vs. with distress."""

    calm_distress_score: float
    distressed_distress_score: float
    delta: float
    passed: bool


def content_invariance_test(
    model: AcousticAffectModel,
    calm_frame: AcousticFrame,
    distressed_frame: AcousticFrame,
    *,
    min_delta: float = 0.20,
) -> ContentInvarianceResult:
    """Verify predictions respond to vocal delivery rather than transcript meaning."""
    p_calm = model.predict(calm_frame)
    p_dist = model.predict(distressed_frame)
    delta = p_dist.distress_score - p_calm.distress_score
    return ContentInvarianceResult(
        calm_distress_score=p_calm.distress_score,
        distressed_distress_score=p_dist.distress_score,
        delta=delta,
        passed=delta >= min_delta,
    )


@dataclass(frozen=True)
class DemographicRecord:
    group: str  # accent, gender, age, or language group
    y_true: str
    y_pred: str


def demographic_parity_report(
    records: Sequence[DemographicRecord],
) -> dict[str, float]:
    """Evaluate UAR per demographic group to detect accent/language/gender bias."""
    by_group: dict[str, list[DemographicRecord]] = {}
    for rec in records:
        by_group.setdefault(rec.group, []).append(rec)

    return {
        group: unweighted_average_recall(
            [r.y_true for r in grp_recs],
            [r.y_pred for r in grp_recs],
        )
        for group, grp_recs in sorted(by_group.items())
    }


__all__ = [
    "ContentInvarianceResult",
    "DemographicRecord",
    "concordance_correlation_coefficient",
    "content_invariance_test",
    "demographic_parity_report",
    "unweighted_average_recall",
]
