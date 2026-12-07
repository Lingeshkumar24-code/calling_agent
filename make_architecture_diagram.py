#!/usr/bin/env python3
"""Generate a clean, non-overlapping architecture diagram (PNG + PDF) for the
Voice-Aware Collections Assistant (Problem 1: Paralinguistic State Detection).

Uses dedicated left/right routing gutters so zero arrows cross any boxes.
"""

from __future__ import annotations

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Palette matching the Final Architecture specification
INFRA = "#f3f4f6"
INFRA_EDGE = "#4b5563"
PERCEPT = "#ede9fe"
PERCEPT_EDGE = "#6d28d9"
DECISION = "#ccfbf1"
DECISION_EDGE = "#0f766e"
SAFETY = "#fef3c7"
SAFETY_EDGE = "#b45309"
TEXT_DARK = "#111827"
TEXT_MUTED = "#4b5563"
ARROW_MAIN = "#374151"
ARROW_BUS = "#6b7280"
ARROW_RETURN = "#0f766e"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    *,
    lw: float = 1.6,
    title_size: float = 9.5,
    sub_size: float = 8.0,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        mutation_aspect=1,
        zorder=3,
    )
    ax.add_patch(patch)
    wrapped_sub = textwrap.fill(subtitle, width=max(18, int(w * 11)))
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=TEXT_DARK,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        wrapped_sub,
        ha="center",
        va="center",
        fontsize=sub_size,
        color=TEXT_MUTED,
        linespacing=1.2,
        zorder=4,
    )


def draw_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = ARROW_MAIN,
    lw: float = 1.6,
    ls: str = "-",
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
) -> None:
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=2)
    x1, y1 = pts[-2]
    x2, y2 = pts[-1]
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        color=color,
        linestyle=ls,
        shrinkA=0,
        shrinkB=2,
        zorder=2,
    )
    ax.add_patch(a)
    if label and label_pos:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=color,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor=color,
                linewidth=0.7,
            ),
            zorder=5,
        )


def build_diagram(out_dir: str) -> tuple[str, str]:
    fig, ax = plt.subplots(figsize=(16, 12.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    # Header
    ax.text(
        8.0,
        11.88,
        "Global + Indian Multilingual Voice-Aware Collections Architecture",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.text(
        8.0,
        11.55,
        "LiveKit SIP + REA  •  en / hi / kn / ta / te / ml / mr / bn / gu  •  Purple = Perception | Teal = Decision | Amber = Latched Safety | Gray = Infra",
        ha="center",
        va="center",
        fontsize=8.9,
        color=TEXT_MUTED,
    )

    # Row 1: Ingress & Consent Gateway
    draw_box(
        ax,
        1.8,
        10.50,
        12.4,
        0.74,
        "Global Ingress & Consent Gateway",
        "LiveKit SIP (E.164 Twilio/Exotel/Vonage) & WebRTC · AI disclosure · DPDP/GDPR consent",
        INFRA,
        INFRA_EDGE,
    )

    # Row 2: Stream Bus
    draw_box(
        ax,
        1.8,
        9.48,
        12.4,
        0.70,
        "Stream Bus (REA Evidence)",
        "Per-call, ordered, replayable event stream feeding Event Store & Post-Call Report",
        INFRA,
        INFRA_EDGE,
    )

    # Lane container labels
    ax.text(
        4.65,
        9.15,
        "LEFT LANE — WORDS (Content)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PERCEPT_EDGE,
    )
    ax.text(
        11.35,
        9.15,
        "RIGHT LANE — VOICE (Content-Invariant, ≤500 ms CPU)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=SAFETY_EDGE,
    )

    # Row 3: VAD (Left) & Acoustic Affect Model (Right)
    draw_box(
        ax,
        1.8,
        8.12,
        5.7,
        0.82,
        "VAD & Endpointing",
        "Silero VAD · adaptive pause (0.7s default, 1.8s distress)",
        PERCEPT,
        PERCEPT_EDGE,
    )
    draw_box(
        ax,
        8.5,
        8.12,
        5.7,
        0.82,
        "Acoustic Affect Model",
        "WavLM-base+ + eGeMAPS · audio-only (no words leak)",
        PERCEPT,
        PERCEPT_EDGE,
    )

    # Row 4: Streaming ASR (Left) & Smoothing (Right)
    draw_box(
        ax,
        1.8,
        6.98,
        5.7,
        0.82,
        "Multilingual Streaming ASR",
        "Deepgram nova-3 (multi) / Indic faster-whisper",
        PERCEPT,
        PERCEPT_EDGE,
    )
    draw_box(
        ax,
        8.5,
        6.98,
        5.7,
        0.82,
        "Smoothing & Uncertainty",
        "Per-call baseline · EMA smoothing · normalized entropy",
        PERCEPT,
        PERCEPT_EDGE,
    )

    # Row 5: NLP Analysis (Left) & Safety Engine (Right)
    draw_box(
        ax,
        1.8,
        5.84,
        5.7,
        0.82,
        "Multilingual NLP Analysis",
        "Script/Language ID (en, hi, kn, ta, te, mr) · intent · hardship · PTP",
        PERCEPT,
        PERCEPT_EDGE,
    )
    draw_box(
        ax,
        8.5,
        5.84,
        5.7,
        0.82,
        "Safety Engine (Latched)",
        "4 actions: continue · empathise · restructure · hand off",
        SAFETY,
        SAFETY_EDGE,
        lw=2.1,
    )

    # Row 6: Dialogue Manager (Meeting Point)
    draw_box(
        ax,
        1.8,
        4.68,
        12.4,
        0.78,
        "Dialogue Manager (Single Meeting Point)",
        "Combines Left Lane (NLP) + Right Lane (Latched Safety) + turn state before reply drafting",
        DECISION,
        DECISION_EDGE,
        lw=2.0,
    )

    # Row 7: Hybrid RAG, Policy KB, Human Console
    draw_box(
        ax,
        1.8,
        3.44,
        3.7,
        0.84,
        "Hybrid RAG Search",
        "BM25 + dense + rerank",
        DECISION,
        DECISION_EDGE,
    )
    draw_box(
        ax,
        6.15,
        3.44,
        3.7,
        0.84,
        "Policy KB",
        "Versioned compliance clauses",
        INFRA,
        INFRA_EDGE,
    )
    draw_box(
        ax,
        10.5,
        3.44,
        3.7,
        0.84,
        "Human Console",
        "Immediate handoff & live takeover",
        INFRA,
        INFRA_EDGE,
    )

    # Row 8: Reply LLM, Reply Guardrail, Speech Synthesis
    draw_box(
        ax,
        1.8,
        2.22,
        3.7,
        0.84,
        "Reply LLM",
        "Grounded & cited (or abstain)",
        DECISION,
        DECISION_EDGE,
    )
    draw_box(
        ax,
        6.15,
        2.22,
        3.7,
        0.84,
        "Reply Guardrail",
        "No pressure wording · citation check",
        DECISION,
        DECISION_EDGE,
    )
    draw_box(
        ax,
        10.5,
        2.22,
        3.7,
        0.84,
        "Multilingual TTS",
        "Cartesia Sonic-2 / Indic TTS (streamed)",
        DECISION,
        DECISION_EDGE,
    )

    # Row 9: Floor Controller
    draw_box(
        ax,
        10.5,
        1.22,
        3.7,
        0.68,
        "Floor Controller",
        "Barge-in stops TTS ≤200 ms",
        DECISION,
        DECISION_EDGE,
    )

    # Row 10: REA Event Store, Report Generator, Report Archive
    draw_box(
        ax,
        1.8,
        0.22,
        3.7,
        0.72,
        "Durable Event Store",
        "Append-only JSONL / Postgres · raw audio off",
        INFRA,
        INFRA_EDGE,
    )
    draw_box(
        ax,
        6.15,
        0.22,
        3.7,
        0.72,
        "Report Generator",
        "Post-call audit & affect timeline",
        INFRA,
        INFRA_EDGE,
    )
    draw_box(
        ax,
        10.5,
        0.22,
        3.7,
        0.72,
        "Report Archive",
        "PDF · JSON · dashboard",
        INFRA,
        INFRA_EDGE,
    )

    # ================= ARROWS (ZERO CROSSINGS) =================
    # Ingress -> Stream Bus
    draw_arrow(ax, [(8.0, 10.50), (8.0, 10.18)])

    # Stream Bus -> Left & Right Lanes
    draw_arrow(ax, [(4.65, 9.48), (4.65, 8.94)])
    draw_arrow(ax, [(11.35, 9.48), (11.35, 8.94)])

    # Left lane vertical chain
    draw_arrow(ax, [(4.65, 8.12), (4.65, 7.80)])
    draw_arrow(ax, [(4.65, 6.98), (4.65, 6.66)])

    # Right lane vertical chain
    draw_arrow(ax, [(11.35, 8.12), (11.35, 7.80)])
    draw_arrow(ax, [(11.35, 6.98), (11.35, 6.66)])

    # NLP -> Safety Engine (human request / hardship only)
    draw_arrow(
        ax,
        [(7.5, 6.25), (8.5, 6.25)],
        label="human req",
        label_pos=(8.0, 6.50),
    )

    # Both lanes -> Dialogue Manager
    draw_arrow(ax, [(4.65, 5.84), (4.65, 5.46)])
    draw_arrow(ax, [(11.35, 5.84), (11.35, 5.46)])

    # Dialogue Manager -> Hybrid RAG & Human Console
    draw_arrow(ax, [(3.65, 4.68), (3.65, 4.28)])
    draw_arrow(
        ax,
        [(12.35, 4.68), (12.35, 4.28)],
        color=SAFETY_EDGE,
        label="handoff",
        label_pos=(13.15, 4.48),
    )

    # Policy KB -> Hybrid RAG
    draw_arrow(ax, [(6.15, 3.86), (5.50, 3.86)])

    # Hybrid RAG -> Reply LLM -> Reply Guardrail -> Speech Synthesis -> Floor Controller
    draw_arrow(ax, [(3.65, 3.44), (3.65, 3.06)])
    draw_arrow(ax, [(5.50, 2.64), (6.15, 2.64)])
    draw_arrow(ax, [(9.85, 2.64), (10.50, 2.64)])
    draw_arrow(ax, [(12.35, 2.22), (12.35, 1.90)])

    # Left gutter: Stream Bus -> Event Store -> Report Generator -> Report Archive
    draw_arrow(
        ax,
        [(1.8, 9.83), (0.85, 9.83), (0.85, 0.58), (1.8, 0.58)],
        color=ARROW_BUS,
        ls="--",
        label="REA events",
        label_pos=(0.85, 5.15),
    )
    draw_arrow(ax, [(5.50, 0.58), (6.15, 0.58)], color=ARROW_BUS)
    draw_arrow(ax, [(9.85, 0.58), (10.50, 0.58)], color=ARROW_BUS)

    # Right gutter: Floor Controller -> Ingress Gateway (streamed audio out)
    draw_arrow(
        ax,
        [(14.2, 1.56), (15.15, 1.56), (15.15, 10.87), (14.2, 10.87)],
        color=ARROW_RETURN,
        lw=1.9,
        label="audio out",
        label_pos=(15.15, 6.25),
    )

    png_path = os.path.join(out_dir, "ARCHITECTURE.png")
    pdf_path = os.path.join(out_dir, "ARCHITECTURE_DIAGRAM.pdf")
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    png, pdf = build_diagram(out)
    print(f"Generated {png} and {pdf}")
