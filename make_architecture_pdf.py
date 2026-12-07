#!/usr/bin/env python3
"""Generate a clean, non-overlapping architecture + workflow PDF for the
Debt Collections calling agent with Paralinguistic State Detection from Voice.

Uses REA's Investigate → Evidence → Reconstruct workflow throughout.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

# ---------------------------------------------------------------- palette
LIVEKIT   = "#dbeafe"   # blue - LiveKit cloud
SIP       = "#e0e7ff"   # light blue - SIP/telephony
AGENT     = "#e6f3ee"   # green - agent core
PLUGIN    = "#fce7f3"   # pink - STT/LLM/TTS plugins
PARA      = "#fffbeb"   # amber - paralinguistic detection (core value)
DATA      = "#f3f4f6"   # gray - data/evidence
REA1      = "#fef3c7"   # Investigate
REA2      = "#d1fae5"   # Evidence
REA3      = "#bfdbfe"   # Reconstruct
LINE      = "#111827"
ACCENT    = "#2563eb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})

def box(ax, x, y, w, h, text, facecolor, edgecolor=LINE, fontsize=9.5,
        bold=False, round_=0.06, title=None, title_color="#1f2937"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={round_}",
        linewidth=1.6, edgecolor=edgecolor, facecolor=facecolor, mutation_aspect=1,
    )
    ax.add_patch(p)
    lines = []
    if title:
        lines.append(f"\\n{title}\\n")
    lines.append(textwrap.fill(text, width=max(14, int(w * 30)), break_long_words=False))
    full = "\\n".join(lines)
    ax.text(
        x + w / 2, y + h / 2, full,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#111827", linespacing=1.3,
    )
    return p

def arrow(ax, x1, y1, x2, y2, label=None, color=ACCENT, lw=2.0, ls="-",
          label_offset=(0, 0.025)):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=13, linewidth=lw,
        color=color, linestyle=ls, shrinkA=3, shrinkB=3,
    )
    ax.add_patch(a)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=8,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor=color, linewidth=0.8))

# ================================================================ PAGE 1: System Architecture
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis("off")

ax.text(7, 8.72, "Debt Collections Calling Agent — System Architecture",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#111827")
ax.text(7, 8.42, "Paralinguistic State Detection from Voice  •  REA workflow: Investigate → Evidence → Reconstruct",
        ha="center", va="center", fontsize=9.5, color="#4b5563")

# ================= COLUMN 1: Telephony / SIP (left) =================
box(ax, 0.3, 6.6, 3.0, 1.15, "Caller (Debtor)\nPSTN / mobile phone\nE.164 number", SIP)
box(ax, 0.3, 5.2, 3.0, 1.2, "SIP Trunk Provider\nTwilio / Vonage / Bandwidth\nSIP INVITE → 200 OK", SIP)
box(ax, 0.3, 3.7, 3.0, 1.25, "SIPPhone Adapter\n• route_inbound_to_room\n• place_outbound_call\n• hangup_call\n(provider-specific dispatch)", SIP, bold=True)

# ================= COLUMN 2: LiveKit Cloud =================
box(ax, 3.8, 6.75, 3.4, 1.45, "LiveKit Cloud / Server\nwss://project.livekit.cloud\nJobContext per call\nRoom • Participant • SIP Dispatch", LIVEKIT, bold=True)

box(ax, 3.8, 5.15, 3.4, 1.3, "LiveKit Room\ncall-{callerId}-{timestamp}\nAgent + Debtor participants\nAudio stream shared", LIVEKIT)

# ================= COLUMN 3: Calling Agent Core =================
box(ax, 7.7, 6.7, 3.2, 1.55, "CallingAgent (livekit-agents Agent)\n• on_enter: greet debtor\n• on_user_turn_completed: capture utterance\n• on_agent_reply_completed: log response\n• state: calling_state (idle/listening/speaking)", AGENT, bold=True)

box(ax, 7.7, 5.0, 3.2, 1.5, "AgentSession\nRoomInputOptions / RoomOutputOptions\naudio I/O transport\nreconnect + graceful shutdown", AGENT)

# ================= COLUMN 4: Pipeline Plugins =================
box(ax, 11.4, 7.45, 2.35, 0.75, "Silero VAD\nvoice activity", PLUGIN, fontsize=8.5)
box(ax, 11.4, 6.55, 2.35, 0.75, "Deepgram STT\nspeech → transcript", PLUGIN, fontsize=8.5)
box(ax, 11.4, 5.65, 2.35, 0.75, "OpenAI LLM\ncollection script + reply", PLUGIN, fontsize=8.5)
box(ax, 11.4, 4.75, 2.35, 0.75, "Cartesia TTS\nreply → audio", PLUGIN, fontsize=8.5)

# ================= COLUMN 5: Paralinguistic Detection (CORE) =================
box(ax, 7.7, 2.75, 6.05, 2.05, "Paralinguistic State Detection from Voice (CORE VALUE)\n\nInputs: raw audio + STT transcript per turn\nFeatures: pitch contour, jitter/shimmer, speaking rate,\npause duration, energy, spectral tilt, loudness\n\nOutputs per turn:\n• emotional_state (stress / calm / angry / resigned)\n• willingness_to_pay (high / medium / low)\n• promise_to_pay_detected (bool)\n• risk_score (0-100)\n• collector_coaching_hint\n\nREA Evidence: each turn's paralinguistic trace\nretained with caller + room + timestamp", PARA, bold=True)

# ================= COLUMN 6: Decision / CRM (right) =================
box(ax, 10.3, 0.9, 3.45, 1.55, "Debt Collection Decision Engine\n• willingness-to-pay score\n• risk segmentation\n• next-best-action (payment plan / legal / callback)\n• disposition code (PTP / RPC / DNC / refinance)\n• CRM update (Salesforce / HubSpot)", "#fce7f3", bold=True)

# ================= DATA / EVIDENCE STORE (bottom left) =================
box(ax, 0.3, 0.9, 6.0, 1.55, "REA Evidence Store (per call)\n• audio recording (raw + segmented)\n• STT transcript per turn\n• paralinguistic features + state per turn\n• LLM replies + TTS audio\n• caller identity, room, trunk, timestamps\nRetained for compliance + model retraining", DATA, bold=True)

# ===================== Arrows: Telephony → LiveKit =====================
arrow(ax, 3.35, 7.18, 3.8, 7.18, "SIP INVITE")
arrow(ax, 3.8, 7.18, 5.5, 7.425, "dispatch → room")

# ===================== Arrows: LiveKit → Agent =====================
arrow(ax, 7.2, 7.425, 7.7, 7.425, "audio in")
arrow(ax, 10.9, 7.425, 11.4, 7.425, "VAD")

# ===================== Arrows: Pipeline =====================
arrow(ax, 11.4, 7.45, 11.4, 6.55, "transcript")
arrow(ax, 11.4, 6.55, 11.4, 5.65, "reply")
arrow(ax, 11.4, 5.65, 11.4, 4.75, "audio")
arrow(ax, 10.9, 4.75, 10.9, 7.4, "audio out → debtor", label_offset=(-0.15, 0))

# ===================== Arrows: Agent → Paralinguistic =====================
arrow(ax, 9.3, 6.7, 9.3, 4.8, "raw audio + transcript", color="#b45309")
arrow(ax, 9.3, 4.8, 9.3, 3.4, "paralinguistic state", color="#b45309")

# ===================== Arrows: Paralinguistic → Decision =====================
arrow(ax, 10.7, 3.7, 10.3, 2.45, "state + risk score", color="#b45309")

# ===================== Arrows: Everything → Evidence Store =====================
arrow(ax, 3.9, 6.45, 3.9, 2.45, "retain evidence", color="#6b7280", ls="--")
arrow(ax, 9.3, 5.45, 3.3, 2.45, "retain paralinguistic trace", color="#6b7280", ls="--", label_offset=(-0.5, 0))

# ===================== Footer =====================
ax.text(7, 0.32, "Media: debtor ↔ SIP trunk ↔ LiveKit room ↔ VAD→STT→LLM→TTS ↔ agent   |   Paralinguistic features extracted from raw audio each turn",
        ha="center", va="center", fontsize=8.5, color="#4b5563", style="italic")

# ================================================================ PAGE 2: REA Workflow
fig2, ax2 = plt.subplots(figsize=(14, 9))
ax2.set_xlim(0, 14); ax2.set_ylim(0, 9); ax2.axis("off")

ax2.text(7, 8.72, "REA Investigation → Evidence → Reconstruction Workflow",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#111827")
ax2.text(7, 8.42, "Per debt-collections call — paralinguistic state detection",
        ha="center", va="center", fontsize=9.5, color="#4b5563")

# Phase boxes across top
box(ax2, 0.5, 6.5, 4.2, 1.7, "1 · INVESTIGATE\n\nAgent joins LiveKit room.\nCaptures: caller identity,\nroom name, job ID, SIP trunk,\naudio stream active.", REA1, bold=True, title="PHASE 1")
box(ax2, 5.15, 6.5, 4.2, 1.7, "2 · EVIDENCE\n\nPer-turn trace retained:\nraw audio + STT transcript\n+ paralinguistic features\n(pitch, rate, pauses, energy)\n+ LLM reply + TTS audio.", REA2, bold=True, title="PHASE 2")
box(ax2, 9.8, 6.5, 4.2, 1.7, "3 · RECONSTRUCT\n\nAgentSession rebuilds\nthe collection conversation:\ntranscript feeds LLM,\nparalinguistic state drives\nnext-best-action + coaching.", "#bfdbfe", bold=True, title="PHASE 3")

arrow(ax2, 4.7, 7.35, 5.15, 7.35, "")
arrow(ax2, 9.35, 7.35, 9.8, 7.35, "")

# Detailed per-turn call flow (two columns)
flow_left = [
    ("Debtor answers PSTN call", "SIP INVITE → LiveKit SIP participant → room"),
    ("Agent greets (on_enter)", "\"Hello, this is [Agency] calling about your account.\""),
    ("Debtor speaks", "Silero VAD detects voice activity"),
    ("STT transcribes", "Deepgram: speech → text transcript"),
    ("Paralinguistic features", "Pitch contour, jitter, speaking rate, pause duration, energy"),
    ("LLM collection script", "OpenAI generates compliant collection reply"),
    ("TTS speaks", "Cartesia: reply → audio to debtor"),
]
flow_right = [
    ("Paralinguistic state tagged", "stress / calm / angry / resigned + willingness-to-pay + risk score"),
    ("Evidence stored", "turn record: audio + transcript + paralinguistic state + reply"),
    ("Next-best-action", "payment plan / promise-to-pay / legal / callback / DNC"),
    ("Disposition logged", "PTP / RPC / DNC / refinance → CRM"),
    ("Compliance retained", "full call evidence for audit + model retraining"),
    ("Debtor hangs up", "Agent disconnects; call evidence finalized"),
    ("(end)", ""),
]

y = 5.55
row_h = 0.44
gap = 0.06
for i, (l, r) in enumerate(flow_left):
    box(ax2, 0.5, y - row_h, 6.1, row_h, l, "#ffffff", edgecolor="#9ca3af", fontsize=8.8)
    arrow(ax2, 6.65, y - row_h/2, 6.95, y - row_h/2, "", color="#6b7280", lw=1.2)
    box(ax2, 7.0, y - row_h, 6.55, row_h, flow_right[i][0], "#f9fafb", edgecolor="#9ca3af", fontsize=8.8)
    if flow_right[i][1]:
        box(ax2, 7.0, y - row_h - 0.2, 6.55, 0.18, flow_right[i][1], "#f1f5f9", edgecolor="#cbd5e1", fontsize=7.6)
    y -= row_h + 0.34

# REA workflow summary at bottom
box(ax2, 0.5, 0.55, 13.0, 0.75, "REA principle: Evidence provenance — every paralinguistic state, transcript, and reply is attributable to the caller, room, and timestamp. No state is inferred without retained evidence.",
    "#eff6ff", bold=True, fontsize=9)

# ================================================================ Save PDF
out = r"C:\Users\linge\Downloads\Debt_Collections_Calling_Agent_Architecture.pdf"
with PdfPages(out) as pdf:
    pdf.savefig(fig)
    pdf.savefig(fig2)

print(f"PDF written: {out}")
