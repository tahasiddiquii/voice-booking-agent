"""Evaluation harness for the voice booking agent.

Metrics
-------
task_completion_rate  Fraction of conversations where the agent reached COMPLETE.
slot_extraction_f1    Token-level F1 of extracted vs ground-truth slot values.
avg_turns             Average turns for completed conversations.
abandon_rate          Fraction of conversations that ended in ABANDONED.

CI gates
--------
task_completion_rate >= 0.85
slot_extraction_f1   >= 0.80
avg_turns            <= 6.0
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from voice_booking.agent import BookingAgent
from voice_booking.state import BookingState, ConvStatus

_CONVS = Path(__file__).resolve().parents[2] / "data" / "conversations.jsonl"

THRESHOLDS: dict[str, float] = {
    "task_completion_rate": 0.85,
    "slot_extraction_f1": 0.80,
    "avg_turns": 6.0,  # must be ≤ this
}


@dataclass
class EvalReport:
    n_conversations: int
    task_completion_rate: float
    slot_extraction_f1: float
    avg_turns: float
    abandon_rate: float

    def passed(self) -> bool:
        return (
            self.task_completion_rate >= THRESHOLDS["task_completion_rate"]
            and self.slot_extraction_f1 >= THRESHOLDS["slot_extraction_f1"]
            and self.avg_turns <= THRESHOLDS["avg_turns"]
        )

    def failures(self) -> list[str]:
        out = []
        if self.task_completion_rate < THRESHOLDS["task_completion_rate"]:
            out.append(
                f"task_completion={self.task_completion_rate:.3f} < {THRESHOLDS['task_completion_rate']}"
            )
        if self.slot_extraction_f1 < THRESHOLDS["slot_extraction_f1"]:
            out.append(f"slot_f1={self.slot_extraction_f1:.3f} < {THRESHOLDS['slot_extraction_f1']}")
        if self.avg_turns > THRESHOLDS["avg_turns"]:
            out.append(f"avg_turns={self.avg_turns:.1f} > {THRESHOLDS['avg_turns']}")
        return out


def _token_f1(pred: str, gold: str) -> float:
    """Token-level F1 between two string values (case-insensitive)."""
    p_toks = set(pred.lower().split())
    g_toks = set(gold.lower().split())
    if not g_toks:
        return 1.0 if not p_toks else 0.0
    if not p_toks:
        return 0.0
    overlap = p_toks & g_toks
    precision = len(overlap) / len(p_toks)
    recall = len(overlap) / len(g_toks)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def run_evals(
    agent: BookingAgent | None = None,
    convs_path: Path | None = None,
) -> EvalReport:
    """Run all scripted conversations and compute eval metrics."""
    agent = agent or BookingAgent()
    convs = [json.loads(line) for line in (convs_path or _CONVS).read_text().splitlines() if line.strip()]

    completed = 0
    slot_f1s: list[float] = []
    turn_counts: list[int] = []
    abandoned = 0

    for conv in convs:
        state = BookingState(session_id=conv["id"])
        _, _ = agent.step(state, "")  # greeting

        for utterance in conv["utterances"]:
            state, _ = agent.step(state, utterance)
            if state.is_terminal:
                break

        if state.status == ConvStatus.COMPLETE:
            completed += 1
            turn_counts.append(state.n_turns)

            # Slot F1 against ground truth
            gt_slots: dict[str, str] = conv.get("expected_slots", {})
            if gt_slots:
                f1s = [_token_f1(str(state.slots.get(k) or ""), str(v)) for k, v in gt_slots.items()]
                slot_f1s.append(sum(f1s) / len(f1s) if f1s else 1.0)
        elif state.status == ConvStatus.ABANDONED:
            abandoned += 1

    n = len(convs) or 1
    return EvalReport(
        n_conversations=n,
        task_completion_rate=round(completed / n, 3),
        slot_extraction_f1=round(sum(slot_f1s) / len(slot_f1s), 3) if slot_f1s else 0.0,
        avg_turns=round(sum(turn_counts) / len(turn_counts), 1) if turn_counts else 0.0,
        abandon_rate=round(abandoned / n, 3),
    )
