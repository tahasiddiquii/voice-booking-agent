"""Conversation state for the booking agent.

``BookingState`` is an immutable snapshot passed between agent turns.
Each call to ``BookingAgent.step()`` returns a *new* state, making the
conversation history fully reconstructable from the state sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConvStatus(str, Enum):
    GREETING = "greeting"
    DETECT_INTENT = "detect_intent"
    COLLECT_SLOTS = "collect_slots"
    CLARIFY = "clarify"
    CONFIRM = "confirm"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    ABANDONED = "abandoned"


class Intent(str, Enum):
    BOOK = "book"
    CANCEL = "cancel"
    RESCHEDULE = "reschedule"
    CHECK_AVAILABILITY = "check_availability"
    GENERAL_QUERY = "general_query"
    UNKNOWN = "unknown"


# Required slots per intent
REQUIRED_SLOTS: dict[Intent, list[str]] = {
    Intent.BOOK: ["service", "date", "time", "name"],
    Intent.CANCEL: ["name", "date"],
    Intent.RESCHEDULE: ["name", "date", "new_date", "new_time"],
    Intent.CHECK_AVAILABILITY: ["service", "date"],
    Intent.GENERAL_QUERY: [],
}

# Available appointment services
SERVICES = [
    "general checkup",
    "physical therapy",
    "cardiology",
    "dermatology",
    "pediatrics",
    "mental health",
    "lab work",
    "vaccination",
    "urgent care",
    "telehealth",
]


@dataclass(frozen=True)
class Turn:
    speaker: str  # "user" | "agent"
    text: str


@dataclass
class SlotSet:
    """Holds the extracted slot values for the current conversation."""

    service: str | None = None
    date: str | None = None
    time: str | None = None
    name: str | None = None
    new_date: str | None = None
    new_time: str | None = None

    def get(self, slot: str) -> Any:
        return getattr(self, slot, None)

    def set(self, slot: str, value: Any) -> SlotSet:
        """Return a new SlotSet with the given slot updated."""
        d = {
            "service": self.service,
            "date": self.date,
            "time": self.time,
            "name": self.name,
            "new_date": self.new_date,
            "new_time": self.new_time,
        }
        d[slot] = value
        return SlotSet(**d)

    def missing(self, intent: Intent) -> list[str]:
        """Return the required slots that are still empty."""
        return [s for s in REQUIRED_SLOTS.get(intent, []) if not self.get(s)]

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if v is not None}


@dataclass
class BookingState:
    """Full snapshot of a booking conversation at one point in time."""

    session_id: str
    status: ConvStatus = ConvStatus.GREETING
    intent: Intent = Intent.UNKNOWN
    slots: SlotSet = field(default_factory=SlotSet)
    turns: list[Turn] = field(default_factory=list)
    pending_slot: str | None = None  # which slot is being asked for
    confirmation_text: str | None = None

    def add_turn(self, speaker: str, text: str) -> BookingState:
        """Return a new state with the turn appended."""
        from copy import deepcopy

        new = deepcopy(self)
        new.turns.append(Turn(speaker=speaker, text=text))
        return new

    @property
    def n_turns(self) -> int:
        return len(self.turns)

    @property
    def is_terminal(self) -> bool:
        return self.status in {ConvStatus.COMPLETE, ConvStatus.CANCELLED, ConvStatus.ABANDONED}
