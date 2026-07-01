"""Intent detection and slot extraction from voice utterances.

Both are implemented as deterministic rule-based systems (keywords + regex)
to keep the agent fully offline and testable without any LLM or ML model.
"""

from __future__ import annotations

import re
from typing import Any

from voice_booking.state import SERVICES, Intent

# ── Intent detection ──────────────────────────────────────────────────────────

_BOOK_KW = {"book", "schedule", "appointment", "make", "set up", "reserve", "come in", "see doctor", "visit"}
_CANCEL_KW = {"cancel", "cancellation", "remove", "delete my appointment"}
_RESCHEDULE_KW = {"reschedule", "change", "move", "switch", "different time", "different day"}
_AVAIL_KW = {"available", "availability", "open slot", "opening", "free time", "when can", "do you have"}
_CONFIRM_KW = {
    "yes",
    "yeah",
    "yep",
    "correct",
    "sure",
    "confirm",
    "ok",
    "okay",
    "sounds good",
    "that's right",
}
_DENY_KW = {"no", "nope", "wrong", "not right", "change", "amend", "different", "actually"}


def detect_intent(text: str) -> Intent:
    t = text.lower()
    # Cancellation takes priority over rescheduling
    if any(kw in t for kw in _CANCEL_KW):
        return Intent.CANCEL
    if any(kw in t for kw in _RESCHEDULE_KW):
        return Intent.RESCHEDULE
    if any(kw in t for kw in _AVAIL_KW):
        return Intent.CHECK_AVAILABILITY
    if any(kw in t for kw in _BOOK_KW):
        return Intent.BOOK
    return Intent.UNKNOWN


def is_confirmation(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in _CONFIRM_KW) and not any(kw in t for kw in _DENY_KW)


def is_denial(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in _DENY_KW)


# ── Slot extraction ───────────────────────────────────────────────────────────

_DATE_RE = re.compile(
    r"\b(tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"next\s+\w+|this\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"january|february|march|april|may|june|july|august|"
    r"september|october|november|december|"
    r"\d{1,2}(?:st|nd|rd|th)?(?:\s+of\s+\w+)?|\d{1,2}[/\-]\d{1,2}(?:[/\-]\d{2,4})?)\b",
    re.I,
)
_TIME_RE = re.compile(
    r"\b(\d{1,2}:\d{2}(?:\s*[ap]m)?|\d{1,2}\s*(?:am|pm)|"
    r"noon|midnight|morning|afternoon|evening|"
    r"\d{1,2}\s+(?:o'clock|oclock))\b",
    re.I,
)
_NAME_RE = re.compile(
    r"(?:my name is|the name is|name is|name'?s|i'?m|i am|for)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
    re.I,
)

# Words that look like names in re.I mode but are actually slots or stopwords.
_NON_NAMES = frozenset(
    [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "today",
        "tomorrow",
        "morning",
        "afternoon",
        "evening",
        "noon",
        "midnight",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "next",
        "this",
        "last",
        "week",
        "month",
        "year",
        "at",
        "on",
        "in",
        "the",
        "a",
        "an",
        "and",
        "or",
        "by",
    ]
)


def extract_slots(text: str) -> dict[str, Any]:
    """Extract slot values from a single utterance. Returns only non-None values."""
    slots: dict[str, Any] = {}

    # Service detection (longest match wins)
    t_lower = text.lower()
    found_service = None
    for svc in sorted(SERVICES, key=len, reverse=True):
        if svc in t_lower:
            found_service = svc
            break
    if found_service:
        slots["service"] = found_service

    # Date
    if m := _DATE_RE.search(text):
        slots["date"] = m.group(1).strip().lower()

    # Time
    if m := _TIME_RE.search(text):
        raw = m.group(1).strip().lower()
        slots["time"] = raw

    # Name — require title-case capture; reject date/time words via NON_NAMES.
    # Use finditer so "for tuesday...My name is X" finds X on the second match.
    for m in _NAME_RE.finditer(text):
        name = m.group(1).strip()
        first_word = name.split()[0].lower()
        if name and name[0].isupper() and first_word not in _NON_NAMES:
            slots["name"] = name
            break

    return slots
