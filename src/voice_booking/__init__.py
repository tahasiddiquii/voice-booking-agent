"""Voice Booking Agent — multi-turn appointment booking via slot-filling state machine.

Conversation flow::

    GREETING → DETECT_INTENT → COLLECT_SLOTS ⇄ CLARIFY → CONFIRM → COMPLETE
                                                                   ↘ AMEND

Supported intents: book | cancel | reschedule | check_availability | general_query

Slots for booking: service, date, time, name
Slots for cancel:  name, date (to identify appointment)

The agent uses a pure-Python state machine — no external framework required.
LangGraph / LangChain can wrap this with a single adapter.
"""

from __future__ import annotations

from voice_booking.agent import BookingAgent

__all__ = ["BookingAgent"]
