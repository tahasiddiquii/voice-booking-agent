"""BookingAgent: slot-filling state machine for voice appointment booking.

Design principles
-----------------
* **Stateless step function**: ``step(state, utterance) → (new_state, response)``
  Each call returns a fresh ``BookingState``; the caller holds the history.
  This makes the agent trivially unit-testable and serializable.

* **One missing slot at a time**: the agent asks for slots in order, so the
  conversation never overwhelms the caller with multiple questions at once.

* **Graceful re-entry**: if the user provides multiple slots in one utterance
  the agent fills all of them before deciding what to ask next.

* **Confirmation before commit**: every booking, cancel, or reschedule requires
  an explicit confirmation turn, preventing accidental commits.

LangGraph adapter
-----------------
Wrap this agent in a LangGraph graph by creating a single node that calls
``agent.step(state, utterance)`` and routes on ``state.status``.
"""

from __future__ import annotations

from voice_booking.intents import detect_intent, extract_slots, is_confirmation, is_denial
from voice_booking.responses import (
    amend_prompt,
    ask_for_slot,
    availability_response,
    completion_message,
    confirmation_prompt,
    greeting,
    unknown_intent,
)
from voice_booking.state import BookingState, ConvStatus, Intent


class BookingAgent:
    """Turn-by-turn booking agent.  Feed utterances one at a time::

    agent = BookingAgent()
    state = BookingState(session_id="s001")
    state, response = agent.step(state, "")        # first turn (greeting)
    state, response = agent.step(state, "I'd like to book a cardiology consult for friday at 2pm. My name is Sarah Chen.")
    state, response = agent.step(state, "yes")     # confirm
    assert state.status == ConvStatus.COMPLETE
    """

    def step(self, state: BookingState, utterance: str) -> tuple[BookingState, str]:
        """Advance the conversation by one turn.

        Returns the new state and the agent's response text.
        """
        # Record the user's turn (empty on first call = greeting trigger)
        if utterance.strip():
            state = state.add_turn("user", utterance)

        response, state = self._dispatch(state, utterance)

        state = state.add_turn("agent", response)
        return state, response

    # ── private dispatch ──────────────────────────────────────────────────────

    def _dispatch(self, state: BookingState, utterance: str) -> tuple[str, BookingState]:
        if state.status == ConvStatus.GREETING:
            state.status = ConvStatus.DETECT_INTENT
            return greeting(), state

        if state.status == ConvStatus.DETECT_INTENT:
            return self._handle_detect(state, utterance)

        if state.status == ConvStatus.COLLECT_SLOTS:
            return self._handle_collect(state, utterance)

        if state.status == ConvStatus.CLARIFY:
            return self._handle_clarify(state, utterance)

        if state.status == ConvStatus.CONFIRM:
            return self._handle_confirm(state, utterance)

        # Terminal states
        state.status = ConvStatus.ABANDONED
        return "It looks like we've reached the end of our conversation. Goodbye!", state

    def _handle_detect(self, state: BookingState, utterance: str) -> tuple[str, BookingState]:
        intent = detect_intent(utterance)

        if intent == Intent.UNKNOWN:
            # Try to fill slots anyway — user may have given everything at once
            slots_found = extract_slots(utterance)
            if slots_found:
                intent = Intent.BOOK  # default to booking if we found slot data

        if intent == Intent.UNKNOWN:
            return unknown_intent(), state

        state.intent = intent

        if intent == Intent.CHECK_AVAILABILITY:
            slots = extract_slots(utterance)
            for k, v in slots.items():
                state.slots = state.slots.set(k, v)
            state.status = ConvStatus.COMPLETE
            return availability_response(state.slots.service, state.slots.date), state

        if intent == Intent.GENERAL_QUERY:
            state.status = ConvStatus.COMPLETE
            return (
                "I'm here to help with appointment scheduling. Would you like to book, cancel, or reschedule?",
                state,
            )

        # Extract slots from the detection utterance
        slots_found = extract_slots(utterance)
        for k, v in slots_found.items():
            state.slots = state.slots.set(k, v)

        state.status = ConvStatus.COLLECT_SLOTS
        return self._next_slot_or_confirm(state)

    def _handle_collect(self, state: BookingState, utterance: str) -> tuple[str, BookingState]:
        import re as _re

        slots_found = extract_slots(utterance)
        if state.pending_slot and not slots_found.get(state.pending_slot):
            # Regex didn't catch the pending slot — use special handling.
            raw = utterance.strip().rstrip(".")
            if raw:
                if state.pending_slot == "name":
                    # Try to detect a Title-Case proper noun before falling back.
                    m = _re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", raw)
                    if m:
                        state.slots = state.slots.set("name", m.group(1))
                    else:
                        state.slots = state.slots.set("name", raw.lower())
                else:
                    state.slots = state.slots.set(state.pending_slot, raw.lower())
            state.pending_slot = None
            # Also fill any other slots the regex *did* find in the same utterance.
            for k, v in slots_found.items():
                if not state.slots.get(k):
                    state.slots = state.slots.set(k, v)
        else:
            for k, v in slots_found.items():
                state.slots = state.slots.set(k, v)
            state.pending_slot = None

        return self._next_slot_or_confirm(state)

    def _handle_clarify(self, state: BookingState, utterance: str) -> tuple[str, BookingState]:
        # Clarify is used for the pending slot question — delegate to collect
        state.status = ConvStatus.COLLECT_SLOTS
        return self._handle_collect(state, utterance)

    def _handle_confirm(self, state: BookingState, utterance: str) -> tuple[str, BookingState]:
        if is_confirmation(utterance):
            state.status = ConvStatus.COMPLETE
            return completion_message(state), state

        if is_denial(utterance):
            state.status = ConvStatus.COLLECT_SLOTS
            return amend_prompt(), state

        # Ambiguous — ask again
        return f"Sorry, I didn't catch that. {confirmation_prompt(state)}", state

    # ── helpers ───────────────────────────────────────────────────────────────

    def _next_slot_or_confirm(self, state: BookingState) -> tuple[str, BookingState]:
        missing = state.slots.missing(state.intent)
        if missing:
            next_slot = missing[0]
            state.status = ConvStatus.CLARIFY
            state.pending_slot = next_slot
            return ask_for_slot(next_slot), state

        # All slots filled — go to confirmation
        state.status = ConvStatus.CONFIRM
        state.confirmation_text = confirmation_prompt(state)
        return state.confirmation_text, state
