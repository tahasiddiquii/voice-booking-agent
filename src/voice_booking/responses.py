"""Response templates for the booking agent.

Voice responses follow the "one sentence at a time" principle: short, clear,
and action-oriented.  Each template is parametrized so the agent can fill in
slot values naturally.
"""

from __future__ import annotations

from voice_booking.state import BookingState, Intent

_SLOT_QUESTIONS: dict[str, str] = {
    "service": "What type of appointment would you like? For example: general checkup, physical therapy, or cardiology.",
    "date": "What date works best for you?",
    "time": "What time would you prefer?",
    "name": "Can I get your name for the booking?",
    "new_date": "What new date would you like to reschedule to?",
    "new_time": "What new time works for you?",
}

_SERVICES_LIST = "general checkup, physical therapy, cardiology, dermatology, pediatrics, mental health, lab work, vaccination, urgent care, or telehealth"


def greeting() -> str:
    return "Hello, welcome to HealthCorp scheduling. How can I help you today?"


def ask_for_slot(slot: str) -> str:
    return _SLOT_QUESTIONS.get(slot, f"Could you please provide your {slot.replace('_', ' ')}?")


def confirmation_prompt(state: BookingState) -> str:
    s = state.slots
    if state.intent == Intent.BOOK:
        return (
            f"Got it. I'll book a {s.service} appointment for {s.name} "
            f"on {s.date} at {s.time}. Does that sound right?"
        )
    if state.intent == Intent.CANCEL:
        return f"I'll cancel the appointment for {s.name} on {s.date}. Shall I go ahead?"
    if state.intent == Intent.RESCHEDULE:
        return f"I'll move {s.name}'s appointment from {s.date} to {s.new_date} at {s.new_time}. Confirm?"
    return "Can you confirm the details above?"


def completion_message(state: BookingState) -> str:
    s = state.slots
    if state.intent == Intent.BOOK:
        return (
            f"Done! Your {s.service} appointment for {s.name} is confirmed "
            f"for {s.date} at {s.time}. You'll receive a reminder 48 hours before."
        )
    if state.intent == Intent.CANCEL:
        return f"Your appointment for {s.name} on {s.date} has been cancelled. Is there anything else I can help with?"
    if state.intent == Intent.RESCHEDULE:
        return f"Rescheduled! {s.name}'s appointment is now set for {s.new_date} at {s.new_time}."
    return "Done! Is there anything else I can help with?"


def unknown_intent() -> str:
    return (
        "I can help you book, cancel, or reschedule an appointment. "
        "You can also ask about availability. What would you like to do?"
    )


def availability_response(service: str | None, date: str | None) -> str:
    svc = service or "your requested service"
    dt = date or "that date"
    return f"We have morning and afternoon slots available for {svc} on {dt}. Would you like to book one?"


def amend_prompt() -> str:
    return "No problem. What would you like to change — the date, time, service, or name?"
