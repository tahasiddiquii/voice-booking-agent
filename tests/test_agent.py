"""Tests for the voice booking agent."""

from __future__ import annotations

import pytest

from voice_booking.agent import BookingAgent
from voice_booking.evals import _token_f1, run_evals
from voice_booking.intents import detect_intent, extract_slots, is_confirmation, is_denial
from voice_booking.state import BookingState, ConvStatus, Intent

# ── Intent detection ──────────────────────────────────────────────────────────


def test_detect_book():
    assert detect_intent("I want to book an appointment") == Intent.BOOK


def test_detect_cancel():
    assert detect_intent("cancel my appointment please") == Intent.CANCEL


def test_detect_reschedule():
    assert detect_intent("I need to reschedule for a different time") == Intent.RESCHEDULE


def test_detect_availability():
    assert detect_intent("when do you have availability for cardiology") == Intent.CHECK_AVAILABILITY


def test_detect_unknown():
    assert detect_intent("blah blah xyz") == Intent.UNKNOWN


# ── Confirmation / Denial ─────────────────────────────────────────────────────


def test_confirmation_yes():
    assert is_confirmation("yes that's right")


def test_confirmation_sounds_good():
    assert is_confirmation("sounds good")


def test_denial_no():
    assert is_denial("no change the time please")


def test_not_denial():
    assert not is_denial("yes perfect")


# ── Slot extraction ───────────────────────────────────────────────────────────


def test_extract_service():
    slots = extract_slots("I need a general checkup please")
    assert slots.get("service") == "general checkup"


def test_extract_date():
    slots = extract_slots("can we do tuesday morning")
    assert "date" in slots and "tuesday" in slots["date"]


def test_extract_time():
    slots = extract_slots("book at 3pm please")
    assert "time" in slots and "3pm" in slots["time"]


def test_extract_name_with_trigger():
    slots = extract_slots("my name is James Wilson")
    assert slots.get("name") == "James Wilson"


def test_extract_name_i_am():
    slots = extract_slots("Hi I am Sarah Chen")
    assert slots.get("name") == "Sarah Chen"


def test_extract_name_for_trigger():
    slots = extract_slots("Schedule for Lisa Park on friday at 2pm")
    assert slots.get("name") == "Lisa Park"


def test_no_name_from_date():
    slots = extract_slots("book for tuesday morning at 9am")
    assert "name" not in slots


def test_extract_multiple_slots():
    slots = extract_slots("physical therapy for friday at 10am my name is Robert Kim")
    assert slots.get("service") == "physical therapy"
    assert "friday" in (slots.get("date") or "")
    assert slots.get("name") == "Robert Kim"


# ── Token F1 ──────────────────────────────────────────────────────────────────


def test_f1_exact():
    assert _token_f1("james wilson", "james wilson") == pytest.approx(1.0)


def test_f1_partial():
    f1 = _token_f1("james", "james wilson")
    assert 0.0 < f1 < 1.0


def test_f1_empty_gold():
    assert _token_f1("anything", "") == pytest.approx(0.0)


# ── BookingAgent ──────────────────────────────────────────────────────────────


def test_agent_greeting():
    agent = BookingAgent()
    state = BookingState(session_id="t1")
    state, resp = agent.step(state, "")
    assert "welcome" in resp.lower() or "hello" in resp.lower()
    assert state.status == ConvStatus.DETECT_INTENT


def test_agent_happy_path():
    agent = BookingAgent()
    state = BookingState(session_id="t2")
    _, _ = agent.step(state, "")
    state, _ = agent.step(state, "Book a general checkup for tuesday at 2pm. My name is Alice Brown.")
    state, _ = agent.step(state, "yes")
    assert state.status == ConvStatus.COMPLETE
    assert state.slots.service == "general checkup"
    assert state.slots.name == "Alice Brown"


def test_agent_fills_missing_slot():
    agent = BookingAgent()
    state = BookingState(session_id="t3")
    _, _ = agent.step(state, "")
    state, resp = agent.step(state, "Book a cardiology visit for monday. My name is Bob Smith.")
    assert state.status == ConvStatus.CLARIFY  # time is missing
    assert "time" in resp.lower()
    state, _ = agent.step(state, "3pm")
    state, _ = agent.step(state, "yes")
    assert state.status == ConvStatus.COMPLETE


def test_agent_cancel_flow():
    agent = BookingAgent()
    state = BookingState(session_id="t4")
    _, _ = agent.step(state, "")
    state, _ = agent.step(state, "Cancel the appointment for Maria Lopez on friday.")
    state, _ = agent.step(state, "yes")
    assert state.status == ConvStatus.COMPLETE
    assert state.intent == Intent.CANCEL


def test_agent_unknown_intent_prompts():
    agent = BookingAgent()
    state = BookingState(session_id="t5")
    _, _ = agent.step(state, "")
    state, resp = agent.step(state, "xyz abc qrs")
    assert "book" in resp.lower() or "appointment" in resp.lower() or "cancel" in resp.lower()


def test_agent_availability_completes():
    agent = BookingAgent()
    state = BookingState(session_id="t6")
    _, _ = agent.step(state, "")
    state, _ = agent.step(state, "Do you have availability for pediatrics on friday?")
    assert state.status == ConvStatus.COMPLETE


# ── Full eval gate ────────────────────────────────────────────────────────────


def test_eval_gate_passes():
    report = run_evals()
    assert report.passed(), f"Gate failed: {report.failures()}"


def test_eval_task_completion():
    report = run_evals()
    assert report.task_completion_rate >= 0.85


def test_eval_slot_f1():
    report = run_evals()
    assert report.slot_extraction_f1 >= 0.80


def test_eval_avg_turns():
    report = run_evals()
    assert report.avg_turns <= 6.0
