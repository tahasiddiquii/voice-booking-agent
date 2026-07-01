# voice-booking-agent

[![CI](https://github.com/tahasiddiquii/voice-booking-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/voice-booking-agent/actions)

Multi-turn voice appointment booking agent with a slot-filling state machine, CI-gated on task completion, slot extraction F1, and average conversation turns.

```
User utterance
    |
    +-- Intent detection  (book | cancel | reschedule | check_availability)
    |
    +-- Slot extraction   (service / date / time / name / new_date / new_time)
    |
    +-- State machine     (GREETING → DETECT_INTENT → COLLECT_SLOTS → CONFIRM → COMPLETE)
    |                      ↕ CLARIFY  (one slot at a time)
    +-- Response templates (voice-optimized: short, action-oriented)
```

## Eval results (15 scripted conversations)

| Metric | Value | Gate |
|--------|-------|------|
| Task completion rate | 1.000 | >= 0.85 |
| Slot extraction F1 | 1.000 | >= 0.80 |
| Avg turns to complete | 5.3 | <= 6.0 |
| Abandon rate | 0.000 | — |

Conversations cover happy-path booking, cancel, reschedule, missing-slot clarification, and availability checks.

## Quick start

```bash
git clone https://github.com/tahasiddiquii/voice-booking-agent
cd voice-booking-agent
pip install -e ".[dev]"

# Interactive chat
voice-booking chat

# Run the eval gate
voice-booking eval

# Scripted demo
voice-booking demo
```

## Example conversation

```
Agent: Hello, welcome to HealthCorp scheduling. How can I help you today?
User:  I'd like to book a cardiology appointment for tuesday. My name is Alice Brown.
Agent: What time would you prefer?
User:  2pm
Agent: Got it. I'll book a cardiology appointment for Alice Brown on tuesday at 2pm. Does that sound right?
User:  yes
Agent: Done! Your cardiology appointment for Alice Brown is confirmed for tuesday at 2pm.
```

## Repo layout

```
src/voice_booking/
  agent.py      BookingAgent: step(state, utterance) → (new_state, response)
  state.py      BookingState, SlotSet, ConvStatus, Intent, REQUIRED_SLOTS
  intents.py    detect_intent(), is_confirmation(), extract_slots() (regex NLU)
  responses.py  Voice-optimized response templates
  evals.py      Task completion, slot F1, avg turns, abandon rate
  cli.py        CLI: chat | eval | demo
data/
  conversations.jsonl   15 scripted test conversations with expected slot labels
```

## Design decisions

**Pure state machine, no framework**: The agent is a `step(state, utterance) → (state, response)` function. No LangGraph dependency. The same design maps directly to a LangGraph node — just wrap `agent.step` in a graph node and route on `state.status`.

**One slot at a time**: When multiple slots are missing, the agent asks for them sequentially so callers are never overwhelmed. Each response is one clear question.

**Stateless turns**: Each call returns a new `BookingState` (via `deepcopy`). The full conversation history is reconstructable from the state sequence — important for voice AI audit trails.

**Robust name extraction**: The NLU uses `finditer` over multiple regex matches, skipping date/time words that look like names (e.g. "for tuesday" should not produce name="tuesday"). Title-case validation with a NON_NAMES blocklist prevents date words from being treated as names.

## LangGraph adapter

```python
from langgraph.graph import StateGraph
from voice_booking.agent import BookingAgent
from voice_booking.state import BookingState

agent = BookingAgent()

def booking_node(state):
    utterance = state["messages"][-1]["content"]
    booking_state, response = agent.step(state["booking_state"], utterance)
    return {"booking_state": booking_state, "messages": [{"role": "assistant", "content": response}]}

graph = StateGraph(...)
graph.add_node("booking", booking_node)
```

## License

MIT
