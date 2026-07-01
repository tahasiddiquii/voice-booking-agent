"""CLI for voice-booking-agent: chat | eval | demo."""

from __future__ import annotations

import argparse
import sys


def _cmd_eval(args: argparse.Namespace) -> int:
    from voice_booking.evals import run_evals

    r = run_evals()
    print(f"n_conversations:      {r.n_conversations}")
    print(f"task_completion_rate: {r.task_completion_rate:.3f}")
    print(f"slot_extraction_f1:   {r.slot_extraction_f1:.3f}")
    print(f"avg_turns:            {r.avg_turns:.1f}")
    print(f"abandon_rate:         {r.abandon_rate:.3f}")
    print()
    if r.passed():
        print("EVAL GATE PASSED")
        return 0
    print(f"EVAL GATE FAILED: {r.failures()}")
    return 1


def _cmd_chat(_: argparse.Namespace) -> int:
    from voice_booking.agent import BookingAgent
    from voice_booking.state import BookingState

    agent = BookingAgent()
    state = BookingState(session_id="cli")
    state, response = agent.step(state, "")
    print(f"Agent: {response}\n")

    while not state.is_terminal:
        try:
            utterance = input("You:   ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not utterance:
            continue
        state, response = agent.step(state, utterance)
        print(f"Agent: {response}\n")

    return 0


def _cmd_demo(_: argparse.Namespace) -> int:
    from voice_booking.agent import BookingAgent
    from voice_booking.state import BookingState

    agent = BookingAgent()
    convs = [
        ["Book a general checkup for monday at 10am. My name is Alice Brown.", "yes"],
        ["I need to cancel. The appointment is for Bob Smith on friday.", "yes"],
        ["Do you have availability for cardiology this week?"],
    ]
    for script in convs:
        state = BookingState(session_id="demo")
        state, r = agent.step(state, "")
        print(f"Agent: {r}")
        for utt in script:
            state, r = agent.step(state, utt)
            print(f"User:  {utt}")
            print(f"Agent: {r}")
        print(f"[status: {state.status.value}  slots: {state.slots.to_dict()}]\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice-booking", description="Multi-turn voice booking agent.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eval", help="Run the labeled eval suite.").set_defaults(func=_cmd_eval)
    sub.add_parser("chat", help="Interactive booking conversation.").set_defaults(func=_cmd_chat)
    sub.add_parser("demo", help="Run scripted demo conversations.").set_defaults(func=_cmd_demo)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
