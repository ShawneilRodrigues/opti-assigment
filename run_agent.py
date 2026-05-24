"""Interactive CLI for the Customer Support Resolution Agent.

Supports two modes:
1. Interactive chat: Talk to the agent in a loop.
2. Single ticket: Process a specific ticket from tickets.json.

Usage:
    python run_agent.py                         # Interactive mode
    python run_agent.py --ticket TKT-0001       # Process a single ticket
    python run_agent.py --ticket all            # Process all tickets sequentially
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

# Force UTF-8 output so Unicode characters in agent responses don't crash on
# Windows terminals that default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from agent import run_support_resolution


TICKETS_PATH = Path(__file__).parent / "tickets.json"


def load_tickets() -> list[dict]:
    """Load tickets from tickets.json."""
    with TICKETS_PATH.open() as f:
        data = json.load(f)
    return data["tickets"]


def compose_ticket_message(ticket: dict) -> str:
    """Compose a realistic customer message from a ticket record.

    Includes the email for context (the agent can use it for order lookups)
    and the subject + body as the customer's message.
    """
    return (
        f"[Support Ticket {ticket['ticket_id']}]\n"
        f"From: {ticket['customer_email']}\n"
        f"Subject: {ticket['subject']}\n"
        f"Received: {ticket['received_at']}\n\n"
        f"{ticket['body']}"
    )


def run_interactive() -> None:
    """Run an interactive chat session with the agent."""
    print("=" * 60)
    print("  Customer Support Resolution Agent")
    print("  Type your message and press Enter.")
    print("  Type 'quit' or 'exit' to leave.")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print()
        run_support_resolution(user_input, interactive=True)
        print()


def run_single_ticket(ticket_id: str) -> None:
    """Process a single ticket by ID."""
    tickets = load_tickets()

    ticket = next((t for t in tickets if t["ticket_id"] == ticket_id), None)
    if ticket is None:
        print(f"[ERROR] Ticket '{ticket_id}' not found in tickets.json")
        print(f"   Available: {', '.join(t['ticket_id'] for t in tickets)}")
        sys.exit(1)

    message = compose_ticket_message(ticket)

    print("=" * 60)
    print(f"  Processing {ticket['ticket_id']}: {ticket['subject']}")
    print("=" * 60)
    print(f"\n[Customer message]\n{message}\n")
    print("-" * 60)
    print("[Agent execution]\n")

    run_support_resolution(message, interactive=True)
    print()


def run_all_tickets() -> None:
    """Process all tickets sequentially."""
    tickets = load_tickets()

    for i, ticket in enumerate(tickets, 1):
        message = compose_ticket_message(ticket)

        print("\n" + "=" * 70)
        print(f"  [{i}/{len(tickets)}] {ticket['ticket_id']}: {ticket['subject']}")
        print("=" * 70)
        print(f"\n[Customer message]\n{message}\n")
        print("-" * 60)
        print("[Agent execution]\n")

        run_support_resolution(message, interactive=True)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Customer Support Resolution Agent CLI"
    )
    parser.add_argument(
        "--ticket",
        type=str,
        default=None,
        help="Process a specific ticket by ID (e.g., TKT-0001) or 'all' for all tickets.",
    )
    args = parser.parse_args()

    print("[*] Initializing agent system...")
    print("[OK] System ready!\n")

    if args.ticket is None:
        run_interactive()
    elif args.ticket.lower() == "all":
        run_all_tickets()
    else:
        run_single_ticket(args.ticket)


if __name__ == "__main__":
    main()
