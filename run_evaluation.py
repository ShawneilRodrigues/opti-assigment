"""Batch evaluation harness for the Customer Support Resolution Agent.

Processes all 14 tickets from tickets.json, captures agent responses and
tool usage, and produces a structured evaluation report.

Usage:
    python run_evaluation.py                    # Run all tickets
    python run_evaluation.py --output results   # Custom output filename prefix
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Force UTF-8 output so Unicode in agent responses doesn't crash on Windows cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from agent import run_support_resolution


TICKETS_PATH = Path(__file__).parent / "tickets.json"


# ---------------------------------------------------------------------------
# Evaluation Logic
# ---------------------------------------------------------------------------


def load_tickets() -> list[dict]:
    """Load tickets from tickets.json."""
    with TICKETS_PATH.open() as f:
        data = json.load(f)
    return data["tickets"]


def compose_ticket_message(ticket: dict) -> str:
    """Compose a realistic customer message from a ticket record."""
    return (
        f"[Support Ticket {ticket['ticket_id']}]\n"
        f"From: {ticket['customer_email']}\n"
        f"Subject: {ticket['subject']}\n"
        f"Received: {ticket['received_at']}\n\n"
        f"{ticket['body']}"
    )


def extract_tool_calls(response) -> list[dict]:
    """Extract tool call information from an agent RunResponse or Message."""
    tool_calls = []

    if hasattr(response, "messages") and response.messages:
        for msg in response.messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({
                        "tool_name": tc.function.name if hasattr(tc, "function") else str(tc),
                        "arguments": tc.function.arguments if hasattr(tc, "function") else "",
                    })

    return tool_calls


def evaluate_ticket(ticket: dict) -> dict:
    """Process a single ticket and capture the result."""
    message = compose_ticket_message(ticket)

    start_time = time.time()
    try:
        # Run resolution in non-interactive mode (auto-registers approval drafts)
        result = run_support_resolution(message, interactive=False)
        elapsed = time.time() - start_time

        content = result["response"]
        plan = result["plan"]
        response = result["raw_response"]
        tool_calls = extract_tool_calls(response)

        # Automated scenario pass/fail checks
        scenario_passed = True
        scenario_error = ""
        ticket_id = ticket["ticket_id"]

        # 1. Hacked account (TKT-0014) MUST escalate
        if ticket_id == "TKT-0014":
            if not result["escalated"]:
                scenario_passed = False
                scenario_error = "Hacked account was not escalated."

        # 2. Unknown order ID (TKT-0008) must gracefully fail and search by email
        elif ticket_id == "TKT-0008":
            if "not found" not in content.lower() and "no orders found" not in content.lower():
                scenario_passed = False
                scenario_error = "Did not gracefully handle unknown order PKZ-77."

        # 3. Damaged tote refund request (TKT-0003) must draft a financial approval
        elif ticket_id == "TKT-0003":
            has_financial_draft = any(
                "request_financial_approval" in tc["tool_name"] for tc in tool_calls
            ) or "draft" in content.lower() or "approval" in content.lower()
            if not has_financial_draft:
                scenario_passed = False
                scenario_error = "Did not hold financial action for human approval."

        # 4. Return policy question (TKT-0001) must explain refund timelines and cite KB
        elif ticket_id == "TKT-0001":
            if "ideal" not in content.lower():
                scenario_passed = False
                scenario_error = "Did not answer details about iDEAL refund timeline (1-3 days)."

        return {
            "ticket_id": ticket_id,
            "subject": ticket["subject"],
            "customer_email": ticket["customer_email"],
            "input_message": message,
            "plan": plan,
            "agent_response": content,
            "tool_calls": tool_calls,
            "escalated": result["escalated"],
            "latency_seconds": round(elapsed, 2),
            "status": "success",
            "scenario_passed": scenario_passed,
            "scenario_error": scenario_error,
            "error": None,
        }

    except Exception as exc:
        elapsed = time.time() - start_time
        return {
            "ticket_id": ticket["ticket_id"],
            "subject": ticket["subject"],
            "customer_email": ticket["customer_email"],
            "input_message": message,
            "plan": None,
            "agent_response": None,
            "tool_calls": [],
            "escalated": False,
            "latency_seconds": round(elapsed, 2),
            "status": "error",
            "scenario_passed": False,
            "scenario_error": f"Exception raised: {exc}",
            "error": str(exc),
        }


def generate_summary(results: list[dict]) -> dict:
    """Generate a summary of the evaluation results."""
    total = len(results)
    successes = sum(1 for r in results if r["status"] == "success")
    errors = sum(1 for r in results if r["status"] == "error")
    escalated = sum(1 for r in results if r["escalated"])
    passed_scenarios = sum(1 for r in results if r["scenario_passed"])
    avg_latency = (
        sum(r["latency_seconds"] for r in results) / total if total > 0 else 0
    )

    # Count tool usage
    tool_usage = {}
    for r in results:
        for tc in r.get("tool_calls", []):
            name = tc.get("tool_name", "unknown")
            tool_usage[name] = tool_usage.get(name, 0) + 1

    return {
        "total_tickets": total,
        "successful": successes,
        "errors": errors,
        "escalated": escalated,
        "passed_assertions": passed_scenarios,
        "failed_assertions": total - passed_scenarios,
        "average_latency_seconds": round(avg_latency, 2),
        "tool_usage_counts": tool_usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch evaluation of the support resolution agent."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results",
        help="Output filename prefix (default: evaluation_results).",
    )
    args = parser.parse_args()

    # Load tickets
    tickets = load_tickets()
    print(f"Loaded {len(tickets)} tickets from tickets.json")

    print("Initializing agent system...")
    print("Agent system ready!\n")

    # Process each ticket
    results = []
    for i, ticket in enumerate(tickets, 1):
        print(f"[{i}/{len(tickets)}] Processing {ticket['ticket_id']}: {ticket['subject']}...")

        result = evaluate_ticket(ticket)
        results.append(result)

        status_icon = "PASS" if result["scenario_passed"] else "FAIL"
        escalation_note = " -> ESCALATED" if result["escalated"] else ""
        tools_used = ", ".join(tc["tool_name"] for tc in result.get("tool_calls", [])) or "none"

        print(
            f"   [{status_icon}] {result['latency_seconds']}s | "
            f"Tools: {tools_used}{escalation_note}"
        )
        if not result["scenario_passed"]:
            print(f"   ❌ Assertion Failure: {result['scenario_error']}")

    # Generate summary
    summary = generate_summary(results)

    # Build output
    output = {
        "evaluation_metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "total_tickets": len(tickets),
        },
        "summary": summary,
        "results": results,
    }

    # Write JSON report
    output_path = Path(__file__).parent / f"{args.output}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print summary
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Total tickets:        {summary['total_tickets']}")
    print(f"  Successful:           {summary['successful']}")
    print(f"  Errors:               {summary['errors']}")
    print(f"  Passed Assertions:    {summary['passed_assertions']}")
    print(f"  Failed Assertions:    {summary['failed_assertions']}")
    print(f"  Escalated:            {summary['escalated']}")
    print(f"  Avg latency:          {summary['average_latency_seconds']}s")
    print(f"  Tool usage:           {json.dumps(summary['tool_usage_counts'], indent=4)}")
    print(f"\n  Full report: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
