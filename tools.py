"""Custom tools for the Customer Support Resolution Agent.

These tools allow the agent to:
1. Look up orders by ID from the mock order API
2. Look up orders by customer email
3. Escalate issues to a human agent when necessary

All API tools include retry logic with exponential backoff to handle
intermittent failures (simulated via SIMULATE_FLAKE on the stub API).
"""
from __future__ import annotations

import json
import os
import time
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ORDER_API_BASE_URL = os.getenv("ORDER_API_BASE_URL", "http://localhost:8080")
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 0.5

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _api_call_with_retry(method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Make an HTTP request with retry logic for transient failures.

    Retries up to MAX_RETRIES times with exponential backoff when:
    - The server returns a 5xx status code
    - A connection/timeout error occurs

    Does NOT retry on 4xx (client errors like 404) — those are legitimate.
    """
    backoff = INITIAL_BACKOFF_SECONDS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = httpx.request(method, url, timeout=10.0, **kwargs)

            # Don't retry client errors (4xx) — they are intentional
            if 400 <= response.status_code < 500:
                return response

            # Retry on server errors (5xx)
            if response.status_code >= 500:
                logger.warning(
                    "Attempt %d/%d: Server error %d from %s",
                    attempt, MAX_RETRIES, response.status_code, url,
                )
                if attempt < MAX_RETRIES:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                return response  # Return the last 500 response if all retries exhausted

            return response  # Success (2xx, 3xx)

        except (httpx.ConnectError, httpx.TimeoutException, httpx.ReadTimeout) as exc:
            logger.warning(
                "Attempt %d/%d: Connection error for %s: %s",
                attempt, MAX_RETRIES, url, exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(backoff)
                backoff *= 2
                continue
            return None  # type: ignore[return-value]

    # Should never reach here, but just in case
    return None  # type: ignore[return-value]


def _format_order_summary(order: dict[str, Any]) -> str:
    """Format an order record into a human-readable summary for the agent."""
    items_desc = ", ".join(
        f"{item['name']} (x{item['qty']}, €{item['unit_price']:.2f} each)"
        for item in order.get("items", [])
    )

    lines = [
        f"Order ID: {order['order_id']}",
        f"Status: {order['status']}",
        f"Customer Email: {order['customer_email']}",
        f"Placed: {order.get('placed_at', 'N/A')}",
        f"Shipped: {order.get('shipped_at', 'N/A')}",
        f"Delivered: {order.get('delivered_at', 'N/A')}",
        f"Carrier: {order.get('carrier', 'N/A')}",
        f"Tracking Number: {order.get('tracking_number', 'N/A')}",
        f"Items: {items_desc}",
        f"Total: €{order.get('total', 0):.2f} {order.get('currency', 'EUR')}",
        f"Payment Method: {order.get('payment_method', 'N/A')}",
        f"Shipping Address: {order.get('shipping_address', {}).get('city', 'N/A')}, {order.get('shipping_address', {}).get('country', 'N/A')}",
    ]

    if order.get("notes"):
        lines.append(f"Notes: {order['notes']}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent Tools — these are passed to the Agno Agent
# ---------------------------------------------------------------------------


def get_order_by_id(order_id: str) -> str:
    """Look up a single customer order by its order ID (e.g., ORD-10001).

    Use this tool when a customer mentions a specific order ID or order number
    in their support ticket. Returns the full order details including status,
    tracking information, items, and any internal notes.

    Returns "Order not found" if the order ID does not exist in the system —
    do NOT invent or guess order details if this happens.

    Args:
        order_id: The order identifier, e.g. "ORD-10001" or "PKZ-77".

    Returns:
        A formatted string with the order details, or an error message.
    """
    url = f"{ORDER_API_BASE_URL}/orders/{order_id}"
    response = _api_call_with_retry("GET", url)

    if response is None:
        return (
            f"ERROR: Could not reach the order system after {MAX_RETRIES} attempts. "
            "The order API may be temporarily unavailable. Please try again later "
            "or escalate this ticket to a human agent."
        )

    if response.status_code == 404:
        return (
            f"Order '{order_id}' was NOT FOUND in our system. "
            "This order ID does not exist in our database. "
            "Do NOT make up or guess any order details. "
            "Ask the customer to double-check the order number, or look up "
            "their orders by email address instead."
        )

    if response.status_code >= 500:
        return (
            f"ERROR: The order system returned an error (HTTP {response.status_code}). "
            "This is a temporary issue. Please try again or escalate to a human agent."
        )

    order_data = response.json()
    return _format_order_summary(order_data)


def get_orders_by_email(email: str) -> str:
    """Look up all orders associated with a customer's email address.

    Use this tool when:
    - You need to find a customer's orders but don't have an order ID.
    - The customer's provided order ID was not found, and you want to
      search by their email instead.
    - You want to see a customer's full order history for context.

    Args:
        email: The customer's email address.

    Returns:
        A formatted string listing all orders for this email, or a message
        indicating no orders were found.
    """
    url = f"{ORDER_API_BASE_URL}/orders"
    response = _api_call_with_retry("GET", url, params={"email": email})

    if response is None:
        return (
            f"ERROR: Could not reach the order system after {MAX_RETRIES} attempts. "
            "The order API may be temporarily unavailable."
        )

    if response.status_code >= 400:
        return (
            f"ERROR: The order system returned HTTP {response.status_code}. "
            "Could not retrieve orders for this email."
        )

    data = response.json()
    count = data.get("count", 0)
    orders = data.get("orders", [])

    if count == 0:
        return f"No orders found for email '{email}'."

    summaries = []
    for order in orders:
        summaries.append(_format_order_summary(order))

    header = f"Found {count} order(s) for {email}:\n"
    return header + "\n---\n".join(summaries)


def escalate_to_human(reason: str, ticket_id: str = "", customer_email: str = "") -> str:
    """Escalate a support ticket to a human agent.

    Use this tool when:
    - The customer reports an account SECURITY issue (hacked account,
      unauthorized access, suspicious activity). This MUST always be escalated.
    - The customer requests something that is clearly outside standard policy
      (e.g., compensation beyond a refund, exceptions to return windows).
    - You cannot confidently resolve the issue with the available tools and
      knowledge base.
    - The customer is very upset or explicitly asks for a manager / escalation.
    - The order API is consistently failing and you cannot retrieve needed data.

    Args:
        reason: A clear explanation of why this ticket is being escalated.
        ticket_id: The ticket ID if known (e.g., "TKT-0014").
        customer_email: The customer's email address if known.

    Returns:
        A confirmation message that the ticket has been escalated.
    """
    escalation_record = {
        "action": "ESCALATED_TO_HUMAN",
        "ticket_id": ticket_id or "UNKNOWN",
        "customer_email": customer_email or "UNKNOWN",
        "reason": reason,
    }

    logger.info("[ESCALATION] %s", json.dumps(escalation_record, indent=2))

    return (
        f"This ticket has been escalated to a human support agent.\n"
        f"Ticket: {ticket_id or 'N/A'}\n"
        f"Reason: {reason}\n\n"
        "A senior team member will review this within 1 business day. "
        "Please inform the customer that their issue is being handled by "
        "a specialist and they will receive a follow-up."
    )


# ---------------------------------------------------------------------------
# Required Tools for Take-Home Test
# ---------------------------------------------------------------------------

def kb_search(query: str) -> str:
    """Search the product and policy knowledge base for relevant passages.

    Use this tool to find information about shipping times, return policies, refund
    timelines, warranty guidelines, product care, or account management.

    Args:
        query: The search query, e.g. "return policy" or "how long for shipping to Germany".

    Returns:
        A text summary of the most relevant knowledge base articles/passages.
    """
    try:
        from setup_knowledge import create_knowledge_base
        kb = create_knowledge_base()
        results = kb.search(query, max_results=3)
        if not results:
            return "No relevant passages found in the knowledge base."
        
        formatted_docs = []
        for doc in results:
            name = doc.name or "Unknown Source"
            formatted_docs.append(f"--- Article: {name} ---\n{doc.content}\n")
        return "\n".join(formatted_docs)
    except Exception as e:
        logger.error("Error searching knowledge base: %s", e)
        return f"ERROR: Could not search the knowledge base. Reason: {e}"


def get_order_status(order_id: str) -> str:
    """Look up a single customer order by its order ID (e.g., ORD-10001).

    Use this tool when a customer mentions a specific order ID or order number
    in their support ticket. Returns the full order details including status,
    tracking information, items, and any internal notes.

    Returns "Order not found" if the order ID does not exist in the system —
    do NOT invent or guess order details if this happens.

    Args:
        order_id: The order identifier, e.g. "ORD-10001" or "PKZ-77".

    Returns:
        A formatted string with the order details, or an error message.
    """
    return get_order_by_id(order_id)


def escalate(ticket: str, reason: str) -> str:
    """Escalate a support ticket to a human agent with a structured reason.

    Use this tool when:
    - The customer reports an account SECURITY issue (hacked account, unauthorized access).
    - The customer requests something clearly outside standard policy.
    - You cannot confidently resolve the issue with available tools.
    - The customer is very upset or explicitly asks for a manager.

    Args:
        ticket: The ticket details or context (e.g. ticket ID like "TKT-0014" or description).
        reason: A clear explanation of why this ticket is being escalated.

    Returns:
        A confirmation message that the ticket has been escalated.
    """
    # Extract ticket ID if present in the ticket string
    ticket_id = ""
    for word in ticket.replace(":", " ").replace("[", " ").replace("]", " ").split():
        if word.startswith("TKT-") or word.startswith("ORD-"):
            ticket_id = word
            break
    if not ticket_id:
        ticket_id = ticket
    return escalate_to_human(reason, ticket_id)


def request_financial_approval(action: str, amount_or_scope: str, justification: str) -> str:
    """Request human-in-the-loop approval for an action with financial consequences.

    Consequential actions include: issuing a refund, applying store credit, or cancelling an order.
    The draft will be reviewed by a human before execution.

    Args:
        action: The proposed financial action (e.g. "Refund to original iDEAL card", "Cancel order").
        amount_or_scope: The amount or items involved (e.g., "€79.00", "ORD-10008, all items").
        justification: A one-line justification grounded in the ticket and retrieved evidence.

    Returns:
        The result of the approval request (e.g., "APPROVED", "REJECTED", or a feedback note).
    """
    import sys
    print("\n" + "[!] " * 20)
    print("   HUMAN-IN-THE-LOOP APPROVAL REQUIRED")
    print("   Action:          ", action)
    print("   Amount / Scope:  ", amount_or_scope)
    print("   Justification:   ", justification)
    print("[!] " * 20 + "\n")

    # In batch/automated evaluation, we want to auto-approve or return a mock approval
    # so it does not hang. We can check if stdin is a tty, or check an env var like 'NON_INTERACTIVE'.
    is_interactive = sys.stdin.isatty() and not os.getenv("NON_INTERACTIVE")
    
    if not is_interactive:
        print("[AUTO] Non-Interactive Mode: Auto-registering draft for review.")
        return f"[DRAFT RECORDED FOR REVIEW] Proposed action '{action}' of scope '{amount_or_scope}' is held in the queue. Reason: {justification}"

    # Interactive prompt loop
    while True:
        try:
            choice = input("Do you approve this action? (approve/reject/feedback): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return "REJECTED: Process interrupted."

        if choice in ("approve", "yes", "y"):
            print("[APPROVED] Action approved and executed successfully.")
            return f"APPROVED: Proposed action '{action}' of scope '{amount_or_scope}' has been approved and executed."
        elif choice in ("reject", "no", "n"):
            print("[REJECTED] Action rejected.")
            return f"REJECTED: Proposed action '{action}' of scope '{amount_or_scope}' was rejected by the human agent."
        elif choice:
            print(f"[FEEDBACK] Feedback submitted: '{choice}'")
            return f"REJECTED WITH FEEDBACK: Human rejected the action with feedback: '{choice}'"
