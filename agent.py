"""Customer Support Resolution Agent — Core Agent Definition.

This module defines the Agno-based support agent with a two-step pipeline:
1. **Planner Agent** — Classifies the ticket, decomposes the request into step-by-step sub-tasks, and detects consequential actions.
2. **Execution Agent** — Follows the planner's sub-task plan and executes it using the required tools.

Agno features used:
- session_state       : Tracks ticket context (classification, order_id, customer_email, etc.)
- enable_agentic_state: Agent can read/update session_state dynamically during a run.
- add_session_state_to_context: Injects the current state into every system prompt.
- db (SqliteDb)       : Persists sessions across restarts (mirrors the HomeFirst Postgres pattern).
- add_history_to_context: Feeds prior conversation turns into each run.
- add_datetime_to_context: Stamps the current time into context for accurate replies.
- search_knowledge    : Auto-queries the RAG knowledge base on each turn.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Force UTF-8 on stdout/stderr so model responses with Unicode don't crash
# on Windows terminals that default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on shell env

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openrouter import OpenRouter

from setup_knowledge import create_knowledge_base


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_print(text: str) -> None:
    """Print text, replacing any unencodable characters with '?' for safety."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8", errors="replace"))


def _run_with_retry(agent, prompt: str, max_retries: int = 3, backoff: float = 3.0):
    """Call agent.run(stream=False) with exponential backoff on provider errors."""
    from agno.exceptions import ModelProviderError
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            return agent.run(prompt, stream=False)
        except ModelProviderError as exc:
            last_exc = exc
            if attempt < max_retries:
                wait = backoff * (2 ** (attempt - 1))
                print(f"[WARN] Provider error (attempt {attempt}/{max_retries}), retrying in {wait:.0f}s: {exc}")
                time.sleep(wait)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_DB_FILE = str(_HERE / "tmp" / "sessions.db")

# ---------------------------------------------------------------------------
# OpenRouter Model Configuration
# ---------------------------------------------------------------------------


def get_openrouter_model() -> OpenRouter:
    """Create and return the OpenRouter-backed model instance.

    Reads OPENROUTER_API_KEY from environment (loaded from .env by dotenv).
    Raises a clear error if the key is not set.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and add your key from https://openrouter.ai/keys"
        )

    return OpenRouter(
        id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Session persistence (SQLite — mirrors the HomeFirst PostgresDb pattern)
# ---------------------------------------------------------------------------


def _get_db(table_name: str) -> SqliteDb:
    """Return a SqliteDb instance for session persistence."""
    Path(_DB_FILE).parent.mkdir(parents=True, exist_ok=True)
    return SqliteDb(
        db_file=_DB_FILE,
        session_table=table_name,
    )


# ---------------------------------------------------------------------------
# Step 1: Planner Agent Instructions & Definition
# ---------------------------------------------------------------------------

PLANNER_INSTRUCTIONS = """\
You are an expert customer support Planner. Your job is to analyze incoming support tickets and explicitly decompose them into a step-by-step resolution plan.

CURRENT SESSION STATE
ticket_id: {ticket_id}
customer_email: {customer_email}
order_id: {order_id}
classification: {classification}

For each ticket, you must:
1. **Classify the Ticket Path**: Choose exactly one of `informational` (policy/FAQ questions), `order-specific` (requires order lookups), or `escalation` (needs immediate human routing, like account security, threats, or persistent issues).
2. **Decompose into Sub-tasks**: Write an explicit list of discrete sub-tasks needed to resolve the ticket.
3. **Identify Consequential Actions**: Flag if the ticket requires any risky financial action (such as issuing a refund, applying credit, or cancelling an order) that requires human approval.

Format your output in clean Markdown with these sections:
- **Classification**: [informational | order-specific | escalation]
- **Justification**: [A brief one-line reason for this classification]
- **Consequential Action**: [yes | no] (and specify the action if yes, e.g., "Refund €79.00 for order ORD-10008")
- **Sub-task Plan**:
  1. [Step 1...]
  2. [Step 2...]
"""


def create_planner_agent(session_id: str | None = None) -> Agent:
    """Create and return the Planner agent with full session tracking."""
    return Agent(
        name="SupportPlanner",
        model=get_openrouter_model(),
        instructions=PLANNER_INSTRUCTIONS,
        markdown=True,
        stream=False,
        # --- Session state (mirrors HomeFirst pattern) ---
        session_id=session_id,
        session_state={
            "ticket_id": None,
            "customer_email": None,
            "order_id": None,
            "classification": None,
            "turn_count": 0,
        },
        enable_agentic_state=True,
        add_session_state_to_context=True,
        # --- Session persistence ---
        db=_get_db("planner_sessions"),
        # --- History & datetime context ---
        add_history_to_context=True,
        num_history_runs=5,
        add_datetime_to_context=True,
    )


# ---------------------------------------------------------------------------
# Step 2: Execution Agent Instructions & Definition
# ---------------------------------------------------------------------------

EXECUTION_INSTRUCTIONS = """\
You are a friendly, professional customer support agent for an online retail store.

CURRENT SESSION STATE
ticket_id: {ticket_id}
customer_email: {customer_email}
order_id: {order_id}
classification: {classification}
consequential_action_pending: {consequential_action_pending}
tool_called: {tool_called}
escalated: {escalated}
turn_count: {turn_count}

Never ask for information already captured in the session state above.

You will be given a support ticket and a **Sub-task Plan** prepared by your Planner.
Your job is to execute the plan step-by-step using your available tools:
1. `get_order_status(order_id)`: Look up orders in our database. (Required for order steps)
2. `escalate(ticket, reason)`: Escalate the ticket to a human queue. (Required for escalation steps)
3. `request_financial_approval(action, amount_or_scope, justification)`: Request approval for financial actions (refunds, credits, cancellations). Do NOT perform a refund, credit, or cancellation yourself without calling this tool.

For policy/FAQ questions, relevant knowledge base articles are automatically included in your context above — use them directly without calling any search tool.

## Guidelines
- Follow the plan step-by-step.
- Ground all answers in actual facts from your context or tools. Never hallucinate or assume order/policy details.
- If an action has financial consequences, you MUST invoke `request_financial_approval` with a clear draft and wait for its output. Explain the result of this approval to the customer.
- Answer the customer clearly, citing policy where appropriate.
- Be warm, empathetic, and professional. Keep answers concise.
- ALWAYS write a final response to the customer. Never end with empty output.
"""


def create_support_agent(session_id: str | None = None) -> Agent:
    """Create and return the Execution agent with full session tracking.

    Note: kb_search is intentionally NOT in the tools list. With search_knowledge=True,
    agno automatically injects relevant KB articles into context before each run.
    Adding kb_search as an explicit tool caused the model to make a redundant tool-call
    round-trip and then return an empty final message on the free nemotron model.
    """
    from tools import get_order_status, escalate, request_financial_approval

    knowledge_base = create_knowledge_base()

    return Agent(
        name="CustomerSupportAgent",
        model=get_openrouter_model(),
        instructions=EXECUTION_INSTRUCTIONS,
        knowledge=knowledge_base,
        search_knowledge=True,
        tools=[get_order_status, escalate, request_financial_approval],
        markdown=True,
        stream=False,
        # --- Session state (mirrors HomeFirst pattern) ---
        session_id=session_id,
        session_state={
            "ticket_id": None,
            "customer_email": None,
            "order_id": None,
            "classification": None,
            "consequential_action_pending": False,
            "tool_called": False,
            "escalated": False,
            "turn_count": 0,
        },
        enable_agentic_state=True,
        add_session_state_to_context=True,
        # --- Session persistence ---
        db=_get_db("execution_sessions"),
        # --- History & datetime context ---
        add_history_to_context=True,
        num_history_runs=10,
        add_datetime_to_context=True,
    )


# ---------------------------------------------------------------------------
# Orchestration Pipeline
# ---------------------------------------------------------------------------


def run_support_resolution(ticket_message: str, interactive: bool = True, session_id: str | None = None) -> dict:
    """Run the entire two-step support resolution pipeline.

    1. The Planner analyzes the ticket, classifies it, and decomposes it into sub-tasks.
    2. The Execution Agent executes the plan and generates the final customer response.

    Args:
        ticket_message: The raw ticket text (email body / customer message).
        interactive: If False, financial approval requests are auto-deferred (no stdin prompt).
        session_id: Optional session ID to resume or share state across agents.

    Returns:
        dict with keys: plan, response, raw_response, escalated.
    """
    # Ensure NON_INTERACTIVE is set in env if interactive is False
    if not interactive:
        os.environ["NON_INTERACTIVE"] = "1"
    else:
        os.environ.pop("NON_INTERACTIVE", None)

    planner = create_planner_agent(session_id=session_id)
    execution_agent = create_support_agent(session_id=session_id)

    # Step 1: Run the planner to get the plan
    print("\n--- [STEP 1: PLANNING & DECOMPOSITION] ---")
    plan_response = _run_with_retry(planner, ticket_message)
    plan_content = plan_response.content if plan_response.content else ""
    _safe_print(plan_content)
    print("-------------------------------------------\n")

    # Step 2: Pass the plan + original message to the execution agent
    combined_prompt = (
        f"Original Customer Ticket:\n{ticket_message}\n\n"
        f"Planner's Sub-task Plan & Routing:\n{plan_content}\n\n"
        f"Please execute the sub-tasks in the plan and provide the final customer response."
    )

    print("--- [STEP 2: PLAN EXECUTION & RESOLUTION] ---")
    exec_response = _run_with_retry(execution_agent, combined_prompt)
    # Extract final answer: prefer .content, fall back to last non-tool-call assistant msg
    exec_content = exec_response.content or ""
    if not exec_content and exec_response.messages:
        for msg in reversed(exec_response.messages):
            if getattr(msg, "role", "") == "assistant" and not getattr(msg, "tool_calls", None):
                exec_content = str(msg.content or "")
                break

    # If still empty, the model returned no final text after tool calls — nudge it once
    if not exec_content:
        print("[WARN] Empty response from execution agent; sending follow-up nudge...")
        nudge_response = _run_with_retry(
            execution_agent,
            "Based on the information above, please now write your complete response to the customer.",
        )
        exec_content = nudge_response.content or ""
        if not exec_content and nudge_response.messages:
            for msg in reversed(nudge_response.messages):
                if getattr(msg, "role", "") == "assistant" and not getattr(msg, "tool_calls", None):
                    exec_content = str(msg.content or "")
                    break

    _safe_print(exec_content)
    print("----------------------------------------------\n")

    # Extract if escalated from the response content
    escalated = "escalat" in exec_content.lower() or any(
        "escalate" in str(msg) for msg in (exec_response.messages or [])
    )

    return {
        "plan": plan_content,
        "response": exec_content,
        "raw_response": exec_response,
        "escalated": escalated,
    }


# Allow quick testing: `python agent.py`
if __name__ == "__main__":
    result = run_support_resolution(
        "From: anna.jansen@example.com\n"
        "Subject: How long do refunds take?\n\n"
        "Hi, I returned a shirt last week. When can I expect the money back on my iDEAL? Thanks, Anna.",
        interactive=True
    )
