"""LangGraph StateGraph: intent/slot extraction -> form interrupt -> confirmation interrupt -> transfer.

The checkpointer thread_id equals the A2A task_id (set in the executor).
Interrupts live in their own side-effect-free nodes; the actual transfer
(side effect) runs in a separate node AFTER the confirmation interrupt.
"""

import os
from typing import Annotated, Literal, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agent import bank

load_dotenv()

REQUIRED_SLOTS = ["recipient", "amount"]


class GraphState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    acting_user: str
    recipient: Optional[str]
    amount: Optional[float]
    purpose: Optional[str]
    intent: str
    answer: str
    confirmed: bool


class IntentExtraction(BaseModel):
    """Structured analysis of the latest user message."""

    intent: Literal["transfer", "other"] = Field(
        description="'transfer' if the user wants to send money, otherwise 'other'."
    )
    recipient: Optional[str] = Field(
        default=None,
        description="Recipient user id (alice, bob or charlie) if mentioned. Map names to ids.",
    )
    amount: Optional[float] = Field(
        default=None, description="Amount in EUR, if mentioned."
    )
    purpose: Optional[str] = Field(
        default=None, description="Payment reference, if mentioned."
    )
    reply: Optional[str] = Field(
        default=None,
        description="For intent='other': a direct, friendly answer in English (e.g. balance information).",
    )


_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        model = os.getenv("LLM_MODEL")
        if not model:
            model = "openai:" + os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        _llm = init_chat_model(model).with_structured_output(IntentExtraction)
    return _llm


def _system_prompt(acting_user: str) -> str:
    acc = bank.ACCOUNTS.get(acting_user, {})
    others = "\n".join(
        f"- {uid}: {a['name']} ({a['iban']})" for uid, a in bank.ACCOUNTS.items()
    )
    return (
        "You are a banking assistant for transfers between three fictional accounts.\n"
        f"The acting user is '{acting_user}' ({acc.get('name', '?')}), "
        f"current balance: {acc.get('balance', 0):.2f} EUR, IBAN: {acc.get('iban', '?')}.\n"
        f"All accounts:\n{others}\n\n"
        "Analyze the latest user message:\n"
        "- Does the user want to transfer money? Then intent='transfer' and extract the slots "
        "(recipient as user id, amount in EUR, purpose). Only extract what the user actually "
        "said: NEVER guess, assume or invent a recipient, amount or purpose. If the user did "
        "not name a recipient, recipient MUST be null. If no amount was given, amount MUST be "
        "null. Missing slots are collected later via a form, so leaving them null is correct. "
        "The recipient can never be the acting user themselves.\n"
        "- Otherwise intent='other' and answer the question directly in 'reply' in English "
        "(you know the acting user's balance but not the balances of the others; "
        "never reveal other users' balances)."
    )


def _recipient_mentioned(recipient: str, messages: list) -> bool:
    """Deterministic guard against hallucinated recipients: the extracted
    recipient must actually appear somewhere in the conversation (user id,
    first name or full name), otherwise it is dropped."""
    acc = bank.ACCOUNTS.get(recipient)
    if not acc:
        return False
    text = " ".join(
        m.content for m in messages if isinstance(getattr(m, "content", None), str)
    ).lower()
    first_name = acc["name"].split()[0].lower()
    return recipient in text or first_name in text or acc["name"].lower() in text


def analyze(state: GraphState) -> dict:
    """Intent + slot extraction via LLM. Fully overwrites old slots (fresh task)."""
    extraction: IntentExtraction = _get_llm().invoke(
        [("system", _system_prompt(state["acting_user"]))] + state["messages"]
    )
    recipient = (extraction.recipient or "").lower() or None
    if recipient and not _recipient_mentioned(recipient, state["messages"]):
        recipient = None
    update = {
        "intent": extraction.intent,
        "recipient": recipient,
        "amount": extraction.amount,
        "purpose": extraction.purpose,
        "confirmed": False,
        "answer": "",
    }
    if extraction.intent == "other":
        update["answer"] = extraction.reply or "How can I help you?"
        update["messages"] = [("assistant", update["answer"])]
    return update


def route_intent(state: GraphState) -> str:
    return "collect" if state.get("intent") == "transfer" else END


def _form_spec(state: GraphState, missing: list[str], errors: dict[str, str]) -> dict:
    sender = state["acting_user"]
    options = [
        {"value": uid, "label": acc["name"]}
        for uid, acc in bank.ACCOUNTS.items()
        if uid != sender
    ]
    prefill = {
        k: v
        for k, v in (
            ("recipient", state.get("recipient")),
            ("amount", state.get("amount")),
            ("purpose", state.get("purpose")),
        )
        if v not in (None, "")
    }
    return {
        "kind": "transfer_form",
        "fields": [
            {"name": "recipient", "label": "Recipient", "type": "select",
             "options": options, "required": True},
            {"name": "amount", "label": "Amount (EUR)", "type": "number",
             "min": 0.01, "required": True},
            {"name": "purpose", "label": "Reference", "type": "text",
             "required": False},
        ],
        "prefill": prefill,
        "missing": missing,
        "errors": errors,
    }


def collect(state: GraphState) -> dict:
    """Validates the slots; if anything is missing or invalid -> form interrupt.

    The node is re-entered via a conditional edge until everything is valid,
    so there is exactly one interrupt() per node execution.
    """
    sender = state["acting_user"]
    missing = [s for s in REQUIRED_SLOTS if state.get(s) in (None, "")]
    errors = bank.validate_transfer(sender, state.get("recipient"), state.get("amount"))
    if not missing and not errors:
        return {}

    submitted = interrupt(_form_spec(state, missing, errors))

    values = submitted.get("values", {}) if isinstance(submitted, dict) else {}
    update: dict = {}
    if values.get("recipient"):
        update["recipient"] = str(values["recipient"]).lower()
    if values.get("amount") not in (None, ""):
        try:
            update["amount"] = float(values["amount"])
        except (TypeError, ValueError):
            update["amount"] = None
    if "purpose" in values:
        update["purpose"] = str(values["purpose"] or "")
    return update


def route_collect(state: GraphState) -> str:
    missing = [s for s in REQUIRED_SLOTS if state.get(s) in (None, "")]
    errors = bank.validate_transfer(
        state["acting_user"], state.get("recipient"), state.get("amount")
    )
    return "confirm" if not missing and not errors else "collect"


def confirm(state: GraphState) -> dict:
    """Confirmation interrupt: 'Everything looks good. Execute the transfer?'"""
    payload = {
        "kind": "confirmation",
        "message": "Everything looks good. Execute the transfer?",
        "summary": {
            "from": state["acting_user"],
            "to": state["recipient"],
            "amount": state["amount"],
            "purpose": state.get("purpose") or "",
        },
    }
    response = interrupt(payload)
    confirmed = bool(isinstance(response, dict) and response.get("confirmed"))
    return {"confirmed": confirmed}


def route_confirm(state: GraphState) -> str:
    return "execute" if state.get("confirmed") else "cancel"


def execute(state: GraphState) -> dict:
    """Side effect: run the transfer, deliberately only AFTER the confirmation interrupt."""
    result = bank.execute_transfer(
        state["acting_user"], state["recipient"], state["amount"],
        state.get("purpose") or "",
    )
    if result["ok"]:
        recipient_name = bank.ACCOUNTS[state["recipient"]]["name"]
        answer = (
            f"Transfer complete: {result['amount']:.2f} EUR sent to {recipient_name}"
            + (f" ({result['purpose']})" if result["purpose"] else "")
            + f". Your new balance is {result['new_balance']:.2f} EUR."
        )
    else:
        details = "; ".join(result["errors"].values())
        answer = f"Transfer failed: {details}"
    return {"answer": answer, "messages": [("assistant", answer)]}


def cancel(state: GraphState) -> dict:
    answer = "No problem, the transfer was cancelled. No money was moved."
    return {"answer": answer, "messages": [("assistant", answer)]}


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("analyze", analyze)
    builder.add_node("collect", collect)
    builder.add_node("confirm", confirm)
    builder.add_node("execute", execute)
    builder.add_node("cancel", cancel)

    builder.add_edge(START, "analyze")
    builder.add_conditional_edges("analyze", route_intent, {"collect": "collect", END: END})
    builder.add_conditional_edges("collect", route_collect, {"confirm": "confirm", "collect": "collect"})
    builder.add_conditional_edges("confirm", route_confirm, {"execute": "execute", "cancel": "cancel"})
    builder.add_edge("execute", END)
    builder.add_edge("cancel", END)

    return builder.compile(checkpointer=InMemorySaver())


graph = build_graph()
