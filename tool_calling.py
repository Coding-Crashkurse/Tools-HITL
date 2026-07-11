import json
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()

ACCOUNTS = {"alice": 2500.00, "bob": 1200.50, "charlie": 310.75}
ACTING_USER = "alice"


@tool
def transfer_money(recipient: str, amount: float, purpose: str = "") -> dict:
    """Transfer money from the acting user's account to another user.

    recipient is the user id (alice, bob or charlie), amount is in EUR,
    purpose is an optional payment reference.
    """
    sender = ACTING_USER
    if recipient not in ACCOUNTS:
        return {"ok": False, "error": f"unknown recipient '{recipient}'"}
    if recipient == sender:
        return {"ok": False, "error": "recipient must differ from sender"}
    if amount <= 0:
        return {"ok": False, "error": "amount must be positive"}
    if amount > ACCOUNTS[sender]:
        return {"ok": False, "error": f"amount exceeds balance ({ACCOUNTS[sender]:.2f} EUR)"}
    ACCOUNTS[sender] -= amount
    ACCOUNTS[recipient] += amount
    return {"ok": True, "from": sender, "to": recipient, "amount": amount, "purpose": purpose}


def print_balances() -> None:
    print("Balances:", " | ".join(f"{u} {b:.2f}" for u, b in ACCOUNTS.items()))


def build_messages(user_text: str) -> list:
    return [
        SystemMessage(
            f"You are a banking assistant. The acting user is '{ACTING_USER}'. "
            "If you have no way to actually perform an action, say so plainly "
            "instead of pretending to do it."
        ),
        HumanMessage(user_text),
    ]


def main() -> None:
    model_name = os.getenv("LLM_MODEL") or "openai:" + os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = init_chat_model(model_name)
    user_text = "Transfer 50 euros to Bob for pizza"

    print("--- Run 1: same prompt, NO tool registered ---")
    print("User    :", user_text)
    response = llm.invoke(build_messages(user_text))
    print("Model   :", response.content)
    print_balances()

    print()
    print("--- Run 2: tool registered via bind_tools ---")
    llm_with_tool = llm.bind_tools([transfer_money])
    messages = build_messages(user_text)
    print("User    :", user_text)

    response = llm_with_tool.invoke(messages)
    if not response.tool_calls:
        print("Model   :", response.content)
        return
    call = response.tool_calls[0]
    print("Proposal:")
    print(json.dumps(response.tool_calls, indent=2))

    if call["name"] != transfer_money.name:
        print("Unknown tool proposed:", call["name"])
        return
    result = transfer_money.invoke(call["args"])
    print("Executed:", f"transfer_money.invoke({call['args']})")
    print("Result  :", result)
    print_balances()

    messages += [response, ToolMessage(json.dumps(result), tool_call_id=call["id"])]
    closing = llm_with_tool.invoke(messages)
    print("Model   :", closing.content)


if __name__ == "__main__":
    main()
