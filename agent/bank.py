"""In-memory bank ledger + transfer logic. Pure POC code, no persistence."""

ACCOUNTS = {
    "alice":   {"name": "Alice Ackermann", "iban": "DE11 0000 0000 0000 0001", "balance": 2500.00},
    "bob":     {"name": "Bob Berger",      "iban": "DE22 0000 0000 0000 0002", "balance": 1200.50},
    "charlie": {"name": "Charlie Cremer",  "iban": "DE33 0000 0000 0000 0003", "balance": 310.75},
}


def validate_transfer(sender: str, recipient: str | None, amount: float | None) -> dict[str, str]:
    """Validates a transfer. Returns {field_name: error_message}, empty if all good."""
    errors: dict[str, str] = {}
    if recipient is not None:
        if recipient not in ACCOUNTS:
            errors["recipient"] = f"Unknown recipient: {recipient}"
        elif recipient == sender:
            errors["recipient"] = "Recipient must be different from the sender."
    if amount is not None:
        if amount <= 0:
            errors["amount"] = "Amount must be greater than 0."
        elif sender in ACCOUNTS and amount > ACCOUNTS[sender]["balance"]:
            errors["amount"] = (
                f"Amount exceeds your available balance "
                f"({ACCOUNTS[sender]['balance']:.2f} EUR)."
            )
    return errors


def execute_transfer(sender: str, recipient: str, amount: float, purpose: str = "") -> dict:
    """Executes the transfer (side effect!). Validate first."""
    errors = validate_transfer(sender, recipient, amount)
    if sender not in ACCOUNTS:
        errors["sender"] = f"Unknown sender: {sender}"
    if errors:
        return {"ok": False, "errors": errors}
    ACCOUNTS[sender]["balance"] = round(ACCOUNTS[sender]["balance"] - amount, 2)
    ACCOUNTS[recipient]["balance"] = round(ACCOUNTS[recipient]["balance"] + amount, 2)
    return {
        "ok": True,
        "from": sender,
        "to": recipient,
        "amount": amount,
        "purpose": purpose,
        "new_balance": ACCOUNTS[sender]["balance"],
    }
