"""Agent server (port 8001): a2a-sdk v1 routes on FastAPI + GET /accounts."""

import logging
import os

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)

from agent.bank import ACCOUNTS
from agent.executor import BankAgentExecutor

load_dotenv()
logging.basicConfig(level=logging.INFO)

PORT = int(os.getenv("AGENT_PORT", "8001"))
URL = os.getenv("AGENT_URL", f"http://localhost:{PORT}")

agent_card = AgentCard(
    name="Bank Transfer Agent",
    description=(
        "Chatbot for bank transfers between three fictional accounts. "
        "If details are missing, the agent asks via input-required with a "
        "dynamic form specification (human in the loop)."
    ),
    version="0.1.0",
    supported_interfaces=[AgentInterface(url=URL, protocol_binding="JSONRPC")],
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    skills=[
        AgentSkill(
            id="bank_transfer",
            name="Bank transfer",
            description="Transfers money between the accounts of Alice, Bob and Charlie, with follow-up questions and confirmation.",
            tags=["banking", "transfer", "hitl"],
            examples=["Transfer 50 euros to Bob for pizza", "What is my balance?"],
        )
    ],
)

handler = DefaultRequestHandler(
    agent_executor=BankAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)

app = FastAPI(title="Bank Transfer Agent")
add_a2a_routes_to_fastapi(
    app,
    agent_card_routes=create_agent_card_routes(agent_card),
    jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"),
)


@app.get("/accounts")
async def accounts() -> dict:
    """UI helper for the frontend (deliberately outside of A2A)."""
    return ACCOUNTS


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=PORT)
