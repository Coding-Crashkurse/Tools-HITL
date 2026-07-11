"""Frontend server (port 8000): serves the chat UI and acts as the A2A client.

The browser only talks REST/JSON to this server; all communication with the
agent server goes exclusively through A2A (JSON-RPC).

Auth (POC level): cookie-based server-side sessions. Every user shares the
demo password "test"; the acting user for A2A metadata is taken from the
session, never from the request body.
"""

import logging
import os
import secrets
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from frontend.a2a_client import BankAgentClient

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PORT = int(os.getenv("FRONTEND_PORT", "8000"))
AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8001")
STATIC_DIR = Path(__file__).parent / "static"

DEMO_PASSWORD = "test"  # POC: same password for everyone, no hashing
SESSION_COOKIE = "nova_session"

app = FastAPI(title="Bank Transfer Frontend")
a2a = BankAgentClient(AGENT_URL)

# token -> {"user_id": ..., "name": ..., "context_id": ..., "task_id": ...}
# task_id is only kept while the task is input-required.
SESSIONS: dict[str, dict[str, Optional[str]]] = {}


class LoginRequest(BaseModel):
    user_id: str
    password: str


class ChatRequest(BaseModel):
    text: Optional[str] = None
    form: Optional[dict[str, Any]] = None  # DataPart payload (form_submit / confirm)


async def _fetch_accounts() -> dict:
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{AGENT_URL}/accounts", timeout=10)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Bank backend is not reachable") from exc


def _session(request: Request) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    session = SESSIONS.get(token) if token else None
    if session is None:
        raise HTTPException(401, "Not signed in")
    return session


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/users")
async def users() -> list[dict]:
    """Public: id + name only, for the login screen (no balances, no IBANs)."""
    accounts = await _fetch_accounts()
    return [{"id": uid, "name": acc["name"]} for uid, acc in accounts.items()]


@app.post("/api/login")
async def login(body: LoginRequest, response: Response) -> dict:
    uid = body.user_id.strip().lower()
    accounts = await _fetch_accounts()
    if uid not in accounts or body.password != DEMO_PASSWORD:
        raise HTTPException(401, "Invalid user or password")
    token = secrets.token_hex(16)
    SESSIONS[token] = {
        "user_id": uid,
        "name": accounts[uid]["name"],
        "context_id": None,
        "task_id": None,
    }
    response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="lax")
    logger.info("Login: %s", uid)
    return {"user_id": uid, "name": accounts[uid]["name"]}


@app.post("/api/logout")
async def logout(request: Request, response: Response) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        SESSIONS.pop(token, None)
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/me")
async def me(request: Request) -> dict:
    session = _session(request)
    return {"user_id": session["user_id"], "name": session["name"]}


@app.get("/api/accounts")
async def accounts(request: Request) -> dict:
    """Own account with balance; other accounts only as recipients
    (name + IBAN), their balances are never exposed to the browser."""
    session = _session(request)
    accounts = await _fetch_accounts()
    uid = session["user_id"]
    return {
        "me": {"id": uid, **accounts[uid]},
        "others": [
            {"id": k, "name": v["name"], "iban": v["iban"]}
            for k, v in accounts.items()
            if k != uid
        ],
    }


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    session = _session(request)
    if not req.text and req.form is None:
        raise HTTPException(400, "text or form required")

    # Continue an active input-required task (same task_id + context_id),
    # otherwise start a new task within the existing context.
    task_id = session["task_id"]
    context_id = session["context_id"]

    try:
        result = await a2a.send(
            acting_user=session["user_id"],
            text=req.text,
            data=req.form,
            task_id=task_id,
            context_id=context_id,
        )
    except Exception as exc:
        logger.exception("A2A send_message failed")
        raise HTTPException(502, f"Agent unreachable or error: {exc}") from exc

    session["context_id"] = result["context_id"]
    if result["state"] == "input-required":
        session["task_id"] = result["task_id"]
        logger.info(
            "User %s: task %s is waiting for input (will be continued on next send)",
            session["user_id"], result["task_id"],
        )
    else:
        session["task_id"] = None

    result["continuation"] = bool(task_id)
    return result


@app.post("/api/reset")
async def reset(request: Request) -> dict:
    """New chat: drop context/task so the next message opens a new context."""
    session = _session(request)
    session["context_id"] = None
    session["task_id"] = None
    return {"ok": True}


if __name__ == "__main__":
    # 127.0.0.1 instead of localhost: on Windows, Docker Desktop (wslrelay)
    # tends to occupy ::1:8000, which would make the IPv6 bind fail.
    uvicorn.run(app, host="127.0.0.1", port=PORT)
