"""A2A client wrapper (a2a-sdk v1) for the frontend server.

Wraps create_client + send_message (non-streaming, blocking) and the task
continuation: replies to input-required go out as a new message with the
same task_id + context_id.
"""

import logging
from typing import Any

import httpx
from google.protobuf.json_format import MessageToDict

from a2a.client import Client, ClientConfig, create_client
from a2a.helpers import (
    get_data_parts,
    get_text_parts,
    new_data_part,
    new_message,
    new_text_part,
)
from a2a.types import Part, Role, SendMessageRequest, Task, TaskState

logger = logging.getLogger(__name__)

STATE_NAMES = {
    TaskState.TASK_STATE_SUBMITTED: "submitted",
    TaskState.TASK_STATE_WORKING: "working",
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input-required",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_AUTH_REQUIRED: "auth-required",
}


class BankAgentClient:
    def __init__(self, agent_url: str):
        self._agent_url = agent_url
        self._client: Client | None = None

    async def _get_client(self) -> Client:
        if self._client is None:
            # Blocking send_message waits for the whole graph run (including
            # the LLM call); the SDK's default timeout is too short for that.
            self._client = await create_client(
                self._agent_url,
                client_config=ClientConfig(
                    streaming=False,
                    httpx_client=httpx.AsyncClient(timeout=120),
                ),
            )
        return self._client

    async def send(
        self,
        acting_user: str,
        text: str | None = None,
        data: dict[str, Any] | None = None,
        task_id: str | None = None,
        context_id: str | None = None,
    ) -> dict[str, Any]:
        """Sends a user message to the agent and returns the task result.

        Returns: {task_id, context_id, state, text, data}
        """
        parts: list[Part] = []
        if text:
            parts.append(new_text_part(text))
        if data is not None:
            parts.append(new_data_part(data))

        message = new_message(
            parts,
            context_id=context_id,
            task_id=task_id,
            role=Role.ROLE_USER,
        )
        message.metadata.update({"acting_user": acting_user})

        client = await self._get_client()
        request = SendMessageRequest(message=message)

        task: Task | None = None
        async for chunk in client.send_message(request):
            if chunk.HasField("task"):
                task = chunk.task
            elif chunk.HasField("message"):
                # Our agent never uses message mode; handle it defensively.
                return {
                    "task_id": None,
                    "context_id": chunk.message.context_id or None,
                    "state": "completed",
                    "text": "\n".join(get_text_parts(chunk.message.parts)),
                    "data": None,
                }

        if task is None:
            raise RuntimeError("A2A response contained neither task nor message.")

        status_parts = task.status.message.parts if task.status.HasField("message") else []
        texts = get_text_parts(status_parts)
        datas = get_data_parts(status_parts)

        result = {
            "task_id": task.id,
            "context_id": task.context_id,
            "state": STATE_NAMES.get(task.status.state, str(task.status.state)),
            "text": "\n".join(texts) if texts else "",
            "data": datas[0] if datas else None,
        }
        logger.info(
            "A2A task=%s context=%s state=%s (continuation=%s)",
            result["task_id"], result["context_id"], result["state"], bool(task_id),
        )
        return result

    def dump_task(self, task: Task) -> dict:
        return MessageToDict(task)
