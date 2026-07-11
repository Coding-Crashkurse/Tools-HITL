"""BankAgentExecutor: bridge between A2A (v1) and the LangGraph agent.

v1 streaming rules:
- New task: ALWAYS enqueue the Task object first, then only status events.
- Resume (task was input-required): do NOT re-enqueue the stored Task object.
  A Task event with state=INPUT_REQUIRED counts as final for the EventConsumer
  and would end the new stream immediately. Send a WORKING status update instead.
"""

import logging

from google.protobuf.json_format import MessageToDict
from langgraph.types import Command

from a2a.helpers import (
    get_data_parts,
    get_message_text,
    new_data_part,
    new_message,
    new_task_from_user_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Role, TaskState

from agent.graph import graph

logger = logging.getLogger(__name__)

# Conversation memory per A2A context (context_id -> LangChain messages).
# The checkpointer thread is task-scoped; this is the bracket across tasks.
CONTEXT_HISTORY: dict[str, list] = {}

INTERRUPT_HINTS = {
    "transfer_form": "Please complete the transfer details.",
    "confirmation": "Everything looks good. Execute the transfer?",
}


def _acting_user(context: RequestContext) -> str:
    if context.message and context.message.HasField("metadata"):
        meta = MessageToDict(context.message.metadata)
        if meta.get("acting_user"):
            return str(meta["acting_user"]).lower()
    return "alice"


class BankAgentExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        resuming = (
            context.current_task is not None
            and context.current_task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        )
        if resuming:
            task = context.current_task
        else:
            task = context.current_task or new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(TaskState.TASK_STATE_WORKING)

        # thread_id = task_id: the workflow state (slots, pending interrupt) is
        # isolated per task. The conversation history is context-scoped and is
        # seeded into new tasks as their initial state (CONTEXT_HISTORY).
        config = {"configurable": {"thread_id": task.id}}

        try:
            if resuming:
                data = get_data_parts(context.message.parts)
                payload = data[0] if data else {"kind": "text", "text": get_message_text(context.message)}
                logger.info("Resuming task %s with payload kind=%s", task.id, payload.get("kind"))
                result = await graph.ainvoke(Command(resume=payload), config)
            else:
                history = CONTEXT_HISTORY.get(task.context_id, [])
                result = await graph.ainvoke(
                    {
                        "messages": [*history, ("user", get_message_text(context.message))],
                        "acting_user": _acting_user(context),
                    },
                    config,
                )
        except Exception:
            logger.exception("Graph execution failed for task %s", task.id)
            await updater.update_status(
                TaskState.TASK_STATE_FAILED,
                message=new_message(
                    [new_text_part("Internal error while processing your request.")],
                    context_id=task.context_id, task_id=task.id, role=Role.ROLE_AGENT,
                ),
            )
            return

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            hint = INTERRUPT_HINTS.get(payload.get("kind"), "Additional input required.")
            message = new_message(
                [new_text_part(hint), new_data_part(payload)],
                context_id=task.context_id, task_id=task.id, role=Role.ROLE_AGENT,
            )
            await updater.update_status(TaskState.TASK_STATE_INPUT_REQUIRED, message=message)
        else:
            # Task finished: copy this task thread's transcript into the
            # context-scoped memory (for follow-up tasks in the same chat).
            CONTEXT_HISTORY[task.context_id] = list(result.get("messages", []))
            answer = result.get("answer") or "Okay."
            message = new_message(
                [new_text_part(answer)],
                context_id=task.context_id, task_id=task.id, role=Role.ROLE_AGENT,
            )
            # A declined confirmation is a normal business outcome of the
            # dialog, so the task ends as completed. The A2A canceled state
            # is reserved for protocol-level cancellation via tasks/cancel
            # (handled by the cancel() method below).
            await updater.update_status(TaskState.TASK_STATE_COMPLETED, message=message)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task:
            updater = TaskUpdater(event_queue, task.id, task.context_id)
            await updater.update_status(TaskState.TASK_STATE_CANCELED)
