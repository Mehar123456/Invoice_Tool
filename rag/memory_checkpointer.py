"""In-memory conversation checkpointer backed by LangGraph's MemorySaver."""

from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import MemorySaver


class InMemoryConversationCheckpointer:
    """Stores and retrieves multi-turn chat history per thread_id in memory."""

    def __init__(self, saver: MemorySaver | None = None) -> None:
        self.saver = saver or MemorySaver()
        self._threads: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

    def get_history(self, thread_id: str) -> list[dict[str, str]]:
        """Return ordered conversation messages for a thread_id."""
        ckpt_tuple = self.saver.get_tuple(self._config(thread_id))
        if ckpt_tuple is None:
            return []
        messages = ckpt_tuple.checkpoint.get("channel_values", {}).get("messages", [])
        return [dict(msg) for msg in messages]

    def append_turn(
        self,
        thread_id: str,
        user_message: str,
        assistant_message: str,
    ) -> list[dict[str, str]]:
        """Append a user/assistant turn and persist a new checkpoint in memory."""
        config = self._config(thread_id)
        existing_tuple = self.saver.get_tuple(config)

        if existing_tuple is None:
            checkpoint = empty_checkpoint()
            prev_messages: list[dict[str, str]] = []
            step = 0
            parent_config = None
        else:
            checkpoint = dict(existing_tuple.checkpoint)
            checkpoint["channel_values"] = dict(checkpoint.get("channel_values", {}))
            checkpoint["channel_versions"] = dict(checkpoint.get("channel_versions", {}))
            prev_messages = list(checkpoint["channel_values"].get("messages", []))
            step = int(existing_tuple.metadata.get("step", 0)) + 1
            parent_config = existing_tuple.config

        updated_messages = prev_messages + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ]
        checkpoint["channel_values"]["messages"] = updated_messages
        next_version = len(updated_messages)
        checkpoint["channel_versions"]["messages"] = next_version

        self.saver.put(
            parent_config or config,
            checkpoint,
            {"source": "loop", "step": step, "parents": {}},
            {"messages": next_version},
        )
        first_user_msg = next(
            (m["content"] for m in updated_messages if m.get("role") == "user"),
            user_message,
        )
        title = (first_user_msg[:48] + "...") if len(first_user_msg) > 48 else first_user_msg
        self._threads[thread_id] = {
            "thread_id": thread_id,
            "title": title or "Conversation",
            "message_count": len(updated_messages),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        return updated_messages

    def list_threads(self) -> list[dict[str, Any]]:
        """Return saved conversation threads ordered by most recently updated."""
        return sorted(
            self._threads.values(),
            key=lambda item: item.get("updated_at", ""),
            reverse=True,
        )

    def clear_thread(self, thread_id: str) -> None:
        """Delete all in-memory checkpoints for a thread_id."""
        self._threads.pop(thread_id, None)
        self.saver.delete_thread(thread_id)

    def format_history(self, thread_id: str, max_turns: int = 6) -> str:
        """Format recent conversation turns for inclusion in LLM prompts."""
        messages = self.get_history(thread_id)
        if not messages:
            return ""
        recent = messages[-(max_turns * 2) :]
        lines = []
        for msg in recent:
            role_label = "User" if msg.get("role") == "user" else "Assistant"
            lines.append(f"{role_label}: {msg.get('content', '')}")
        return "\n".join(lines)
