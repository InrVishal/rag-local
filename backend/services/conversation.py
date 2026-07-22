"""In-memory conversation memory.

Keeps a bounded, per-conversation message history so multi-turn chats have context.
Behind a small interface so a DB-backed implementation can replace it without touching
the chat service.
"""

from __future__ import annotations

from collections import defaultdict

from models.chat import Message


class ConversationStore:
    def __init__(self, max_messages: int = 20) -> None:
        self._history: dict[str, list[Message]] = defaultdict(list)
        self._max = max_messages

    def history(self, conversation_id: str) -> list[Message]:
        return list(self._history.get(conversation_id, []))

    def append(self, conversation_id: str, message: Message) -> None:
        history = self._history[conversation_id]
        history.append(message)
        # Trim from the front, keeping the most recent turns.
        if len(history) > self._max:
            del history[: len(history) - self._max]

    def clear(self, conversation_id: str) -> None:
        self._history.pop(conversation_id, None)
