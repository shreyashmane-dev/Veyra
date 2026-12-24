from __future__ import annotations

from typing import Any

from ..assistant.engine import AssistantEngine
from ..core.state import CognitiveState
from ..memory.database import MemoryDB
from ..tools.registry import ToolRegistry


class CognitiveCore(AssistantEngine):
    """Backward-compatible name for the original cognitive orchestrator.

    New code should use :class:`veyra.assistant.engine.AssistantEngine`.
    """

    def __init__(
        self,
        engine: Any,
        memory: MemoryDB,
        state: CognitiveState,
        tools: ToolRegistry | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(provider=engine, memory=memory, state=state, tools=tools, **kwargs)
