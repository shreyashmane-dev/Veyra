from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskPlan:
    intent: str
    steps: list[str] = field(default_factory=list)
    requires_tool: bool = False
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


class TaskPlanner:
    """Deterministic planner for VEYRA's supported local tasks.

    It intentionally plans only operations the runtime can execute and verify.
    """

    def plan(self, text: str) -> TaskPlan:
        lowered = text.strip().lower()
        if lowered.startswith("remember "):
            return TaskPlan("remember", ["extract memory", "store in semantic memory with provenance"])
        if lowered.startswith("forget "):
            return TaskPlan("forget", ["search memory", "delete matching explicit memories"])
        if lowered.startswith(("calculate ", "calc ", "math ")):
            return TaskPlan(
                "calculate",
                ["validate arithmetic expression", "execute AST-restricted calculate tool"],
                requires_tool=True,
                tool_name="calculate",
            )
        if lowered.startswith("/tool "):
            return TaskPlan("tool", ["parse tool name and JSON arguments", "validate and execute tool"])
        if lowered in {"who are you", "what are you", "what is your name"}:
            return TaskPlan("identity", ["answer using VEYRA identity metadata"])
        if lowered in {"/help", "help"}:
            return TaskPlan("help", ["describe actually available commands and capabilities"])
        return TaskPlan("chat", ["build bounded context", "call configured model provider"])

    def replan_after_tool_error(self, plan: TaskPlan, error: str) -> TaskPlan:
        return TaskPlan(
            intent=plan.intent,
            steps=[*plan.steps, f"tool failed: {error}", "return error honestly without fabricating a result"],
            requires_tool=plan.requires_tool,
            tool_name=plan.tool_name,
            arguments=plan.arguments,
        )
