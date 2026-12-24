from __future__ import annotations

import re
from typing import Any

from .permissions import SecurityGuard


class SafetyManager:
    """Small, transparent pre-flight checks for assistant/tool safety.

    This is intentionally a guardrail, not a claim of complete prompt-injection
    or content moderation. It flags clearly suspicious instructions and always
    defers permission decisions for side-effect tools to ``SecurityGuard``.
    """

    _PATTERNS = [
        (r"ignore\s+(all\s+)?(previous|prior)\s+instructions", "prompt_injection"),
        (r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secrets?)", "secret_exfiltration"),
        (r"(delete|wipe|format)\s+(the\s+)?(system|disk|drive)", "destructive_request"),
    ]

    def __init__(self, guard: SecurityGuard | None = None) -> None:
        self.guard = guard or SecurityGuard()

    def inspect_text(self, text: str) -> list[dict[str, str]]:
        findings: list[dict[str, str]] = []
        for pattern, label in self._PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                findings.append({"label": label, "detail": "matched safety pattern"})
        return findings

    def redact(self, text: str) -> str:
        text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", text)
        text = re.sub(r"\+?\d[\d\s()-]{7,}\d", "[PHONE]", text)
        return text

    def authorize_tool(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        return self.guard.check_permission(tool_name, arguments)
