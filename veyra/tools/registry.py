from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime, timezone
import json
import math
import operator
from pathlib import Path
import threading
import time
from typing import Any, Callable

from ..security.permissions import PermissionLevel, SecurityGuard


class ToolArgumentError(ValueError):
    """Raised when tool arguments do not match the declared JSON schema."""


_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float | int:
    """Evaluates a pure arithmetic expression using a strict AST allowlist."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > 500:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid arithmetic expression: {exc.msg}") from exc

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent is too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            result = _ALLOWED_BINOPS[type(node.op)](left, right)
            if isinstance(result, complex):
                raise ValueError("complex results are not supported")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](_eval(node.operand))
        raise ValueError(f"disallowed expression element: {type(node).__name__}")

    value = _eval(tree)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError("result is not finite")
    return value


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    expected = schema.get("type")
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
    }
    if expected:
        allowed_types = expected if isinstance(expected, list) else [expected]
        if any(t not in checks for t in allowed_types):
            raise ToolArgumentError(f"Unsupported schema type for {path}: {expected}")
        if not any(checks[t](value) for t in allowed_types):
            raise ToolArgumentError(f"Argument '{path}' must be of type {expected}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise ToolArgumentError(f"Argument '{path}' is shorter than minLength")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise ToolArgumentError(f"Argument '{path}' is longer than maxLength")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolArgumentError(f"Argument '{path}' is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolArgumentError(f"Argument '{path}' is above maximum")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{i}]")


def validate_arguments(arguments: Any, schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ToolArgumentError("arguments must be a JSON object")
    if schema.get("type", "object") != "object":
        raise ToolArgumentError("tool parameter schema must describe an object")
    properties = schema.get("properties", {})
    for required in schema.get("required", []):
        if required not in arguments:
            raise ToolArgumentError(f"Missing required argument: {required}")
    if schema.get("additionalProperties") is False:
        unknown = set(arguments) - set(properties)
        if unknown:
            raise ToolArgumentError(f"Unknown arguments: {', '.join(sorted(unknown))}")
    for name, value in arguments.items():
        if name in properties:
            _validate_value(value, properties[name], name)
    return arguments


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., Any],
        permission_level: PermissionLevel = PermissionLevel.SAFE,
        side_effects: str = "none",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.permission_level = permission_level
        self.side_effects = side_effects
        self.timeout_seconds = timeout_seconds

    def execute(self, **kwargs: Any) -> Any:
        return self.handler(**kwargs)

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "permission_level": self.permission_level.value,
            "side_effects": self.side_effects,
            "timeout_seconds": self.timeout_seconds,
        }


class ToolRegistry:
    """Registry for structured tool definitions and secure, validated execution."""

    def __init__(
        self,
        security_guard: SecurityGuard | None = None,
        workspace_root: str | Path | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.tools: dict[str, Tool] = {}
        self.security = security_guard or SecurityGuard()
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._audit_lock = threading.Lock()
        self._register_default_tools()

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool
        self.security.register_tool(tool.name, tool.permission_level)

    def get_tool(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser()
        if self.workspace_root is not None:
            candidate = (path if path.is_absolute() else self.workspace_root / path).resolve()
            try:
                candidate.relative_to(self.workspace_root)
            except ValueError as exc:
                raise PermissionError(
                    f"Path '{raw_path}' resolves outside the configured workspace root"
                ) from exc
            return candidate
        return path

    def _audit(
        self,
        name: str,
        arguments: dict[str, Any],
        status: str,
        started: float,
        error: str | None = None,
    ) -> None:
        if not self.audit_log_path:
            return
        safe_args: dict[str, Any] = {}
        for key, value in arguments.items():
            if key in {"content", "password", "secret", "token", "api_key"}:
                safe_args[key] = f"<redacted:{len(str(value))} chars>"
            else:
                safe_args[key] = value
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": name,
            "arguments": safe_args,
            "status": status,
            "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "error": error,
        }
        with self._audit_lock:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validates schema and permission, then executes the named tool."""
        started = time.perf_counter()
        arguments = arguments if arguments is not None else {}
        tool = self.get_tool(name)
        if not tool:
            self._audit(name, arguments, "error", started, "not found")
            return {"status": "error", "error": f"Tool '{name}' not found."}

        try:
            validate_arguments(arguments, tool.parameters)
        except ToolArgumentError as exc:
            self._audit(name, arguments, "error", started, str(exc))
            return {"status": "error", "error": f"Invalid arguments: {exc}"}

        if not self.security.check_permission(name, arguments):
            self._audit(name, arguments, "denied", started, "permission denied")
            return {
                "status": "denied",
                "error": f"Permission denied for tool '{name}' ({tool.permission_level.value}).",
            }

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(tool.execute, **arguments)
        try:
            result = future.result(timeout=tool.timeout_seconds)
            pool.shutdown(wait=False)
            self._audit(name, arguments, "success", started)
            return {"status": "success", "result": result}
        except FutureTimeout:
            future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            error = f"Tool '{name}' timed out after {tool.timeout_seconds}s"
            self._audit(name, arguments, "error", started, error)
            return {"status": "error", "error": error}
        except Exception as exc:
            pool.shutdown(wait=False)
            self._audit(name, arguments, "error", started, str(exc))
            return {"status": "error", "error": str(exc)}

    def list_tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.tools.values()]

    def _register_default_tools(self) -> None:
        def read_file(path: str) -> str:
            p = self._resolve_path(path)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"File '{path}' does not exist.")
            return p.read_text(encoding="utf-8", errors="replace")[:10000]

        def list_directory(path: str = ".") -> list[str]:
            p = self._resolve_path(path)
            if not p.exists() or not p.is_dir():
                raise FileNotFoundError(f"Directory '{path}' does not exist.")
            return [f.name for f in p.iterdir()][:100]

        def calculate(expression: str) -> str:
            value = safe_eval_math(expression)
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)

        def write_file(path: str, content: str) -> str:
            p = self._resolve_path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"Successfully wrote {len(content)} characters to '{path}'."

        self.register(
            Tool(
                name="read_file",
                description="Reads up to 10,000 characters from a local text file.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "minLength": 1}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
                handler=read_file,
                permission_level=PermissionLevel.SAFE,
                side_effects="reads local file",
            )
        )
        self.register(
            Tool(
                name="list_directory",
                description="Lists files and folders inside a directory.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "additionalProperties": False,
                },
                handler=list_directory,
                permission_level=PermissionLevel.SAFE,
                side_effects="reads local directory",
            )
        )
        self.register(
            Tool(
                name="calculate",
                description="Safely calculates a pure arithmetic expression.",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 500}},
                    "required": ["expression"],
                    "additionalProperties": False,
                },
                handler=calculate,
                permission_level=PermissionLevel.SAFE,
                side_effects="none",
            )
        )
        self.register(
            Tool(
                name="write_file",
                description="Writes content to a file on disk (requires approval).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
                handler=write_file,
                permission_level=PermissionLevel.CAUTION,
                side_effects="creates or overwrites a local file",
            )
        )


class ToolExecutor:
    """Thin execution façade kept separate for assistant/planner dependency injection."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or ToolRegistry()

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.registry.execute(name, arguments or {})

    def schemas(self) -> list[dict[str, Any]]:
        return self.registry.list_tool_schemas()
