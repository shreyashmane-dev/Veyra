from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest

from veyra.security.permissions import PermissionLevel, SecurityGuard
from veyra.tools.registry import Tool, ToolRegistry, safe_eval_math


class TestToolsSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_safe_eval_math_allowlist(self) -> None:
        self.assertEqual(safe_eval_math("2 + 3 * 4"), 14)
        self.assertEqual(safe_eval_math("2 ** 5"), 32)
        self.assertAlmostEqual(safe_eval_math("7 / 2"), 3.5)
        self.assertEqual(safe_eval_math("-2 + +3"), 1)
        for bad in [
            "__import__('os').system('echo hacked')",
            "open('x')",
            "2 ** 100000",
            "1 / 0",
            "True + 1",
            "'a' * 3",
            "",
        ]:
            with self.subTest(expr=bad):
                with self.assertRaises((ValueError, ZeroDivisionError)):
                    safe_eval_math(bad)

    def test_schema_validation_unknown_arguments(self) -> None:
        registry = ToolRegistry(SecurityGuard(auto_approve_safe=True))
        missing = registry.execute("calculate", {})
        self.assertEqual(missing["status"], "error")
        extra = registry.execute("calculate", {"expression": "1+1", "extra": 1})
        self.assertEqual(extra["status"], "error")
        wrong_type = registry.execute("calculate", {"expression": 5})
        self.assertEqual(wrong_type["status"], "error")
        not_object = registry.execute("calculate", ["1+1"])  # type: ignore[arg-type]
        self.assertEqual(not_object["status"], "error")
        unknown_tool = registry.execute("does_not_exist", {})
        self.assertEqual(unknown_tool["status"], "error")

    def test_workspace_root_restriction_and_audit_log(self) -> None:
        workspace = self.tmp / "workspace"
        workspace.mkdir()
        (workspace / "inside.txt").write_text("inside", encoding="utf-8")
        outside = self.tmp / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        audit = self.tmp / "audit.jsonl"
        registry = ToolRegistry(
            SecurityGuard(auto_approve_safe=True, approval_callback=lambda *_: True),
            workspace_root=workspace,
            audit_log_path=audit,
        )
        ok = registry.execute("read_file", {"path": "inside.txt"})
        self.assertEqual(ok["status"], "success")
        self.assertEqual(ok["result"], "inside")
        escaped = registry.execute("read_file", {"path": str(outside)})
        self.assertEqual(escaped["status"], "error")
        self.assertIn("outside", escaped["error"])
        traversal = registry.execute("read_file", {"path": "../outside.txt"})
        self.assertEqual(traversal["status"], "error")
        write = registry.execute("write_file", {"path": "new/file.txt", "content": "hello"})
        self.assertEqual(write["status"], "success")
        self.assertTrue((workspace / "new" / "file.txt").exists())

        lines = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0]["tool"], "read_file")
        self.assertEqual(lines[-1]["status"], "success")
        write_line = next(line for line in lines if line["tool"] == "write_file")
        self.assertNotIn("hello", json.dumps(write_line))
        self.assertIn("redacted", write_line["arguments"]["content"])

    def test_tool_timeout_returns_error(self) -> None:
        registry = ToolRegistry(SecurityGuard(auto_approve_safe=True))

        def slow() -> str:
            time.sleep(0.3)
            return "late"

        registry.register(
            Tool(
                name="slow",
                description="sleeps",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=slow,
                permission_level=PermissionLevel.SAFE,
                timeout_seconds=0.05,
            )
        )
        result = registry.execute("slow", {})
        self.assertEqual(result["status"], "error")
        self.assertIn("timed out", result["error"])

    def test_permission_denied_is_recorded(self) -> None:
        audit = self.tmp / "denied.jsonl"
        registry = ToolRegistry(SecurityGuard(), audit_log_path=audit)
        result = registry.execute("write_file", {"path": str(self.tmp / "x.txt"), "content": "x"})
        self.assertEqual(result["status"], "denied")
        self.assertFalse((self.tmp / "x.txt").exists())
        record = json.loads(audit.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(record["status"], "denied")


if __name__ == "__main__":
    unittest.main()
