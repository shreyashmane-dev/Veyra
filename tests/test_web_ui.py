from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from veyra.app import create_assistant
from veyra.knowledge.retrieval import RetrievalEngine
from veyra.memory.database import MemoryDB
from veyra.web_ui import VeyraHTTPHandler


class TestWebUI(unittest.TestCase):
    """End-to-end smoke test for the stdlib-only VEYRA web server."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db = MemoryDB(self.tmp / "memory.db")
        self.retrieval = RetrievalEngine(self.tmp / "knowledge.db")
        self.assistant, _registry, provider = create_assistant(
            self.db,
            retrieval=self.retrieval,
            model_id="starter",
            workspace_root=self.tmp,
        )
        self.info = provider.info()

        VeyraHTTPHandler.core = self.assistant
        VeyraHTTPHandler.engine_desc = self.info.name
        VeyraHTTPHandler.model_desc = self.info.reason

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), VeyraHTTPHandler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        VeyraHTTPHandler.core = None
        self.retrieval.close()
        self.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _get(self, path: str) -> str:
        with urllib.request.urlopen(self.base + path, timeout=10) as response:
            self.assertEqual(response.status, 200)
            return response.read().decode("utf-8")

    def _post(self, path: str, payload: dict) -> str:
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 200)
            return response.read().decode("utf-8")

    def test_info_chat_and_clear(self) -> None:
        page = self._get("/")
        self.assertIn("VEYRA", page)

        info = json.loads(self._get("/api/info"))
        self.assertEqual(info["model_name"], self.info.name)
        self.assertEqual(info["status"], "online")

        stream = self._post("/api/chat", {"message": "hello"})
        self.assertIn('"token"', stream)
        self.assertIn("data: [DONE]", stream)
        history = self.assistant.history()
        self.assertTrue(any(m["role"] == "user" and m["content"] == "hello" for m in history))

        cleared = json.loads(self._post("/api/clear", {}))
        self.assertEqual(cleared, {"status": "cleared"})
        history = self.assistant.history()
        self.assertFalse(any(m["content"] == "hello" for m in history))

    def test_empty_message_is_rejected(self) -> None:
        request = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps({"message": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
