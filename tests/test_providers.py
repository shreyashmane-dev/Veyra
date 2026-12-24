from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from veyra.memory.database import MemoryDB
from veyra.providers import (
    ModelRegistry,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderUnavailableError,
    VeyraLocalProvider,
)
from veyra.providers.registry import ProviderSpec


class TestRemoteProvider(unittest.TestCase):
    def test_openai_compatible_injected_transport(self) -> None:
        captured: dict = {}

        def transport(url, headers, payload, timeout):
            captured.update(url=url, headers=headers, payload=payload, timeout=timeout)
            return {
                "choices": [{"message": {"content": "hello from remote"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            }

        with mock.patch.dict(os.environ, {"TEST_VEYRA_KEY": "secret-value"}, clear=False):
            provider = OpenAICompatibleProvider(
                model_id="remote",
                model_name="test-model",
                base_url="http://localhost:9999/v1/",
                api_key_env="TEST_VEYRA_KEY",
                transport=transport,
                timeout=3.5,
            )
            info = provider.info()
            self.assertTrue(info.available)
            self.assertFalse(info.local)
            self.assertTrue(info.requires_credentials)
            self.assertNotIn("secret-value", str(info.to_dict()))
            pieces: list[str] = []
            result = provider.generate(
                [{"role": "user", "content": "hi"}],
                max_new_tokens=12,
                temperature=0.2,
                callback=pieces.append,
            )

        self.assertEqual(result.text, "hello from remote")
        self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(pieces, ["hello from remote"])
        self.assertEqual(captured["url"], "http://localhost:9999/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer secret-value")
        self.assertEqual(captured["payload"]["model"], "test-model")
        self.assertEqual(captured["payload"]["max_tokens"], 12)
        self.assertEqual(captured["timeout"], 3.5)

    def test_missing_credentials_makes_remote_unavailable(self) -> None:
        env_name = "TEST_VEYRA_MISSING_KEY_XYZ"
        os.environ.pop(env_name, None)
        provider = OpenAICompatibleProvider(
            model_id="remote",
            model_name="model",
            api_key_env=env_name,
        )
        self.assertFalse(provider.info().available)
        self.assertIn(env_name, provider.info().reason)
        with self.assertRaises(ProviderUnavailableError):
            provider.generate([{"role": "user", "content": "hi"}])

    def test_malformed_response_raises_provider_error(self) -> None:
        provider = OpenAICompatibleProvider(
            model_id="remote",
            model_name="model",
            requires_api_key=False,
            base_url="http://localhost:1",
            transport=lambda *_: {"unexpected": True},
        )
        with self.assertRaises(ProviderError):
            provider.generate([{"role": "user", "content": "hi"}])


class TestRegistryAndLocal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.memory = MemoryDB(self.tmp / "memory.db")

    def tearDown(self) -> None:
        self.memory.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_config(self, content: str) -> Path:
        path = self.tmp / "providers.yaml"
        path.write_text(content, encoding="utf-8")
        return path

    def test_env_expansion_before_parse_and_auto_selection(self) -> None:
        config = self._write_config(
            """
default_model: auto
models:
  - id: starter
    name: Starter
    provider: starter
    kind: starter
  - id: local
    name: Local
    provider: auto
    checkpoint: ${TEST_CKPT:-missing.pt}
    tokenizer: missing-tok
  - id: remote-placeholder
    name: Remote
    provider: auto
    model: ${TEST_MODEL_NAME:-default-model}
    base_url: http://localhost:1/v1
    api_key_env: TEST_PLACEHOLDER_KEY
    requires_api_key: false
"""
        )
        with mock.patch.dict(os.environ, {"TEST_MODEL_NAME": "expanded-model", "TEST_CKPT": "x.pt"}, clear=False):
            registry = ModelRegistry.from_config(config, memory=self.memory)
        specs = {spec.id: spec for spec in registry.specs()}
        self.assertEqual(specs["remote-placeholder"].model, "expanded-model")
        self.assertEqual(specs["local"].checkpoint, "x.pt")
        self.assertIsInstance(registry._make_provider(specs["local"]), VeyraLocalProvider)
        remote_provider = registry._make_provider(specs["remote-placeholder"])
        self.assertIsInstance(remote_provider, OpenAICompatibleProvider)
        self.assertTrue(remote_provider.info().available)
        infos = {info.id: info for info in registry.list_models()}
        self.assertTrue(infos["starter"].available)
        self.assertFalse(infos["local"].available)
        starter = registry.load("starter")
        self.assertTrue(registry.active() is starter)
        registry.unload("starter")
        self.assertIsNone(registry.active())

    def test_duplicate_ids_and_invalid_yaml(self) -> None:
        duplicate = self._write_config(
            """
models:
  - id: a
    name: A
    provider: starter
  - id: a
    name: B
    provider: starter
"""
        )
        with self.assertRaises(ValueError):
            ModelRegistry.from_config(duplicate, memory=self.memory)
        bad = self.tmp / "bad.yaml"
        bad.write_text("models: not-a-list\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ModelRegistry.from_config(bad, memory=self.memory)

    def test_explicit_specs_and_dependency_report(self) -> None:
        registry = ModelRegistry(memory=self.memory)
        registry.register(ProviderSpec(id="s", name="Starter", provider="starter", kind="starter"))
        registry.register(
            ProviderSpec(
                id="bad",
                name="Bad",
                provider="not-a-provider",
                requires_api_key=False,
            )
        )
        infos = {i.id: i for i in registry.list_models()}
        self.assertTrue(infos["s"].available)
        self.assertFalse(infos["bad"].available)
        report = ModelRegistry.dependency_report()
        self.assertIn("torch", report)
        self.assertTrue(report["torch"])

    def test_local_provider_missing_files_reports_reason(self) -> None:
        provider = VeyraLocalProvider(
            model_id="missing",
            checkpoint_path=self.tmp / "nope.pt",
            tokenizer_path=self.tmp / "nope-tok",
        )
        info = provider.info()
        self.assertFalse(info.available)
        self.assertIn("checkpoint not found", info.reason)
        with self.assertRaises(ProviderUnavailableError):
            provider.load()


if __name__ == "__main__":
    unittest.main()
