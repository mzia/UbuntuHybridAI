"""Unit Tests for UbuntuHybridAI Orchestrator and Loopback HTTP Server."""

from __future__ import annotations

import tempfile
import unittest

from ubuntuhybrid.guardian import GuardianPolicy
from ubuntuhybrid.history import PromptHistoryManager
from ubuntuhybrid.orchestrator import ComputeMode, HybridOrchestrator
from ubuntuhybrid.server import create_server, dispatch_request


class TestOrchestratorAndServer(unittest.TestCase):
    def _make_orch(self, tmp: str) -> HybridOrchestrator:
        return HybridOrchestrator(
            history_manager=PromptHistoryManager(custom_local_dir=tmp)
        )

    def test_hybrid_scrubs_pii_and_restores_locally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = self._make_orch(tmp)
            res = orch.run_task(
                prompt="Compare security options for Jane Doe (jane@example.com) with key sk-abcdef1234567890abcdef",
                mode=ComputeMode.HYBRID,
                cloud_provider="gemini",
            )
            self.assertIsNotNone(res.cloud_prompt_sent)
            assert res.cloud_prompt_sent is not None
            self.assertNotIn("jane@example.com", res.cloud_prompt_sent)
            self.assertNotIn("sk-abcdef1234567890abcdef", res.cloud_prompt_sent)
            self.assertIn("jane@example.com", res.final_output)
            self.assertEqual(len(res.stations), 4)
            self.assertTrue(res.receipt.cloud_zero_retention)

    def test_force_local_blocks_cloud_on_pii(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = self._make_orch(tmp)
            orch.update_config({"guardian_policy": GuardianPolicy.FORCE_LOCAL_ON_PII.value})
            res = orch.run_task(
                prompt="Summarize SSN 123-45-6789 privately",
                mode=ComputeMode.HYBRID,
            )
            self.assertIsNone(res.cloud_prompt_sent)
            self.assertTrue(res.receipt.nothing_left_device)

    def test_server_dispatch_and_loopback_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = self._make_orch(tmp)
            status, health = dispatch_request(orch, "GET", "/health")
            self.assertEqual(status, 200)
            self.assertEqual(health["platform"], "ubuntu")

            st_oa, oa_resp = dispatch_request(
                orch,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "ubuntuhybrid-local",
                    "messages": [{"role": "user", "content": "Hello Ubuntu"}],
                },
            )
            self.assertEqual(st_oa, 200)
            self.assertEqual(oa_resp["object"], "chat.completion")

            with self.assertRaises(ValueError):
                create_server(host="0.0.0.0", port=0, orchestrator=orch)


if __name__ == "__main__":
    unittest.main()
