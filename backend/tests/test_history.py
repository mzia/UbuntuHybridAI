"""Unit Tests for XDG PromptHistoryManager."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from ubuntuhybrid.history import (
    HistoryRetentionPolicy,
    HistoryStorageLocation,
    PromptHistoryManager,
)


class TestPromptHistoryManager(unittest.TestCase):
    def test_record_encrypt_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key = b"k" * 32
            mgr = PromptHistoryManager(
                storage_location=HistoryStorageLocation.LOCAL,
                retention_policy=HistoryRetentionPolicy.DAYS_7,
                custom_local_dir=tmp,
                encrypt_at_rest=True,
                encryption_key=key,
            )
            s = mgr.record_exchange(
                prompt="Analyze report for jane@example.com",
                response_text="Analysis complete.",
                compute_mode="hybrid",
                cloud_provider="gemini",
                sanitized_cloud_prompt="Analyze report for [EMAIL_1]",
                pii_masked_count=1,
                pii_restored_count=1,
            )
            raw_disk = (Path(tmp) / "chat_history.json").read_text(encoding="utf-8")
            self.assertNotIn("jane@example.com", raw_disk)
            self.assertIn("SHA256-CTR-HMAC-SHA256", raw_disk)

            reloaded = mgr.load_sessions()
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0].session_id, s.session_id)

    def test_retention_pruning_and_markdown_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = PromptHistoryManager(
                retention_policy=HistoryRetentionPolicy.HOURS_24,
                custom_local_dir=tmp,
            )
            t0 = time.time() - (48 * 3600)
            s = mgr.record_exchange(
                prompt="Old prompt",
                response_text="Old answer",
                compute_mode="local",
                cloud_provider="none",
                sanitized_cloud_prompt=None,
                pii_masked_count=0,
                pii_restored_count=0,
                now=t0,
            )
            self.assertEqual(mgr.prune_expired(now=time.time()), 1)
            self.assertEqual(len(mgr.load_sessions()), 0)

            s2 = mgr.record_exchange(
                prompt="Fresh prompt",
                response_text="Fresh answer",
                compute_mode="hybrid",
                cloud_provider="gemini",
                sanitized_cloud_prompt="Fresh prompt",
                pii_masked_count=0,
                pii_restored_count=0,
            )
            md_path = mgr.export_session_to_shared_folder(s2.session_id, use_sanitized=True)
            self.assertIsNotNone(md_path)
            assert md_path is not None
            self.assertTrue(md_path.is_file())
            self.assertNotEqual(s.session_id, s2.session_id)


if __name__ == "__main__":
    unittest.main()
