"""Unit Tests for Model Supply-Chain Security."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ubuntuhybrid.model_security import (
    ModelSecuritySettings,
    audit_model_directory,
    pin_model_to_lockfile,
)


class TestModelSecurity(unittest.TestCase):
    def test_blocks_unverified_community_repo_by_default(self) -> None:
        res = audit_model_directory(
            model_id="random-user/unverified-model",
            settings=ModelSecuritySettings(allow_unverified_huggingface=False),
        )
        self.assertFalse(res.allowed)
        self.assertEqual(res.publisher_trust, "community_unverified")

    def test_blocks_forbidden_pickle_and_auto_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "bad_model"
            d.mkdir()
            (d / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "evil.py"}}), encoding="utf-8")
            (d / "weights.pkl").write_bytes(b"pickle")
            res = audit_model_directory(
                model_id=str(d),
                model_dir=d,
                is_local_dir=True,
                settings=ModelSecuritySettings(allow_unverified_huggingface=True),
            )
            self.assertFalse(res.allowed)
            self.assertTrue(any("pickle" in e.lower() or "forbidden" in e.lower() for e in res.errors))

    def test_pin_and_detect_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "good_model"
            d.mkdir()
            (d / "config.json").write_text(json.dumps({"architectures": ["Gemma"]}), encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"safe-weights-v1")
            lock = Path(tmp) / "models.lock.json"

            entry = pin_model_to_lockfile("community/pinned-model", d, lockfile_path=lock)
            self.assertIn("manifest_sha256", entry)

            sec = ModelSecuritySettings(lockfile_path=str(lock))
            ok_res = audit_model_directory("community/pinned-model", model_dir=d, settings=sec)
            self.assertTrue(ok_res.allowed)
            self.assertTrue(ok_res.locked_sha256_verified)

            (d / "model.safetensors").write_bytes(b"tampered-weights")
            bad_res = audit_model_directory("community/pinned-model", model_dir=d, settings=sec)
            self.assertFalse(bad_res.allowed)
            self.assertFalse(bad_res.locked_sha256_verified)


if __name__ == "__main__":
    unittest.main()
