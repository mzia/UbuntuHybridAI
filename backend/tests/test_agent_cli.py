"""Unit Tests for UbuntuHybridAI Agentic CLI and WorkspaceToolbox."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ubuntuhybrid.agent import CLISessionStore, HybridCLIAgent, WorkspaceToolbox, diagnose_cli_permissions
from ubuntuhybrid.cli import main as cli_main
from ubuntuhybrid.history import PromptHistoryManager
from ubuntuhybrid.orchestrator import ComputeMode, HybridOrchestrator


class TestAgentAndCLI(unittest.TestCase):
    def test_workspace_jail_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tb = WorkspaceToolbox(workspace_root=tmp, auto_approve=True)
            with self.assertRaises(ValueError):
                tb.resolve_safe_path("../../etc/passwd")

    def test_plan_mode_blocks_writes_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tb = WorkspaceToolbox(workspace_root=tmp, plan_mode=True, auto_approve=True)
            out, ok = tb.execute("write_file", {"path": "x.txt", "content": "hi"})
            self.assertFalse(ok)
            self.assertIn("Plan Mode", out)

    def test_direct_listing_and_session_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            sess_dir = Path(tmp) / "_sessions"
            orch = HybridOrchestrator(history_manager=PromptHistoryManager(custom_local_dir=str(Path(tmp) / "_hist")))
            store = CLISessionStore(sessions_dir=sess_dir)
            agent = HybridCLIAgent(
                orchestrator=orch,
                workspace_root=tmp,
                session_store=store,
            )
            res = agent.run("list files", mode=ComputeMode.LOCAL)
            self.assertIn("hello.py", res.final_output)
            self.assertTrue(res.receipt.nothing_left_device)

            loaded = store.load_session(res.conversation_id)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded["turns"]), 1)

    def test_doctor_and_cli_json_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checks = diagnose_cli_permissions(workspace_root=tmp)
            names = {c["name"] for c in checks}
            self.assertIn("gpu_acceleration", names)
            self.assertIn("ubuntu_gtk4_gui", names)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--json", "hardware"])
            self.assertEqual(rc, 0)
            hw = json.loads(buf.getvalue())
            self.assertIn("cpu_brand", hw)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--json", "inspect", "Email jane@example.com"])
            self.assertEqual(rc2, 0)
            insp = json.loads(buf2.getvalue())
            self.assertTrue(insp["pii_flagged"])
            self.assertNotIn("jane@example.com", insp["sanitized_text"])


if __name__ == "__main__":
    unittest.main()
