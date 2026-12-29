"""Unit Tests for M365 Copilot Proxy & Markdown-Fence Tool Emulator."""

from __future__ import annotations

import json
import unittest

from ubuntuhybrid.m365_proxy import (
    M365CopilotProxyManager,
    M365ModelCatalog,
    M365ToolEmulator,
)


class TestM365Proxy(unittest.TestCase):
    def test_temporary_chat_env_strips_save_history(self) -> None:
        mgr = M365CopilotProxyManager()
        env = mgr.build_environment()
        self.assertNotIn("M365_SAVE_HISTORY", env)
        self.assertEqual(env.get("M365_ENABLE_INTERACTIVE_APPROVAL"), "1")

    def test_fenced_tool_call_parsing_and_shell_routing(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ]
        prompt = M365ToolEmulator.format_tools_prompt(tools)
        self.assertIn("<tools>", prompt)

        model_out = "Let's check status:\n```bash\ngit status -s\n```"
        calls = M365ToolEmulator.parse_fenced_tool_calls(model_out, declared_tools=tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_command")
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["command"], "git status -s")
        self.assertEqual(M365ModelCatalog.resolve_model("auto"), M365ModelCatalog.DEFAULT_TOOL_MODEL)


if __name__ == "__main__":
    unittest.main()
