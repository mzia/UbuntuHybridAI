"""Unit Tests for LinuxHardwareProfiler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ubuntuhybrid.profiler import LinuxHardwareProfiler


class TestLinuxHardwareProfiler(unittest.TestCase):
    def test_profile_returns_valid_linux_hardware_info(self) -> None:
        prof = LinuxHardwareProfiler.profile()
        d = prof.to_dict()
        self.assertGreaterEqual(prof.cpu_cores_total, 1)
        self.assertGreaterEqual(prof.total_memory_gb, 4)
        self.assertIn(prof.thermal_state, {"nominal", "fair", "serious", "critical"})
        self.assertIn(prof.memory_pressure_level, {"normal", "warn", "critical"})
        self.assertIn("gpu_backend", d)
        self.assertIn("npu_available", d)
        self.assertTrue(len(prof.recommendations) > 0)

    def test_guardrail_steps_down_on_thermal_or_memory_pressure(self) -> None:
        m, triggered, reason = LinuxHardwareProfiler.evaluate_guardrail(
            requested_model="qwen3:32b",
            fast_fallback_model="gemma3:4b",
            mem_used_pct=92,
            avail_mem_gb=2.0,
            thermal_state="nominal",
        )
        self.assertTrue(triggered)
        self.assertEqual(m, "gemma3:4b")
        self.assertIn("memory", reason.lower())

        m2, trig2, _ = LinuxHardwareProfiler.evaluate_guardrail(
            requested_model="qwen3:32b",
            fast_fallback_model="gemma3:4b",
            mem_used_pct=40,
            avail_mem_gb=16.0,
            thermal_state="critical",
        )
        self.assertTrue(trig2)
        self.assertEqual(m2, "gemma3:4b")

    def test_hf_cache_inspection_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cached, complete, _, _, _ = LinuxHardwareProfiler.inspect_hf_model_cache(
                "../../etc/passwd", hf_hub_dir=Path(tmp)
            )
            self.assertFalse(cached)
            self.assertFalse(complete)

    def test_benchmark_returns_metrics(self) -> None:
        res = LinuxHardwareProfiler.run_benchmark(max_tokens=16)
        self.assertGreater(res.decode_tps, 0)
        self.assertGreater(res.duration_ms, 0)

    def test_intel_corporation_not_misclassified_as_ati(self) -> None:
        prof = LinuxHardwareProfiler.profile()
        if "intel" in prof.gpu_name.lower():
            self.assertEqual(prof.gpu_backend, "vulkan_intel")


if __name__ == "__main__":
    unittest.main()
