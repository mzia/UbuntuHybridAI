"""Unit & Zero-PII-Leak Regression Tests for PIIGuardian."""

from __future__ import annotations

import unittest

from ubuntuhybrid.guardian import GuardianPolicy, PIIGuardian


class TestPIIGuardian(unittest.TestCase):
    def test_reversible_mask_and_restore(self) -> None:
        g = PIIGuardian(policy=GuardianPolicy.REVERSIBLE_MASK)
        raw = (
            "Prepared for Jane Doe (jane.doe@example.com, 415-555-0199) "
            "at Acme Holdings using key sk-testsecretkey1234567890abcd and SSN 123-45-6789."
        )
        res = g.redact(raw)
        self.assertTrue(res.pii_flagged)
        self.assertNotIn("Jane Doe", res.sanitized_text)
        self.assertNotIn("jane.doe@example.com", res.sanitized_text)
        self.assertNotIn("415-555-0199", res.sanitized_text)
        self.assertNotIn("sk-testsecretkey1234567890abcd", res.sanitized_text)
        self.assertNotIn("123-45-6789", res.sanitized_text)

        restored, count = g.restore(f"Summary: {res.sanitized_text}")
        self.assertGreaterEqual(count, 5)
        self.assertIn("Jane Doe", restored)
        self.assertIn("jane.doe@example.com", restored)
        self.assertIn("123-45-6789", restored)

    def test_force_local_on_pii(self) -> None:
        g = PIIGuardian(policy=GuardianPolicy.FORCE_LOCAL_ON_PII)
        res = g.redact("Contact: Alice Smith alice@corp.org")
        self.assertTrue(res.forced_local)
        self.assertGreaterEqual(res.pii_count, 2)

    def test_strict_redact_does_not_restore(self) -> None:
        g = PIIGuardian(policy=GuardianPolicy.STRICT_REDACT)
        res = g.redact("Email me at bob@test.io")
        self.assertIn("[REDACTED_EMAIL]", res.sanitized_text)
        restored, count = g.restore(res.sanitized_text)
        self.assertEqual(count, 0)
        self.assertEqual(restored, res.sanitized_text)

    def test_custom_terms_and_allowlist(self) -> None:
        g = PIIGuardian(
            custom_sensitive_terms=["Project Orion"],
            allowlist_terms=["public@example.com"],
        )
        res = g.redact("Project Orion contact is public@example.com and private@example.com")
        self.assertNotIn("Project Orion", res.sanitized_text)
        self.assertIn("public@example.com", res.sanitized_text)
        self.assertNotIn("private@example.com", res.sanitized_text)


if __name__ == "__main__":
    unittest.main()
