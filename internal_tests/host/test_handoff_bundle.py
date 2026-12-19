"""Integration checks requiring the complete internal handoff bundle."""

import json
import unittest
from pathlib import Path

from validate_handoff import validate

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    return json.loads((ROOT / name).read_text())


class HostChecks(unittest.TestCase):
    def test_validator(self):
        self.assertEqual(validate(ROOT)["handoff_contracts"], "PASS")

    def test_hardware_not_fake(self):
        status = load("IMPLEMENTATION_STATUS.json")
        if status["single_gpu_qualified_on_user_device"]:
            audit = load("reports/environment_audit.json")
            self.assertTrue(audit["smoke_hash_matches"])
            self.assertTrue(audit["smoke"]["qualified"])
            self.assertFalse(audit["smoke"]["financial_research_result"])
        else:
            self.assertFalse(status["single_gpu_qualified_on_user_device"])

    def test_safe_launch(self):
        s = (ROOT / "scripts/Start-InteractiveCodex.ps1").read_text()
        self.assertIn('approvals_reviewer="auto_review"', s)
        self.assertIn("'on-request'", s)
        self.assertIn("'workspace-write'", s)
        self.assertNotIn("--dangerously-bypass", s)

    def test_no_shell_eval(self):
        s = (ROOT / "scripts/dispatch_wsl.sh").read_text()
        self.assertNotIn('eval "$', s)
        self.assertIn('"$@"', s)

    def test_no_driver_installer(self):
        s = (ROOT / "scripts/bootstrap_wsl.sh").read_text()
        self.assertNotIn("sudo ", s)
        self.assertNotIn("apt-get install", s)
        self.assertIn("USE_CUDA=ON", s)
