"""Verify CD-V93-04 (Item 67) deprecation gate on legacy uncalibrated Tier 2-4 CLIs."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LEGACY_CLIS = (
    "pleiades.py",
    "antares.py",
    "antares_packager.py",
    "validate_triceratops.py",
    "loyo_validator.py",
    "ctoi_packager.py",
)


class TestLegacyTierDeprecationGate(unittest.TestCase):
    def test_legacy_clis_refuse_without_explicit_opt_in(self):
        env = dict(os.environ)
        env.pop("ALDEBARAN_ALLOW_UNCALIBRATED_LEGACY", None)
        env["ALDEBARAN_OFFLINE"] = "1"
        env["MPLBACKEND"] = "Agg"
        for script in LEGACY_CLIS:
            with self.subTest(script=script):
                proc = subprocess.run(
                    [sys.executable, "-B", str(REPO_ROOT / script)],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(
                    proc.returncode,
                    2,
                    f"{script} exited {proc.returncode}; stdout={proc.stdout!r} stderr={proc.stderr!r}",
                )
                self.assertIn("DEPRECATED / UNCALIBRATED LEGACY", proc.stderr)
                self.assertIn("CD-V93-04", proc.stderr)
                self.assertIn("--allow-uncalibrated-legacy", proc.stderr)


if __name__ == "__main__":
    unittest.main()
