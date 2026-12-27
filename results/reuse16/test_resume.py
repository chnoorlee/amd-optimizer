"""Dry runs for the v16 recovery guard. No CUDA or checkpoint needed."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import resume


class ResumeTest(unittest.TestCase):
    def test_idle_and_identity(self):
        uid = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.object(subprocess, "check_output") as call:
            call.return_value = f"{uid}, 15, 40000, 130.0\n"
            self.assertEqual(resume.sample(3), (uid, [15, 40000, 130.0]))
            for s in ("16, 41000, 20", "10, 39000, 20", "10, 41000, 131",
                      "0, 41000, nan", "[N/A], 41000, 20"):
                call.return_value = f"{uid}, {s}"
                with self.assertRaises((ValueError, RuntimeError)):
                    resume.sample(3)

    def test_probe_only(self):
        with (patch.object(sys, "argv", ["resume", "--probe-only", "3", "4"]),
              patch.object(resume, "probe", side_effect=str) as probe,
              patch.object(resume, "gpu_tests") as tests):
            resume.main()
            self.assertEqual(probe.call_count, 2)
            tests.assert_not_called()
            probe.side_effect = None
            probe.return_value = "same physical GPU"
            with self.assertRaisesRegex(RuntimeError, "distinct"):
                resume.main()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sys.argv[-1] = "3"
                resume.main()

    def test_incomplete_runs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "test_gemm16.log"
            for status in ("Ran 2 tests in 1s\nOK", "Ran 3 tests in 1s\nOK (skipped=3)"):
                log.write_text(status)
                with self.assertRaisesRegex(RuntimeError, "no skips"):
                    resume.check_tests(root)
            log.write_text("Ran 3 tests in 1s\nOK")
            resume.check_tests(root)
            with self.assertRaises(FileNotFoundError):
                resume.verify(root)

    def test_timeout_is_scoped_to_new_job(self):
        with (patch.object(subprocess, "Popen") as new, patch.object(resume.os, "killpg") as kill):
            child = new.return_value.__enter__.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired("cmd", 1), -9]
            log = io.StringIO()
            self.assertEqual(resume.run_gpu(["cmd"], {"REUSE16_TIMEOUT_SECONDS": "1"}, log), 124)
            self.assertTrue(new.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(child.pid, resume.signal.SIGKILL)
            self.assertIn("Timed out", log.getvalue())
            with self.assertRaises(ValueError):
                resume.run_gpu(["cmd"], {"REUSE16_TIMEOUT_SECONDS": "0"}, log)
            new.assert_called_once()


if __name__ == "__main__":
    unittest.main()
