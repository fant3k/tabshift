"""Offline checks for the data queue and exit-status propagation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

QUEUES = Path(__file__).resolve().parents[1] / "queues"


class QueueChecks(unittest.TestCase):
    def test_prepares_every_other_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TABSHIFT_ROOT": tmp, "PYTHON": "/bin/echo"}
            subprocess.run(["bash", QUEUES / "vec.sh"], env=env, check=True)
            rows = (Path(tmp) / "logs/q_vec.log").read_text().splitlines()
            args = [row.split("vectorize_types.py ")[1] for row in rows if "vectorize_types.py " in row]
            self.assertCountEqual([a.split()[0] for a in args], ["Win32", "Dot_Net", "APK", "ELF", "PDF"])
            self.assertEqual([a.split()[0] for a in args if "--per-week 10000" in a], ["Win32"])

    def test_failed_job_stops_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "TABSHIFT_ROOT": tmp, "PYTHON": "/usr/bin/false"}
            p = subprocess.run(["bash", QUEUES / "cpu.sh"], env=env, capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            log = (Path(tmp) / "logs/q_cpu.log").read_text()
            self.assertIn("FAILED tune", log)
            self.assertNotIn("QUEUE_DONE", log)


if __name__ == "__main__":
    unittest.main()
