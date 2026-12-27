"""Regression checks for the downloadable, aggregate-only Win64 series."""
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analysis import win64_csv
from analysis.review import runs, weekly


class Win64CSVTests(unittest.TestCase):
    def test_published_rows_match_the_figure(self):
        data = win64_csv.PUBLISHED.read_bytes()
        self.assertEqual(data.count(b"\r\n"), 53)
        header, *rows = csv.reader(io.StringIO(data.decode("ascii")))
        self.assertEqual(header, ["evaluation_week", "dataset_week",
                                  "win64_lgbm_mean_false_alarms_per_10000_benign", "mean_auc"])
        records = runs("lgbm")
        points = zip(weekly(records, "fpr@1%"), weekly(records, "auc"), strict=True)
        self.assertEqual(len(rows), 52)
        for i, (row, (fpr, auc)) in enumerate(zip(rows, points, strict=True), start=1):
            self.assertEqual(row, [str(i), str(i + 12), str(round(10_000 * fpr, 6)), str(round(auc, 8))])

    def test_invalid_inputs_before_averaging(self):
        records = runs("lgbm")
        for field, value in (("auc", float("nan")), ("auc", 1.001), ("auc", True),
                             ("fpr@1%", -0.01), ("n", 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                run = dict(records[-1])
                run["weeks"] = [dict(run["weeks"][0], **{field: value}), *run["weeks"][1:]]
                win64_csv.render([*records[:-1], run])

    def test_cli_export_and_read_only_checks_without_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            def cli(*args):
                return subprocess.run([sys.executable, "-S", win64_csv.__file__, *args],
                                      cwd=tmp, capture_output=True, text=True)

            path = Path(tmp) / "weekly.csv"
            cli("--csv", path).check_returncode()
            data = path.read_bytes()
            self.assertEqual(data, win64_csv.PUBLISHED.read_bytes())
            cli("--check").check_returncode()
            cli("--check", path).check_returncode()
            for changed, line in ((data.replace(b"mean_auc", b"auc"), 1),
                                  (data.replace(b"153.6", b"153.7"), 2),
                                  (data.replace(b"\r\n", b"\n"), 1),
                                  (data[:-1], 53), (data + b"\r\n", 54)):
                with self.subTest(line=line):
                    path.write_bytes(changed)
                    result = cli("--check", path)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"line {line} differs", result.stderr)
                    self.assertEqual(path.read_bytes(), changed)
