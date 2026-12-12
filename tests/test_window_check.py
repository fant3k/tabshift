"""Contract checks for the aggregate-only analysis."""
import csv
import io
import unittest

from analysis import window_check as wc


class WindowChecks(unittest.TestCase):
    def test_equal_weight_and_seed_pairing(self):
        result = wc.compare([[10, 20, 999, 30, 40], [80, 80, 999, 60, 60]], 2)
        self.assertEqual((result["first"], result["last"], result["change"]), (47.5, 47.5, 0))
        self.assertEqual((result["min_seed_change"], result["max_seed_change"]), (-20, 20))
        self.assertEqual(result["seeds_up"], 1)

    def test_disjoint_windows(self):
        for size in (0, -1, 3):
            with self.assertRaises(ValueError):
                wc.compare([[1, 2, 3, 4]], size)
        self.assertEqual(wc.compare([[1, 2, 3, 4]], 2)["change"], 2)

    def test_misaligned_seeds(self):
        for records in ([], [[1, 2], [1, 2, 3]]):
            with self.assertRaises(ValueError):
                wc.compare(records, 1)
        with self.assertRaises(ValueError):
            wc.by_week([{"weeks": [{"n": 0, "fpr@1%": 0.1}]}])

    def test_rates_and_denominators(self):
        def row(rate, n=500):
            return {"weeks": [{"n": n, "fpr@1%": rate}]}
        self.assertEqual(wc.by_week([row(0.01)]), [[100]])
        for invalid in [row(-0.2), row(2), row(float("nan")), row(True), row(0.2, 499)]:
            with self.assertRaises(ValueError):
                wc.by_week([row(0.1), invalid])

    def test_published_results_and_export(self):
        rows = list(wc.calculate())
        readme = (wc.ROOT / "README.md").read_text()
        wc.check_headline(rows, readme)
        for value in ("0.9958", "331"):
            with self.assertRaises(ValueError):
                wc.check_headline(rows, readme.replace(value, "0"))
        keys = {(r["dataset"], r["model"], r["weeks"]) for r in rows}
        self.assertEqual((len(keys), len(rows)), (690, 690))
        win = [r for r in rows if r["dataset"] == "Win64"]
        self.assertEqual(len(win), 115)
        self.assertTrue(all(r["seeds_up"] == 5 for r in win))
        headline = next(r for r in win if r["model"] == "lgbm" and r["weeks"] == 8)
        self.assertEqual((round(headline["first"]), round(headline["last"])), (181, 331))
        pdf = [r for r in rows if r["dataset"] == "PDF" and r["weeks"] == 8]
        self.assertEqual(sum(r["change"] < 0 for r in pdf), 4)
        buf = io.StringIO()
        wc.write_csv(rows, buf)
        buf.seek(0)
        exported = list(csv.DictReader(buf))
        self.assertEqual(len(exported), len(rows))
        self.assertAlmostEqual(float(exported[0]["change"]), rows[0]["change"], places=5)
