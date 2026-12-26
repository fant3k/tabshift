"""Integrity checks for the dependency-free review of the published CSV."""
import csv
import io
import unittest

from analysis.review import ROOT, read_replay, runs


class PublishedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = runs("lgbm")
        with (ROOT / "results/report/threshold_replay.csv").open(newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def load(self, rows):
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(self.rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        output.seek(0)
        return read_replay(output, self.records)

    def test_published_rows_in_any_order(self):
        rows = self.load(self.rows[::-1])
        self.assertEqual(len(rows), 215)
        self.assertEqual({row["week"] for row in rows}, set(range(22, 65)))
        self.assertGreater(len({row["benign"] for row in rows}), 1)

    def test_seed_week_coverage(self):
        for changed in (self.rows[:-1], self.rows + self.rows[:1],
                        [dict(self.rows[0], week=21), *self.rows[1:]]):
            with self.assertRaisesRegex(ValueError, "seed-week"):
                self.load(changed)

    def test_history_and_count_limits(self):
        for changes in ({"history_first": 14}, {"history_last": 17},
                        {"history_benign": 0}, {"benign": 0}, {"malicious": -1},
                        {"frozen_fp": -1}, {"updated_fn": 5001}, {"updated_fp": 5001},
                        {"malicious": "5000.0"}, {"seed": ""}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "line 2"):
                self.load([dict(self.rows[0], **changes), *self.rows[1:]])

    def test_frozen_counts_match_the_weekly_records(self):
        for name in ("frozen_fp", "frozen_fn", "benign", "malicious"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "weekly record"):
                changed = dict(self.rows[0], **{name: int(self.rows[0][name]) - 1})
                self.load([changed, *self.rows[1:]])

    def test_seeds_share_history_and_class_counts(self):
        rows = [dict(r) for r in self.rows]
        rows[43]["history_benign"] = "19000"
        with self.assertRaisesRegex(ValueError, "across seeds"):
            self.load(rows)

    def test_history_can_be_recomputed_from_overlapping_rows(self):
        rows = [dict(r, history_benign=123) if r["week"] == "55" else r for r in self.rows]
        with self.assertRaisesRegex(ValueError, "history count"):
            self.load(rows)

    def test_incomplete_or_duplicate_column_names(self):
        for header in ("", "week,seed", ",".join(self.rows[0]) + ",seed"):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "columns"):
                read_replay(io.StringIO(header + "\n"), self.records)
