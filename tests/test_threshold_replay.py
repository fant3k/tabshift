"""Guard the label delay and both error denominators in the threshold replay."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.threshold_replay import replay


class DelayedReplayTests(unittest.TestCase):
    def test_excludes_recent_and_current_labels_from_threshold(self):
        weeks = np.repeat(np.arange(13, 65), 3)
        labels = np.tile([0, 1, 1], 52)
        scores = np.full(weeks.size, .90)
        scores[(weeks <= 16) & (labels == 0)] = .20
        scores[(weeks <= 16) & (labels == 1)] = .99
        scores[weeks == 22] = [.30, .19, .21]
        first = next(replay(weeks, labels, scores, .50))
        self.assertEqual(first, (22, 13, 16, 4, 1, 2, 0, 2, 1, 1))

    def test_requires_four_distinct_calibration_weeks(self):
        weeks = np.repeat(np.arange(14, 65), 2)
        labels = np.tile([0, 1], 51)
        with self.assertRaisesRegex(ValueError, "Incomplete history"):
            next(replay(weeks, labels, np.full(weeks.size, .5), .5))
