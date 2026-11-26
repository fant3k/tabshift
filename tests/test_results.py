"""Regression checks for validating and resuming a run. All data are generated locally."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import audit
import run


class TinyWeeks:
    dataset = "Win64"
    challenge = np.array([[0.98], [0.2]])
    challenge_week = np.array([54, 15])
    challenge_type = np.array(["Win64", "PDF"])

    def take(self, lo, hi):
        w = np.repeat(np.arange(lo, hi + 1), 4)
        y = np.tile([0, 1, 0, 1], hi - lo + 1)
        x = np.tile([0.1, 0.8, 0.4, 0.9], hi - lo + 1)
        return x[:, None], y, w


class RunChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metrics = self.root / "results/final/Win64/lgbm_longgap_s0.json"
        self.preds = self.metrics.parent / "preds/lgbm_longgap_s0.npz"
        self.calls = 0

    def run_local(self, extra="{}"):
        def fit(*args):
            self.calls += 1
            return lambda x: x[:, 0], {}
        with patch.object(run, "ROOT", self.root), patch.object(run, "Data", return_value=TinyWeeks()), \
                patch.dict(run.FITTERS, lgbm=fit), patch.object(sys, "argv", [
                    "run.py", "--model", "lgbm", "--split", "longgap", "--extra", extra]):
            run.main()

    def validate(self):
        return audit.validate(self.metrics, self.preds, "Win64", "lgbm", "longgap", "temporal", 0)

    def test_matched_validation_keeps_training_rows_fixed(self):
        class RowIdentities:
            def take(self, lo, hi):
                weeks = np.repeat(np.arange(lo, hi + 1), 10)
                ids = np.arange(lo * 10, (hi + 1) * 10)
                return ids[:, None], ids % 2, weeks

        data = RowIdentities()
        fit_t, val_t = run.make_sets(data, run.SPLITS["longgap"], "matched_temporal", 0)
        fit_r, val_r = run.make_sets(data, run.SPLITS["longgap"], "matched_random", 4)
        np.testing.assert_array_equal(fit_t[0], fit_r[0])
        np.testing.assert_array_equal(fit_t[1], fit_r[1])
        self.assertEqual(len(val_t[1]), len(val_r[1]))
        self.assertLess(fit_t[0].max(), val_t[0].min())
        self.assertEqual(np.intersect1d(fit_r[0], val_r[0]).size, 0)

    def test_origin_window_caps_evaluation_and_same_type_challenge(self):
        data = TinyWeeks()
        data.challenge = np.array([[.98], [.98], [.10], [.98]])
        data.challenge_type = np.array(["Win64", "PDF", "Win64", "Win64"])
        data.challenge_week = np.array([12, 13, 32, 33])
        record, arrays = run.evaluate(lambda x: x[:, 0], data, run.SPLITS["origin1"])
        self.assertEqual(np.unique(arrays["eval_week"]).tolist(), list(range(13, 33)))
        self.assertEqual(record["challenge"]["n"], 1)
        self.assertEqual(record["challenge"]["tpr@1%"], 0)

    def test_resume_and_parameter_conflict(self):
        self.run_local()
        self.run_local()
        self.assertEqual(self.calls, 1)
        with self.assertRaisesRegex(ValueError, "different parameters"):
            self.run_local('{"num_leaves": 90}')
        self.assertEqual(self.validate()["params"], {})

    def test_rebuild_after_truncation(self):
        self.run_local()
        self.preds.write_bytes(b"")
        with self.assertRaises(audit.INVALID_RESULT):
            self.validate()
        self.run_local()
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.validate()["challenge"]["n"], 1)

    def test_weekly_scores_checked_against_json(self):
        self.run_local()
        r = json.loads(self.metrics.read_text())
        for week in r["weeks"]:
            week["tpr@1%"] = 0.0
        r["mean_tpr@1%"] = 0.0
        self.metrics.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError, "inconsistent weekly"):
            self.validate()

    def test_auc_recomputed_from_scores(self):
        self.run_local()
        original = self.metrics.read_text()
        for field in ("calib_auc", "eval_auc", "weekly AUC"):
            with self.subTest(field=field):
                record = json.loads(original)
                if field == "weekly AUC":
                    for week in record["weeks"]:
                        week["auc"] = 0.5
                    record["mean_auc"] = 0.5
                else:
                    record[field] = 0.5
                self.metrics.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, field):
                    self.validate()

    def test_auc_precision_and_ties(self):
        labels = np.array([0, 0, 1])
        scores = np.array([0.1, 0.8, 0.8], dtype=np.float32)
        audit.check_auc(labels, scores, 0.75, "auc", rounded=False)
        with self.assertRaisesRegex(ValueError, "auc"):
            audit.check_auc(labels, scores, 1.0, "auc", rounded=False)
        audit.check_auc(labels, scores, 1.0, "auc", rounded=True)
        with self.assertRaisesRegex(ValueError, "auc"):
            audit.check_auc(labels, scores, 0.4, "auc", rounded=True)

    def test_old_false_success(self):
        for tag, dataset, model, split, mode, seed in audit.plan():
            folder = self.root / "results" / tag / dataset
            (folder / "preds").mkdir(parents=True, exist_ok=True)
            stem = f"{model}_{split}{audit.VAL_SUFFIX[mode]}_s{seed}"
            (folder / (stem + ".json")).write_text('{"val_logloss": null}')
            (folder / "preds" / (stem + ".npz")).touch()
        p = subprocess.run([sys.executable, CODE / "audit.py"], env={**os.environ, "TABSHIFT_ROOT": str(self.root)},
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn("planned 176, done 0, missing 0, incomplete 176", p.stdout)


if __name__ == "__main__":
    unittest.main()
