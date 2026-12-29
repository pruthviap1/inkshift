import json
import unittest
from pathlib import Path

import numpy as np

from inkshift.model import measure, prediction_sets, quantile, shift_right, split_indices, train


class SetTests(unittest.TestCase):
    def test_ceiling_with_finite_sample_correction(self):
        self.assertEqual(quantile(np.array([0.5, 0.1, 0.3, 0.2]), 0.4), 0.3)

    def test_too_few_calibration_rows(self):
        self.assertEqual(quantile(np.array([0.1, 0.2]), 0.01), 1.0)

    def test_invalid_scores(self):
        for s in ([], [np.nan], [-1], [2]):
            with self.assertRaises(ValueError):
                quantile(np.array(s), 0.1)

    def test_include_boundary_ties(self):
        np.testing.assert_array_equal(prediction_sets(np.array([[.5, .5]]), .5), [[True, True]])

    def test_no_automatic_decisions(self):
        p = np.array([[0.5, 0.5]])
        for q in (0.1, 0.9):
            result = measure(p, np.array([1]), q)
            self.assertEqual(result["review_rate"], 1)
            self.assertIsNone(result["accepted_accuracy"])

    def test_no_wraparound(self):
        x = np.zeros((2, 64))
        x[:, 7] = 1
        self.assertEqual(shift_right(x).sum(), 0)

    def test_nonoverlap(self):
        groups = split_indices(1797)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(vars(groups).values()))),
                                      np.arange(1797))

    def test_export_matches_inference(self):
        model, scores, _, x, y = train()
        source = (Path(__file__).resolve().parents[1] / "model.js").read_text()
        demo = json.loads(source.split("=", 1)[1].strip(" ;\n"))
        logits = x @ np.array(demo["weights"]).T + demo["bias"]
        unscaled = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = unscaled / unscaled.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(p, model.predict_proba(x), rtol=1e-5, atol=2e-6)
        self.assertGreater(measure(p, y, quantile(scores, .02))["accuracy"], 0.9)

    def test_augmentation_keeps_test_and_calibration_indices(self):
        _, _, a, x, y = train()
        _, _, b, u, v = train(augment=True)
        np.testing.assert_array_equal(a.calibration, b.calibration)
        np.testing.assert_array_equal(a.test, b.test)
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(y, v)
