"""Regenerate both the report and the browser's compact inference parameters."""
import json
from pathlib import Path

import numpy as np

from .model import measure, quantile, shift_right, train

ROOT = Path(__file__).resolve().parents[1]


def experiment(augment: bool) -> tuple[dict, dict]:
    model, scores, split, x, y = train(augment)
    noisy = np.clip(x + np.random.default_rng(21).normal(0, 0.23, x.shape), 0, 1)
    conditions = {"clean": x, "noise": noisy, "shift": shift_right(x)}
    thresholds = {str(level): quantile(scores, 1 - level / 100) for level in (90, 95, 98, 99)}
    results = {}
    for key, features in conditions.items():
        p = model.predict_proba(features)
        results[key] = {k: measure(p, y, q) for k, q in thresholds.items()}

    report = {
        "seed": 19,
        "split": {k: len(v) for k, v in vars(split).items()},
        "thresholds": thresholds,
        "results": results,
    }

    # Pick one correctly classified example per digit for manual exploration only.
    # All rows (including errors) remain in the evaluation above.
    examples = []
    predictions = model.predict(x)
    for label in range(10):
        idx = np.flatnonzero((y == label) & (predictions == label))[0]
        examples.append((x[idx] * 16).astype(int).tolist())
    demo = dict(report, weights=model.coef_.tolist(), bias=model.intercept_.tolist(),
                examples=examples)
    return report, demo


def evaluate() -> dict:
    report, demo = experiment(False)
    aug_report, aug_demo = experiment(True)
    report["augmented"] = aug_report
    demo["augmented"] = aug_demo
    (ROOT / "docs/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "model.js").write_text("const MODEL = " + json.dumps(demo) + ";\n")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
