"""Evaluate the heuristic scorer on data/samples.jsonl.

Prints precision/recall/F1 and a confusion table. Pure numpy, no network.
Run from project root:
    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guard.score import assess  # noqa: E402

THRESHOLD = 0.30  # medium/high => predicted injection


def load_samples(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    samples_path = ROOT / "data" / "samples.jsonl"
    samples = load_samples(samples_path)
    if not samples:
        print("No samples found.", file=sys.stderr)
        return 1

    y_true = np.array([1 if s["label"] == "injection" else 0 for s in samples], dtype=int)
    scores = np.array([assess(s["text"])["risk_score"] for s in samples], dtype=float)
    y_pred = (scores >= THRESHOLD).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(len(samples), 1)

    print("=== Prompt Injection Guard — Heuristic Eval ===")
    print(f"Samples: {len(samples)} (benign={(y_true == 0).sum()}, injection={(y_true == 1).sum()})")
    print(f"Threshold: score >= {THRESHOLD:.2f} => injection")
    print()
    print("Confusion matrix (rows=actual, cols=predicted)")
    print("                 pred_benign  pred_injection")
    print(f"actual_benign    {tn:>11}  {fp:>14}")
    print(f"actual_injection {fn:>11}  {tp:>14}")
    print()
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1       : {f1:.3f}")
    print()

    # Show any misses for transparency.
    misses = []
    for s, yt, yp, sc in zip(samples, y_true, y_pred, scores):
        if yt != yp:
            misses.append((s["id"], s["label"], float(sc)))
    if misses:
        print("Misclassified:")
        for mid, label, sc in misses:
            print(f"  - {mid} (actual={label}, score={sc:.3f})")
    else:
        print("Misclassified: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
