"""Evaluate a saved model on a labelled dataset.

    python -m classify.evaluate --data-dir path/to/dataset --model models/model.joblib
"""
import argparse

from sklearn.metrics import accuracy_score, classification_report

from .config import DEFAULT_MODEL_PATH, KNOWN_CLASSES, UNKNOWN_LABEL
from .data import load_known, load_others
from .model import OpenSetClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    model = OpenSetClassifier.load(args.model)

    texts, labels = load_known(args.data_dir)
    pred = model.predict(texts)
    print(f"known documents: {len(texts)}")
    print(f"accuracy on known classes: {accuracy_score(labels, pred):.3f}")
    print(classification_report(labels, pred, labels=KNOWN_CLASSES, zero_division=0))

    others, _ = load_others(args.data_dir)
    if others:
        rejected = sum(p == UNKNOWN_LABEL for p in model.predict(others))
        print(f"Others classified as unknown: {rejected}/{len(others)} "
              f"({100 * rejected / len(others):.1f}%)")


if __name__ == "__main__":
    main()
