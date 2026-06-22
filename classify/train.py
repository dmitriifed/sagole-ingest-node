"""Train the classifier, calibrate the rejection thresholds, and save the model.

    python -m classify.train --data-dir path/to/dataset
"""
import argparse
from pathlib import Path

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .config import DEFAULT_MODEL_PATH, KNOWN_CLASSES, RANDOM_SEED, UNKNOWN_LABEL
from .data import load_known, load_others
from .model import OpenSetClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--test-size", type=float, default=0.15)
    args = ap.parse_args()

    texts, labels = load_known(args.data_dir)
    print(f"loaded {len(texts)} known documents across {len(set(labels))} classes")

    held = args.val_size + args.test_size
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(
        texts, labels, test_size=held, stratify=labels, random_state=RANDOM_SEED
    )
    x_val, x_te, y_val, y_te = train_test_split(
        x_tmp, y_tmp, test_size=args.test_size / held,
        stratify=y_tmp, random_state=RANDOM_SEED,
    )

    model = OpenSetClassifier().fit(x_tr, y_tr).calibrate(x_val)

    pred = model.predict(x_te)
    print("\nknown-class test performance")
    print(classification_report(y_te, pred, labels=KNOWN_CLASSES, zero_division=0))
    wrongly_rejected = sum(p == UNKNOWN_LABEL for p in pred)
    print(f"known documents wrongly rejected: {wrongly_rejected}/{len(pred)}")

    others, _ = load_others(args.data_dir)
    if others:
        rejected = sum(p == UNKNOWN_LABEL for p in model.predict(others))
        print(f"\nOthers classified as unknown: {rejected}/{len(others)} "
              f"({100 * rejected / len(others):.1f}%)")

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"\nsaved model to {out}")


if __name__ == "__main__":
    main()
