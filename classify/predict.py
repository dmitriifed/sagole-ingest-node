"""Classify one HTML file or a folder of them.

    python -m classify.predict --model models/model.joblib path/to/file_or_dir
"""
import argparse
from pathlib import Path

from .config import DEFAULT_MODEL_PATH
from .model import OpenSetClassifier


def _targets(path):
    path = Path(path)
    return sorted(path.glob("*.htm*")) if path.is_dir() else [path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="an HTML file or a directory of HTML files")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    model = OpenSetClassifier.load(args.model)
    files = _targets(args.path)
    docs = [f.read_text(encoding="utf-8", errors="ignore") for f in files]
    labels, conf = model.predict_with_confidence(docs)
    for f, label, c in zip(files, labels, conf):
        print(f"{f.name}\t{label}\t{c:.2f}")


if __name__ == "__main__":
    main()
