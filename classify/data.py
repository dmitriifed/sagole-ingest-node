"""Load the HTML dataset from disk."""
from pathlib import Path

from .config import KNOWN_CLASSES, OTHERS_DIRNAME, UNKNOWN_LABEL


def _read(path):
    return path.read_text(encoding="utf-8", errors="ignore")


def _html_files(folder):
    return sorted(folder.glob("*.htm*"))


def load_known(data_dir):
    """Raw HTML and labels for the four trained classes."""
    data_dir = Path(data_dir)
    docs, labels = [], []
    for label in KNOWN_CLASSES:
        folder = data_dir / label
        if not folder.is_dir():
            raise FileNotFoundError(f"missing class folder: {folder}")
        for path in _html_files(folder):
            docs.append(_read(path))
            labels.append(label)
    return docs, labels


def load_others(data_dir):
    """Raw HTML from the Others folder, for evaluation only."""
    folder = Path(data_dir) / OTHERS_DIRNAME
    if not folder.is_dir():
        return [], []
    docs = [_read(p) for p in _html_files(folder)]
    return docs, [UNKNOWN_LABEL] * len(docs)
