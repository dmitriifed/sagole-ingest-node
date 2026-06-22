"""HTML to text, structural features, and the combined feature space.

Two kinds of signal are used:

- Text: word and character TF-IDF over the rendered text. Character n-grams stay
  stable under the OCR noise in these files; word n-grams pick up the phrases
  that name each statement.
- Structure: the shape of the table itself (rows, columns, numeric density,
  subtotal lines, header cues). A statement's shape is roughly the same whatever
  company it belongs to, so these features do not latch onto company names the
  way the text can -- which is where the Notes class was overfitting.

Documents enter the pipeline as raw HTML; the text branches convert to text via
a preprocessor, and the structural branch reads the markup directly.
"""
import re

import numpy as np
from bs4 import BeautifulSoup
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import MaxAbsScaler

from .config import CHAR_NGRAMS, MIN_DF, USE_STRUCTURE, WORD_NGRAMS

_NUMBER = re.compile(r"^\(?-?[\d,]*\.?\d+\)?$")
_DATE = re.compile(r"\b(19\d\d|20\d\d|[a-z]{3}-\d\d|\d{2}-\d{2}-\d{4})\b")


def html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator=" ").lower()
    return re.sub(r"\s+", " ", text).strip()


def _structural_features(html):
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.find_all("tr")
    cells = soup.find_all(["td", "th"])
    cell_text = [c.get_text(" ", strip=True) for c in cells]
    nonempty = [t for t in cell_text if t]
    numeric = [t for t in nonempty if _NUMBER.match(t.replace(" ", ""))]
    widths = [len(r.find_all(["td", "th"])) for r in rows] or [0]
    text = " ".join(cell_text).lower()
    return [
        len(rows),
        max(widths),
        float(np.mean(widths)),
        len(cells),
        len(numeric) / max(len(nonempty), 1),
        len(soup.find_all("table")),
        sum("total" in t.lower() for t in cell_text),
        len(_DATE.findall(text)),
        text.count("%"),
        len(text),
    ]


class StructuralFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([_structural_features(h) for h in X], dtype=float)


def build_features():
    word = TfidfVectorizer(
        analyzer="word", ngram_range=WORD_NGRAMS, token_pattern=r"[a-z]{2,}",
        min_df=MIN_DF, sublinear_tf=True, preprocessor=html_to_text,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=CHAR_NGRAMS,
        min_df=MIN_DF, sublinear_tf=True, preprocessor=html_to_text,
    )
    branches = [("word", word), ("char", char)]
    if USE_STRUCTURE:
        branches.append(("structure", make_pipeline(StructuralFeatures(), MaxAbsScaler())))
    return FeatureUnion(branches)
