"""Open-set classifier.

A linear model separates the four known statement types. A document is called
unknown when either the model's confidence or its similarity to the training
data falls below a threshold. Both thresholds come from a validation split of
the known classes alone, so the Others folder is never used to fit anything.
"""
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from .config import KNN_K, REJECT_PERCENTILE, UNKNOWN_LABEL
from .features import build_features


class OpenSetClassifier:
    def __init__(self, k=KNN_K, reject_percentile=REJECT_PERCENTILE):
        self.k = k
        self.reject_percentile = reject_percentile
        self.features = build_features()
        self.clf = LogisticRegression(class_weight="balanced", C=10.0, max_iter=2000)
        self.classes_ = None
        self._train_matrix = None
        self.conf_threshold = None
        self.sim_threshold = None

    def fit(self, docs, labels):
        X = self.features.fit_transform(docs)
        self.clf.fit(X, labels)
        self.classes_ = self.clf.classes_
        self._train_matrix = normalize(X)
        return self

    def calibrate(self, docs):
        _, conf, sim = self._raw(docs)
        self.conf_threshold = float(np.percentile(conf, self.reject_percentile))
        self.sim_threshold = float(np.percentile(sim, self.reject_percentile))
        return self

    def predict(self, docs):
        return self._decide(docs)[0]

    def predict_with_confidence(self, docs):
        labels, conf, _ = self._decide(docs)
        return labels, conf

    def _raw(self, docs):
        X = self.features.transform(docs)
        proba = self.clf.predict_proba(X)
        conf = proba.max(axis=1)
        pred = self.classes_[proba.argmax(axis=1)]
        sims = (normalize(X) @ self._train_matrix.T).toarray()
        k = min(self.k, sims.shape[1])
        sim = np.sort(sims, axis=1)[:, -k:].mean(axis=1)
        return pred, conf, sim

    def _decide(self, docs):
        if self.conf_threshold is None:
            raise RuntimeError("call calibrate() before predict()")
        pred, conf, sim = self._raw(docs)
        reject = (conf < self.conf_threshold) | (sim < self.sim_threshold)
        labels = [UNKNOWN_LABEL if r else p for r, p in zip(reject, pred)]
        return labels, conf, sim

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
