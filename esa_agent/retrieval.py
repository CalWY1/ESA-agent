"""Hybrid retrieval over the ESA guide chunks.

Two lexical retrievers that fail differently, fused with reciprocal rank fusion (RRF):
- BM25 (implemented here, ~30 lines): rewards exact rare terms like "averaging agreement"
- TF-IDF cosine over word 1-2 grams (scikit-learn): rewards overall wording overlap

Every result keeps chapter, section and url so the agent can cite it.
"""
import json
import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS = set("""a an and are as at be been but by can do does for from has have how i if in is it its
my of on or so that the their there this to was what when where which who will with would you your
employee employees employer""".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.docs else 0
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (d, dl) in enumerate(zip(self.docs, self.lengths)):
            s = 0.0
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        # headings carry a lot of signal, so they are indexed with the body
        texts = ["%s. %s. %s" % (c["chapter"], c["section"], c["text"]) for c in chunks]
        self.bm25 = BM25(texts)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=list(STOPWORDS))
        self.matrix = self.tfidf.fit_transform(texts)

    @classmethod
    def from_file(cls, path):
        return cls(load_chunks(path))

    def _rank(self, scores):
        order = np.argsort(-scores, kind="stable")
        return [i for i in order if scores[i] > 0]

    def search(self, query, k=5, mode="hybrid", rrf_k=60):
        if mode == "bm25":
            ranked = self._rank(self.bm25.scores(query))
        elif mode == "tfidf":
            ranked = self._rank((self.matrix @ self.tfidf.transform([query]).T).toarray().ravel())
        elif mode == "hybrid":
            fused = Counter()
            for sub in ("bm25", "tfidf"):
                for rank, i in enumerate(self._ids(query, sub, 50)):
                    fused[i] += 1.0 / (rrf_k + rank + 1)
            ranked = [i for i, _ in fused.most_common()]
        else:
            raise ValueError("mode must be bm25, tfidf or hybrid")
        return [self.chunks[i] for i in ranked[:k]]

    def _ids(self, query, mode, k):
        if mode == "bm25":
            return self._rank(self.bm25.scores(query))[:k]
        return self._rank((self.matrix @ self.tfidf.transform([query]).T).toarray().ravel())[:k]
