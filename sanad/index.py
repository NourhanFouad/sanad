"""Three retrievers over document pages: BM25, TF-IDF cosine and LSA.

Each returns ranked pages with a score, so the same abstain rule and the same
evaluation can be applied to all three. No external service and no downloads.
"""

import math
from collections import Counter

import numpy as np

from sanad.normalize import sentences, tokens


class Page:
    def __init__(self, doc_id, page_no, text):
        self.doc_id = doc_id
        self.page_no = page_no
        self.text = text
        self.tokens = tokens(text)
        self.sentences = [tokens(piece) for piece in sentences(text)] or [self.tokens]

    def __repr__(self):
        return "Page(%s p%d)" % (self.doc_id, self.page_no)


class Corpus:
    def __init__(self, pages):
        self.pages = pages
        self.vocabulary = sorted({token for page in pages for token in page.tokens})
        self.index_of = {token: position for position, token in enumerate(self.vocabulary)}
        self.counts = [Counter(page.tokens) for page in pages]
        self.lengths = [len(page.tokens) for page in pages]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def __len__(self):
        return len(self.pages)


class BM25:
    """Okapi BM25: the lexical baseline every stronger method has to beat."""

    name = "bm25"

    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        document_frequency = Counter()
        for counts in corpus.counts:
            document_frequency.update(counts.keys())
        total = len(corpus) or 1
        self.idf = {
            token: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def scores(self, query):
        query_tokens = tokens(query)
        results = []
        for position, page in enumerate(self.corpus.pages):
            counts = Counter()
            best = 0.0
            for sentence_tokens in page.sentences:
                sentence_counts = Counter(sentence_tokens)
                score = 0.0
                length = len(sentence_tokens) or 1
                for token in query_tokens:
                    frequency = sentence_counts.get(token, 0)
                    if not frequency:
                        continue
                    denominator = frequency + self.k1 * (1 - self.b + self.b * length / 12.0)
                    score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
                best = max(best, score)
            results.append(best)
        return np.array(results)

    def _page_scores(self, query):
        query_tokens = tokens(query)
        results = []
        for position, counts in enumerate(self.corpus.counts):
            length = self.corpus.lengths[position] or 1
            score = 0.0
            for token in query_tokens:
                frequency = counts.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / (self.corpus.average_length or 1)
                )
                score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
            results.append(score)
        return np.array(results)


class Tfidf:
    """TF-IDF with cosine similarity: still lexical, but weighted differently."""

    name = "tfidf"

    def __init__(self, corpus):
        self.corpus = corpus
        matrix = np.zeros((len(corpus), len(corpus.vocabulary)))
        for row, counts in enumerate(corpus.counts):
            for token, frequency in counts.items():
                column = corpus.index_of.get(token)
                if column is not None:
                    matrix[row, column] = 1 + math.log(frequency)
        document_frequency = (matrix > 0).sum(axis=0)
        self.idf = np.log((1 + len(corpus)) / (1 + document_frequency)) + 1
        self.matrix = matrix * self.idf
        norms = np.linalg.norm(self.matrix, axis=1)
        self.norms = np.where(norms == 0, 1.0, norms)

    def _vector(self, query):
        vector = np.zeros(len(self.corpus.vocabulary))
        for token in tokens(query):
            column = self.corpus.index_of.get(token)
            if column is not None:
                vector[column] += 1
        vector = vector * self.idf
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def scores(self, query):
        vector = self._vector(query)
        if not vector.any():
            return np.zeros(len(self.corpus))
        return (self.matrix @ vector) / self.norms


class LSA:
    """TF-IDF reduced with a truncated SVD: matches paraphrases, not just words."""

    name = "lsa"

    def __init__(self, corpus, components=48):
        self.corpus = corpus
        self.tfidf = Tfidf(corpus)
        matrix = self.tfidf.matrix
        components = max(2, min(components, min(matrix.shape) - 1)) if min(matrix.shape) > 2 else 2
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        self.u = u[:, :components]
        self.s = s[:components]
        self.vt = vt[:components, :]
        self.components = components

    def _project(self, vector):
        return (vector @ self.vt.T) * self.s

    def scores(self, query):
        vector = self.tfidf._vector(query)
        if not vector.any():
            return np.zeros(self.tfidf.matrix.shape[0])
        query_vector = self._project(vector)
        pages = self.u * self.s
        page_norms = np.linalg.norm(pages, axis=1)
        page_norms = np.where(page_norms == 0, 1.0, page_norms)
        query_norm = np.linalg.norm(query_vector) or 1.0
        return (pages @ query_vector) / (page_norms * query_norm)


def rank(retriever, query, top_k=3):
    scores = retriever.scores(query)
    order = np.argsort(scores)[::-1][:top_k]
    return [(retriever.corpus.pages[index], float(scores[index])) for index in order]
