"""Three retrievers over document pages: BM25, TF-IDF cosine and LSA.

Each returns ranked pages with a score, so the same abstain rule and the same
evaluation can be applied to all three. No external service and no downloads.
"""

import math
from collections import Counter

import numpy as np

from sanad.normalize import expand, sentences, tokens, trigrams


class Page:
    def __init__(self, doc_id, page_no, text):
        self.doc_id = doc_id
        self.page_no = page_no
        self.text = text
        self.tokens = tokens(text)
        self.pieces = trigrams(text)
        self.sentences = [tokens(piece) for piece in sentences(text)] or [self.tokens]
        # Two-sentence windows: a fact is often split across a sentence break
        # ("It was carved in the 13th century BC. It was dedicated to Ra.").
        self.windows = [first + second for first, second in zip(self.sentences, self.sentences[1:])] or self.sentences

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

    def __init__(self, corpus, k1=1.5, b=0.75, window=False):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.window = window
        document_frequency = Counter()
        for counts in corpus.counts:
            document_frequency.update(counts.keys())
        total = len(corpus) or 1
        self.idf = {
            token: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def scores(self, query):
        query_tokens = expand(tokens(query))
        results = []
        for position, page in enumerate(self.corpus.pages):
            counts = Counter()
            best = 0.0
            units = page.windows if self.window else page.sentences
            for sentence_tokens in units:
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
        for token in expand(tokens(query)):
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


def piece_overlap(query, page):
    """Share of the question's character 4-grams the page also contains.

    A fuzzy signal next to BM25's exact tokens: it still matches when a word is
    inflected differently (granodiorite/granodioritic) or spelled with a clitic.
    """
    pieces = trigrams(query)
    if not pieces:
        return 0.0
    page_pieces = set(page.pieces)
    return sum(1 for piece in pieces if piece in page_pieces) / len(pieces)


class Hybrid:
    """BM25, rescaled to 0..1, plus a weighted character-overlap term."""

    name = "hybrid"

    def __init__(self, corpus, alpha=1.0, window=True, k1=1.5, b=0.75):
        self.corpus = corpus
        self.alpha = alpha
        self.bm25 = BM25(corpus, k1=k1, b=b, window=window)
        self.idf = self.bm25.idf

    def scores(self, query):
        base = self.bm25.scores(query)
        top = float(base.max()) if base.size else 0.0
        base = base / top if top else base
        pieces = np.array([piece_overlap(query, page) for page in self.corpus.pages])
        return base + self.alpha * pieces


def coverage(retriever, query, page):
    """How much of the question's known vocabulary this page actually contains.

    Only words the corpus knows are counted, weighted by rarity, so a rare term
    the page is missing hurts more than a common one. Words the corpus has never
    seen are reported separately: they are the strongest hint that the question
    is about something else, but a single unknown word ("stand" in "how tall
    does the dam stand") should not veto a good match.
    """
    query_tokens = tokens(query)
    if not query_tokens:
        return {"coverage": 0.0, "unknown_rate": 0.0}
    vocabulary = set(retriever.corpus.vocabulary)
    idf = getattr(retriever, "idf", {})
    if isinstance(idf, dict):
        lookup = idf
    else:
        lookup = {token: float(idf[retriever.corpus.index_of[token]])
                  for token in vocabulary if token in retriever.corpus.index_of}
    page_tokens = set(page.tokens)
    total = found = 0.0
    unknown = 0
    unknown_tokens = []
    for token in query_tokens:
        if token not in vocabulary:
            unknown += 1
            unknown_tokens.append(token)
            continue
        weight = float(lookup.get(token, 1.0))
        total += weight
        if token in page_tokens:
            found += weight
    return {
        "coverage": round(found / total, 3) if total else 0.0,
        "unknown_rate": round(unknown / len(query_tokens), 3),
        "unknown_tokens": unknown_tokens,
    }


def decide(retriever, query, threshold, minimum_coverage=0.6):
    """Answer with a page, or refuse. A score floor and a coverage floor."""
    ranked = rank(retriever, query, top_k=3)
    page, score = ranked[0]
    measure = coverage(retriever, query, page)
    # A capitalised word the corpus never uses is usually a different entity:
    # "Hoover Dam" against a corpus about the Aswan Dam. Lower-case noise such as
    # "stand" in "how tall does the dam stand" is not treated as a veto.
    words = {word.strip(".,؟?!").lower() for word in query.split()}
    named_unknown = any(
        token[0].isupper() for token in query.split()
        if token.strip(".,؟?!").lower() in measure["unknown_tokens"]
    )
    answered = (
        score >= threshold
        and measure["coverage"] >= minimum_coverage
        and not named_unknown
    )
    measure["named_unknown"] = named_unknown
    return {
        "answered": answered,
        "page": page,
        "score": score,
        "coverage": measure["coverage"],
        "unknown_rate": measure["unknown_rate"],
        "unknown_tokens": measure["unknown_tokens"],
        "named_unknown": measure.get("named_unknown", False),
        "ranked": ranked,
    }


def rank(retriever, query, top_k=3):
    scores = retriever.scores(query)
    order = np.argsort(scores)[::-1][:top_k]
    return [(retriever.corpus.pages[index], float(scores[index])) for index in order]
