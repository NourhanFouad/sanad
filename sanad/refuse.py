"""A learned refusal signal, instead of a hand-picked score threshold.

Features come from the query and the two best pages. The model is a logistic
regression fitted with plain numpy on the development sets only; the frozen
benchmark is never used for training or for choosing anything.
"""

import json
import pathlib

import numpy as np

from sanad.index import BM25, coverage, decide, rank, tokens

FEATURES = ("top_score", "margin", "coverage", "unknown_rate", "query_terms", "match_share")


def features(retriever, query):
    ranked = rank(retriever, query, top_k=2)
    page, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    measure = coverage(retriever, query, page)
    query_tokens = tokens(query)
    matched = len(set(query_tokens) & set(page.tokens))
    return {
        "top_score": float(top),
        "margin": float((top - second) / top) if top else 0.0,
        "coverage": float(measure["coverage"]),
        "unknown_rate": float(measure["unknown_rate"]),
        "query_terms": float(len(query_tokens)),
        "match_share": float(matched / len(query_tokens)) if query_tokens else 0.0,
    }


def vector(row):
    return np.array([row[name] for name in FEATURES], dtype=float)


def fit(rows, labels, epochs=4000, learning_rate=0.35):
    """Logistic regression by gradient descent, with the features standardised."""
    matrix = np.array([vector(row) for row in rows])
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1.0
    matrix = (matrix - mean) / scale
    labels = np.array(labels, dtype=float)
    weights = np.zeros(matrix.shape[1])
    bias = 0.0
    for _ in range(epochs):
        scores = 1 / (1 + np.exp(-(matrix @ weights + bias)))
        error = scores - labels
        weights -= learning_rate * (matrix.T @ error) / len(labels)
        bias -= learning_rate * error.mean()
    return {"weights": weights.tolist(), "bias": float(bias),
            "mean": mean.tolist(), "scale": scale.tolist()}


def predict(model, row):
    matrix = (vector(row) - np.array(model["mean"])) / np.array(model["scale"])
    return float(1 / (1 + np.exp(-(matrix @ np.array(model["weights"]) + model["bias"]))))


def save(model, path="data/refuser.json"):
    pathlib.Path(path).write_text(json.dumps(model, indent=2))


def load(path="data/refuser.json"):
    return json.loads(pathlib.Path(path).read_text())


def answer_with_model(retriever, model, query, threshold=0.5):
    probability = predict(model, features(retriever, query))
    page, score = rank(retriever, query, 1)[0]
    return {"answered": probability >= threshold, "probability": round(probability, 3),
            "page": page, "score": score}


def training_set():
    """Development data only: the synthetic corpus and the older wiki dev half.

    Nothing from the frozen benchmark is in here, and nothing from the held-out
    half of the older suite either.
    """
    from sanad.corpus import ANSWERABLE, UNANSWERABLE
    from sanad.evaluate import build_corpus as synthetic_corpus
    from sanad.fresh_eval import ARABIC, HARD_NEGATIVES, PARAPHRASE_EN, build_corpus, split

    rows, labels = [], []

    synthetic = synthetic_corpus()
    retriever = BM25(synthetic)
    pages = [(page.doc_id, page.page_no, page.text) for page in synthetic.pages]
    for question, doc_id, page_no, _needle in ANSWERABLE:
        page, _ = rank(retriever, question, 1)[0]
        rows.append(features(retriever, question))
        labels.append(1 if (page.doc_id == doc_id and page.page_no == page_no) else 0)
    for question in UNANSWERABLE:
        rows.append(features(retriever, question))
        labels.append(0)

    wiki, _ = build_corpus()
    retriever = BM25(wiki)
    pages = [(page.doc_id, page.page_no, page.text) for page in wiki.pages]
    dev_en, dev_ar = split(PARAPHRASE_EN)[0], split(ARABIC)[0]
    dev_neg = split(HARD_NEGATIVES)[0]
    for question, doc_id, needle in dev_en + dev_ar:
        gold = {number for d, number, text in pages if d == doc_id and needle.lower() in text.lower()}
        page, _ = rank(retriever, question, 1)[0]
        rows.append(features(retriever, question))
        labels.append(1 if (page.doc_id == doc_id and page.page_no in gold) else 0)
    for question, _absent, _doc in dev_neg:
        rows.append(features(retriever, question))
        labels.append(0)
    return rows, labels


def leave_one_out(rows, labels):
    """An honest dev estimate: fit on the rest, predict the one left out."""
    correct = 0
    for index in range(len(rows)):
        rest_rows = rows[:index] + rows[index + 1:]
        rest_labels = labels[:index] + labels[index + 1:]
        model = fit(rest_rows, rest_labels, epochs=1500)
        probability = predict(model, rows[index])
        correct += int((probability >= 0.5) == bool(labels[index]))
    return round(correct / len(rows), 3)
