"""The demo: ask a question, get the passage and the page it came from.

If the documents do not contain the answer, it says so instead of guessing.
"""

import json
import os
import pathlib

from flask import Flask, jsonify, render_template, request

from sanad.index import BM25, Corpus, LSA, Page, Tfidf, decide, rank
from sanad.wiki import build_pages

RETRIEVERS = {"bm25": BM25, "tfidf": Tfidf, "lsa": LSA}

# The demo serves the same documents and the same settings as the reported
# evaluation, so what a visitor sees is what the numbers describe.
def best_method():
    """The method the held-out evaluation chose, so the demo matches the report."""
    path = pathlib.Path("results-fresh.json")
    if path.exists():
        report = json.loads(path.read_text())
        methods = report.get("methods", {})
        if methods:
            return max(methods.items(), key=lambda item: item[1].get("overall", 0))[0]
    return "bm25"


DEFAULT_METHOD = os.environ.get("SANAD_METHOD", best_method())


def evaluation_settings(method):
    """The threshold and coverage floor that the evaluation chose for a method."""
    path = pathlib.Path("results-fresh.json")
    if path.exists():
        report = json.loads(path.read_text())
        entry = report.get("methods", {}).get(method)
        if entry:
            return entry["threshold"], entry["minimum_coverage"], report.get("pages")
    return 0.0, 0.5, None


def create_app(corpus_directory=None, method=DEFAULT_METHOD):
    app = Flask(__name__, template_folder="templates")
    if corpus_directory:
        from sanad.evaluate import build_corpus as synthetic_corpus

        corpus = synthetic_corpus(corpus_directory)
    else:
        corpus = Corpus([Page(doc_id, number, text) for doc_id, number, text in build_pages()])
    retriever = RETRIEVERS[method](corpus)
    threshold, minimum_coverage, _ = evaluation_settings(method)
    app.config["CORPUS"] = corpus
    app.config["RETRIEVER"] = retriever
    app.config["THRESHOLD"] = threshold

    def answer(question):
        if not question.strip():
            return {"question": question, "abstained": True, "reason": "empty question"}
        ranked = rank(retriever, question, top_k=3)
        verdict = decide(retriever, question, threshold, minimum_coverage)
        page, score = verdict["page"], verdict["score"]
        if not verdict["answered"]:
            return {
                "question": question,
                "abstained": True,
                "score": round(score, 3),
                "reason": "no page scores above the threshold with enough of the question in it",
                "coverage": verdict["coverage"],
                "near": [{"document": p.doc_id, "page": p.page_no, "score": round(s, 3)} for p, s in ranked],
            }
        return {
            "question": question,
            "abstained": False,
            "answer": _passage(page, question),
            "citation": {"document": page.doc_id, "page": page.page_no},
            "score": round(score, 3),
            "also_considered": [
                {"document": p.doc_id, "page": p.page_no, "score": round(s, 3)}
                for p, s in ranked[1:]
            ],
        }

    def _passage(page, question):
        """The sentence that actually answers, not the page header."""
        from sanad.normalize import sentences, tokens as tokenise

        wanted = set(tokenise(question))
        best, best_overlap = "", 0
        for sentence in sentences(page.text):
            cleaned = sentence.strip()
            if cleaned.startswith("=") or len(cleaned.split()) < 6:
                continue  # a section header is not an answer
            overlap = len(wanted & set(tokenise(cleaned)))
            if overlap > best_overlap:
                best, best_overlap = cleaned, overlap
        return best or page.text.strip()[:300]

    @app.get("/")
    def home():
        return render_template(
            "index.html",
            question="",
            result=None,
            pages=len(corpus),
            method=method,
            threshold=threshold,
            coverage_floor=minimum_coverage,
            documents=sorted({page.doc_id for page in corpus.pages}),
        )

    @app.post("/ask")
    def ask():
        question = request.form.get("question", "")
        result = answer(question)
        return render_template(
            "index.html",
            question=question,
            result=result,
            pages=len(corpus),
            method=method,
            threshold=threshold,
            coverage_floor=minimum_coverage,
            documents=sorted({page.doc_id for page in corpus.pages}),
        )

    @app.get("/api/ask")
    def api_ask():
        return jsonify(answer(request.args.get("q", "")))

    @app.get("/health")
    def health():
        return {"ok": True, "pages": len(corpus), "method": method}

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
