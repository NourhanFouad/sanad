"""The demo: ask a question, get the passage and the page it came from.

If the documents do not contain the answer, it says so instead of guessing.
"""

import os
import pathlib

from flask import Flask, jsonify, render_template, request

from sanad.evaluate import build_corpus
from sanad.index import BM25, LSA, Tfidf, decide, rank

# thresholds and coverage floors chosen on the synthetic dev corpus
THRESHOLDS = {"bm25": 0.05, "tfidf": 0.30, "lsa": 0.60}
COVERAGE = {"bm25": 0.5, "tfidf": 0.6, "lsa": 0.5}
RETRIEVERS = {"bm25": BM25, "tfidf": Tfidf, "lsa": LSA}


def create_app(corpus_directory=None, method="bm25"):
    app = Flask(__name__, template_folder="templates")
    corpus = build_corpus(corpus_directory or os.environ.get("SANAD_CORPUS", "data/pdfs"))
    retriever = RETRIEVERS[method](corpus)
    threshold = THRESHOLDS[method]
    minimum_coverage = COVERAGE[method]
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
            overlap = len(wanted & set(tokenise(sentence)))
            if overlap > best_overlap:
                best, best_overlap = sentence.strip(), overlap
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
