"""The evaluation: does retrieval find the right page, and does it abstain?

Splits the gold questions into a dev half (where the abstain threshold is
chosen) and a held-out half (where the numbers are reported), so the threshold
is not tuned on the data it is scored on.
"""

import json
import pathlib
import random
import tempfile

import numpy as np

from sanad.corpus import ANSWERABLE, UNANSWERABLE, build_pdfs, read_pages
from sanad.index import BM25, Corpus, LSA, Page, Tfidf, rank
from sanad.normalize import from_pdf


def build_corpus(directory=None):
    directory = pathlib.Path(directory or tempfile.mkdtemp(prefix="sanad-"))
    pages = []
    for path in build_pdfs(directory):
        doc_id = path.stem
        for number, text in enumerate(read_pages(path), start=1):
            page = Page(doc_id, number, from_pdf(text))
            if len(page.tokens) >= 4:  # a blank tail page is not a page
                pages.append(page)
    return Corpus(pages)


def split_questions(seed=7, dev_share=0.5):
    answerable = list(ANSWERABLE)
    unanswerable = list(UNANSWERABLE)
    random.Random(seed).shuffle(answerable)
    random.Random(seed + 1).shuffle(unanswerable)
    dev_cut = int(len(answerable) * dev_share)
    dev_unanswerable_cut = int(len(unanswerable) * dev_share)
    return (
        (answerable[:dev_cut], unanswerable[:dev_unanswerable_cut]),
        (answerable[dev_cut:], unanswerable[dev_unanswerable_cut:]),
    )


def answer_one(retriever, question, threshold):
    """The demo's behaviour: cite the top page, or say it is not there."""
    top = rank(retriever, question, top_k=3)
    best_page, best_score = top[0]
    if best_score < threshold:
        return {"abstained": True, "page": None, "score": best_score, "top3": top}
    return {"abstained": False, "page": best_page, "score": best_score, "top3": top}


def score_split(retriever, answerable, unanswerable, threshold):
    hits_at_1 = hits_at_3 = answered = abstained = 0
    misses = []
    for question, doc_id, page_no, answer_word in answerable:
        result = answer_one(retriever, question, threshold)
        if result["abstained"]:
            abstained += 1
            misses.append({"question": question, "why": "abstained on an answerable question"})
            continue
        answered += 1
        page = result["page"]
        if page.doc_id == doc_id and page.page_no == page_no:
            hits_at_1 += 1
        if any(p.doc_id == doc_id and p.page_no == page_no for p, _ in result["top3"]):
            hits_at_3 += 1
        elif page.doc_id != doc_id:
            misses.append({"question": question,
                           "why": "cited %s p%d instead of %s p%d" % (page.doc_id, page.page_no, doc_id, page_no)})
    correct_abstain = 0
    for question in unanswerable:
        result = answer_one(retriever, question, threshold)
        if result["abstained"]:
            correct_abstain += 1
        else:
            misses.append({"question": question,
                           "why": "answered from %s p%d when the corpus has no answer"
                                  % (result["page"].doc_id, result["page"].page_no)})
    total = len(answerable) + len(unanswerable)
    overall = (hits_at_1 + correct_abstain) / total if total else 0.0
    return {
        "questions": total,
        "page_at_1": round(hits_at_1 / len(answerable), 3) if answerable else 0.0,
        "recall_at_3": round(hits_at_3 / len(answerable), 3) if answerable else 0.0,
        "answered": answered,
        "abstained_on_answerable": abstained,
        "abstain_accuracy": round(correct_abstain / len(unanswerable), 3) if unanswerable else 0.0,
        "overall": round(overall, 3),
        "misses": misses,
    }


def choose_threshold(retriever, dev_answerable, dev_unanswerable):
    """The threshold that answers the most dev questions correctly."""
    candidates = np.linspace(0.0, 2.0, 41) if retriever.name == "bm25" else np.linspace(0.0, 1.0, 41)
    best, best_score = 0.0, -1.0
    for threshold in candidates:
        scored = score_split(retriever, dev_answerable, dev_unanswerable, float(threshold))
        if scored["overall"] > best_score:
            best, best_score = float(threshold), scored["overall"]
    return round(best, 4), best_score


def evaluate_all(corpus=None):
    corpus = corpus or build_corpus()
    (dev_answerable, dev_unanswerable), (test_answerable, test_unanswerable) = split_questions()
    report = {"pages": len(corpus), "retrievers": {}}
    for builder in (BM25, Tfidf, LSA):
        retriever = builder(corpus)
        threshold, dev_overall = choose_threshold(retriever, dev_answerable, dev_unanswerable)
        test = score_split(retriever, test_answerable, test_unanswerable, threshold)
        report["retrievers"][retriever.name] = {
            "threshold": threshold,
            "dev_overall": round(dev_overall, 3),
            "test": test,
        }
    return report


def main():
    report = evaluate_all()
    print("pages indexed: %d" % report["pages"])
    print()
    print("%-8s %6s %8s %8s %8s %8s %8s" % ("method", "thr", "dev", "page@1", "recall@3", "abstain", "test all"))
    for name, result in report["retrievers"].items():
        test = result["test"]
        print("%-8s %6.2f %8.2f %8.2f %8.2f %8.2f %8.2f" % (
            name, result["threshold"], result["dev_overall"], test["page_at_1"],
            test["recall_at_3"], test["abstain_accuracy"], test["overall"]))
    best = max(report["retrievers"].items(), key=lambda item: item[1]["test"]["overall"])
    print()
    print("best on the held-out half: %s" % best[0])
    for miss in best[1]["test"]["misses"][:6]:
        print("  miss: %s — %s" % (miss["question"], miss["why"]))
    pathlib.Path("results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
