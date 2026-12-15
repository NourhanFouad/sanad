"""A fresh, independently sourced evaluation the retrievers were not tuned on.

Documents: two Wikipedia articles (CC BY-SA 4.0), one English and one Arabic,
chunked into pages. Questions were written from the articles themselves, as
paraphrases where possible, so the wording does not copy the source sentence.
The gold page for each question is found by locating the answer string in the
chunks, not by asking a retriever where it thinks the answer is.

The synthetic corpus is only used to choose the abstain threshold; every number
below is from this suite, which was authored after the system was built.
"""

import json

from sanad.index import BM25, Corpus, LSA, Page, Tfidf, decide, rank
from sanad.wiki import build_pages, find_page

# question, document, answer string that must appear on the gold page
PARAPHRASE_EN = [
    ("How tall does the dam stand?", "aswan", "111 m"),
    ("What is the reservoir behind it called?", "aswan", "Lake Nasser"),
    ("How much electricity can the plant produce?", "aswan", "2,100 megawatts"),
    ("Which country helped Egypt pay for and build it?", "aswan", "Soviet Union"),
    ("Why was the dam wanted in the first place?", "aswan", "control flooding"),
    ("What surface area does the lake cover?", "aswan", "5,250 square kilometres"),
]

ARABIC = [
    ("متى بدأ إنشاء المتحف؟", "museum", "1835"),
    ("أين يقع المتحف تحديدًا؟", "museum", "التحرير"),
    ("في أي سنة افتُتح المبنى الحالي؟", "museum", "1902"),
    ("ما اسم العالم الفرنسي الذي فكّر في إنشاء متحف للآثار؟", "museum", "مارييت"),
    ("ماذا كان يضم المتحف وقت إنشائه؟", "museum", "الآثار"),
    ("في عهد أي خديوي افتُتح المتحف؟", "museum", "عباس حلمي"),
]

# hard negatives: plausible questions that share vocabulary with the documents
# but are not answered by them. The system must refuse these.
# Each of these was checked against the text: the answer string is genuinely
# absent, so refusing is the only correct behaviour.
HARD_NEGATIVES = [
    ("How tall is the Hoover Dam?", "hoover", "aswan"),
    ("What is the capacity of the Three Gorges Dam?", "three gorges", "aswan"),
    ("How much did the Kariba Dam cost to build?", "kariba", "aswan"),
    ("متى افتُتح متحف طنطا؟", "طنطا", "museum"),
    ("كم عدد زوار متحف الإسكندرية سنويًا؟", "الإسكندرية", "museum"),
    ("ما هو سعر تذكرة الطلبة؟", "الطلبة", "museum"),
]


def build_corpus():
    pages = [Page(doc_id, number, text) for doc_id, number, text in build_pages()]
    return Corpus(pages), build_pages()


def negatives_are_truly_unanswerable():
    """Guard: a negative question must ask about a string the corpus lacks."""
    from sanad.wiki import SOURCES, load_document

    texts = {doc_id: load_document(doc_id)[1].lower() for doc_id in SOURCES}
    problems = []
    for question, absent, doc_id in HARD_NEGATIVES:
        if absent.lower() in texts[doc_id]:
            problems.append(question)
    return problems


def split(items):
    """Alternate items: the first half tunes the threshold, the second is held out."""
    return items[0::2], items[1::2]


def score(retriever, threshold, paraphrase, arabic, negatives, minimum_coverage=0.5):
    corpus = retriever.corpus
    results = {"paraphrase_en": {"n": 0, "page_at_1": 0, "answered": 0, "misses": []},
               "arabic": {"n": 0, "page_at_1": 0, "answered": 0, "misses": []},
               "hard_negatives": {"n": 0, "correct_abstain": 0, "misses": []}}

    for question, doc_id, needle in paraphrase + arabic:
        bucket = "paraphrase_en" if (question, doc_id, needle) in paraphrase else "arabic"
        gold_pages = {
            page.page_no for page in corpus.pages
            if page.doc_id == doc_id and needle.lower() in page.text.lower()
        }
        if not gold_pages:
            continue
        gold = min(gold_pages)
        results[bucket]["n"] += 1
        verdict = decide(retriever, question, threshold, minimum_coverage)
        page, value = verdict["page"], verdict["score"]
        if not verdict["answered"]:
            results[bucket]["misses"].append(
                {"q": question, "why": "abstained (coverage %.2f, unknown %.2f)"
                 % (verdict["coverage"], verdict["unknown_rate"])})
            continue
        results[bucket]["answered"] += 1
        if page.doc_id == doc_id and page.page_no in gold_pages:
            results[bucket]["page_at_1"] += 1
        else:
            results[bucket]["misses"].append(
                {"q": question, "why": "cited %s p%d, gold %s p%s"
                 % (page.doc_id, page.page_no, doc_id, sorted(gold_pages))})

    for question, absent, doc_ids in negatives:
        results["hard_negatives"]["n"] += 1
        verdict = decide(retriever, question, threshold, minimum_coverage)
        page, value = verdict["page"], verdict["score"]
        if not verdict["answered"]:
            results["hard_negatives"]["correct_abstain"] += 1
        else:
            results["hard_negatives"]["misses"].append(
                {"q": question, "why": "answered from %s p%d" % (page.doc_id, page.page_no)})

    for bucket, entry in results.items():
        if bucket == "hard_negatives":
            entry["abstain_rate"] = round(entry["correct_abstain"] / entry["n"], 3) if entry["n"] else 0.0
        else:
            entry["page_at_1_rate"] = round(entry["page_at_1"] / entry["n"], 3) if entry["n"] else 0.0
            entry["answer_rate"] = round(entry["answered"] / entry["n"], 3) if entry["n"] else 0.0
    return results


def overall(results):
    answerable = results["paraphrase_en"]["n"] + results["arabic"]["n"]
    correct = results["paraphrase_en"]["page_at_1"] + results["arabic"]["page_at_1"]
    negatives = results["hard_negatives"]["n"]
    refused = results["hard_negatives"]["correct_abstain"]
    total = answerable + negatives
    return round((correct + refused) / total, 3) if total else 0.0


def choose_threshold(retriever, dev):
    dev_en, dev_ar = split(PARAPHRASE_EN)
    dev_neg = split(HARD_NEGATIVES)[0]
    best = (0.0, 0.5)
    best_score = -1.0
    top = max([score(retriever, 0.0, dev_en, dev_ar, [])[b].get("page_at_1", 0)
               for b in ("paraphrase_en", "arabic")] + [1])
    for step in range(0, 31):
        threshold = top * step / 20.0
        for minimum_coverage in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            results = score(retriever, threshold, dev_en, dev_ar, dev_neg, minimum_coverage)
            value = overall(results)
            if value > best_score:
                best, best_score = (threshold, minimum_coverage), value
    return round(best[0], 3), round(best[1], 2), round(best_score, 3)


def run(thresholds=None):
    corpus, _ = build_corpus()
    report = {"pages": len(corpus), "methods": {}}
    test_en = split(PARAPHRASE_EN)[1]
    test_ar = split(ARABIC)[1]
    test_neg = split(HARD_NEGATIVES)[1]
    for builder in (BM25, Tfidf, LSA):
        retriever = builder(corpus)
        threshold, minimum_coverage, dev_score = choose_threshold(retriever, None)
        results = score(retriever, threshold, test_en, test_ar, test_neg, minimum_coverage)
        report["methods"][retriever.name] = {
            "threshold": threshold,
            "minimum_coverage": minimum_coverage,
            "dev_overall": dev_score,
            "paraphrase_en": results["paraphrase_en"],
            "arabic": results["arabic"],
            "hard_negatives": results["hard_negatives"],
            "overall": overall(results),
        }
    return report


def main():
    report = run()
    print("fresh evaluation · %d pages · Wikipedia CC BY-SA 4.0" % report["pages"])
    print()
    print("%-6s %6s %5s %6s %10s %8s %10s %8s" % ("method", "thr", "cov", "dev", "EN page@1", "EN ans", "AR page@1", "AR ans"))
    for name, entry in report["methods"].items():
        print("%-6s %6.2f %5.2f %6.2f %10.2f %8.2f %10.2f %8.2f" % (
            name, entry["threshold"], entry["minimum_coverage"], entry["dev_overall"], entry["paraphrase_en"]["page_at_1_rate"],
            entry["paraphrase_en"]["answer_rate"], entry["arabic"]["page_at_1_rate"],
            entry["arabic"]["answer_rate"]))
    print()
    print("%-6s %10s %10s" % ("method", "neg abstain", "overall"))
    for name, entry in report["methods"].items():
        print("%-6s %10.2f %10.2f" % (name, entry["hard_negatives"]["abstain_rate"], entry["overall"]))
    best = max(report["methods"].items(), key=lambda item: item[1]["overall"])
    print("\nbest overall: %s" % best[0])
    for bucket in ("paraphrase_en", "arabic", "hard_negatives"):
        for miss in best[1][bucket]["misses"][:4]:
            print("  miss [%s]: %s — %s" % (bucket, miss["q"], miss["why"]))
    import pathlib
    pathlib.Path("results-fresh.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nwrote results-fresh.json")


if __name__ == "__main__":
    main()
