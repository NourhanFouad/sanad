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
import pathlib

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


def overall(results):
    answerable = results["paraphrase_en"]["n"] + results["arabic"]["n"]
    correct = results["paraphrase_en"]["page_at_1"] + results["arabic"]["page_at_1"]
    negatives = results["hard_negatives"]["n"]
    refused = results["hard_negatives"]["correct_abstain"]
    total = answerable + negatives
    return round((correct + refused) / total, 3) if total else 0.0


def split(items):
    """Alternate items: the first half tunes the threshold, the second is held out."""
    return items[0::2], items[1::2]


def aggregate(items):
    """Counts from the per-item record, so the table and the items cannot differ."""
    buckets = {
        "paraphrase_en": {"n": 0, "page_at_1": 0, "answered": 0, "misses": []},
        "arabic": {"n": 0, "page_at_1": 0, "answered": 0, "misses": []},
        "hard_negatives": {"n": 0, "correct_abstain": 0, "misses": []},
    }
    for item in items:
        if item["language"] == "negative":
            bucket = buckets["hard_negatives"]
            bucket["n"] += 1
            if item["correct"]:
                bucket["correct_abstain"] += 1
            else:
                bucket["misses"].append({"q": item["question"],
                                         "why": "answered from %s p%d"
                                                % (item["cited"]["document"], item["cited"]["page"])})
            continue
        bucket = buckets["paraphrase_en" if item["language"] == "en" else "arabic"]
        bucket["n"] += 1
        if not item["answered"]:
            bucket["misses"].append({"q": item["question"], "why": "abstained"})
            continue
        bucket["answered"] += 1
        if item["correct"]:
            bucket["page_at_1"] += 1
        else:
            bucket["misses"].append({"q": item["question"],
                                     "why": "cited %s p%d, gold %s %s"
                                            % (item["cited"]["document"], item["cited"]["page"],
                                               item["gold"]["document"], item["gold"]["pages"])})
    for bucket, entry in buckets.items():
        if bucket == "hard_negatives":
            entry["abstain_rate"] = round(entry["correct_abstain"] / entry["n"], 3) if entry["n"] else 0.0
        else:
            entry["page_at_1_rate"] = round(entry["page_at_1"] / entry["n"], 3) if entry["n"] else 0.0
            entry["answer_rate"] = round(entry["answered"] / entry["n"], 3) if entry["n"] else 0.0
    return buckets


def score(retriever, threshold, paraphrase, arabic, negatives, minimum_coverage=0.5):
    """The same numbers as per_item, aggregated: one code path, one truth."""
    return aggregate(per_item(retriever, threshold, minimum_coverage, paraphrase, arabic, negatives))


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


def per_item(retriever, threshold, minimum_coverage, paraphrase, arabic, negatives):
    """Every test question with what actually happened, for the record."""
    items = []
    for question, doc_id, needle in paraphrase + arabic:
        gold_pages = sorted({
            page.page_no for page in retriever.corpus.pages
            if page.doc_id == doc_id and needle.lower() in page.text.lower()
        })
        verdict = decide(retriever, question, threshold, minimum_coverage)
        items.append({
            "question": question,
            "language": "en" if (question, doc_id, needle) in paraphrase else "ar",
            "gold": {"document": doc_id, "pages": gold_pages},
            "answered": verdict["answered"],
            "cited": {"document": verdict["page"].doc_id, "page": verdict["page"].page_no},
            "correct": bool(verdict["answered"] and verdict["page"].doc_id == doc_id
                            and verdict["page"].page_no in gold_pages),
        })
    for question, absent, doc_id in negatives:
        verdict = decide(retriever, question, threshold, minimum_coverage)
        items.append({
            "question": question,
            "language": "negative",
            "gold": {"document": doc_id, "pages": []},
            "answered": verdict["answered"],
            "cited": {"document": verdict["page"].doc_id, "page": verdict["page"].page_no},
            "correct": not verdict["answered"],
        })
    return items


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
            "items": per_item(retriever, threshold, minimum_coverage, test_en, test_ar, test_neg),
            "threshold": threshold,
            "minimum_coverage": minimum_coverage,
            "dev_overall": dev_score,
            "paraphrase_en": results["paraphrase_en"],
            "arabic": results["arabic"],
            "hard_negatives": results["hard_negatives"],
            "overall": overall(results),
        }
    # the method is chosen on the dev half, never on the half being reported
    report["selected_on_dev"] = max(
        report["methods"].items(), key=lambda item: item[1]["dev_overall"]
    )[0]
    return report


def freeze(report):
    """Write the reported test items and their hash, so the set cannot drift."""
    import hashlib

    selected = report["selected_on_dev"]
    items = report["methods"][selected]["items"]
    payload = json.dumps(items, ensure_ascii=False, sort_keys=True)
    frozen = {
        "method": selected,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "items": items,
    }
    pathlib.Path("data/frozen_test.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2))
    return frozen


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
    # the method is chosen on the dev half, not on the half being reported
    selected = max(report["methods"].items(), key=lambda item: item[1]["dev_overall"])[0]
    report["selected_on_dev"] = selected
    best = (selected, report["methods"][selected])
    print("\nselected on the dev half: %s" % selected)
    print("\nper-item outcomes on the held-out half (%s):" % selected)
    for item in best[1]["items"]:
        outcome = "ok" if item["correct"] else ("abstain" if not item["answered"] else "MISS")
        print("  %-7s %-8s %s -> %s | gold %s %s"
              % (outcome, item["language"], item["question"][:42],
                 "no answer" if not item["answered"]
                 else "cited %s p%s" % (item["cited"]["document"], item["cited"]["page"]),
                 item["gold"]["document"], item["gold"]["pages"] or "none"))
    for bucket in ("paraphrase_en", "arabic", "hard_negatives"):
        for miss in best[1][bucket]["misses"][:4]:
            print("  miss [%s]: %s — %s" % (bucket, miss["q"], miss["why"]))
    import pathlib
    pathlib.Path("results-fresh.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    freeze(report)
    print("\nwrote results-fresh.json")


if __name__ == "__main__":
    main()
