"""Development-only tuning. Every number printed here is development data.

Two dev sources, both already used for design decisions, so nothing here can be
quoted as a release result:

  * the dev halves of the older suite (Aswan High Dam / المتحف المصري)
  * the 24-item benchmark from December 15, which has been looked at twice and
    is therefore development data from now on

A fresh frozen set is authored and scored once afterwards; that score is the one
that gets reported.
"""

import json
import pathlib

from sanad.fresh_eval import ARABIC, HARD_NEGATIVES, PARAPHRASE_EN, build_corpus, split
from sanad.index import BM25, Corpus, Hybrid, Page, decide
from sanad.wiki import chunks

BENCH_SOURCES = {
    "rosetta": "data/wiki/en-Rosetta-Stone.txt",
    "khan": "data/wiki/ar-خان-الخليلي.txt",
}

# The December 15 items, kept here as dev material. Gold is recomputed from the
# corpus, so this file cannot drift from the text.
BENCH_EN = [
    ("When was the decree on the stone issued?", "rosetta", "196 BC"),
    ("What kind of stone is it?", "rosetta", "granodiorite"),
    ("Where has it been on display since 1802?", "rosetta", "British Museum"),
    ("In which year was it found?", "rosetta", "1799"),
    ("Who announced the transliteration in 1822?", "rosetta", "Champollion"),
    ("Which scripts appear on it?", "rosetta", "hieroglyphic"),
    ("What happened to it under the Capitulation of Alexandria?", "rosetta", "1801"),
    ("Which decree does the text belong to?", "rosetta", "Memphis"),
]
BENCH_AR = [
    ("من هو الكاتب الذي ألّف رواية باسم الحي؟", "khan", "نجيب محفوظ"),
    ("في أي سنة ميلادية أُنشئ الحي؟", "khan", "1382"),
    ("ما الذي يتميز به الحي إلى جانب الأسواق؟", "khan", "بازارات"),
    ("من أي عصر يعود الحي القديم؟", "khan", "المماليك"),
    ("في أي محافظة يقع الحي؟", "khan", "القاهرة"),
    ("ماذا يجذب الحي بالنسبة للزوار؟", "khan", "سياحي"),
    ("ما اسم الرواية التي حملت اسم الحي؟", "khan", "خان الخليلي"),
    ("ما نوع المحلات الموجودة في الحي؟", "khan", "مطاعم"),
]
BENCH_NEG = [
    ("How much is a ticket to the British Museum?", "ticket", "rosetta"),
    ("Does the museum offer insurance for the stone?", "insurance", "rosetta"),
    ("Which restaurant is inside the museum?", "restaurant", "rosetta"),
    ("Is there a hotel next to the stone?", "hotel", "rosetta"),
    ("كم يبعد خان الخليلي عن المطار؟", "المطار", "khan"),
    ("هل يوجد مترو قريب من خان الخليلي؟", "مترو", "khan"),
    ("ما هو سعر التأمين على البضائع في الخان؟", "التأمين", "khan"),
    ("هل توجد فنادق داخل خان الخليلي؟", "فنادق", "khan"),
]


def bench_corpus():
    pages = []
    for doc_id, path in BENCH_SOURCES.items():
        text = pathlib.Path(path).read_text()
        for number, chunk in enumerate(chunks(text), start=1):
            pages.append(Page(doc_id, number, chunk))
    return Corpus(pages)


def gold_pages(corpus, doc_id, needle):
    return sorted({page.page_no for page in corpus.pages
                   if page.doc_id == doc_id and needle.lower() in page.text.lower()})


def dev_items():
    """Both dev sources as one list of {question, kind, doc, gold}."""
    items = []
    fresh, raw = build_corpus()
    dev_en, _ = split(PARAPHRASE_EN)
    dev_ar, _ = split(ARABIC)
    dev_neg, _ = split(HARD_NEGATIVES)
    for question, doc_id, needle in dev_en:
        items.append({"corpus": "fresh", "question": question, "kind": "en", "doc": doc_id,
                      "gold": gold_pages(fresh, doc_id, needle)})
    for question, doc_id, needle in dev_ar:
        items.append({"corpus": "fresh", "question": question, "kind": "ar", "doc": doc_id,
                      "gold": gold_pages(fresh, doc_id, needle)})
    for question, _absent, doc_id in dev_neg:
        items.append({"corpus": "fresh", "question": question, "kind": "negative", "doc": doc_id,
                      "gold": []})

    bench = bench_corpus()
    for question, doc_id, needle in BENCH_EN:
        items.append({"corpus": "bench", "question": question, "kind": "en", "doc": doc_id,
                      "gold": gold_pages(bench, doc_id, needle)})
    for question, doc_id, needle in BENCH_AR:
        items.append({"corpus": "bench", "question": question, "kind": "ar", "doc": doc_id,
                      "gold": gold_pages(bench, doc_id, needle)})
    for question, _absent, doc_id in BENCH_NEG:
        items.append({"corpus": "bench", "question": question, "kind": "negative", "doc": doc_id,
                      "gold": []})
    return {"fresh": fresh, "bench": bench}, items


def precompute(retrievers, items):
    """Score every item once; the threshold and coverage grids are then free."""
    from sanad.index import coverage, rank

    out = []
    for item in items:
        retriever = retrievers[item["corpus"]]
        page, score = rank(retriever, item["question"], top_k=1)[0]
        measure = coverage(retriever, item["question"], page)
        words = {word.strip(".,؟?!").lower() for word in item["question"].split()}
        named_unknown = any(
            token[0].isupper() for token in item["question"].split()
            if token.strip(".,؟?!").lower() in measure["unknown_tokens"])
        out.append({"kind": item["kind"], "doc": item["doc"], "gold": item["gold"],
                    "score": float(score), "page_doc": page.doc_id, "page_no": page.page_no,
                    "coverage": measure["coverage"], "named_unknown": named_unknown})
    return out


def evaluate(rows, threshold, minimum_coverage):
    correct = 0
    tally = {"en": [0, 0], "ar": [0, 0], "negative": [0, 0]}
    for row in rows:
        answered = (row["score"] >= threshold and row["coverage"] >= minimum_coverage
                    and not row["named_unknown"])
        if row["kind"] == "negative":
            ok = not answered
        else:
            ok = bool(answered and row["page_doc"] == row["doc"] and row["page_no"] in row["gold"])
        correct += int(ok)
        tally[row["kind"]][0] += int(ok)
        tally[row["kind"]][1] += 1
    return correct, tally


def build(retriever_name, alpha=None):
    corpora, items = dev_items()
    def make(corpus):
        if retriever_name == "bm25":
            return BM25(corpus)
        if retriever_name == "bm25_window":
            return BM25(corpus, window=True)
        return Hybrid(corpus, alpha=alpha, window=True)
    return {key: make(corpus) for key, corpus in corpora.items()}, items


def main():
    grid = [("bm25", None), ("bm25_window", None),
            ("hybrid", 0.25), ("hybrid", 0.5), ("hybrid", 1.0), ("hybrid", 2.0)]
    coverage_grid = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    rows = []
    for name, alpha in grid:
        retrievers, items = build(name, alpha)
        scored = precompute(retrievers, items)
        top = max(row["score"] for row in scored) or 1.0
        for step in range(0, 21):
            threshold = round(top * step / 20.0, 3)
            for coverage in coverage_grid:
                correct, tally = evaluate(scored, threshold, coverage)
                # Balanced accuracy, so refusing everything cannot look good:
                # the three categories count equally, then answered questions.
                balanced = sum(tally[k][0] / tally[k][1] for k in tally) / 3
                rows.append({"method": name, "alpha": alpha, "threshold": threshold,
                             "minimum_coverage": coverage, "correct": correct,
                             "items": len(items), "rate": round(correct / len(items), 3),
                             "balanced": round(balanced, 3),
                             "answered_correct": tally["en"][0] + tally["ar"][0],
                             "tally": {k: "%d/%d" % (v[0], v[1]) for k, v in tally.items()}})
    rows.sort(key=lambda row: (-row["balanced"], -row["answered_correct"], row["threshold"],
                                row["minimum_coverage"]))
    best = rows[0]
    pathlib.Path("data/dev_choice.json").write_text(json.dumps(
        {"chosen": {k: best[k] for k in ("method", "alpha", "threshold", "minimum_coverage")},
         "dev_correct": best["correct"], "dev_items": best["items"], "dev_tally": best["tally"],
         "dev_balanced": best["balanced"],
         "note": "development data only: the older dev halves plus the twice-used Dec 15 benchmark"},
        ensure_ascii=False, indent=2))
    print("dev items: %d  (tuned, not a release score)\n" % len(items))
    print("%-12s %-5s %-8s %-5s %-8s %s" % ("method", "alpha", "thresh", "cov", "bal", "en/ar/neg"))
    for row in rows[:12]:
        print("%-12s %-5s %-8s %-5s %-8s %s/%s/%s" % (
            row["method"], row["alpha"], row["threshold"], row["minimum_coverage"],
            row["balanced"], row["tally"]["en"], row["tally"]["ar"],
            row["tally"]["negative"]))
    print("\nchose %s" % best["method"])


if __name__ == "__main__":
    main()
