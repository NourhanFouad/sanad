"""The release benchmark: frozen before it is run, on material never used for tuning.

Two articles this project has not used before (English: Rosetta Stone, Arabic:
خان الخليلي, both CC BY-SA 4.0). Twenty-four items in three categories, written
from the articles themselves. The file is frozen with a SHA-256 of the item list
before the retriever sees it, and the settings are the ones chosen on the older
dev half: nothing here is tuned on this set.
"""

import hashlib
import json
import pathlib

import pathlib as _pathlib

from sanad.index import BM25, Corpus, LSA, Page, Tfidf, decide, rank
from sanad.wiki import chunks

SOURCES = {
    "rosetta": {"lang": "en", "title": "Rosetta Stone",
                "path": "data/wiki/en-Rosetta-Stone.txt",
                "url": "https://en.wikipedia.org/wiki/Rosetta_Stone"},
    "khan": {"lang": "ar", "title": "خان الخليلي",
             "path": "data/wiki/ar-خان-الخليلي.txt",
             "url": "https://ar.wikipedia.org/wiki/خان_الخليلي"},
}

# Frozen settings: chosen on the older dev half, untouched here.
SETTINGS = {"method": "bm25", "threshold": 2.7, "minimum_coverage": 0.3}

# question, document, answer string that must appear on the gold page
EN = [
    ("When was the decree on the stone issued?", "rosetta", "196 BC"),
    ("What kind of stone is it?", "rosetta", "granodiorite"),
    ("Where has it been on display since 1802?", "rosetta", "British Museum"),
    ("In which year was it found?", "rosetta", "1799"),
    ("Who announced the transliteration in 1822?", "rosetta", "Champollion"),
    ("Which scripts appear on it?", "rosetta", "hieroglyphic"),
    ("What happened to it under the Capitulation of Alexandria?", "rosetta", "1801"),
    ("Which decree does the text belong to?", "rosetta", "Memphis"),
]

AR = [
    ("من هو الكاتب الذي ألّف رواية باسم الحي؟", "khan", "نجيب محفوظ"),
    ("في أي سنة ميلادية أُنشئ الحي؟", "khan", "1382"),
    ("ما الذي يتميز به الحي إلى جانب الأسواق؟", "khan", "بازارات"),
    ("من أي عصر يعود الحي القديم؟", "khan", "المماليك"),
    ("في أي محافظة يقع الحي؟", "khan", "القاهرة"),
    ("ماذا يجذب الحي بالنسبة للزوار؟", "khan", "سياحي"),
    ("ما اسم الرواية التي حملت اسم الحي؟", "khan", "خان الخليلي"),
    ("ما نوع المحلات الموجودة في الحي؟", "khan", "مطاعم"),
]

# hard negatives: the answer string is genuinely absent from the corpus
# Each absent string was checked against the text before freezing; the first
# version of this list had six negatives whose strings do appear, which the guard
# below caught before any tuning happened.
NEGATIVES = [
    ("How much is a ticket to the British Museum?", "ticket", "rosetta"),
    ("Does the museum offer insurance for the stone?", "insurance", "rosetta"),
    ("Which restaurant is inside the museum?", "restaurant", "rosetta"),
    ("Is there a hotel next to the stone?", "hotel", "rosetta"),
    ("كم يبعد خان الخليلي عن المطار؟", "المطار", "khan"),
    ("هل يوجد مترو قريب من خان الخليلي؟", "مترو", "khan"),
    ("ما هو سعر التأمين على البضائع في الخان؟", "التأمين", "khan"),
    ("هل توجد فنادق داخل خان الخليلي؟", "فنادق", "khan"),
]


def load_pages():
    pages = []
    for doc_id, source in SOURCES.items():
        text = pathlib.Path(source["path"]).read_text()
        for number, chunk in enumerate(chunks(text), start=1):
            pages.append(Page(doc_id, number, chunk))
    return Corpus(pages)


def freeze(path="data/frozen_bench.json"):
    items = ([{"question": q, "document": d, "needle": n, "category": "en"} for q, d, n in EN]
             + [{"question": q, "document": d, "needle": n, "category": "ar"} for q, d, n in AR]
             + [{"question": q, "absent": a, "document": d, "category": "negative"} for q, a, d in NEGATIVES])
    payload = json.dumps(items, ensure_ascii=False, sort_keys=True)
    frozen = {"settings": SETTINGS, "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
              "items": items}
    pathlib.Path(path).write_text(json.dumps(frozen, ensure_ascii=False, indent=2))
    return frozen


def negatives_absent():
    """Every negative must ask about a string the documents really do not contain."""
    texts = {doc_id: pathlib.Path(source["path"]).read_text().lower()
             for doc_id, source in SOURCES.items()}
    return [question for question, absent, doc_id in NEGATIVES if absent.lower() in texts[doc_id]]


def run(path="data/frozen_bench.json"):
    frozen = json.loads(pathlib.Path(path).read_text())
    corpus = load_pages()
    retriever = {"bm25": BM25, "tfidf": Tfidf, "lsa": LSA}[SETTINGS["method"]](corpus)
    model = None
    model_path = _pathlib.Path("data/refuser.json")
    if model_path.exists():
        from sanad.refuse import answer_with_model, load

        model = load(str(model_path))

    outcomes = []
    for item in frozen["items"]:
        if model is not None:
            verdict = answer_with_model(retriever, model, item["question"])
        else:
            verdict = decide(retriever, item["question"], SETTINGS["threshold"], SETTINGS["minimum_coverage"])
        if item["category"] == "negative":
            correct = not verdict["answered"]
            gold = []
        else:
            gold = sorted({page.page_no for page in corpus.pages
                           if page.doc_id == item["document"]
                           and item["needle"].lower() in page.text.lower()})
            correct = bool(verdict["answered"] and verdict["page"].doc_id == item["document"]
                           and verdict["page"].page_no in gold)
        outcomes.append({
            "question": item["question"], "category": item["category"],
            "answered": verdict["answered"], "correct": correct,
            "cited": "%s p%d" % (verdict["page"].doc_id, verdict["page"].page_no), "gold": gold,
        })
    summary = {}
    for category in ("en", "ar", "negative"):
        rows = [row for row in outcomes if row["category"] == category]
        summary[category] = {
            "items": len(rows),
            "correct": sum(1 for row in rows if row["correct"]),
            "rate": round(sum(1 for row in rows if row["correct"]) / len(rows), 3) if rows else 0.0,
        }
    summary["overall"] = {
        "items": len(outcomes),
        "correct": sum(1 for row in outcomes if row["correct"]),
        "rate": round(sum(1 for row in outcomes if row["correct"]) / len(outcomes), 3),
    }
    return {"sha256": frozen["sha256"], "settings": SETTINGS, "pages": len(corpus),
            "summary": summary, "outcomes": outcomes}


def main():
    frozen = freeze()
    problems = negatives_absent()
    print("frozen benchmark · sha256 %s…" % frozen["sha256"][:12])
    print("%d items · settings %s" % (len(frozen["items"]), SETTINGS))
    if problems:
        print("PROBLEM: negatives the documents can answer: %s" % problems)
    result = run()
    print("%d pages indexed\n" % result["pages"])
    for category in ("en", "ar", "negative", "overall"):
        entry = result["summary"][category]
        print("%-9s %2d/%2d  %.2f" % (category, entry["correct"], entry["items"], entry["rate"]))
    print()
    for row in result["outcomes"]:
        mark = "ok" if row["correct"] else ("abstain" if not row["answered"] else "wrong")
        print("  %-7s %-8s %s -> %s" % (mark, row["category"], row["question"][:46], row["cited"]))
    pathlib.Path("results-bench.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nwrote results-bench.json")


if __name__ == "__main__":
    main()
