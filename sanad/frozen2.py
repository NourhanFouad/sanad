"""Frozen release set #2: authored after the tuning, scored once.

Two articles this project has never used (English: Abu Simbel, Arabic:
مسجد محمد علي, both CC BY-SA 4.0, cached under data/wiki). The settings come from
data/dev_choice.json, which was chosen on the older development material only.

The item list is frozen with a SHA-256 before any retriever sees it, and the
score in results-frozen2.json is a single run.
"""

import hashlib
import json
import pathlib

from sanad.index import BM25, Corpus, Hybrid, Page
from sanad.wiki import chunks

SOURCES = {
    "abusimbel": {"lang": "en", "title": "Abu Simbel",
                  "path": "data/wiki/en-Abu-Simbel.txt",
                  "url": "https://en.wikipedia.org/wiki/Abu_Simbel"},
    "mosque": {"lang": "ar", "title": "مسجد محمد علي",
               "path": "data/wiki/ar-مسجد-محمد-علي.txt",
               "url": "https://ar.wikipedia.org/wiki/مسجد_محمد_علي"},
}

# question, document, answer string that must appear on the gold page
EN = [
    ("In which century BC were the temples carved out of the mountainside?", "abusimbel", "13th century BC"),
    ("Which pharaoh's reign saw the temples built?", "abusimbel", "Ramesses II"),
    ("What is the name of his chief wife, honoured in the smaller temple?", "abusimbel", "Nefertari"),
    ("In which year was the whole complex moved to higher ground?", "abusimbel", "1968"),
    ("Which lake would have submerged the temples?", "abusimbel", "Lake Nasser"),
    ("Which battle do the sculptures inside the Great Temple commemorate?", "abusimbel", "Kadesh"),
    ("Who came across the small temple in March 1813?", "abusimbel", "Burckhardt"),
    ("When did the party finally get inside the Great Temple?", "abusimbel", "1 August 1817"),
]

AR = [
    ("في أي سنة بدأ بناء المسجد؟", "mosque", "1830"),
    ("على غرار أي مسجد بُني تصميمه؟", "mosque", "السلطان أحمد"),
    ("من الخليفة الذي أمر بأضخم عملية ترميم؟", "mosque", "فؤاد الأول"),
    ("داخل أي قلعة يقع المسجد؟", "mosque", "صلاح الدين"),
    ("من هو المهندس التركي الذي وضع تصميم المسجد؟", "mosque", "يوسف بشناق"),
    ("بأي طراز معماري بُني المسجد؟", "mosque", "العثماني"),
    ("بأي مادة كُسيت جدران المسجد؟", "mosque", "الرخام"),
    ("في أي سنة توفي محمد علي باشا؟", "mosque", "1848"),
]

# hard negatives: the answer string is genuinely absent from the documents.
# Every one is checked by negatives_absent() before the set is frozen.
NEGATIVES = [
    ("How much is an entrance ticket to the temples?", "ticket", "abusimbel"),
    ("Is there a gift shop at the site?", "gift shop", "abusimbel"),
    ("Which airline flies to the site?", "airline", "abusimbel"),
    ("How many staff work at the site?", "staff", "abusimbel"),
    ("كم سعر تذكرة الدخول إلى المسجد؟", "تذكرة", "mosque"),
    ("هل يوجد مصعد داخل المسجد؟", "مصعد", "mosque"),
    ("ما هو رقم هاتف إدارة المسجد؟", "هاتف", "mosque"),
    ("هل يُسمح بالتصوير داخل المسجد؟", "التصوير", "mosque"),
]


def items():
    rows = ([{"question": q, "document": d, "needle": n, "category": "en"} for q, d, n in EN]
            + [{"question": q, "document": d, "needle": n, "category": "ar"} for q, d, n in AR]
            + [{"question": q, "absent": a, "document": d, "category": "negative"}
               for q, a, d in NEGATIVES])
    return rows


def texts():
    return {doc_id: pathlib.Path(source["path"]).read_text() for doc_id, source in SOURCES.items()}


def problems():
    """Guards, run before freezing: gold strings must exist, negatives must not."""
    body = {doc_id: text.lower() for doc_id, text in texts().items()}
    missing = [(q, n) for q, d, n in EN + AR if n.lower() not in body[d]]
    answerable = [(q, a) for q, a, d in NEGATIVES if a.lower() in body[d]]
    return missing, answerable


def load_pages():
    pages = []
    for doc_id, source in SOURCES.items():
        for number, chunk in enumerate(chunks(pathlib.Path(source["path"]).read_text()), start=1):
            pages.append(Page(doc_id, number, chunk))
    return Corpus(pages)


def freeze(path="data/frozen_bench2.json", settings_path="data/dev_choice.json"):
    settings = json.loads(pathlib.Path(settings_path).read_text())["chosen"]
    rows = items()
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True)
    frozen = {"settings": settings,
              "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
              "sources": {k: {"url": v["url"], "title": v["title"], "lang": v["lang"]}
                          for k, v in SOURCES.items()},
              "items": rows}
    pathlib.Path(path).write_text(json.dumps(frozen, ensure_ascii=False, indent=2))
    return frozen


def build_retriever(corpus, settings):
    method = settings["method"]
    if method == "bm25":
        return BM25(corpus)
    if method == "bm25_window":
        return BM25(corpus, window=True)
    return Hybrid(corpus, alpha=settings.get("alpha") or 1.0, window=True)


def run(path="data/frozen_bench2.json"):
    from sanad.index import decide

    frozen = json.loads(pathlib.Path(path).read_text())
    settings = frozen["settings"]
    corpus = load_pages()
    retriever = build_retriever(corpus, settings)
    outcomes = []
    for item in frozen["items"]:
        verdict = decide(retriever, item["question"], settings["threshold"],
                         settings["minimum_coverage"])
        if item["category"] == "negative":
            gold = []
            correct = not verdict["answered"]
        else:
            gold = sorted({page.page_no for page in corpus.pages
                           if page.doc_id == item["document"]
                           and item["needle"].lower() in page.text.lower()})
            correct = bool(verdict["answered"] and verdict["page"].doc_id == item["document"]
                           and verdict["page"].page_no in gold)
        outcomes.append({"question": item["question"], "category": item["category"],
                         "answered": verdict["answered"], "correct": correct,
                         "score": round(verdict["score"], 3), "coverage": verdict["coverage"],
                         "cited": "%s p%d" % (verdict["page"].doc_id, verdict["page"].page_no),
                         "gold": gold})
    summary = {}
    for category in ("en", "ar", "negative"):
        rows = [row for row in outcomes if row["category"] == category]
        summary[category] = {"items": len(rows), "correct": sum(r["correct"] for r in rows),
                             "rate": round(sum(r["correct"] for r in rows) / len(rows), 3)}
    summary["overall"] = {"items": len(outcomes), "correct": sum(r["correct"] for r in outcomes),
                          "rate": round(sum(r["correct"] for r in outcomes) / len(outcomes), 3)}
    answered = [r for r in outcomes if r["category"] != "negative" and r["answered"]]
    summary["answered_share"] = round(len(answered) / 16, 3)
    return {"sha256": frozen["sha256"], "settings": settings, "pages": len(corpus),
            "documents": {k: {"url": v["url"], "title": v["title"]} for k, v in SOURCES.items()},
            "summary": summary, "outcomes": outcomes}


def main():
    missing, answerable = problems()
    print("guard · gold strings missing: %d · negatives the text can answer: %d"
          % (len(missing), len(answerable)))
    for question, needle in missing:
        print("  missing gold: %s -> %r" % (question, needle))
    for question, needle in answerable:
        print("  answerable negative: %s -> %r" % (question, needle))
    if missing or answerable:
        raise SystemExit("fix the item list before freezing")
    frozen = freeze()
    print("frozen · sha256 %s… · %d items · settings %s"
          % (frozen["sha256"][:12], len(frozen["items"]), frozen["settings"]))
    result = run()
    print("%d pages indexed\n" % result["pages"])
    for category in ("en", "ar", "negative", "overall"):
        entry = result["summary"][category]
        print("%-9s %2d/%2d  %.2f" % (category, entry["correct"], entry["items"], entry["rate"]))
    print("answered share of the 16 answerable items: %.2f" % result["summary"]["answered_share"])
    print()
    for row in result["outcomes"]:
        mark = "ok" if row["correct"] else ("abstain" if not row["answered"] else "wrong")
        print("  %-7s %-8s %s -> %s" % (mark, row["category"], row["question"][:46], row["cited"]))
    pathlib.Path("results-frozen2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nwrote results-frozen2.json")


if __name__ == "__main__":
    main()
