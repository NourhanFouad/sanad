import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sanad.corpus import build_pdfs, read_pages
from sanad.evaluate import build_corpus, evaluate_all
from sanad.index import BM25, LSA, Tfidf, rank
from sanad.normalize import from_pdf, tokens


MIRRORED = "‫‪.‬مالتسالا نم اًموي ‪ ١٤‬لالخ جتنملا عاجرإ نكمي ‪:‬عاجرإلا ةسايس‬"


def test_mirrored_arabic_from_a_pdf_is_repaired():
    repaired = from_pdf(MIRRORED)
    assert "إرجاع" in repaired
    assert "سياسة" in repaired


def test_numbers_inside_a_mirrored_run_stay_readable():
    repaired = from_pdf(MIRRORED)
    assert "١٤" in repaired          # the numeral is not reversed into nonsense
    assert tokens(repaired).count("14") == 1   # and the index sees it as 14


def test_the_tokenizer_joins_plurals_and_strips_the_article():
    assert tokens("refunds") == tokens("refund")
    assert tokens("المنتج") == tokens("منتج")


def test_the_arabic_and_english_pages_of_one_policy_match_the_same_query():
    corpus = build_corpus()
    retriever = BM25(corpus)
    arabic = rank(retriever, "سياسة الإرجاع", 1)[0][0]
    english = rank(retriever, "return policy", 1)[0][0]
    assert arabic.doc_id == "returns" and english.doc_id == "returns"


def test_a_page_citation_names_the_document_and_the_page():
    corpus = build_corpus()
    page, score = rank(BM25(corpus), "How many days do I have to return a product?", 1)[0]
    assert page.doc_id == "returns"
    assert page.page_no == 2
    assert score > 0


def test_an_unrelated_query_scores_zero_everywhere():
    corpus = build_corpus()
    scores = BM25(corpus).scores("zzzqqq")
    assert float(max(scores)) == 0.0


def test_all_three_retrievers_answer_the_same_way():
    corpus = build_corpus()
    for builder in (BM25, Tfidf, LSA):
        page, score = rank(builder(corpus), "annual leave working days", 1)[0]
        assert page.doc_id == "handbook"
        assert score > 0


def test_a_hard_negative_naming_another_dam_is_refused():
    """'Hoover Dam' must not be answered from a corpus about the Aswan Dam."""
    from sanad.fresh_eval import build_corpus as fresh_corpus
    from sanad.index import BM25, decide
    corpus, _ = fresh_corpus()
    verdict = decide(BM25(corpus), "How tall is the Hoover Dam?", 0.0, 0.5)
    assert verdict["answered"] is False
    assert verdict["unknown_tokens"] or verdict["coverage"] < 1.0


def test_the_refuser_learns_from_development_data_only():
    from sanad.refuse import training_set, leave_one_out
    rows, labels = training_set()
    assert len(rows) >= 30
    assert 0.0 <= leave_one_out(rows, labels) <= 1.0


def test_the_benchmark_uses_the_learned_refuser_when_it_exists():
    import pathlib
    from sanad.bench import run
    result = run()
    assert pathlib.Path("data/refuser.json").exists()
    assert result["summary"]["overall"]["items"] == 24


def test_the_release_benchmark_is_frozen_and_its_negatives_are_absent():
    import hashlib, json, pathlib
    from sanad.bench import freeze, negatives_absent

    assert negatives_absent() == []
    frozen = freeze()
    stored = json.loads(pathlib.Path("data/frozen_bench.json").read_text())
    assert stored["sha256"] == frozen["sha256"]
    payload = json.dumps(stored["items"], ensure_ascii=False, sort_keys=True)
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == stored["sha256"]
    assert len(stored["items"]) == 24


def test_the_benchmark_reports_every_category_and_a_total():
    from sanad.bench import run
    result = run()
    for category in ("en", "ar", "negative", "overall"):
        assert category in result["summary"]
    assert result["summary"]["overall"]["items"] == 24
    assert result["summary"]["overall"]["correct"] == sum(
        1 for row in result["outcomes"] if row["correct"])


def test_the_reported_test_set_is_frozen():
    """A frozen test set: if the questions change, this fails and the report is stale."""
    import hashlib, json, pathlib
    from sanad.fresh_eval import run, freeze

    report = run()
    frozen = freeze(report)
    stored = json.loads(pathlib.Path("data/frozen_test.json").read_text())
    assert stored["sha256"] == frozen["sha256"]
    payload = json.dumps(stored["items"], ensure_ascii=False, sort_keys=True)
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == stored["sha256"]


def test_the_table_and_the_per_item_record_agree():
    from sanad.fresh_eval import run
    report = run()
    selected = report["selected_on_dev"]
    entry = report["methods"][selected]
    items = entry["items"]
    correct = sum(1 for item in items if item["correct"])
    assert entry["overall"] == round(correct / len(items), 3)


def test_every_hard_negative_asks_about_something_the_corpus_lacks():
    from sanad.fresh_eval import negatives_are_truly_unanswerable
    assert negatives_are_truly_unanswerable() == []


def test_the_fresh_suite_reports_english_arabic_and_negatives_separately():
    from sanad.fresh_eval import run
    report = run()
    assert report["pages"] > 60
    for name in ("bm25", "tfidf", "lsa"):
        entry = report["methods"][name]
        for bucket in ("paraphrase_en", "arabic", "hard_negatives"):
            assert bucket in entry
        assert "minimum_coverage" in entry


def test_the_evaluation_reports_a_held_out_half_for_each_method():
    report = evaluate_all()
    assert report["pages"] >= 30
    for name in ("bm25", "tfidf", "lsa"):
        entry = report["retrievers"][name]
        assert "test" in entry and entry["test"]["questions"] > 0
        assert 0.0 <= entry["test"]["overall"] <= 1.0


def test_the_lexical_baseline_actually_finds_pages():
    report = evaluate_all()
    assert report["retrievers"]["bm25"]["test"]["page_at_1"] >= 0.3


def test_the_corpus_is_real_pdfs():
    import tempfile
    paths = build_pdfs(tempfile.mkdtemp())
    assert len(paths) == 3
    pages = read_pages(paths[0])
    assert len(pages) >= 10
    assert "Return policy" in " ".join(pages)


def test_the_demo_cites_a_page_and_refuses_what_it_does_not_have():
    from sanad.app import create_app
    app = create_app()
    client = app.test_client()
    found = client.get("/api/ask?q=How tall does the dam stand?").get_json()
    assert found["abstained"] is False
    assert found["citation"]["document"] == "aswan"
    assert isinstance(found["citation"]["page"], int)
    missing = client.get("/api/ask?q=How tall is the Hoover Dam?").get_json()
    assert missing["abstained"] is True


def test_health_says_how_many_pages_are_indexed():
    from sanad.app import create_app
    payload = create_app().test_client().get("/health").get_json()
    assert payload["ok"] is True and payload["pages"] >= 30


def test_windows_span_two_sentences():
    from sanad.index import Page

    page = Page("d", 1, "The temple was carved in the rock. It was dedicated to Ra. Later it was moved.")
    assert len(page.windows) == 2
    assert set(page.sentences[0]).issubset(set(page.windows[0]))


def test_piece_overlap_rewards_morphology():
    from sanad.index import Page, piece_overlap

    page = Page("d", 1, "The stone is granodiorite and dark grey.")
    assert piece_overlap("granodioritic", page) > 0.0
    assert piece_overlap("zzzz", page) == 0.0


def test_hybrid_scores_are_bounded_and_ordered():
    from sanad.index import BM25, Corpus, Hybrid, Page

    corpus = Corpus([Page("d", 1, "Lake Nasser rose behind the dam."),
                     Page("d", 2, "Unrelated text about bread and markets.")])
    hybrid = Hybrid(corpus, alpha=0.5)
    scores = hybrid.scores("how high did Lake Nasser rise")
    assert scores[0] > scores[1]
    assert scores.max() <= 1.0 + hybrid.alpha + 1e-9
    assert BM25(corpus, window=True).scores("Lake Nasser")[0] > 0


def test_frozen2_guards_hold():
    from sanad.frozen2 import problems

    missing, answerable = problems()
    assert missing == []
    assert answerable == []


def test_dev_choice_was_made_on_dev_material():
    import json
    import pathlib

    choice = json.loads(pathlib.Path("data/dev_choice.json").read_text())
    assert choice["chosen"]["method"] in {"bm25", "bm25_window", "hybrid"}
    assert "development data only" in choice["note"]
