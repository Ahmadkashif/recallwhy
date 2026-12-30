"""Small tests use made-up notes. Tests with the `papers` fixture use the bundled SciFact data."""
import json
from dataclasses import replace

import numpy as np
import pytest

from recallwhy import cli, demo, evaluate
from recallwhy.explain import explain
from recallwhy.index import Doc, Index, Settings, only, split

TOPICS = ["solar panel roof power", "bread oven flour yeast", "river fish net boat", "violin string bow concert", "goat cheese milk farm", "train track signal station"]
DOCS = [Doc(f"{t}-{i}", f"{TOPICS[t]} note{t}x{i} " + " ".join(TOPICS[t].split()[(i + j) % 4] for j in range(6 + i)), {"team": "a"}) for t in range(6) for i in range(4)]
QUERY = "bread flour note1x2"


@pytest.fixture(scope="module")
def small():
    return Index(DOCS, 60, 10, 12)


@pytest.fixture(scope="module")
def papers():
    docs, claims = evaluate.load()
    return Index(docs), claims


def ask(index, k=1, **where):
    return index.ask(QUERY, Settings(k=k, where=where))


def doc(name="1-2"):
    return next(d for d in DOCS if d.id == name)


def test_passages_cover_every_word_and_overlap():
    w = [str(i) for i in range(25)]
    got = split(" ".join(w), 10, 3)
    assert set(" ".join(got).split()) == set(w)
    assert got[0].split()[-3:] == got[1].split()[:3]
    assert split("", 10, 3) == [""]


def test_a_returned_document_needs_no_repair(small):
    rep = explain(ask(small, team="a"), doc(), small.stored("1-2"))
    assert rep.verdict == "returned" and rep.trials == [] and rep.also == []


def test_missing_entry(small):
    rep = explain(ask(small), doc(), None)
    assert rep.verdict == "not indexed" and rep.now.final is None and rep.trials[0].returned


def test_document_that_the_index_never_saw():
    index = Index([d for d in DOCS if d.id != "1-2"], 60, 10, 12)
    assert explain(index.ask("bread flour yeast oven", Settings(k=4)), doc(), index.stored("1-2")).verdict == "not indexed"


def test_filter(small):
    rep = explain(ask(small, team="b"), doc(), small.stored("1-2"))
    assert rep.verdict == "filter" and rep.now.final is None


def test_two_faults_that_only_work_when_repaired_together(small):
    q, good = ask(small, team="a"), small.stored("1-2")
    glued = small.make_entry(doc(), ["".join(good.passages[0].split())])
    rep = explain(q, doc(), replace(glued, meta={"team": "b"}))
    assert rep.verdict == "filter"
    assert {"words damaged", "vector stale"} <= set(rep.also)
    assert not rep.trials[0].returned and rep.trials[-1].returned and "+" in rep.trials[-1].step


def test_harmless_fault_on_a_returned_document_is_still_listed(small):
    good = small.stored("1-2")
    rep = explain(ask(small, k=10), doc(), replace(good, vectors=-good.vectors))
    assert rep.verdict == "returned" and rep.also == ["vector stale"]


def test_answer_split_between_two_passages():
    filler = lambda n: " ".join(f"pad{n}{i}" for i in range(9))
    target = Doc("t", f"{filler('a')} copper kettle {filler('b')}")
    rivals = [Doc(f"r{i}", f"copper pipe{i} {filler(f'c{i}')}") for i in range(3)] + [Doc(f"s{i}", f"kettle lid{i} {filler(f'd{i}')}") for i in range(3)]
    index = Index([*rivals, target], 10, 0, 6)
    assert index.stored("t").passages[0].endswith("copper") and index.stored("t").passages[1].startswith("kettle")
    q = index.ask("copper kettle", Settings(k=1))
    rep = explain(q, target, index.stored("t"))
    assert rep.now.final != 1 and rep.verdict == "split"


def test_swapped_rank_is_the_same_as_the_shown_results(papers):
    index, claims = papers
    for claim, doc_id in evaluate.pairs(claims, "dev")[:60]:
        for s in (Settings(), only(Settings(), "words"), only(Settings(), "meaning")):
            q = index.ask(claim, s)
            r = q.ranks(doc_id, index.stored(doc_id)).final
            shown = q.results()
            assert (doc_id in shown) == bool(r and r <= s.k)
            if doc_id in shown:
                assert shown.index(doc_id) + 1 == r


def test_stored_vectors_match_vectors_made_again(papers):
    index, _ = papers
    for d in index.docs[::400]:
        assert np.allclose(index.stored(d.id).vectors, index.make_entry(d).vectors, atol=1e-3)


def test_score_verdicts_hold_when_that_score_is_really_used_alone(papers):
    index, claims = papers
    seen = 0
    for m in evaluate.misses(index, evaluate.pairs(claims, "dev")[:150]):
        name = {"meaning score": "words", "word score": "meaning"}.get(m["report"].verdict)
        if name:
            seen += 1
            assert m["doc"] in index.ask(m["claim"], only(Settings(), name)).results()
    assert seen >= 5


def test_planted_faults_are_named_more_often_than_by_reading_ranks(papers):
    index, claims = papers
    got = evaluate.planted(index, evaluate.pairs(claims, "dev"), each=15)
    assert all(r["lost"] == 15 and r["named"] == 15 for r in got.values())
    assert sum(r["right"] for r in got.values()) > sum(r["from_ranks"] for r in got.values())


def test_command_line_compares_source_with_what_was_indexed(tmp_path, capsys):
    row = lambda d: json.dumps({"id": d.id, "text": d.text, "meta": d.meta})
    a, b = tmp_path / "docs.jsonl", tmp_path / "indexed.jsonl"
    a.write_text("\n".join(map(row, DOCS)))
    b.write_text("\n".join(row(d) for d in DOCS if d.id != "1-2"))
    assert cli.main(["explain", QUERY, "--doc", "1-2", "--docs", str(a), "--indexed", str(b), "--k", "2"]) == 0
    assert "NO ENTRY" in capsys.readouterr().out
    assert cli.main(["explain", QUERY, "--doc", "1-2", "--docs", str(a), "--where", "team=b"]) == 0
    assert "THE FILTER REMOVED IT" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--doc", "nope"], ["--doc", "1-2", "--size", "5", "--overlap", "5"]])
def test_bad_input_is_an_error_message(tmp_path, capsys, extra):
    f = tmp_path / "docs.jsonl"
    f.write_text("\n".join(json.dumps({"id": d.id, "text": d.text}) for d in DOCS))
    assert cli.main(["explain", QUERY, "--docs", str(f), *extra]) == 2
    assert capsys.readouterr().err.startswith("recallwhy: ")


def test_demo_page_is_whole_and_offline(tmp_path):
    out = tmp_path / "index.html"
    text = demo.run(out)
    page = out.read_text()
    assert "{{" not in page and "http://" not in page and "https://" not in page
    assert "339 question" in text and page.count('"planted": true') == 5
