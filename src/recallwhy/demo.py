"""Explain every real miss on the 339 development questions, plant one fault of each kind, and draw the page."""
from __future__ import annotations

import html
import json
from collections import Counter
from importlib import resources
from pathlib import Path

from .evaluate import LIVE, PLANTS, damage, found, load, misses, other_model, pairs
from .explain import FIXES, STEPS, Report, explain
from .index import Index, Settings

# The stops on the line, in the order a search passes them, and the verdicts that belong to each.
STOPS = [("Indexed", ("not indexed",)), ("Filter", ("filter",)), ("Passages", ("passages missing", "split")), ("Word score", ("words damaged", "word score")),
         ("Meaning score", ("vector stale", "meaning score")), ("Top 10", ("cut-off", "weak on both"))]
REPAIR = {"not indexed": "Put it in the index", "filter": "Correct its label", "passages missing": "Store all passages", "words damaged": "Store the right words",
          "vector stale": "Embed it again", "split": "Join the passages", "words alone": "Use the word score alone", "meaning alone": "Use the meaning score alone"}
SHOW = {"meaning score": 5, "word score": 3, "cut-off": 3, "split": 2, "weak on both": 4}


def case(claim: str, title: str, rep: Report, planted: bool) -> dict:
    stop = next(i for i, (_, v) in enumerate(STOPS) if rep.verdict in v)
    return {"q": claim, "title": title, "planted": planted, "stop": stop, "verdict": STEPS[rep.verdict], "fix": FIXES[rep.verdict],
            "ranks": [rep.now.words, rep.now.meaning, rep.now.final], "trials": [[" and ".join(REPAIR[s] for s in t.step.split(" + ")), t.rank, t.returned] for t in rep.trials],
            "shared": rep.shared, "absent": rep.absent}


def run(out: Path) -> str:
    docs, claims = load()
    index, wanted = Index(docs), pairs(claims, "dev")
    title = {d.id: d.meta["title"] for d in docs}
    results = misses(index, wanted)
    counts = Counter(m["report"].verdict for m in results)
    cases = []
    for verdict, n in SHOW.items():
        some = [m for m in results if m["report"].verdict == verdict][:n]
        cases += [case(m["claim"], title[m["doc"]], m["report"], False) for m in some]
    s, turn = Settings(where=LIVE), other_model(index)
    healthy = [p for p, ok in zip(wanted, found(index, wanted[:60], s)) if ok]
    for n, kind in enumerate(PLANTS):
        for claim, doc_id in healthy[n * 5:]:
            doc = index.docs[index.where[doc_id]]
            rep = explain(index.ask(claim, s), doc, damage(index, doc, claim, kind, turn))
            if rep.verdict == kind:
                cases.append(case(claim, title[doc_id], rep, True))
                break
    stored = json.loads(resources.files("recallwhy.bundled").joinpath("results.json").read_text())
    lost = len(wanted) - counts["returned"]
    order = sorted((v for v in counts if v != "returned"), key=lambda v: -counts[v])
    bars = "".join(f'<li><b>{counts[v]}</b><i style="--w:{counts[v] / lost:.3f}"></i><span>{html.escape(STEPS[v])}</span></li>' for v in order)
    plant = "".join(f'<tr><th scope=row>{html.escape(STEPS[k])}</th><td data-label="recallwhy">{r["right"] / r["lost"]:.0%}</td><td data-label="Reading the ranks">{r["from_ranks"] / r["lost"]:.0%}</td></tr>'
                    for k, r in stored["planted"].items())
    a = stored["advice"]
    fill = {"DATA": json.dumps({"stops": [n for n, _ in STOPS], "cases": cases}, ensure_ascii=False).replace("</", "<\\/"), "BARS": bars, "PLANT": plant, "PAIRS": len(wanted), "LOST": lost,
            "FOUND": counts["returned"], "DOCS": f"{len(docs):,}", "BEFORE": f"{a['before']:.0%}", "AFTER": f"{a['after']:.0%}", "TRAIN": stored["train_pairs"],
            "LOW": f"{a['range'][0] * 100:.0f}", "HIGH": f"{a['range'][1] * 100:.0f}", "TRAINMEANING": stored["train"]["meaning score"], "TRAINWORD": stored["train"]["word score"]}
    page = resources.files("recallwhy.bundled").joinpath("page.html").read_text(encoding="utf-8")
    for k, v in fill.items():
        page = page.replace("{{" + k + "}}", str(v))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    lines = [f"{len(docs):,} papers, {len(wanted)} question and paper pairs. {counts['returned']} papers were returned in the top 10, {lost} were lost:"]
    lines += [f"  {counts[v]:4}  {STEPS[v]}" for v in order]
    lines += [f"Stored result: following the advice from {stored['train_pairs']} other pairs moves these from {a['before']:.0%} to {a['after']:.0%} found.", f"Wrote {out}"]
    return "\n".join(lines)
