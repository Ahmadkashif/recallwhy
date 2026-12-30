from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import demo, evaluate
from .explain import FIXES, STEPS, Report, explain
from .index import Doc, Index, Settings


def read(path: Path) -> list[Doc]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            d = json.loads(line)
            if "id" not in d or "text" not in d:
                raise ValueError(f"{path} line {n} needs an id and a text")
            out.append(Doc(str(d["id"]), " ".join(filter(None, [d.get("title"), d["text"]])), d.get("meta", {})))
    if len(out) < 2:
        raise ValueError(f"{path} holds fewer than two documents")
    return out


def place(n: int | None) -> str:
    return f"place {n:,}" if n else "nowhere"


def as_text(rep: Report, k: int) -> str:
    out = [f"{STEPS[rep.verdict].upper()}", f"Fix: {FIXES[rep.verdict]}",
           f"Now: word score {place(rep.now.words)}, meaning score {place(rep.now.meaning)}, final {place(rep.now.final)} (top {k} are shown)"]
    if rep.also:
        out.append("Also wrong: " + "; ".join(STEPS[a].lower() for a in rep.also))
    for t in rep.trials:
        out.append(f"  repair {t.step}: {place(t.rank)}{', returned' if t.returned else ''}")
    out.append("Query words in the document: " + (", ".join(rep.shared) or "none"))
    out.append("Query words not in it: " + (", ".join(rep.absent) or "none"))
    if rep.passage:
        out.append(f"Closest stored passage: {rep.passage[:160]}")
    return "\n".join(out)


def cmd_explain(a) -> int:
    if a.docs:
        source = read(a.docs)
        indexed = read(a.indexed) if a.indexed else source
    else:
        source = indexed = evaluate.load()[0]
    doc = next((d for d in source if d.id == a.doc), None)
    if doc is None:
        raise ValueError(f"document {a.doc} is not in the source file")
    where = dict(w.split("=", 1) for w in a.where)
    index = Index(indexed, a.size, a.overlap)
    q = index.ask(a.query, Settings(k=a.k, where=where))
    if not q.words:
        raise ValueError("the query has no words to search for")
    print(as_text(explain(q, doc, index.stored(doc.id)), a.k))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="recallwhy", description="Explain why a search did not return a document you expected.")
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("explain", help="find the step where one document was lost")
    s.add_argument("query")
    s.add_argument("--doc", required=True, help="id of the document you expected")
    s.add_argument("--docs", type=Path, help="JSON lines with id, text and optional title and meta (default: the bundled SciFact papers)")
    s.add_argument("--indexed", type=Path, help="what was really given to the index, if it differs from --docs")
    s.add_argument("--where", action="append", default=[], metavar="FIELD=VALUE", help="filter used by the search")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--size", type=int, default=120, help="words in a passage")
    s.add_argument("--overlap", type=int, default=20)
    s.set_defaults(run=cmd_explain)
    s = sub.add_parser("evaluate", help="real misses, planted faults and the advice check, as JSON (about a minute)")
    s.set_defaults(run=lambda a: print(json.dumps(evaluate.evaluate(), indent=1)) or 0)
    s = sub.add_parser("demo", help="explain the real misses on 339 questions and write demo/index.html (offline)")
    s.add_argument("--out", type=Path, default=Path("demo/index.html"))
    s.set_defaults(run=lambda a: print(demo.run(a.out)) or 0)
    a = p.parse_args(argv)
    try:
        if getattr(a, "size", 2) <= getattr(a, "overlap", 0):
            raise ValueError("--size must be larger than --overlap")
        return a.run(a)
    except (OSError, ValueError) as e:
        print(f"recallwhy: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
