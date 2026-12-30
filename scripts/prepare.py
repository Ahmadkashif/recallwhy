"""Pack the SciFact release in data/scifact into the two files the demo reads. No text is changed."""
import gzip
import json
from pathlib import Path

SRC, OUT = Path("data/scifact/data"), Path("src/recallwhy/bundled")
docs = [json.loads(x) for x in (SRC / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
rows = [{"id": str(d["doc_id"]), "title": d["title"], "text": " ".join(d["abstract"])} for d in docs]
questions = [{"set": s, "claim": q["claim"], "docs": sorted({str(i) for i in q["cited_doc_ids"]})}
             for s in ("train", "dev") for q in map(json.loads, (SRC / f"claims_{s}.jsonl").read_text(encoding="utf-8").splitlines())]
for name, data in (("corpus", rows), ("claims", questions)):
    body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in data).encode()
    (OUT / f"{name}.jsonl.gz").write_bytes(gzip.compress(body, 9, mtime=0))
    print(name, len(data), (OUT / f"{name}.jsonl.gz").stat().st_size)
