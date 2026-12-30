# Data

## SciFact (claims and paper abstracts)

- **By:** David Wadden and others, Allen Institute for AI, "Fact or Fiction: Verifying Scientific Claims" (EMNLP 2020).
- **Project:** https://github.com/allenai/scifact
- **File:** https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz (3,115,079 bytes)
- **Fetched:** 2026-12-30, one download with `curl` from the link in the project's README, with a generic client name.
- **Licence page read:** https://raw.githubusercontent.com/allenai/scifact/master/LICENSE.md, which says:
  - "All claims and evidence annotations -- in the files `claims_*.jsonl` -- are released under CC BY 4.0."
  - "The abstracts in the corpus -- in the file `corpus.jsonl` -- are part of the Semantic Scholar S2ORC dataset and are licensed under ODC-By 1.0."
- **Licence texts:** https://creativecommons.org/licenses/by/4.0/ and https://opendatacommons.org/licenses/by/1-0/
- **In this repo:** yes, `src/recallwhy/bundled/corpus.jsonl.gz` and `claims.jsonl.gz` (2.8 MB together).
- **Changes:** sentences of each abstract joined with spaces. Only the id, title, text, claim, set name and cited ids were kept. `scripts/prepare.py` does this.

**Copies elsewhere state other licences.** On Hugging Face, `BeIR/scifact` says CC BY-SA 4.0 and `allenai/scifact` says CC BY-NC 2.0. This project uses neither copy. It uses the authors' own release and the licence file in the authors' own repository.

ODC-By covers the database. Single abstracts may carry rights of their authors or publishers.

## Made up for this project

The notes in the small tests are made up. The planted faults are made by code from the SciFact papers and are labelled as planted on the demo page.
