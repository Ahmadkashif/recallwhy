# recallwhy

You know a document is there, but the search does not return it, and the ranks alone do not say why. recallwhy follows that one document through the search, repairs one step at a time, and names the step that lost it.

![The demo page: a search claim, the expected paper, and the line of steps with the one that lost it marked](demo/screenshot.png)

## Quick start

```sh
uv run recallwhy demo       # offline, about 10 seconds, writes demo/index.html
uv run recallwhy explain "ALDH1 expression is associated with better breast cancer outcomes." --doc 45638119
uv run recallwhy explain "refund after 30 days" --doc policy-7 --docs docs.jsonl --indexed indexed.jsonl --where status=current
uv run recallwhy evaluate   # all measurements below, about a minute
uv run pytest
```

Your own files hold one JSON object per line, with `id`, `text` and, if you like, `title` and `meta`. `--indexed` is what was really given to the index, if that is not the same as the source.

## How it works

The search splits documents into passages of 120 words, gives each a word score (BM25) and a meaning score (vectors), applies a filter, joins the two rankings by reciprocal rank fusion, and shows the top 10.

For a lost document, recallwhy does this:

1. It compares the stored entry with what the document should have given: is there an entry, does it pass the filter, are all passages, words and vectors there?
2. It repairs each fault it finds, alone, and ranks the document again. The first repair that brings it back is the verdict. If no single repair does, it tries all of them together.
3. If the index is right, it tests the design: join neighbouring passages, use the word score alone, use the meaning score alone. What is left ranked just below the cut-off, or was ranked too low by both scores.

The meaning score is latent semantic analysis, computed here from the documents. No language model or neural embedding model is used.

## Measured results

Data: SciFact, 5,183 paper abstracts, and claims that cite them. "Found" means that the cited paper is in the top 10.

**Real misses.** Of 339 claim and paper pairs in the development set, 231 were found and 108 were lost: 54 ranked too low by both scores, 33 held back by the meaning score, 13 just below the cut-off, 6 held back by the word score, 2 split between passages.

**Does the advice help on new questions?** On the 919 training pairs, the meaning score held back 78 papers and the word score 11. That points to switching the meaning score off. On the 339 development pairs this moves found papers from 68% to 74%, a gain of 2 to 10 points (95% range, resampling pairs). Simply trying both settings on the training pairs leads to the same choice (72% against 78%). recallwhy adds the reason, paper by paper.

**Does it name the right step?** 100 papers were lost to each planted fault. The baseline guesses from the two ranks, as one could from a search log.

| Planted fault | recallwhy | Reading the ranks |
|---|---|---|
| Not indexed | 100% | 100% |
| Filtered out by a wrong label | 100% | 0% |
| Best passage missing | 100% | 79% |
| Words damaged by text extraction | 96% | 45% |
| Vector from another model | 100% | 100% |

This comparison is not equal: recallwhy sees the source document and the index, and the baseline sees only ranks. A log shows a filtered and a missing document the same way, so the baseline can never name the filter. In the four damaged-words cases that were not named first, the vectors were wrong too and were named first, with the words listed as also wrong.

## Limits

- It explains the small search in this package. To explain another search engine, its stored passages and vectors have to be loaded as entries (`Entry` in `index.py`).
- The faults were planted by the same person who wrote the checks, so near-perfect scores are expected. They show that the checks work, not how often such faults happen.
- For design choices the verdict means "changing this alone brings the document back". Another change may do so too.
- The command line can find faults in the text and labels given to the index. Stale vectors can only be checked from Python.
- A neural embedding model would lose other papers than latent semantic analysis does.
- Some cited papers do not settle the claim they are cited for, so not every miss is a fault.

## Data

SciFact by the Allen Institute for AI. Claims: CC BY 4.0. Abstracts: ODC-By 1.0. See `DATA_LICENSES.md`. The code is MIT.
