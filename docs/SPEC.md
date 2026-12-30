# recallwhy: spec

**User:** someone who runs a document search and gets the complaint "it did not find the page I know is there".

**Core idea:** repair one step at a time for that one document, rank it again, and name the first repair that brings it back.

## Criteria

1. Given a query and a document, it gives the document's place in each score and in the final list, and these agree with the results a user sees.
2. It finds a missing entry, a filter, missing passages, damaged words and a stale vector, and names the one that lost the document.
3. When only several repairs together bring the document back, it says so and lists all of them.
4. With a correct index, it tells apart a split answer, a score that holds the document back, a near miss at the cut-off, and a document ranked too low by both.
5. It explains every real miss in the SciFact development set, and its advice is tested on questions that were not used to form it.
6. Planted faults with a known answer are named more often than by a guess from the ranks.
7. The demo runs offline in under a minute and writes one self-contained page.

## Out of scope

Connectors to search engines, neural embedding models, reranking models, and automatic repair of an index.
