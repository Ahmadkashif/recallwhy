# Status: done

- **Tests, from a clean copy:** `16 passed in 22.10s`
- **Demo:** `uv run recallwhy demo` (6 seconds, offline, same page from a clean copy)
- **Full measurements:** `uv run recallwhy evaluate` (about a minute, rerun gave the same `results.json`)

| Criterion | Evidence |
|---|---|
| 1. Places agree with shown results | `test_swapped_rank_is_the_same_as_the_shown_results` on 60 pairs and 3 settings |
| 2. Finds and names faults | tests for each fault, and 500 planted cases: 496 named first, all 500 listed |
| 3. Repairs that only work together | `test_two_faults_that_only_work_when_repaired_together` |
| 4. Tells design causes apart | `test_answer_split_between_two_passages`, `test_score_verdicts_hold_when_that_score_is_really_used_alone` |
| 5. Real misses, advice on unseen questions | 108 of 339 explained; found papers 68% to 74%, gain 2 to 10 points |
| 6. Better than a guess from the ranks | 496 of 500 against 324 of 500, with less information for the guess |
| 7. Demo page | no requests, no overflow at 1200, 390 and 320 px |

## Known gaps

- It explains its own small search. There is no connector to another search engine.
- The meaning score is latent semantic analysis, not a neural model.
- Half of the real misses end as "neither score ranked it high enough", which is true but gives little to act on.
- Copies of SciFact on Hugging Face state other licences than the authors' repository. See `DATA_LICENSES.md`.
