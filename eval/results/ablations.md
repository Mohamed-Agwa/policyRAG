# Ablation results

| Variant | Change | Grounded % | Citation acc. % | Refusal acc. % | Key facts exact % | Token F1 | Hit rate % | p50 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | k=4, chunk 800/100, re-ranker on, cited prompt | 100.0 | 100.0 | 100.0 | 95.8 | 0.543 | 100.0 | None |
| k2 | top-k = 2 | 100.0 | 100.0 | 100.0 | 91.7 | 0.496 | 100.0 | 867.7 |
| k6 | top-k = 6 | 100.0 | 100.0 | 100.0 | 91.7 | 0.515 | 100.0 | 837.4 |
| chunk500 | chunk size 500, overlap 50 | 96.6 | 96.6 | 100.0 | 91.7 | 0.536 | 100.0 | 837.6 |
| chunk1200 | chunk size 1200, overlap 150 | 100.0 | 100.0 | 100.0 | 95.8 | 0.532 | 100.0 | 965.9 |
| no_rerank | re-ranker off (vector order only) | 100.0 | 100.0 | 100.0 | 91.7 | 0.561 | 100.0 | 613.5 |
| plain_prompt | prompt without grounding/citation rules | 93.1 | 27.6 | 40.0 | 91.7 | 0.402 | 100.0 | 1088.5 |

Latency p50 is computed over fresh LLM calls only; cached re-runs show `None`.
