# Retrieval Evaluation Summary

- **Benchmark:** `benchmark_v2.json` — 20 labeled queries (5 easy, 5 medium, 5 hard, 5 attribute)
- **Corpus:** 222 clips
- **Indexes:** multi-frame CLIP embeddings (`embeddings.json`, 5 frames/clip averaged) and structured captions (`captions_v2.json`, 3-frame vision captioning)
- **Full output:** `eval_results_final.txt`; per-query details: `work/eval_details_final.json`

## Overall results

| Method | Recall@3 | Recall@5 | MRR |
|---|---|---|---|
| CLIP visual | 1.000 | 1.000 | **0.925** |
| Keyword (TF-IDF) | 1.000 | 1.000 | 0.867 |
| Caption embedding | 0.950 | 0.950 | 0.736 |
| **Hybrid (0.45 visual + 0.35 caption + 0.20 keyword)** | 1.000 | 1.000 | **0.925** |

**Winner: CLIP visual and hybrid, tied at MRR 0.925.** Recall@3/@5 are
saturated (every method except caption embedding finds a relevant clip in the
top 3 for all 20 queries), so MRR — which rewards putting a relevant clip at
rank 1 — is the discriminating metric on this benchmark.

## By difficulty (MRR)

| Difficulty | CLIP | Keyword | Caption | Hybrid |
|---|---|---|---|---|
| easy | **1.000** | 0.900 | 0.600 | **1.000** |
| medium | **1.000** | 0.900 | 0.867 | 0.900 |
| hard | 0.900 | 0.900 | 0.900 | **1.000** |
| attribute | **0.800** | 0.767 | 0.577 | **0.800** |

## By query type (MRR)

| Query type (n) | CLIP | Keyword | Caption | Hybrid |
|---|---|---|---|---|
| single_concept (5) | **1.000** | 0.900 | 0.600 | **1.000** |
| two_concept (5) | **1.000** | 0.900 | 0.867 | 0.900 |
| specific_composition (5) | 0.900 | 0.900 | 0.900 | **1.000** |
| mood_scene (2) | 0.750 | 0.750 | **1.000** | 0.750 |
| mood_time (1) | **1.000** | 0.333 | 0.333 | 0.500 |
| mood_weather (1) | 0.500 | 1.000 | 0.053 | **1.000** |
| mood_time_weather (1) | **1.000** | 1.000 | 0.500 | **1.000** |

## Reading of the results

- **CLIP visual is the strongest single method.** It wins or ties on simple
  and compositional queries and is never the worst method on any slice.
  Multi-frame averaging (round 1 fix) is part of why: clips are represented
  by their whole content.
- **Hybrid matches CLIP overall and is the most robust.** It wins outright on
  *hard* and *specific_composition* queries (MRR 1.000, where CLIP alone slips
  to 0.900) and rescues the keyword channel's failure cases. Its only losses
  vs CLIP are *medium/two_concept* (0.900 vs 1.000) and the single
  *mood_time* query — cases where a noisy text channel dilutes a correct
  visual rank-1.
- **Caption embedding is the weakest overall** (MRR 0.736, and the only
  method to miss recall on one attribute query — the *mood_weather* query at
  MRR 0.053). Compressing a clip to one caption sentence loses attribute
  detail; it shines only on *mood_scene* queries (MRR 1.000), where a
  human-readable mood word in the caption beats raw pixels.
- **Keyword is solid but rarely wins alone** — its value shows up inside the
  hybrid (e.g. *mood_weather*: keyword 1.000 vs CLIP 0.500, hybrid 1.000).

**Recommendation to report:** use the **hybrid** index for the narrative
pipeline — equal to CLIP on aggregate (MRR 0.925), stronger on hard and
compositional queries, and protected against single-channel failure modes.
A caveat for the writeup: the benchmark's relevance labels were made from
middle-frame visual inspection (`relevance_basis:
middle_frame_visual_content_only`), which slightly favors visual methods on
attribute queries like time-of-day and weather.
