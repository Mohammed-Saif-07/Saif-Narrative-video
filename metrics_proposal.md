# Video quality metrics proposal

## Local Metrics (existing)

- CLIP visual ranking, `multi_index.py:265`, `search_clip_visual`.
  Measures per-query visual retrieval quality by ranking clips with `cos(q, e_i)`, where `q` is the CLIP text embedding of the query and `e_i` is the stored visual embedding of clip `i`.

- Keyword ranking, `multi_index.py:277`, `search_keyword`.
  Measures per-query lexical retrieval quality by ranking clips with TF-IDF overlap between query terms and structured caption fields: caption, keywords, objects, scene type, time of day, and mood.

- Caption semantic ranking, `multi_index.py:307`, `search_caption_semantic`.
  Measures per-query caption-level semantic retrieval quality by ranking clips with `cos(q, c_i)`, where `c_i` is the CLIP text embedding of clip `i`'s generated caption.

- Hybrid ranking, `multi_index.py:329`, `search_hybrid`.
  Measures per-query combined retrieval quality with `0.45 * visual + 0.35 * caption + 0.20 * keyword` after min-max normalization of each channel.

- Recall@3 and Recall@5, `multi_index.py:431-433`, `run_eval`.
  Measure whether at least one relevant clip appears in the top 3 or top 5 results for a benchmark query.

- MRR, `multi_index.py:430-434`, `run_eval`.
  Measures how early the first relevant clip appears for a benchmark query: `MRR(q) = 1 / rank_first_relevant(q)`, or `0` if no relevant clip appears.

## Global Metrics (proposed)

Let a rendered video timeline contain ordered shots `S = (s_1, ..., s_n)`. Let `e_i` be the normalized visual embedding for shot `s_i`. Let `T` be the full narrative text, and let `t` be the normalized CLIP text embedding for `T`.

### a) Temporal coherence

- Formal definition: `TC(S) = (1 / (n - 1)) * sum_{i=1}^{n-1} cos(e_i, e_{i+1})` for `n > 1`; `TC(S) = 1` for a one-shot video.
- Data required: ordered timeline shots and visual embeddings from `embeddings.json`.
- Score range: cosine range is `[-1, 1]`; with CLIP embeddings in this corpus, observed values are usually positive.
- High score: adjacent shots are visually similar and the sequence is smooth.
- Low score: adjacent shots jump between visually unrelated clips.

### b) Narrative-to-video alignment

- Formal definition: `NVA(T, S) = cos(t, mean(e_1, ..., e_n))`, where the mean shot embedding is normalized before cosine comparison.
- Data required: full narrative text or a timeline-derived narrative proxy, visual embeddings from `embeddings.json`, and a CLIP text encoder.
- Score range: cosine range is `[-1, 1]`; observed values are usually positive.
- High score: the selected shot sequence matches the overall narrative embedding.
- Low score: the rendered video is globally off-topic even if some individual beats matched locally.

### c) Duration alignment

- Formal definition: `DA(D_n, D_v) = max(0, 1 - abs(D_n - D_v) / max(D_n, D_v))`, where `D_n` is narration duration and `D_v` is rendered video duration.
- Data required: narration duration, rendered video duration from ffprobe or timeline duration.
- Score range: `[0, 1]`.
- High score: narration and video durations match.
- Low score: narration and rendered video length differ enough to require padding, truncation, or silence.

### d) Diversity

- Formal definition: `DIV(S) = 1 - (2 / (n * (n - 1))) * sum_{1 <= i < j <= n} sim(e_i, e_j)` for `n > 1`, where `sim(e_i, e_j) = (cos(e_i, e_j) + 1) / 2`. For `n = 1`, `DIV(S) = 0`.
- Data required: all selected timeline shots and visual embeddings from `embeddings.json`.
- Score range: `[0, 1]`.
- High score: the video uses visually distinct shots and avoids repetition.
- Low score: shots are redundant or near-duplicates.

## Database-oriented framing

This scoring problem can be treated as query optimization. A narrative is a query. Candidate clips are tuples. The final timeline is an execution plan that chooses tuples, orders them, trims them, and joins them with transitions.

- Local scoring is tuple cost: Recall@K and MRR check whether each beat query retrieves good candidate tuples.
- Global scoring is plan cost: temporal coherence, narrative alignment, duration alignment, and diversity evaluate whether the full ordered timeline is a good plan.
- Trimming is predicate pushdown: trimming early reduces downstream mismatch between narration time and selected video ranges.
- Composition is join ordering: adjacent shots are ordered so that transitions have low visual discontinuity while still satisfying the narrative.

The database frame matters because the contribution is not a new vision model. The contribution is a cost model for selecting, ordering, and trimming retrieved video tuples into a better execution plan.

## Composite score proposal

Use:

`GlobalScore = 0.30 * NVA + 0.25 * TC + 0.25 * DA + 0.20 * DIV`

Weight choices:

- Narrative-to-video alignment gets the largest weight because the final video should answer the narrative query as a whole.
- Temporal coherence and duration alignment get equal middle weights because a video can fail either by jumping between unrelated shots or by mismatching narration length.
- Diversity gets a smaller but still material weight because repetition should be penalized, but too much diversity can hurt coherence.

For implementation, cosine-based terms should be clipped to `[0, 1]` before the composite score so that all four terms share the same direction and scale.
