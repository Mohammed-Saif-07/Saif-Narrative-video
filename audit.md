# Evaluation audit

## Files read

- `multi_index.py`
- `narrate.py`
- `results_summary.md`

## Local scoring already present

- `multi_index.py:265`, `search_clip_visual`: ranks every clip for one text query by cosine similarity between the CLIP text embedding of the query and the stored visual embedding for each clip.
- `multi_index.py:277`, `search_keyword`: ranks clips by TF-IDF overlap between the query and structured caption text fields: caption, keywords, objects, scene type, time of day, and mood.
- `multi_index.py:307`, `search_caption_semantic`: ranks clips by cosine similarity between the CLIP text embedding of the query and the stored CLIP text embedding of each generated clip caption.
- `multi_index.py:329`, `search_hybrid`: ranks clips by a weighted normalized score: `0.45 * visual + 0.35 * caption + 0.20 * keyword`.
- `multi_index.py:394`, `run_eval`: evaluates each benchmark query independently against relevance labels and records `recall@3`, `recall@5`, `mrr`, first relevant rank, top-1 clip, and top-5 hit count.
- `multi_index.py:405-408`: stores local metrics overall, by difficulty, and by query type.
- `multi_index.py:431-437`: defines each per-query result as binary Recall@3, binary Recall@5, and reciprocal rank of the first relevant clip.
- `results_summary.md:10-20`: reports Recall@3, Recall@5, and MRR for CLIP visual, keyword, caption embedding, and hybrid retrieval on `benchmark_v2.json`.
- `results_summary.md:22-41`: reports MRR by difficulty and by query type.

These are local metrics because each score is tied to a single query and a ranked list of candidate clips. They measure whether the retrieval layer returns at least one relevant tuple near the top of the ranked result set.

## Timeline information available for global scoring

- `narrate.py:348`, `build_timeline`: converts matched beats into a timeline-level plan.
- `narrate.py:366-378`: each shot stores clip filename, trim range, timeline range, transition, beat id, beat description, match score, and score breakdown.
- `narrate.py:382-387`: the timeline stores total duration, shot count, crossfade, edge fade, and the ordered shot list.

This is enough to evaluate video-level properties after clip selection because the timeline gives the selected shots, order, durations, and beat text.

## Missing global scoring

- No existing file evaluates the rendered video as one complete plan.
- There is no metric for temporal coherence across adjacent selected clips.
- There is no metric for alignment between the full narrative and the average embedding of the chosen shot sequence.
- There is no duration metric comparing expected narration duration to rendered video duration.
- There is no diversity metric penalizing repeated or near-duplicate selected shots.
- There is no composite score that treats the timeline as a plan with multiple cost terms.
- There is no report that compares global video-level metrics across `baseline_demo.mp4`, `improved_demo.mp4`, `final_demo.mp4`, and `final_demo_v2.mp4`.
