# CHANGELOG — Retrieval & Rendering Improvements

Date: 2026-07-07
Scope: `extract_embeddings.py`, `multi_index.py`, `narrate.py`, new `compare_search.py`

---

## 1. Multi-frame embeddings (`extract_embeddings.py`)

**Issue found.** Each clip was represented by a single CLIP embedding of its
*middle frame only* (`extract_middle_frame`). Clips with motion, scene change,
or a subject that enters/leaves frame were indexed by whatever happened to be
on screen at the 50% mark — often unrepresentative.

**Fix.** New `extract_frames()` samples **5 evenly spaced frames** per clip at
the centers of 5 equal segments (10%, 30%, 50%, 70%, 90% — avoids black/fading
first and last frames). Each frame is embedded and L2-normalized, the
embeddings are **averaged and re-normalized** (`get_clip_embedding`), so
downstream dot-product cosine similarity keeps working unchanged. Frame count
is configurable via `--num_frames` (default 5). While re-extracting,
`embeddings.json` now also stores each clip's `width`/`height` (needed by the
new aspect-ratio scoring in `narrate.py`) and `num_frames_sampled`.

**Re-run.** All 222 clips re-embedded (`embeddings.json`, 5 frames/clip). The
old middle-frame index is preserved at `work/embeddings_middleframe_backup.json`.

**Before/after comparison** (5 queries, top-5, via new `compare_search.py`;
full results in `work/search_before_after.json`):

| Query | Top-5 overlap old↔new |
|---|---|
| boats in a harbor by the sea | 3/5 |
| busy street market with vendors and pedestrians | 4/5 |
| people walking on a rainy street with umbrellas | 3/5 |
| city skyline at night with illuminated buildings | 4/5 |
| a quiet peaceful street in the early morning | 3/5 |

Top-1/2 results are stable (sanity check: averaging didn't destroy the index),
while lower ranks shift toward clips whose overall content matches. Example:
for the umbrella query, `001_pexels_19551102.mp4` (cyclist + pedestrians with
umbrellas throughout the clip) now enters the top-5 — its middle frame alone
had under-represented it. Scores for relevant clips generally increased
(e.g. quiet-street top-1: 0.2607 → 0.2816).

---

## 2. Caption quality (`multi_index.py`)

**Issues found.**
- `captions.json` audit: the fields `objects`, `scene_type`, `time_of_day`,
  `mood`, `camera_motion` were populated in **0 of 222 clips** — the caption
  prompt never asked for them; it only requested `caption` + `keywords`.
- Captioning sent a **single middle frame** to the vision model, so
  `camera_motion` could never have been judged even if the prompt had asked
  for it (motion is invisible in one frame).

**Fixes.**
- `CAPTION_PROMPT` rewritten to require all 7 fields, with **constrained
  vocabularies** (`scene_type` ∈ street/market/beach/harbor/…,
  `time_of_day` ∈ dawn/…/night/unknown, `camera_motion` ∈
  static/pan/tilt/zoom/tracking/handheld/aerial/unknown) and an explicit
  "never leave a field empty" instruction.
- Captioning now sends **3 evenly spaced frames** (start/middle/end) per clip
  (`extract_sample_frames`, `caption_frames`) and tells the model to judge
  motion from the differences between them.
- Response parsing validates every field and raises (triggering the existing
  retry) if any comes back empty.
- The keyword index (`search_keyword`) now also indexes the new
  `objects`/`scene_type`/`time_of_day`/`mood` terms when present (tolerant of
  old-format caption files).
- Added `caption --limit N` to test prompt changes on an evenly-spread sample
  without re-captioning everything.

**Verification.** Re-captioned 10 sample clips
(`python3 multi_index.py caption --limit 10 --output work/captions_test10.json`):
all 5 structured fields populated in **10/10** clips with sensible values
(e.g. rainy street clip → `scene_type=street, time_of_day=evening,
camera_motion=static`). The full 222-clip re-caption has **not** been run yet
(per instructions); run `python3 multi_index.py caption` when ready.

---

## 3. Smarter beat→clip matching (`narrate.py`)

**Issue found.** `match_beats_to_clips` was a pure greedy argmax on CLIP
similarity per beat. It ignored how consecutive shots look next to each other,
could pick four clips of identical length (monotonous pacing), and could
freely mix vertical and horizontal footage (vertical clips get pillarboxed
into the 1280×720 render).

**Fix.** Selection now takes the **top-8 candidates by relevance** for each
beat and scores each candidate on four weighted factors:

| Factor | Weight | Definition |
|---|---|---|
| relevance | 0.60 | CLIP text↔clip similarity, min-max normalized within candidates |
| continuity | 0.15 | embedding similarity to the *previous selected clip* |
| duration diversity | 0.10 | distance of candidate duration from already-picked durations (capped 10s) |
| aspect consistency | 0.15 | matches majority orientation of picks so far; first beat prefers landscape (render target) |

The chosen clip's full `score_breakdown` is printed per beat and written into
`timeline.json` for inspection. Relevance keeps the dominant weight so the
secondary factors act as tie-breakers among near-equal candidates rather than
overriding semantics.

**Also added** `--beats_file` to skip the LLM and reuse saved beats — the LLM
decomposition is stochastic (temperature 0.7), so this is what makes
baseline-vs-improved comparisons apples-to-apples.

---

## 4. Timeline transitions + render (`narrate.py`)

**Issues found.**
- The renderer produced **hard cuts only**: it concatenated clips with
  `-c copy`. The `"transition"` field written to `timeline.json` (including
  `"fade_in"` on the first shot) was **never read by the renderer** — dead
  metadata.
- Every ffmpeg call used `subprocess.run(capture_output=True)` with **no
  return-code check** — a failed encode would silently produce a broken or
  empty output file.

**Fixes.**
- `build_timeline()` now schedules a **0.5 s crossfade** between consecutive
  shots (shots overlap on the timeline; `timeline_in/out` and
  `total_duration` account for it) plus `fade_in`/`edge_fade` metadata.
  Crossfade length is configurable via `--crossfade`.
- `render_video()` replaces concat-copy with an **`xfade` filter graph**
  (`transition=fade, duration=0.5`, cumulative offsets computed from
  ffprobe-measured durations of the normalized intermediates) and applies
  **fade-in from black / fade-out to black** (0.5 s each) at the edges.
- Intermediate clips are normalized to identical size/fps/pixel format
  (`fps=30,format=yuv420p`) — required for `xfade` inputs to line up.
- All ffmpeg/ffprobe calls now **check return codes** and raise with the
  stderr tail on failure.

**Verification.** `improved_demo.mp4` duration is exactly
4×6 s − 3×0.5 s = **22.5 s**; frame at t=0.05 s is near-black (fade-in,
mean luma 7/255), frame at t=5.75 s shows two shots blended (crossfade),
end fades to black.

---

## 5. End-to-end comparison

Story: *"A peaceful morning in a coastal town turns into a lively afternoon
market"* — same 4 beats used for both runs (`work/demo_beats.json`).

| | `baseline_demo.mp4` (old code + old embeddings) | `improved_demo.mp4` (new code + multi-frame embeddings) |
|---|---|---|
| Beat 2 clip | `049_pexels_34705683.mp4` (a *night* street — wrong time of day) | `019_pexels_5220216.mp4` (quiet daylight street, flows from beat 1) |
| Transitions | hard cuts only | fade-in, 3 × 0.5 s crossfades, fade-out |
| Duration | 24.0 s | 22.5 s (crossfade overlap) |
| Orientation | unconstrained | all-landscape enforced |

Reproduce:

```bash
export OPENROUTER_API_KEY=...
# improved (reusing the saved beats for a fair comparison)
python3 narrate.py --story "A peaceful morning in a coastal town turns into a lively afternoon market" \
    --beats_file work/demo_beats.json --output improved_demo.mp4
# embedding before/after search comparison
python3 compare_search.py -e work/embeddings_middleframe_backup.json -c embeddings.json
```

## Files added
- `compare_search.py` — top-5 search comparison between two embedding files
- `work/embeddings_middleframe_backup.json` — old single-frame index
- `work/baseline_search_results.json`, `work/search_before_after.json`
- `work/captions_test10.json` — 10-clip caption quality test
- `work/demo_beats.json`, `work/baseline_timeline.json`
- `baseline_demo.mp4`, `improved_demo.mp4`

---

# Round 2 — 2026-07-07 (later the same day)

## 6. Full 222-clip re-caption (`captions_v2.json`)

Ran the fixed captioning pipeline (structured prompt + 3 frames/clip) over
the whole pool: **222/222 clips captioned, every structured field populated
in 222/222** (old single-frame captions kept as `captions.json`).

Field distributions look sensible for this pool:
- `scene_type`: street 104, nature 49, other 23, transit 11, aerial 10, …, market 4, harbor 4
- `camera_motion`: static 199, tracking 17, zoom 3, unknown 3
- `time_of_day`: unknown 97, night 44, evening 31, midday 22, morning 14, afternoon 9, dawn 5
  (a high `unknown` count is expected — many daylight clips have no clear
  time signal, and the prompt tells the model not to guess)

## 7. Hybrid relevance in `narrate.py`

**Issue.** `match_beats_to_clips` ranked candidates by CLIP visual similarity
only — captions were generated but never used by the narrative pipeline.

**Fix.** Relevance is now a hybrid:

```
relevance = 0.7 * CLIP visual similarity (min-max normalized over pool)
          + 0.3 * text score
text score = 0.5 * caption-semantic (query emb · stored caption embedding)
           + 0.5 * keyword TF-IDF over caption + keywords + objects
                   + scene_type + time_of_day + mood
```

Implemented via new `load_captions()` / `text_match_scores()` (reusing
`multi_index.search_keyword`, so the two files can't drift apart). New
`--captions` flag (default `captions_v2.json`); falls back to visual-only
with a warning if the file is missing. `score_breakdown` now records
`visual_sim` and `text_score` separately per pick.

## 8. Three-way comparison (same 4 beats, `work/demo_beats.json`)

| Beat | baseline_demo.mp4 | improved_demo.mp4 | final_demo.mp4 (hybrid) |
|---|---|---|---|
| 1 "sunrise over a calm ocean…" | Taj Mahal silhouette at dawn (!) | same Taj Mahal clip | **actual ocean clip** (buoy in ocean water) |
| 2 "quiet streets… first light of day" | night street | daylight rainy street | night street again (see note) |
| 3 "vendors setting up… market square" | street-corn vendor cart | same vendor cart | **scene_type=market clip** (bustling market) |
| 4 "lively market… people chatting" | busy street near fast-food | same | **street-market clip** (mood: busy, lively) |

**Where hybrid clearly won:** beat 1 is the flagship example — CLIP visual
alone scored a dawn *Taj Mahal silhouette* as the best "sunrise over a calm
ocean" (silhouette + orange sky look the part); the captions know it's not
an ocean, and the hybrid replaced it with real ocean footage. Beats 3–4 now
land on clips whose `scene_type` is actually `market` instead of generic
street scenes.

**Honest regression note:** beat 2 went back to the night street the
baseline picked. Its caption "a quiet street scene at night" overlaps the
beat text "quiet streets" strongly in both TF-IDF and caption-semantic
space, and nothing in the text channel penalizes `time_of_day=night`
against "first light of day". Known limitation: the structured fields are
indexed as positive keywords only; a proper fix is a hard/soft constraint
on `time_of_day` extracted from the beat (see next steps).

## Files added (round 2)
- `captions_v2.json` — full re-caption, all structured fields populated
- `final_demo.mp4`, `work/final_timeline.json`
- `work/recaption_log.txt`

## Next steps
- Re-run `multi_index.py eval` against `benchmark.json` with
  `captions_v2.json` to quantify keyword/hybrid retrieval gains.
- Extract `time_of_day` / `scene_type` hints from each beat description and
  apply them as soft constraints (penalties, not just keyword overlap) —
  would fix the beat-2 night/morning mismatch.
- `camera_motion` is now populated but unused in matching; could feed the
  continuity factor (e.g. avoid cutting from a tracking shot to a static one).
