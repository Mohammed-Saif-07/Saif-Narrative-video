# Saif Narrative Video

This repository contains a Python prototype for building short videos from a text narrative and a local pool of stock video clips. The code can download clips from Pexels, build clip metadata, extract CLIP embeddings from sampled frames, generate structured captions through OpenRouter, compare retrieval methods, match narrative beats to clips, write a timeline JSON file, and render an MP4 with ffmpeg crossfades.

## Architecture

The scripts are separate command-line tools connected by JSON and video files:

1. `download_clips.py` optionally downloads Pexels videos into `clips/` and writes `clips/metadata.csv`.
2. `build_metadata.py` scans a directory of `.mp4` files and writes `clips_metadata.json`.
3. `extract_embeddings.py` reads `clips_metadata.json` and the clips directory, samples frames from each clip, embeds them with `openai/clip-vit-base-patch32`, and writes `embeddings.json`.
4. `multi_index.py caption` reads clip metadata and clips, sends sampled frames to OpenRouter vision, embeds generated captions with CLIP text embeddings, and writes a captions JSON file.
5. `multi_index.py search` and `multi_index.py eval` read embeddings plus captions and compare CLIP visual retrieval, TF-IDF keyword retrieval, caption-embedding retrieval, and a fixed weighted hybrid.
6. `narrate.py` decomposes a story into visual beats through OpenRouter unless `--beats_file` is provided, matches beats to clips using embeddings plus optional caption text scores, writes `timeline.json`, and renders an output MP4 with ffmpeg.
7. `compare_search.py` compares fixed test-query search results between one or two embedding files.
8. `shot_detection.py` is a standalone utility for detecting cuts in one input video and splitting it into shot files with metadata.

`narrate.py` imports `search_keyword` from `multi_index.py`; the other scripts communicate through files rather than direct imports.

## Setup

Python dependencies used by the tracked scripts:

```bash
pip install opencv-python numpy requests pillow torch transformers scenedetect
```

External command-line tools used by the code:

```bash
brew install ffmpeg
```

The render path calls both `ffmpeg` and `ffprobe`.

Environment variables used by the scripts:

```bash
export PEXELS_API_KEY="..."
export OPENROUTER_API_KEY="..."
```

`PEXELS_API_KEY` is required by `download_clips.py`. `OPENROUTER_API_KEY` is required by `multi_index.py caption` and by `narrate.py` when `--beats_file` is not provided.

## Usage

Download clips from Pexels, if you are not using the committed `clips/` directory:

```bash
PEXELS_API_KEY=... python3 download_clips.py \
  --query "people walking" \
  --count 200 \
  --out clips \
  --orientation landscape \
  --max-duration 20
```

Build clip metadata:

```bash
python3 build_metadata.py --clips_dir clips --output clips_metadata.json
```

Extract CLIP frame embeddings:

```bash
python3 extract_embeddings.py \
  --clips_dir clips \
  --metadata clips_metadata.json \
  --output embeddings.json \
  --num_frames 5
```

Optionally test one text query after embedding extraction:

```bash
python3 extract_embeddings.py \
  --clips_dir clips \
  --metadata clips_metadata.json \
  --output embeddings.json \
  --test_query "busy city street at night"
```

Generate structured captions through OpenRouter:

```bash
OPENROUTER_API_KEY=... python3 multi_index.py caption \
  --clips_dir clips \
  --metadata clips_metadata.json \
  --output captions.json \
  --workers 8
```

Limit captioning to an evenly sampled subset:

```bash
OPENROUTER_API_KEY=... python3 multi_index.py caption --limit 10 --output captions_test10.json
```

Search with all retrieval methods:

```bash
python3 multi_index.py search \
  --query "busy city street at night" \
  --embeddings embeddings.json \
  --captions captions_v2.json \
  --top 5
```

Evaluate retrieval methods against a benchmark file:

```bash
python3 multi_index.py eval \
  --embeddings embeddings.json \
  --captions captions_v2.json \
  --benchmark benchmark_v2.json \
  --details eval_details.json \
  --top 5
```

Render a narrative video using OpenRouter for beat decomposition:

```bash
OPENROUTER_API_KEY=... python3 narrate.py \
  --story "A quiet city wakes up and gets busy" \
  --clips_dir clips \
  --embeddings embeddings.json \
  --captions captions_v2.json \
  --output output.mp4 \
  --beats 4 \
  --max_shot 6.0 \
  --crossfade 0.5
```

Render with a prewritten beats file instead of calling OpenRouter for beat decomposition:

```bash
python3 narrate.py \
  --story "A peaceful morning in a coastal town turns into a lively afternoon market" \
  --beats_file work/demo_beats.json \
  --clips_dir clips \
  --embeddings embeddings.json \
  --captions captions_v2.json \
  --output output.mp4
```

Compare one embedding file or two embedding files on fixed test queries:

```bash
python3 compare_search.py --embeddings embeddings.json --top 5
python3 compare_search.py --embeddings old_embeddings.json --compare embeddings.json --top 5 --save search_comparison.json
```

Split a single video into detected shots:

```bash
python3 shot_detection.py \
  --input video.mp4 \
  --output_dir shots \
  --threshold 27.0
```

## Command Arguments

`download_clips.py`:
- `--query`
- `--count`
- `--out`
- `--orientation`
- `--max-duration`

`build_metadata.py`:
- `--clips_dir`, `-c`
- `--output`, `-o`

`extract_embeddings.py`:
- `--clips_dir`, `-c`
- `--metadata`, `-m`
- `--output`, `-o`
- `--test_query`, `-q`
- `--num_frames`, `-n`

`multi_index.py caption`:
- `--clips_dir`, `-c`
- `--metadata`, `-m`
- `--output`, `-o`
- `--workers`, `-w`
- `--limit`, `-l`

`multi_index.py search`:
- `--query`, `-q`
- `--embeddings`, `-e`
- `--captions`
- `--top`, `-t`

`multi_index.py eval`:
- `--embeddings`, `-e`
- `--captions`
- `--benchmark`, `-b`
- `--details`
- `--top`, `-t`

`narrate.py`:
- `--story`, `-s`
- `--clips_dir`, `-c`
- `--embeddings`, `-e`
- `--output`, `-o`
- `--beats`, `-b`
- `--max_shot`
- `--beats_file`
- `--crossfade`
- `--captions`

`compare_search.py`:
- `--embeddings`, `-e`
- `--compare`, `-c`
- `--top`, `-t`
- `--save`, `-s`

`shot_detection.py`:
- `--input`, `-i`
- `--output_dir`, `-o`
- `--threshold`, `-t`

## File Structure

- `download_clips.py`: downloads Pexels videos and writes CSV metadata.
- `build_metadata.py`: extracts duration, FPS, dimensions, and frame counts from `.mp4` clips.
- `extract_embeddings.py`: samples frames from clips and writes CLIP image embeddings.
- `multi_index.py`: generates captions, runs retrieval comparisons, and evaluates retrieval against benchmark labels.
- `narrate.py`: turns a story or beats file into matched clips, `timeline.json`, and a rendered MP4.
- `compare_search.py`: compares search results for fixed test queries across embedding files.
- `shot_detection.py`: detects scene cuts and splits one input video into shots.
- `clips/`: committed clip pool. It contains 222 `.mp4` files and `metadata.csv`.
- `clips_metadata.json`: metadata generated for the clip pool.
- `embeddings.json`: CLIP frame embeddings generated from the clip pool.
- `captions.json`: older caption file with captions, keywords, and caption embeddings.
- `captions_v2.json`: structured caption file with captions, keywords, objects, scene type, time of day, mood, camera motion, and caption embeddings.
- `benchmark.json`: benchmark query file with relevance labels.
- `benchmark_v2.json`: benchmark query file with visual-inspection relevance labels.
- `timeline.json`: last generated render timeline.
- `baseline_demo.mp4`, `improved_demo.mp4`, `final_demo.mp4`, `final_demo_v2.mp4`, `output.mp4`: committed rendered demo outputs.
- `busy_day.mp4`, `nature_sunrise.mp4`, `rainy_evening.mp4`: top-level MP4 files not hardcoded by the scripts.
- `CHANGELOG.md`: notes on retrieval and rendering changes.
- `eval_analysis.md`: analysis text for `benchmark_v2.json`.
- `results_summary.md`: retrieval evaluation summary.
- `eval_results.txt`, `eval_results_v2.txt`, `eval_results_final.txt`: saved evaluation console outputs.
- `eval_details.json`, `eval_details_v2.json`: saved per-query evaluation details.
- `work/`: generated intermediate frames, contact sheets, timelines, logs, and comparison outputs.

## Data Flow

`download_clips.py` writes:
- `clips/*.mp4`
- `clips/metadata.csv`

`build_metadata.py` consumes:
- `clips/*.mp4`

`build_metadata.py` writes:
- `clips_metadata.json`

`extract_embeddings.py` consumes:
- `clips_metadata.json`
- `clips/*.mp4`

`extract_embeddings.py` writes:
- `embeddings.json` or the path passed to `--output`

`multi_index.py caption` consumes:
- `clips_metadata.json`
- `clips/*.mp4`
- `OPENROUTER_API_KEY`

`multi_index.py caption` writes:
- `captions.json` or the path passed to `--output`

`multi_index.py search` consumes:
- an embeddings JSON file
- a captions JSON file

`multi_index.py eval` consumes:
- an embeddings JSON file
- a captions JSON file
- a benchmark JSON file

`multi_index.py eval` writes:
- the JSON path passed to `--details`, if provided

`narrate.py` consumes:
- `--story`
- an embeddings JSON file
- a captions JSON file, unless `--captions ''` is used
- `clips/*.mp4`
- `OPENROUTER_API_KEY`, unless `--beats_file` is provided

`narrate.py` writes:
- `timeline.json`
- the MP4 path passed to `--output`

`compare_search.py` consumes:
- one embeddings JSON file, or two if `--compare` is provided

`compare_search.py` writes:
- the JSON path passed to `--save`, if provided

`shot_detection.py` consumes:
- one input video file

`shot_detection.py` writes:
- shot `.mp4` files in `--output_dir`
- `--output_dir/shots_metadata.json`

## Known Limitations

- There is no shared configuration file or requirements file; dependencies are inferred from imports.
- `download_clips.py` checks `PEXELS_API_KEY` at import time, so even `--help` requires a value unless the environment variable is set.
- `shot_detection.py` runs ffmpeg with `capture_output=True` but does not check the return code for each extracted shot.
- `narrate.py` always writes the timeline to `timeline.json`; there is no argument for the timeline output path.
- `narrate.py` removes temporary files only after a successful render. If ffmpeg fails during rendering, temporary `/tmp/shot_*.mp4` files can remain.
- `narrate.py` uses OpenRouter with temperature `0.7` for beat decomposition, so generated beats can vary unless `--beats_file` is used.
- `multi_index.py caption` retries caption generation once per clip, but failed clips are skipped rather than stopping the run.
- `multi_index.py` contains a `sys` import that is not used.
- `narrate.py` computes a soft time-of-day score only when the beat text matches the hardcoded regex hints in `TIME_HINTS`.
- The renderer drops audio by passing `-an` when it creates normalized temporary clips.
