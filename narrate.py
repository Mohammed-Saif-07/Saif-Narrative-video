"""
Narrative Video Synthesis — Full Pipeline
==========================================
Story in → Video out.

Takes a narrative, breaks it into beats (via LLM on OpenRouter),
matches each beat to the best clip (via CLIP embeddings),
builds a timeline, and renders the final video with ffmpeg.

Usage:
    export OPENROUTER_API_KEY="sk-or-v1-YOUR_KEY"
    python narrate.py --story "A quiet city wakes up and gets busy" --clips_dir clips

Requirements:
    pip install requests torch torchvision transformers pillow
    ffmpeg must be installed (brew install ffmpeg)
"""

import json
import os
import re
import argparse
import subprocess
import numpy as np
import requests
import torch
import cv2
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


# ─────────────────────────────────────────────
# 1. DECOMPOSE NARRATIVE → BEATS (LLM via OpenRouter)
# ─────────────────────────────────────────────

def decompose_narrative(narrative: str, num_beats: int = 4) -> list[dict]:
    """
    Use LLM to break a narrative into ordered beats.
    Each beat = a short visual description suitable for clip matching.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY environment variable first!")

    prompt = f"""You are a video editor. Break this narrative into exactly {num_beats} ordered visual beats.
Each beat should be a short, concrete visual description (what a camera would SEE, not abstract concepts).

Narrative: "{narrative}"

Respond ONLY with a JSON array, no other text. Example format:
[
  {{"beat_id": 1, "description": "empty city street at dawn with soft golden light"}},
  {{"beat_id": 2, "description": "a few people walking on a sidewalk past shops"}},
  {{"beat_id": 3, "description": "cars and buses moving through an intersection"}},
  {{"beat_id": 4, "description": "crowded busy city street with many pedestrians"}}
]"""

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
        },
    )

    if response.status_code != 200:
        raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")

    content = response.json()["choices"][0]["message"]["content"]

    # Clean up response (strip markdown fences if present)
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1]  # remove first line
        content = content.rsplit("```", 1)[0]  # remove last fence

    beats = json.loads(content)
    return beats


# ─────────────────────────────────────────────
# 2. MATCH BEATS → CLIPS (CLIP embeddings)
# ─────────────────────────────────────────────

def load_clip_model(device: str):
    """Load CLIP model."""
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = model.to(device)
    model.eval()
    return model, processor


def _to_tensor(output):
    """Handle both old and new transformers return types."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output[0]


def get_text_embedding(model, processor, text, device):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        raw = model.get_text_features(**inputs)
        emb = _to_tensor(raw)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def _minmax(values: list[float]) -> list[float]:
    """Min-max normalize a list to [0, 1]; constant lists map to 0.5."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


TIME_HINTS = [
    # (regex over the beat description, acceptable time_of_day caption values)
    (r"\b(dawn|sunrise|daybreak|first light|early morning)\b", {"dawn", "morning"}),
    (r"\bmorning\b", {"dawn", "morning"}),
    (r"\b(midday|noon)\b", {"midday"}),
    (r"\bafternoon\b", {"afternoon", "midday"}),
    (r"\b(evening|dusk|sunset|twilight)\b", {"evening"}),
    (r"\b(night|midnight|after dark)\b", {"night"}),
]


def beat_time_hint(description: str) -> set | None:
    """Extract the time-of-day a beat asks for, or None if unspecified."""
    text = description.lower()
    for pattern, allowed in TIME_HINTS:
        if re.search(pattern, text):
            return allowed
    return None


def load_captions(captions_path: str) -> dict | None:
    """Load caption metadata keyed by filename, or None if unavailable."""
    if not captions_path or not os.path.exists(captions_path):
        return None
    with open(captions_path) as f:
        clips = json.load(f)["clips"]
    return {
        c["filename"]: {
            "caption_embedding": np.array(c["caption_embedding"]),
            "entry": c,
        }
        for c in clips
        if c.get("caption_embedding")
    }


def text_match_scores(query: str, query_emb, captions: dict) -> dict[str, float]:
    """Per-filename text score in [0, 1]: caption-semantic + keyword TF-IDF.

    - caption-semantic: CLIP text embedding of the beat vs the stored CLIP
      embedding of each clip's caption
    - keyword: TF-IDF match over caption text, keywords, objects,
      scene_type, time_of_day, mood (from multi_index.search_keyword)
    Both channels are min-max normalized over the pool, then averaged.
    """
    from multi_index import search_keyword

    filenames = list(captions)
    semantic = [
        float(np.dot(query_emb, captions[fn]["caption_embedding"])) for fn in filenames
    ]
    sem_norm = dict(zip(filenames, _minmax(semantic)))

    kw_scored = search_keyword(query, [captions[fn]["entry"] for fn in filenames])
    kw_values = _minmax([s for _, s in kw_scored])
    kw_norm = dict(zip([fn for fn, _ in kw_scored], kw_values))

    return {
        fn: 0.5 * sem_norm[fn] + 0.5 * kw_norm.get(fn, 0.0) for fn in filenames
    }


def match_beats_to_clips(beats, embeddings_path, model, processor, device,
                         captions_path: str = "captions_v2.json",
                         top_k: int = 8,
                         w_relevance: float = 0.60,
                         w_continuity: float = 0.15,
                         w_duration: float = 0.10,
                         w_aspect: float = 0.15,
                         w_time: float = 0.15,
                         w_visual: float = 0.7,
                         w_text: float = 0.3):
    """
    For each beat, pick a clip from the top_k most relevant candidates by
    combining four scoring factors:

    - relevance:  hybrid retrieval score =
                      w_visual * CLIP text-image similarity
                    + w_text   * caption/keyword match (caption-semantic +
                                 TF-IDF over the structured caption fields)
                  Falls back to visual-only if the captions file is missing.
    - continuity: visual similarity to the PREVIOUS selected clip, so
                  consecutive shots flow into each other
    - duration:   diversity bonus — prefer durations different from clips
                  already picked, avoiding a monotonous all-5s or all-25s edit
    - aspect:     orientation consistency — don't mix vertical and horizontal
                  clips; the first beat prefers landscape (matches the
                  1280x720 render target), later beats follow earlier picks
    - time:       soft time-of-day constraint — if the beat names a time
                  ("first light", "night", ...), clips whose captioned
                  time_of_day matches get 1.0, unknown stays neutral (0.5),
                  conflicting clips get 0.0

    Returns a list of {beat, matched_clip, score, score_breakdown}.
    """
    with open(embeddings_path) as f:
        emb_data = json.load(f)

    captions = load_captions(captions_path)
    if captions is None:
        print(f"   ⚠️  Captions file '{captions_path}' not found — using visual-only relevance")

    clip_embeddings = []
    for clip in emb_data["clips"]:
        w = clip.get("width") or 16
        h = clip.get("height") or 9
        clip_embeddings.append({
            "filename": clip["filename"],
            "shot_id": clip["shot_id"],
            "duration": clip["duration"],
            "orientation": "landscape" if w >= h else "portrait",
            "embedding": np.array(clip["embedding"]),
        })

    matches = []
    used_clips = set()  # don't reuse the same clip for different beats
    prev_embedding = None
    picked_durations = []
    picked_orientations = []

    for beat in beats:
        query_emb = get_text_embedding(model, processor, beat["description"], device)

        # Per-beat text scores over the whole pool (hybrid channel 2)
        text_scores = (
            text_match_scores(beat["description"], query_emb, captions)
            if captions else {}
        )

        # Rank all unused clips by hybrid relevance, keep the top_k as candidates
        pool = [c for c in clip_embeddings if c["filename"] not in used_clips]
        visual_raw = [float(np.dot(query_emb, c["embedding"])) for c in pool]
        visual_norm = _minmax(visual_raw)
        for c, v_raw, v_norm in zip(pool, visual_raw, visual_norm):
            c["_visual_sim"] = v_raw
            c["_text_score"] = text_scores.get(c["filename"], 0.0)
            if captions:
                c["_relevance"] = w_visual * v_norm + w_text * c["_text_score"]
            else:
                c["_relevance"] = v_norm
        candidates = sorted(pool, key=lambda c: c["_relevance"], reverse=True)[:top_k]

        rel_norm = _minmax([c["_relevance"] for c in candidates])

        # Continuity: similarity of candidate to the previously selected clip
        if prev_embedding is not None:
            cont_raw = [float(np.dot(prev_embedding, c["embedding"])) for c in candidates]
            cont_norm = _minmax(cont_raw)
        else:
            cont_norm = [0.5] * len(candidates)

        # Duration diversity: distance from already-picked durations (capped at 10s)
        if picked_durations:
            dur_score = [
                min(min(abs(c["duration"] - d) for d in picked_durations), 10.0) / 10.0
                for c in candidates
            ]
        else:
            dur_score = [0.5] * len(candidates)

        # Aspect consistency: follow the majority orientation of picks so far,
        # defaulting to landscape (the render target) for the first beat
        if picked_orientations:
            target = max(set(picked_orientations), key=picked_orientations.count)
        else:
            target = "landscape"
        ar_score = [1.0 if c["orientation"] == target else 0.0 for c in candidates]

        # Time-of-day soft constraint from the beat description
        allowed_times = beat_time_hint(beat["description"]) if captions else None
        time_score = []
        for c in candidates:
            if allowed_times is None:
                time_score.append(0.5)
                continue
            entry = captions.get(c["filename"])
            clip_time = entry["entry"].get("time_of_day", "unknown") if entry else "unknown"
            if clip_time == "unknown":
                time_score.append(0.5)
            elif clip_time in allowed_times:
                time_score.append(1.0)
            else:
                time_score.append(0.0)

        best_idx, best_total = 0, -1.0
        for i, c in enumerate(candidates):
            total = (
                w_relevance * rel_norm[i]
                + w_continuity * cont_norm[i]
                + w_duration * dur_score[i]
                + w_aspect * ar_score[i]
                + w_time * time_score[i]
            )
            if total > best_total:
                best_total, best_idx = total, i

        best_clip = candidates[best_idx]
        used_clips.add(best_clip["filename"])
        prev_embedding = best_clip["embedding"]
        picked_durations.append(best_clip["duration"])
        picked_orientations.append(best_clip["orientation"])

        matches.append({
            "beat_id": beat["beat_id"],
            "description": beat["description"],
            "matched_clip": best_clip["filename"],
            "shot_id": best_clip["shot_id"],
            "duration": best_clip["duration"],
            "orientation": best_clip["orientation"],
            "score": round(best_clip["_relevance"], 4),
            "score_breakdown": {
                "combined": round(best_total, 4),
                "relevance": round(rel_norm[best_idx], 3),
                "hybrid_relevance": round(best_clip["_relevance"], 4),
                "visual_sim": round(best_clip["_visual_sim"], 4),
                "text_score": round(best_clip["_text_score"], 4),
                "continuity": round(cont_norm[best_idx], 3),
                "duration_diversity": round(dur_score[best_idx], 3),
                "aspect_consistency": ar_score[best_idx],
                "time_of_day": time_score[best_idx],
                "beat_time_hint": sorted(allowed_times) if allowed_times else None,
            },
        })

    return matches


# ─────────────────────────────────────────────
# 3. BUILD TIMELINE (JSON)
# ─────────────────────────────────────────────

def build_timeline(matches, max_shot_duration: float = 6.0,
                   crossfade: float = 0.5, edge_fade: float = 0.5) -> dict:
    """
    Build a declarative timeline from matched beats.
    Each shot is trimmed to max_shot_duration for pacing.
    Consecutive shots overlap by `crossfade` seconds (dissolve transition);
    the video fades in from black at the start and out at the end.
    """
    shots = []
    current_time = 0.0

    for i, match in enumerate(matches):
        # Trim clip to max duration for better pacing
        clip_duration = min(match["duration"], max_shot_duration)

        # Each crossfade overlaps this shot with the previous one
        start = current_time if i == 0 else current_time - crossfade

        shot = {
            "clip": match["matched_clip"],
            "in": 0.0,
            "out": clip_duration,
            "timeline_in": round(start, 2),
            "timeline_out": round(start + clip_duration, 2),
            "transition": "fade_in" if i == 0 else "crossfade",
            "transition_duration": edge_fade if i == 0 else crossfade,
            "beat_id": match["beat_id"],
            "beat_description": match["description"],
            "match_score": match["score"],
            "score_breakdown": match.get("score_breakdown"),
        }
        shots.append(shot)
        current_time = start + clip_duration

    timeline = {
        "total_duration": round(current_time, 2),
        "total_shots": len(shots),
        "crossfade": crossfade,
        "edge_fade": edge_fade,
        "shots": shots,
    }

    return timeline


# ─────────────────────────────────────────────
# 4. RENDER (ffmpeg)
# ─────────────────────────────────────────────

def _probe_duration(path: str) -> float:
    """Exact duration of a video file via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    return float(out.stdout.strip())


def render_video(timeline, clips_dir, output_path="output.mp4", resolution="1280x720"):
    """
    Render the timeline to a video using ffmpeg.
    Trims each clip, scales to uniform resolution, then joins shots with
    xfade crossfades and applies fade-in/fade-out at the edges.
    """
    width, height = resolution.split("x")
    crossfade = timeline.get("crossfade", 0.5)
    edge_fade = timeline.get("edge_fade", 0.5)

    # Step 1: Create trimmed + scaled clips (uniform size/fps so xfade works)
    temp_files = []
    for i, shot in enumerate(timeline["shots"]):
        temp_path = f"/tmp/shot_{i:04d}.mp4"
        clip_path = os.path.join(clips_dir, shot["clip"])

        cmd = [
            "ffmpeg", "-y",
            "-i", clip_path,
            "-ss", str(shot["in"]),
            "-t", str(shot["out"] - shot["in"]),
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "fast",
            "-an",  # no audio for now
            temp_path,
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {clip_path}:\n{result.stderr.decode()[-800:]}")
        temp_files.append(temp_path)

    # Step 2: Chain shots with xfade. Each xfade consumes `crossfade` seconds
    # of overlap, so offsets are cumulative durations minus the overlaps.
    durations = [_probe_duration(t) for t in temp_files]

    if len(temp_files) == 1:
        filter_parts = []
        last_label = "0:v"
        total = durations[0]
    else:
        filter_parts = []
        last_label = "0:v"
        elapsed = durations[0]
        for i in range(1, len(temp_files)):
            offset = max(elapsed - crossfade, 0)
            out_label = f"x{i}"
            filter_parts.append(
                f"[{last_label}][{i}:v]xfade=transition=fade:duration={crossfade}:offset={offset:.3f}[{out_label}]"
            )
            last_label = out_label
            elapsed = offset + durations[i]
        total = elapsed

    # Step 3: Fade in from black and out to black at the edges
    fade_out_start = max(total - edge_fade, 0)
    filter_parts.append(
        f"[{last_label}]fade=t=in:st=0:d={edge_fade},"
        f"fade=t=out:st={fade_out_start:.3f}:d={edge_fade}[vout]"
    )

    cmd = ["ffmpeg", "-y"]
    for temp in temp_files:
        cmd += ["-i", temp]
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed:\n{result.stderr.decode()[-800:]}")

    # Cleanup
    for temp in temp_files:
        os.remove(temp)

    return output_path


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Narrative → Video pipeline")
    parser.add_argument("--story", "-s", required=True, help="The narrative text")
    parser.add_argument("--clips_dir", "-c", default="clips", help="Clips directory")
    parser.add_argument("--embeddings", "-e", default="embeddings.json", help="Embeddings file")
    parser.add_argument("--output", "-o", default="output.mp4", help="Output video path")
    parser.add_argument("--beats", "-b", type=int, default=4, help="Number of beats")
    parser.add_argument("--max_shot", type=float, default=6.0, help="Max seconds per shot")
    parser.add_argument("--beats_file", default=None,
                        help="Skip the LLM and load beats from a JSON file "
                             "([{beat_id, description}, ...]) — for reproducible comparisons")
    parser.add_argument("--crossfade", type=float, default=0.5, help="Crossfade duration between shots (s)")
    parser.add_argument("--captions", default="captions_v2.json",
                        help="Captions file for hybrid text matching (set to '' for visual-only)")

    args = parser.parse_args()

    # Pick device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    # ── Step 1: Decompose narrative ──
    print(f"\n📖 Narrative: \"{args.story}\"")

    if args.beats_file:
        print(f"\n🧠 Step 1: Loading beats from {args.beats_file}...\n")
        with open(args.beats_file) as f:
            beats = json.load(f)
    else:
        print(f"\n🧠 Step 1: Breaking into {args.beats} beats (LLM via OpenRouter)...\n")
        beats = decompose_narrative(args.story, num_beats=args.beats)

    for beat in beats:
        print(f"   Beat {beat['beat_id']}: {beat['description']}")

    # ── Step 2: Match beats to clips ──
    print(f"\n🔍 Step 2: Matching beats to clips (CLIP)...\n")
    print(f"   Loading CLIP model...")
    model, processor = load_clip_model(device)

    matches = match_beats_to_clips(beats, args.embeddings, model, processor, device,
                                   captions_path=args.captions)

    for m in matches:
        print(f"   Beat {m['beat_id']}: {m['matched_clip']} (hybrid: {m['score']}, {m['orientation']}, {m['duration']:.1f}s)")
        print(f"            \"{m['description']}\"")
        bd = m["score_breakdown"]
        print(f"            combined={bd['combined']} visual={bd['visual_sim']} text={bd['text_score']} "
              f"cont={bd['continuity']} dur_div={bd['duration_diversity']} aspect={bd['aspect_consistency']} "
              f"time={bd['time_of_day']} (hint: {bd['beat_time_hint']})")

    # ── Step 3: Build timeline ──
    print(f"\n🎬 Step 3: Building timeline...\n")

    timeline = build_timeline(matches, max_shot_duration=args.max_shot, crossfade=args.crossfade)

    # Save timeline JSON
    timeline_path = "timeline.json"
    with open(timeline_path, "w") as f:
        json.dump(timeline, f, indent=2)
    print(f"   Timeline saved: {timeline_path}")
    print(f"   Total duration: {timeline['total_duration']}s ({timeline['total_shots']} shots)")

    # ── Step 4: Render ──
    print(f"\n🎥 Step 4: Rendering with ffmpeg...\n")

    output = render_video(timeline, args.clips_dir, args.output)

    print(f"   ✅ Video rendered: {output}")
    print(f"\n{'='*60}")
    print(f"  DONE! Open {output} to watch your narrative video.")
    print(f"{'='*60}")
    print(f"\n  Pipeline: story → {len(beats)} beats → {len(matches)} clips → timeline → mp4")
    print(f"  Edit timeline.json to change clips/timing, then re-render.")


if __name__ == "__main__":
    main()
