"""
Narrative Video Synthesis — Multi-Index Retrieval
==================================================
Builds multiple search indexes over the clip pool and compares them:

1. CLIP visual index   — image embeddings from extract_embeddings.py
2. Keyword index       — inverted index over LLM-generated captions
3. Caption semantic    — CLIP text embeddings of the captions

Usage:
    export OPENROUTER_API_KEY="sk-or-v1-YOUR_KEY"

    # Generate captions for all clips (OpenRouter vision API) → captions.json
    python multi_index.py caption

    # Compare all 3 retrieval methods side by side for a query
    python multi_index.py search -q "busy city street at night"

    # Run evaluation over a set of test queries
    python multi_index.py eval
"""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import requests
from PIL import Image

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
VISION_MODEL = "openai/gpt-4o-mini"

CAPTION_PROMPT = (
    "You are indexing a video clip for a stock-footage search engine. "
    "The images below are frames sampled from the START, MIDDLE, and END of the same clip, in order. "
    "Use the differences between frames to judge motion. "
    "Respond ONLY with JSON, no other text, in exactly this format:\n"
    "{\n"
    '  "caption": "one concrete sentence describing what the camera sees across the clip",\n'
    '  "keywords": ["5-10", "lowercase", "search", "keywords"],\n'
    '  "objects": ["main", "visible", "objects", "and", "subjects"],\n'
    '  "scene_type": "one of: street, market, beach, harbor, park, building, interior, aerial, nature, crowd, transit, other",\n'
    '  "time_of_day": "one of: dawn, morning, midday, afternoon, evening, night, unknown",\n'
    '  "mood": "1-3 lowercase words, e.g. calm, busy, tense, cheerful",\n'
    '  "camera_motion": "one of: static, pan, tilt, zoom, tracking, handheld, aerial, unknown"\n'
    "}\n"
    "Every field is REQUIRED. Never leave a field empty; use \"unknown\" or \"other\" if unsure."
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with",
    "is", "are", "was", "were", "by", "for", "as", "it", "its", "from",
    "this", "that", "there", "into", "over", "under", "up", "down",
}


# ─────────────────────────────────────────────
# CAPTION GENERATION (OpenRouter vision API)
# ─────────────────────────────────────────────

def extract_sample_frames(video_path: str, num_frames: int = 3) -> list[Image.Image]:
    """Extract evenly spaced frames (start/middle/end) as PIL Images.

    Multiple frames let the vision model see motion and scene change —
    camera_motion in particular is impossible to judge from one frame.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
    positions = [
        min(int(total_frames * (i + 0.5) / num_frames), total_frames - 1)
        for i in range(num_frames)
    ]
    frames = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def frame_to_data_url(image: Image.Image, max_side: int = 512) -> str:
    """Downscale a frame and encode it as a base64 JPEG data URL."""
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def caption_frames(api_key: str, data_urls: list[str]) -> dict:
    """Ask the vision model for structured metadata for one clip's frames."""
    content_parts = [{"type": "text", "text": CAPTION_PROMPT}]
    content_parts += [
        {"type": "image_url", "image_url": {"url": url}} for url in data_urls
    ]
    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": VISION_MODEL,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.2,
        },
        timeout=120,
    )
    if response.status_code != 200:
        raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")

    content = response.json()["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    parsed = json.loads(content)

    result = {
        "caption": parsed["caption"],
        "keywords": [k.lower() for k in parsed.get("keywords", [])],
        "objects": [o.lower() for o in parsed.get("objects", [])],
        "scene_type": str(parsed.get("scene_type", "other")).lower() or "other",
        "time_of_day": str(parsed.get("time_of_day", "unknown")).lower() or "unknown",
        "mood": str(parsed.get("mood", "unknown")).lower() or "unknown",
        "camera_motion": str(parsed.get("camera_motion", "unknown")).lower() or "unknown",
    }
    for field in ("caption", "scene_type", "time_of_day", "mood", "camera_motion"):
        if not result[field]:
            raise ValueError(f"Model returned empty '{field}'")
    if not result["keywords"]:
        raise ValueError("Model returned no keywords")
    return result


def caption_one_clip(api_key: str, clips_dir: str, clip: dict) -> dict:
    """Caption a single clip, with one retry on failure."""
    filepath = os.path.join(clips_dir, clip["filename"])
    frames = extract_sample_frames(filepath)
    if not frames:
        return None
    data_urls = [frame_to_data_url(f) for f in frames]

    last_err = None
    for _ in range(2):
        try:
            result = caption_frames(api_key, data_urls)
            return {
                "shot_id": clip["shot_id"],
                "filename": clip["filename"],
                "duration": clip["duration"],
                **result,
            }
        except Exception as e:
            last_err = e
    print(f"  ⚠️  Failed: {clip['filename']} ({last_err})")
    return None


def run_caption(args):
    """Generate captions for every clip and save captions.json."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY environment variable first!")

    with open(args.metadata) as f:
        clips = json.load(f)["clips"]

    if args.limit:
        # Spread the sample across the pool rather than taking the first N
        step = max(1, len(clips) // args.limit)
        clips = clips[::step][: args.limit]

    print(f"\n📝 Captioning {len(clips)} clips via OpenRouter ({VISION_MODEL})\n")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(caption_one_clip, api_key, args.clips_dir, clip): clip
            for clip in clips
        }
        for future in as_completed(futures):
            entry = future.result()
            if entry is None:
                continue
            results.append(entry)
            print(f"  ✓ [{len(results)}/{len(clips)}] {entry['filename']}")
            print(f"      \"{entry['caption']}\"")

    results.sort(key=lambda e: e["shot_id"])

    # Embed captions with CLIP's text encoder so search doesn't recompute them
    print(f"\n  Embedding {len(results)} captions with CLIP text encoder...")
    model, processor, device = load_clip()
    for entry in results:
        entry["caption_embedding"] = get_text_embedding(
            model, processor, entry["caption"], device
        ).tolist()

    with open(args.output, "w") as f:
        json.dump({
            "vision_model": VISION_MODEL,
            "embedding_model": "openai/clip-vit-base-patch32",
            "total_clips": len(results),
            "clips": results,
        }, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Captioned {len(results)}/{len(clips)} clips")
    print(f"  Saved: {args.output}")
    print(f"{'='*60}")
    print(f"\n✅ Done! Try: python multi_index.py search -q \"busy city street at night\"")


# ─────────────────────────────────────────────
# CLIP MODEL (shared by visual + caption search)
# ─────────────────────────────────────────────

def load_clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor, device


def get_text_embedding(model, processor, text: str, device: str) -> np.ndarray:
    import torch

    inputs = processor(
        text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(device)
    with torch.no_grad():
        raw = model.get_text_features(**inputs)
        if isinstance(raw, torch.Tensor):
            emb = raw
        elif hasattr(raw, "pooler_output"):
            emb = raw.pooler_output
        else:
            emb = raw[0]
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


# ─────────────────────────────────────────────
# THE THREE RETRIEVAL METHODS
# ─────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", text.lower()) if t not in STOPWORDS]


def search_clip_visual(query: str, embeddings_path: str, model, processor, device):
    """Method 1: CLIP text query vs. image embeddings."""
    with open(embeddings_path) as f:
        clips = json.load(f)["clips"]
    q = get_text_embedding(model, processor, query, device)
    scored = [
        (c["filename"], float(np.dot(q, np.array(c["embedding"])))) for c in clips
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def search_keyword(query: str, captions: list[dict]):
    """Method 2: TF-IDF keyword match over captions + keyword lists."""
    docs = {}
    for c in captions:
        extra_terms = c.get("objects", []) + [
            c.get("scene_type", ""), c.get("time_of_day", ""), c.get("mood", ""),
        ]
        docs[c["filename"]] = Counter(
            tokenize(c["caption"])
            + [t for kw in c["keywords"] for t in tokenize(kw)]
            + [t for term in extra_terms for t in tokenize(term)]
        )

    df = defaultdict(int)
    for terms in docs.values():
        for term in terms:
            df[term] += 1
    n_docs = len(docs)

    q_terms = tokenize(query)
    scored = []
    for filename, terms in docs.items():
        score = sum(
            terms[t] * math.log(1 + n_docs / df[t]) for t in q_terms if t in terms
        )
        scored.append((filename, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def search_caption_semantic(query: str, captions: list[dict], model, processor, device):
    """Method 3: CLIP text query vs. CLIP-embedded captions."""
    q = get_text_embedding(model, processor, query, device)
    scored = [
        (c["filename"], float(np.dot(q, np.array(c["caption_embedding"]))))
        for c in captions
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def normalize_scores(scored: list[tuple[str, float]]) -> dict[str, float]:
    """Min-max normalize one ranked list into a filename -> score map."""
    if not scored:
        return {}
    values = [score for _, score in scored]
    lo, hi = min(values), max(values)
    if hi == lo:
        return {filename: 0.0 for filename, _ in scored}
    return {filename: (score - lo) / (hi - lo) for filename, score in scored}


def search_hybrid(query: str, args, captions: list[dict], model, processor, device):
    """Blend visual, caption-semantic, and keyword signals after score normalization."""
    visual = search_clip_visual(query, args.embeddings, model, processor, device)
    keyword = search_keyword(query, captions)
    caption = search_caption_semantic(query, captions, model, processor, device)

    visual_norm = normalize_scores(visual)
    keyword_norm = normalize_scores(keyword)
    caption_norm = normalize_scores(caption)
    filenames = {c["filename"] for c in captions}

    scored = []
    for filename in filenames:
        score = (
            0.45 * visual_norm.get(filename, 0.0)
            + 0.35 * caption_norm.get(filename, 0.0)
            + 0.20 * keyword_norm.get(filename, 0.0)
        )
        scored.append((filename, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def run_all_methods(query: str, args, model, processor, device):
    with open(args.captions) as f:
        captions = json.load(f)["clips"]
    caption_by_file = {c["filename"]: c["caption"] for c in captions}

    return {
        "CLIP": search_clip_visual(query, args.embeddings, model, processor, device),
        "keyword": search_keyword(query, captions),
        "caption": search_caption_semantic(query, captions, model, processor, device),
        "hybrid": search_hybrid(query, args, captions, model, processor, device),
    }, caption_by_file


def run_search(args):
    """Compare all 3 retrieval methods side by side for one query."""
    print(f"\n🔍 Query: \"{args.query}\"\n")
    print("  Loading CLIP model...")
    model, processor, device = load_clip()

    results, caption_by_file = run_all_methods(args.query, args, model, processor, device)

    for method, scored in results.items():
        print(f"\n  ── {method} ── top {args.top}")
        print(f"  {'Rank':<6}{'Score':<10}{'Clip'}")
        print(f"  {'─'*6}{'─'*10}{'─'*44}")
        for rank, (filename, score) in enumerate(scored[: args.top], 1):
            print(f"  {rank:<6}{score:<10.4f}{filename}")
            print(f"  {'':<16}\"{caption_by_file.get(filename, '?')[:70]}\"")

    # Agreement between methods (overlap of top-N sets)
    names = list(results)
    tops = {m: {f for f, _ in results[m][: args.top]} for m in names}
    print(f"\n  ── Method agreement (top-{args.top} overlap) ──")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = tops[names[i]] & tops[names[j]]
            print(f"  {names[i]} ∩ {names[j]}: {len(inter)}/{args.top} {sorted(inter) if inter else ''}")

    print(f"\n✅ Done!")


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def run_eval(args):
    """Compare retrieval methods across benchmark queries with relevance labels."""
    with open(args.benchmark) as f:
        benchmark = json.load(f)
    eval_queries = benchmark["queries"] if isinstance(benchmark, dict) else benchmark

    print(f"\n📊 Evaluating 3 retrieval methods on {len(eval_queries)} benchmark queries\n")
    print(f"  Benchmark: {args.benchmark}")
    print("  Loading CLIP model...")
    model, processor, device = load_clip()

    metrics = defaultdict(lambda: {"recall@3": [], "recall@5": [], "mrr": []})
    by_type = defaultdict(lambda: defaultdict(lambda: {"recall@3": [], "recall@5": [], "mrr": []}))
    by_qtype = defaultdict(lambda: defaultdict(lambda: {"recall@3": [], "recall@5": [], "mrr": []}))
    per_query = []

    for item in eval_queries:
        query = item["query"]
        relevant = set(item["relevant_clips"])
        if not relevant:
            raise ValueError(f"Benchmark query has no relevant clips: {query}")

        results, _ = run_all_methods(query, args, model, processor, device)
        print(f"\n  \"{query}\"")
        row = {
            "id": item.get("id", query),
            "query": query,
            "difficulty": item.get("difficulty", "unknown"),
            "type": item.get("query_type", "unknown"),
            "relevant_count": len(relevant),
            "methods": {},
        }
        for method, scored in results.items():
            ranked = [filename for filename, _ in scored]
            top3 = set(ranked[:3])
            top5 = set(ranked[:5])
            first_rank = next((i + 1 for i, filename in enumerate(ranked) if filename in relevant), None)
            result = {
                "recall@3": 1.0 if top3 & relevant else 0.0,
                "recall@5": 1.0 if top5 & relevant else 0.0,
                "mrr": 1.0 / first_rank if first_rank else 0.0,
                "first_relevant_rank": first_rank,
                "top1": ranked[0],
                "top5_hits": len(top5 & relevant),
            }
            row["methods"][method] = result
            for metric in ("recall@3", "recall@5", "mrr"):
                metrics[method][metric].append(result[metric])
                by_type[row["difficulty"]][method][metric].append(result[metric])
                by_qtype[row["type"]][method][metric].append(result[metric])
            print(
                f"    {method:<8} R@3={result['recall@3']:.0f} "
                f"R@5={result['recall@5']:.0f} MRR={result['mrr']:.3f} "
                f"first_rel={result['first_relevant_rank']} top1={result['top1']}"
            )
        per_query.append(row)

    print(f"\n{'='*60}")
    print(f"  OVERALL METRICS")
    print(f"{'='*60}")
    for method, values in metrics.items():
        print(
            f"  {method:<8} "
            f"Recall@3={np.mean(values['recall@3']):.3f} "
            f"Recall@5={np.mean(values['recall@5']):.3f} "
            f"MRR={np.mean(values['mrr']):.3f}"
        )

    print(f"\n{'='*60}")
    print(f"  BY DIFFICULTY")
    print(f"{'='*60}")
    for difficulty in sorted(by_type):
        print(f"  {difficulty}")
        for method, values in by_type[difficulty].items():
            print(
                f"    {method:<8} "
                f"Recall@3={np.mean(values['recall@3']):.3f} "
                f"Recall@5={np.mean(values['recall@5']):.3f} "
                f"MRR={np.mean(values['mrr']):.3f}"
            )

    print(f"\n{'='*60}")
    print(f"  BY QUERY TYPE")
    print(f"{'='*60}")
    for qtype in sorted(by_qtype):
        print(f"  {qtype} (n={len(next(iter(by_qtype[qtype].values()))['mrr'])})")
        for method, values in by_qtype[qtype].items():
            print(
                f"    {method:<8} "
                f"Recall@3={np.mean(values['recall@3']):.3f} "
                f"Recall@5={np.mean(values['recall@5']):.3f} "
                f"MRR={np.mean(values['mrr']):.3f}"
            )

    if args.details:
        with open(args.details, "w") as f:
            json.dump(per_query, f, indent=2)
        print(f"\n  Wrote per-query details: {args.details}")
    print(f"\n✅ Done!")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-index retrieval over the clip pool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cap = sub.add_parser("caption", help="Generate captions via OpenRouter vision API")
    p_cap.add_argument("--clips_dir", "-c", default="clips")
    p_cap.add_argument("--metadata", "-m", default="clips_metadata.json")
    p_cap.add_argument("--output", "-o", default="captions.json")
    p_cap.add_argument("--workers", "-w", type=int, default=8)
    p_cap.add_argument("--limit", "-l", type=int, default=None,
                       help="Caption only N clips (evenly sampled) — for testing prompt changes")

    p_search = sub.add_parser("search", help="Compare all 3 retrieval methods for a query")
    p_search.add_argument("--query", "-q", required=True)
    p_search.add_argument("--embeddings", "-e", default="embeddings.json")
    p_search.add_argument("--captions", default="captions.json")
    p_search.add_argument("--top", "-t", type=int, default=5)

    p_eval = sub.add_parser("eval", help="Evaluate methods over a fixed query set")
    p_eval.add_argument("--embeddings", "-e", default="embeddings.json")
    p_eval.add_argument("--captions", default="captions.json")
    p_eval.add_argument("--benchmark", "-b", default="benchmark.json")
    p_eval.add_argument("--details", default="eval_details.json")
    p_eval.add_argument("--top", "-t", type=int, default=5)

    args = parser.parse_args()

    if args.command == "caption":
        run_caption(args)
    elif args.command == "search":
        run_search(args)
    elif args.command == "eval":
        run_eval(args)


if __name__ == "__main__":
    main()
