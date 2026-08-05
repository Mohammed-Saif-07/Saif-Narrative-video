"""Compute global quality metrics for a rendered narrative video timeline."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(normalize(a), normalize(b)))


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def load_visual_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    data = load_json(path)
    return {
        item["filename"]: normalize(np.array(item["embedding"], dtype=np.float32))
        for item in data["clips"]
    }


def load_captions(path: str | Path) -> dict[str, dict[str, Any]]:
    if not path or not os.path.exists(path):
        return {}
    data = load_json(path)
    return {item["filename"]: item for item in data.get("clips", [])}


def get_text_embedding(text: str, device: str | None = None) -> np.ndarray:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if device is None:
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    inputs = processor(
        text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(device)
    with torch.no_grad():
        raw = model.get_text_features(**inputs)
    if not isinstance(raw, torch.Tensor):
        if hasattr(raw, "pooler_output"):
            raw = raw.pooler_output
        else:
            raw = raw[0]
    emb = raw / raw.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def probe_video_duration(path: str | Path) -> float | None:
    if not path:
        return None
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return float(result.stdout.strip())


def selected_shot_embeddings(
    timeline: dict[str, Any], embeddings: dict[str, np.ndarray]
) -> tuple[list[np.ndarray], list[str]]:
    vectors = []
    missing = []
    for shot in timeline.get("shots", []):
        filename = shot["clip"]
        if filename not in embeddings:
            missing.append(filename)
            continue
        vectors.append(embeddings[filename])
    return vectors, missing


def timeline_narrative_text(timeline: dict[str, Any]) -> str:
    descriptions = [
        str(shot.get("beat_description", "")).strip()
        for shot in timeline.get("shots", [])
        if str(shot.get("beat_description", "")).strip()
    ]
    return " ".join(descriptions)


def temporal_coherence(vectors: list[np.ndarray]) -> float:
    if len(vectors) <= 1:
        return 1.0
    values = [cosine(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)]
    return float(np.mean(values))


def narrative_alignment(narrative_embedding: np.ndarray, vectors: list[np.ndarray]) -> float:
    if not vectors:
        return 0.0
    mean_video = normalize(np.mean(np.stack(vectors), axis=0))
    return cosine(narrative_embedding, mean_video)


def duration_alignment(narration_duration: float, video_duration: float) -> float:
    if narration_duration <= 0 or video_duration <= 0:
        return 0.0
    denom = max(narration_duration, video_duration)
    return clip01(1.0 - abs(narration_duration - video_duration) / denom)


def diversity(vectors: list[np.ndarray]) -> float:
    if len(vectors) <= 1:
        return 0.0
    similarities = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            similarities.append((cosine(vectors[i], vectors[j]) + 1.0) / 2.0)
    return clip01(1.0 - float(np.mean(similarities)))


def compute_metrics(
    timeline: dict[str, Any],
    embeddings: dict[str, np.ndarray],
    narrative_text: str,
    narration_duration: float,
    video_duration: float,
) -> dict[str, float]:
    vectors, missing = selected_shot_embeddings(timeline, embeddings)
    if missing:
        raise ValueError(f"Missing embeddings for clips: {', '.join(missing)}")
    if not vectors:
        raise ValueError("Timeline has no shots with embeddings")

    narrative_embedding = get_text_embedding(narrative_text)

    tc = temporal_coherence(vectors)
    nva = narrative_alignment(narrative_embedding, vectors)
    da = duration_alignment(narration_duration, video_duration)
    div = diversity(vectors)
    composite = (
        0.30 * clip01(nva)
        + 0.25 * clip01(tc)
        + 0.25 * da
        + 0.20 * div
    )

    return {
        "temporal_coherence": tc,
        "narrative_to_video_alignment": nva,
        "duration_alignment": da,
        "diversity": div,
        "composite_score": composite,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    timeline = load_json(args.timeline)
    embeddings = load_visual_embeddings(args.embeddings)
    captions = load_captions(args.captions)

    narrative_text = args.narrative or timeline_narrative_text(timeline)
    if not narrative_text:
        raise ValueError("Provide --narrative or use a timeline with beat_description fields")

    video_duration = (
        probe_video_duration(args.video)
        if args.video
        else float(timeline.get("total_duration", 0.0))
    )
    narration_duration = (
        args.narration_duration
        if args.narration_duration is not None
        else float(timeline.get("total_duration", video_duration))
    )

    metrics = compute_metrics(
        timeline=timeline,
        embeddings=embeddings,
        narrative_text=narrative_text,
        narration_duration=narration_duration,
        video_duration=video_duration,
    )

    return {
        "timeline": str(args.timeline),
        "video": str(args.video) if args.video else None,
        "embeddings": str(args.embeddings),
        "captions": str(args.captions) if args.captions else None,
        "shot_count": len(timeline.get("shots", [])),
        "clips": [shot["clip"] for shot in timeline.get("shots", [])],
        "timeline_duration": timeline.get("total_duration"),
        "video_duration": video_duration,
        "narration_duration": narration_duration,
        "narrative_source": "argument" if args.narrative else "timeline_beat_descriptions",
        "caption_records_loaded": len(captions),
        "metrics": metrics,
        "weights": {
            "narrative_to_video_alignment": 0.30,
            "temporal_coherence": 0.25,
            "duration_alignment": 0.25,
            "diversity": 0.20,
        },
        "limitations": [
            "Duration alignment uses timeline duration as the narration duration when no narration duration is supplied.",
            "The metric uses stored whole-clip embeddings, not embeddings of the exact trimmed ranges.",
            "Cosine scores depend on the CLIP embedding space and should be compared within the same corpus and model.",
        ],
    }


def print_report(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    print("Video quality metrics")
    print(f"Timeline: {report['timeline']}")
    if report["video"]:
        print(f"Video: {report['video']}")
    print(f"Shots: {report['shot_count']}")
    print(f"Video duration: {report['video_duration']:.3f}s")
    print(f"Narration duration: {report['narration_duration']:.3f}s")
    print("")
    print(f"{'Metric':<34}{'Score':>10}")
    print(f"{'Temporal coherence':<34}{metrics['temporal_coherence']:>10.4f}")
    print(f"{'Narrative-to-video alignment':<34}{metrics['narrative_to_video_alignment']:>10.4f}")
    print(f"{'Duration alignment':<34}{metrics['duration_alignment']:>10.4f}")
    print(f"{'Diversity':<34}{metrics['diversity']:>10.4f}")
    print(f"{'Composite score':<34}{metrics['composite_score']:>10.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute global quality metrics for a timeline JSON file"
    )
    parser.add_argument("timeline", help="Path to timeline JSON")
    parser.add_argument("--video", default=None, help="Rendered MP4 path for measured duration")
    parser.add_argument("--embeddings", default="embeddings.json", help="Visual embeddings JSON")
    parser.add_argument("--captions", default="captions_v2.json", help="Captions JSON")
    parser.add_argument("--narrative", default=None, help="Full narrative text")
    parser.add_argument(
        "--narration-duration",
        type=float,
        default=None,
        help="Narration duration in seconds; defaults to timeline total_duration",
    )
    parser.add_argument(
        "--output",
        default="video_quality_report.json",
        help="Output JSON report path",
    )
    args = parser.parse_args()

    report = build_report(args)
    print_report(report)

    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print("")
    print(f"Report written: {args.output}")


if __name__ == "__main__":
    main()
