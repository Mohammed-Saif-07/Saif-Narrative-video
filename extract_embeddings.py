"""
Narrative Video Synthesis — Step 3: Extract CLIP Embeddings
============================================================
For each clip in the pool, this script:
1. Extracts N evenly spaced frames (default 5) across the clip
2. Runs each through CLIP and averages the embeddings (then re-normalizes),
   so clips with motion/scene change are represented by their whole content,
   not just whatever happens to be in the middle frame
3. Saves all embeddings + metadata to a single file

After this, you can query "busy city street" and find the closest clip.

Usage:
    python extract_embeddings.py --clips_dir clips --metadata clips_metadata.json --output embeddings.json
    python extract_embeddings.py --clips_dir clips --metadata clips_metadata.json -q "busy city street at night"
    python extract_embeddings.py --num_frames 3   # fewer frames, faster
"""

import json
import os
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


def load_clip_model(device: str):
    """Load the CLIP model and processor."""
    print("  Loading CLIP model (first time will download ~600MB)...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = model.to(device)
    model.eval()
    print(f"  ✓ CLIP loaded on {device}\n")
    return model, processor


def extract_frames(video_path: str, num_frames: int = 5) -> list[Image.Image]:
    """Extract num_frames evenly spaced frames from a video as PIL Images.

    Frames are sampled at the centers of num_frames equal segments
    (e.g. for 5 frames: 10%, 30%, 50%, 70%, 90%), which avoids the
    often-black/fading first and last frames.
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


def _to_tensor(output):
    """Handle both old (Tensor) and new (BaseModelOutput) return types."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output[0]


def get_clip_embedding(model, processor, frames: list[Image.Image], device: str) -> list:
    """Get the averaged CLIP embedding for a clip's frames.

    Each frame is embedded and L2-normalized, the embeddings are averaged,
    and the mean is re-normalized so cosine similarity via dot product
    still works downstream.
    """
    inputs = processor(images=frames, return_tensors="pt").to(device)

    with torch.no_grad():
        raw = model.get_image_features(**inputs)
        embeddings = _to_tensor(raw)

    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    mean = embeddings.mean(dim=0)
    mean = mean / mean.norm()
    return mean.cpu().numpy().tolist()


def get_text_embedding(model, processor, text: str, device: str) -> list:
    """Get CLIP embedding for a text query. Returns a list of floats."""
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        raw = model.get_text_features(**inputs)
        embedding = _to_tensor(raw)

    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.cpu().numpy()[0].tolist()


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    parser = argparse.ArgumentParser(description="Extract CLIP embeddings from video clips")
    parser.add_argument("--clips_dir", "-c", default="clips", help="Directory with .mp4 clips")
    parser.add_argument("--metadata", "-m", default="clips_metadata.json", help="Metadata JSON from build_metadata.py")
    parser.add_argument("--output", "-o", default="embeddings.json", help="Output file for embeddings")
    parser.add_argument("--test_query", "-q", default=None, help="Optional: test a text query after extraction")
    parser.add_argument("--num_frames", "-n", type=int, default=5, help="Frames sampled per clip (evenly spaced)")

    args = parser.parse_args()

    with open(args.metadata) as f:
        meta = json.load(f)

    clips = meta["clips"]
    print(f"\n🎬 Extracting CLIP embeddings for {len(clips)} clips\n")

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model, processor = load_clip_model(device)

    embeddings_data = []

    for clip in clips:
        filepath = os.path.join(args.clips_dir, clip["filename"])

        frames = extract_frames(filepath, num_frames=args.num_frames)
        if not frames:
            print(f"  ⚠️  Skipping {clip['filename']} (could not read frames)")
            continue

        embedding = get_clip_embedding(model, processor, frames, device)

        embeddings_data.append({
            "shot_id": clip["shot_id"],
            "filename": clip["filename"],
            "duration": clip["duration"],
            "width": clip.get("width"),
            "height": clip.get("height"),
            "num_frames_sampled": len(frames),
            "embedding": embedding,
        })

        print(f"  ✓ {clip['shot_id']}: {clip['filename']} → {len(frames)} frames → {len(embedding)}-dim vector")

    with open(args.output, "w") as f:
        json.dump({
            "model": "openai/clip-vit-base-patch32",
            "frames_per_clip": args.num_frames,
            "embedding_dim": len(embeddings_data[0]["embedding"]) if embeddings_data else 0,
            "total_clips": len(embeddings_data),
            "clips": embeddings_data,
        }, f)

    print(f"\n  📄 Embeddings saved to {args.output}")
    print(f"     ({len(embeddings_data)} clips × {len(embeddings_data[0]['embedding'])}-dim)")

    if args.test_query:
        print(f"\n🔍 Testing query: \"{args.test_query}\"\n")

        query_emb = get_text_embedding(model, processor, args.test_query, device)

        results = []
        for clip_data in embeddings_data:
            sim = cosine_similarity(query_emb, clip_data["embedding"])
            results.append((clip_data["filename"], sim))

        results.sort(key=lambda x: x[1], reverse=True)

        print(f"  {'Rank':<6} {'Score':<8} {'Clip'}")
        print(f"  {'─'*6} {'─'*8} {'─'*40}")
        for rank, (filename, score) in enumerate(results[:5], 1):
            print(f"  {rank:<6} {score:.4f}   {filename}")

    print(f"\n✅ Done! Your clips are now searchable by text.")
    print(f"   Try: python extract_embeddings.py -q \"busy city at night\"")


if __name__ == "__main__":
    main()
