"""
Compare CLIP visual search results between two embedding files
(e.g. old middle-frame embeddings vs new multi-frame averaged embeddings).

Usage:
    # Print top-5 for the standard test queries against one embeddings file
    python compare_search.py --embeddings embeddings.json

    # Side-by-side diff of two embedding files
    python compare_search.py --embeddings embeddings_old.json --compare embeddings.json
"""

import argparse
import json

import numpy as np

TEST_QUERIES = [
    "boats in a harbor by the sea",
    "busy street market with vendors and pedestrians",
    "people walking on a rainy street with umbrellas",
    "city skyline at night with illuminated buildings",
    "a quiet peaceful street in the early morning",
]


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


def get_text_embedding(model, processor, text, device):
    import torch

    inputs = processor(
        text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(device)
    with torch.no_grad():
        raw = model.get_text_features(**inputs)
        emb = raw if isinstance(raw, torch.Tensor) else getattr(raw, "pooler_output", raw[0])
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def top_k(query_emb, clips, k=5):
    scored = [
        (c["filename"], float(np.dot(query_emb, np.array(c["embedding"]))))
        for c in clips
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", "-e", default="embeddings.json")
    parser.add_argument("--compare", "-c", default=None,
                        help="Second embeddings file to compare against")
    parser.add_argument("--top", "-t", type=int, default=5)
    parser.add_argument("--save", "-s", default=None, help="Save results as JSON")
    args = parser.parse_args()

    with open(args.embeddings) as f:
        clips_a = json.load(f)["clips"]
    clips_b = None
    if args.compare:
        with open(args.compare) as f:
            clips_b = json.load(f)["clips"]

    model, processor, device = load_clip()

    results = {}
    for query in TEST_QUERIES:
        q = get_text_embedding(model, processor, query, device)
        res_a = top_k(q, clips_a, args.top)
        results[query] = {"a": res_a}
        print(f"\nQuery: \"{query}\"")
        if clips_b is None:
            for rank, (fn, score) in enumerate(res_a, 1):
                print(f"  {rank}. {score:.4f}  {fn}")
        else:
            res_b = top_k(q, clips_b, args.top)
            results[query]["b"] = res_b
            set_a = {fn for fn, _ in res_a}
            set_b = {fn for fn, _ in res_b}
            print(f"  {'OLD (' + args.embeddings + ')':<52} NEW ({args.compare})")
            for (fa, sa), (fb, sb) in zip(res_a, res_b):
                marker = " " if fb in set_a else "*"
                print(f"  {sa:.4f} {fa:<44} {sb:.4f} {fb} {marker}")
            print(f"  overlap: {len(set_a & set_b)}/{args.top}  (* = new entry)")

    if args.save:
        with open(args.save, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved: {args.save}")


if __name__ == "__main__":
    main()
