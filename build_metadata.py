"""
Narrative Video Synthesis — Step 2: Build Clip Metadata
========================================================
For stock clips (each clip = one shot), this script:
1. Reads each .mp4 in the clips/ folder
2. Extracts metadata (duration, resolution, fps)
3. Assigns a shot_id to each
4. Saves clips_metadata.json

Usage:
    python build_metadata.py --clips_dir clips --output clips_metadata.json
"""

import json
import os
import argparse
import cv2


def get_video_metadata(video_path: str) -> dict:
    """Extract metadata from a video file using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"  ⚠️  Could not open: {video_path}")
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        "duration": round(duration, 3),
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "frame_count": frame_count,
    }


def build_metadata(clips_dir: str, output_path: str):
    """Build metadata JSON for all clips in a directory."""
    
    # Find all mp4 files
    clip_files = sorted([f for f in os.listdir(clips_dir) if f.lower().endswith(".mp4")])
    
    if not clip_files:
        print(f"No .mp4 files found in {clips_dir}/")
        return
    
    print(f"\n📂 Found {len(clip_files)} clips in {clips_dir}/\n")
    
    clips_metadata = []
    total_duration = 0
    
    for i, filename in enumerate(clip_files):
        shot_id = f"shot_{i:04d}"
        filepath = os.path.join(clips_dir, filename)
        
        meta = get_video_metadata(filepath)
        if meta is None:
            continue
        
        clip_entry = {
            "shot_id": shot_id,
            "filename": filename,
            "source_in": 0.0,
            "source_out": meta["duration"],
            "duration": meta["duration"],
            "fps": meta["fps"],
            "width": meta["width"],
            "height": meta["height"],
            "frame_count": meta["frame_count"],
        }
        
        clips_metadata.append(clip_entry)
        total_duration += meta["duration"]
        
        print(f"  ✓ {shot_id}: {filename}")
        print(f"      {meta['width']}x{meta['height']} | {meta['fps']}fps | {meta['duration']:.1f}s")
    
    # Save metadata
    output_data = {
        "clips_dir": clips_dir,
        "total_clips": len(clips_metadata),
        "total_duration_sec": round(total_duration, 1),
        "clips": clips_metadata,
    }
    
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    # Summary
    avg_dur = total_duration / len(clips_metadata) if clips_metadata else 0
    print(f"\n{'='*60}")
    print(f"  CLIP POOL SUMMARY")
    print(f"{'='*60}")
    print(f"  Total clips:     {len(clips_metadata)}")
    print(f"  Total duration:  {total_duration:.1f}s ({total_duration/60:.1f} min)")
    print(f"  Avg clip length: {avg_dur:.1f}s")
    print(f"  Metadata saved:  {output_path}")
    print(f"{'='*60}")
    
    print(f"\n✅ Done! Next step: run embedding extraction on these clips.")


def main():
    parser = argparse.ArgumentParser(description="Build metadata for clip pool")
    parser.add_argument("--clips_dir", "-c", default="clips", help="Directory containing .mp4 clips")
    parser.add_argument("--output", "-o", default="clips_metadata.json", help="Output metadata file")
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.clips_dir):
        print(f"Error: Directory not found: {args.clips_dir}")
        return
    
    build_metadata(args.clips_dir, args.output)


if __name__ == "__main__":
    main()
