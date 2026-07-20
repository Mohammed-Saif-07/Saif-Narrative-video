"""
Narrative Video Synthesis shot detection pipeline.

This script takes a video, detects cuts (scene changes),
and splits it into individual shots with metadata.

Usage:
    python shot_detection.py --input video.mp4 --output_dir shots/

What it does:
    1. Detects scene boundaries (cuts) using PySceneDetect
    2. Splits the video into individual shot clips
    3. Saves metadata JSON for each shot (timestamps, duration, shot_id)
    4. Generates a summary report

This is Week 2, Step 1 of the narrative video pipeline.
"""

import json
import os
import argparse
import subprocess
from pathlib import Path

from scenedetect import open_video, SceneManager, ContentDetector


def detect_scenes(video_path: str, threshold: float = 27.0):
    """
    Detect scene boundaries (cuts) in a video.
    
    Args:
        video_path: Path to the input video file
        threshold: Sensitivity for cut detection (lower = more sensitive)
                   Default 27.0 works well for most content.
                   Try 20-25 for subtle transitions, 30-35 for obvious hard cuts only.
    
    Returns:
        List of (start_time, end_time) tuples for each detected shot
    """
    video = open_video(video_path)
    scene_manager = SceneManager()
    
    # ContentDetector finds cuts by measuring how much the image changes frame-to-frame
    # Big change = a cut happened
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    
    # Process the entire video
    scene_manager.detect_scenes(video)
    
    # Get the list of scenes (each scene = one shot between two cuts)
    scene_list = scene_manager.get_scene_list()
    
    return scene_list


def split_video_into_shots(video_path: str, scene_list, output_dir: str):
    """
    Split the video into individual shot files using ffmpeg.
    Also saves metadata JSON for each shot.
    
    Args:
        video_path: Path to input video
        scene_list: List of (start, end) timecodes from detect_scenes()
        output_dir: Directory to save shot clips + metadata
    """
    os.makedirs(output_dir, exist_ok=True)
    
    shots_metadata = []
    
    for i, (start_time, end_time) in enumerate(scene_list):
        shot_id = f"shot_{i:04d}"
        shot_filename = f"{shot_id}.mp4"
        shot_path = os.path.join(output_dir, shot_filename)
        
        # Calculate duration
        start_sec = start_time.seconds
        end_sec = end_time.seconds
        duration_sec = end_sec - start_sec
        
        # Use ffmpeg to extract the shot (fast, no re-encoding)
        cmd = [
            "ffmpeg", "-y",              # overwrite if exists
            "-i", video_path,            # input video
            "-ss", str(start_sec),       # start time
            "-to", str(end_sec),         # end time
            "-c", "copy",                # no re-encoding (fast!)
            "-avoid_negative_ts", "1",
            shot_path
        ]
        
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed on {video_path} ({start_sec:.3f}-{end_sec:.3f}s):\n"
                f"{result.stderr.decode()[-800:]}"
            )
        
        # Build metadata for this shot
        shot_meta = {
            "shot_id": shot_id,
            "source_file": os.path.basename(video_path),
            "source_in": round(start_sec, 3),
            "source_out": round(end_sec, 3),
            "duration": round(duration_sec, 3),
            "shot_file": shot_filename,
        }
        
        shots_metadata.append(shot_meta)
        print(f"  {shot_id}: {start_sec:.1f}s to {end_sec:.1f}s ({duration_sec:.1f}s)")
    
    # Save all metadata to a single JSON file
    meta_path = os.path.join(output_dir, "shots_metadata.json")
    with open(meta_path, "w") as f:
        json.dump({
            "source_video": os.path.basename(video_path),
            "total_shots": len(shots_metadata),
            "shots": shots_metadata
        }, f, indent=2)
    
    print(f"\n  Metadata saved to {meta_path}")
    
    return shots_metadata


def print_summary(video_path: str, scene_list, shots_metadata):
    """Print a human-readable summary of detected shots."""
    total_duration = sum(s["duration"] for s in shots_metadata)
    avg_duration = total_duration / len(shots_metadata) if shots_metadata else 0
    
    print("\n  Shot detection summary")
    print(f"  Video:          {os.path.basename(video_path)}")
    print(f"  Total shots:    {len(shots_metadata)}")
    print(f"  Total duration: {total_duration:.1f}s")
    print(f"  Avg shot length:{avg_duration:.1f}s")
    print(f"  Shortest shot:  {min(s['duration'] for s in shots_metadata):.1f}s")
    print(f"  Longest shot:   {max(s['duration'] for s in shots_metadata):.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Detect cuts and split video into shots")
    parser.add_argument("--input", "-i", required=True, help="Path to input video")
    parser.add_argument("--output_dir", "-o", default="shots", help="Output directory for shots")
    parser.add_argument("--threshold", "-t", type=float, default=27.0,
                        help="Cut detection sensitivity (lower=more sensitive, default=27.0)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Video file not found: {args.input}")
        return
    
    # Step 1: Detect cuts
    print(f"\nDetecting cuts in: {args.input}")
    print(f"   Threshold: {args.threshold}")
    scene_list = detect_scenes(args.input, threshold=args.threshold)
    
    if not scene_list:
        print("   No cuts detected. Try lowering the threshold (e.g., --threshold 20)")
        return
    
    print(f"   Found {len(scene_list)} shots\n")
    
    # Step 2: Split into individual shot files
    print(f"Splitting into shots: {args.output_dir}/")
    shots_metadata = split_video_into_shots(args.input, scene_list, args.output_dir)
    
    # Step 3: Summary
    print_summary(args.input, scene_list, shots_metadata)
    
    print("\nNext steps:")
    print(f"   1. Check shots in {args.output_dir}/")
    print(f"   2. Run embedding extraction (Step 2) on these shots")
    print(f"   3. Index embeddings into FAISS (Step 3)")


if __name__ == "__main__":
    main()
