import os
import time
import csv
import argparse
import requests
from pathlib import Path

API_KEY = os.getenv("PEXELS_API_KEY")
if not API_KEY:
    raise SystemExit("API key missing. Run: export PEXELS_API_KEY='your_key_here'")

SEARCH_URL = "https://api.pexels.com/v1/videos/search"
HEADERS = {"Authorization": API_KEY}

def pick_video_file(video_files):
    mp4s = [f for f in video_files if f.get("file_type") == "video/mp4" and f.get("link")]
    if not mp4s:
        return None

    under_720 = [f for f in mp4s if f.get("height") and f["height"] <= 720]
    if under_720:
        return max(under_720, key=lambda x: x.get("height", 0))

    return min(mp4s, key=lambda x: x.get("height") or 99999)

def download_file(link, filepath):
    with requests.get(link, stream=True, timeout=90) as r:
        r.raise_for_status()
        with open(filepath, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="people walking")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--out", default="clips")
    parser.add_argument("--orientation", default="landscape", choices=["landscape", "portrait", "square"])
    parser.add_argument("--max-duration", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = out_dir / "metadata.csv"
    downloaded = 0
    page = 1
    per_page = 80
    seen_ids = set()

    with open(metadata_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=[
            "filename", "pexels_id", "duration", "creator", "pexels_url", "download_url"
        ])
        writer.writeheader()

        while downloaded < args.count:
            params = {
                "query": args.query,
                "page": page,
                "per_page": per_page,
                "orientation": args.orientation
            }

            res = requests.get(SEARCH_URL, headers=HEADERS, params=params, timeout=30)
            res.raise_for_status()
            data = res.json()

            videos = data.get("videos", [])
            if not videos:
                print("No more videos found.")
                break

            for video in videos:
                if downloaded >= args.count:
                    break

                video_id = video.get("id")
                if video_id in seen_ids:
                    continue
                seen_ids.add(video_id)

                duration = video.get("duration")
                if args.max_duration and duration and duration > args.max_duration:
                    continue

                chosen = pick_video_file(video.get("video_files", []))
                if not chosen:
                    continue

                filename = f"{downloaded + 1:03d}_pexels_{video_id}.mp4"
                filepath = out_dir / filename

                print(f"Downloading {filename}...")
                try:
                    download_file(chosen["link"], filepath)
                except Exception as e:
                    print(f"Skipped {video_id}: {e}")
                    continue

                user = video.get("user", {})
                writer.writerow({
                    "filename": filename,
                    "pexels_id": video_id,
                    "duration": duration,
                    "creator": user.get("name"),
                    "pexels_url": video.get("url"),
                    "download_url": chosen.get("link")
                })

                downloaded += 1
                time.sleep(0.25)

            page += 1

            if not data.get("next_page"):
                print("Reached last page.")
                break

    print(f"Done. Downloaded {downloaded} videos into: {out_dir}")
    print(f"Metadata saved at: {metadata_path}")

if __name__ == "__main__":
    main()
