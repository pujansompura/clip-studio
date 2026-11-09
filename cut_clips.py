"""
Clip Studio - Lesson 3
Cut the AI-picked clips out of the video as vertical 9:16 MP4s.

Usage:
    python cut_clips.py                 (uses the newest clip list)
    python cut_clips.py HVLUtJWlcJY     (uses data/clips/HVLUtJWlcJY.json)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

# ---------- Settings ----------
CLIPS_DIR = Path("data/clips")       # Clip lists made by find_clips.py
VIDEO_DIR = Path("videos")           # Original videos
OUT_DIR = Path("data/output")        # Finished vertical clips go here
MODE = "blur"                        # "blur" = full frame + blurred background, "crop" = center crop
WIDTH, HEIGHT = 1080, 1920           # Vertical 9:16 size


def find_clip_list(arg: str | None) -> Path:
    """Work out which clip list (JSON) to use."""
    if arg:
        path = Path(arg)
        if path.exists():
            return path
        path = CLIPS_DIR / f"{arg}.json"
        if path.exists():
            return path
        sys.exit(f"Clip list not found: {arg}")

    files = sorted(CLIPS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No clip lists yet. Run find_clips.py first.")
    return files[-1]


def find_video(video_id: str) -> Path:
    """Find the original video with the same name (any extension)."""
    for path in VIDEO_DIR.glob(f"{video_id}.*"):
        if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}:
            return path
    sys.exit(f"Video for '{video_id}' not found in {VIDEO_DIR}/")


def slug(text: str, limit: int = 40) -> str:
    """Turn 'How the iPhone X Redefined!' into 'how-the-iphone-x-redefined' (safe file name)."""
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return text[:limit].strip("-") or "clip"


def video_filter() -> str:
    """FFmpeg instructions for turning a wide video into a vertical one."""
    if MODE == "crop":
        # Cut the middle 9:16 part of the frame, then resize to 1080x1920
        return f"crop='trunc(ih*9/16/2)*2':ih,scale={WIDTH}:{HEIGHT},setsar=1"

    # Blur mode: blurred zoomed copy behind, full sharp video on top in the middle
    return (
        f"split[bg][fg];"
        f"[bg]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},boxblur=20:5[bg];"
        f"[fg]scale={WIDTH}:-2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )


def cut(video: Path, start: float, end: float, out: Path) -> None:
    """Cut one clip with FFmpeg and make it vertical."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.2f}",          # Jump to the start time
        "-i", str(video),
        "-t", f"{end - start:.2f}",     # Clip length
        "-vf", video_filter(),          # Make it vertical
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",  # Good quality H.264
        "-c:a", "aac", "-b:a", "128k",  # Standard audio
        "-movflags", "+faststart",      # Starts playing faster online
        str(out),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit("FFmpeg is not installed. Run: sudo apt-get install -y ffmpeg")
    except subprocess.CalledProcessError as error:
        print(f"   FFmpeg failed for {out.name}:\n{error.stderr[-600:]}")


def main() -> None:
    clip_list = find_clip_list(sys.argv[1] if len(sys.argv) > 1 else None)
    video_id = clip_list.stem
    video = find_video(video_id)
    clips = json.loads(clip_list.read_text(encoding="utf-8"))
    if not clips:
        sys.exit("Clip list is empty.")

    out_folder = OUT_DIR / video_id
    out_folder.mkdir(parents=True, exist_ok=True)

    print(f"Video: {video}")
    print(f"Cutting {len(clips)} clip(s) in '{MODE}' mode...\n")

    for n, c in enumerate(clips, start=1):
        out = out_folder / f"{n:02d}_{slug(c.get('title', 'clip'))}.mp4"
        print(f"[{n}/{len(clips)}] {c['length']}s  {c.get('title', '')}")
        cut(video, float(c["start"]), float(c["end"]), out)

    print(f"\nDone. Clips saved in: {out_folder}/")


if __name__ == "__main__":
    main()
