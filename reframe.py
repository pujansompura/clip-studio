"""
Clip Studio - Lesson 3.5: Smart Reframe
Vertical clips that zoom in on and follow phones and people, with smooth
camera movement and extended edges when the subject is too wide.

Usage:
    python reframe.py                 (uses the newest clip list)
    python reframe.py HVLUtJWlcJY
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ---------- Settings ----------
CLIPS_DIR = Path("data/clips")
VIDEO_DIR = Path("videos")
OUT_DIR = Path("data/output")
OUT_W, OUT_H = 1080, 1920
ASPECT = OUT_W / OUT_H        # 9:16 = 0.5625
DETECT_EVERY = 5              # Run AI detection every N frames (lower = more accurate, slower)
SMOOTH = 0.12                 # Camera speed 0-1 (lower = smoother, slower movement)
DEADZONE = 0.04               # Ignore target moves smaller than 4% of the width (stops shaking)
MAX_ZOOM = 2.2                # Don't zoom further than this (image gets blurry)
CUT_THRESHOLD = 30            # How different two frames must be to count as a scene change
PERSON, PHONE = 0, 67         # YOLO class numbers: 0 = person, 67 = cell phone


# ---------- Finding files ----------
def find_clip_list(arg):
    if arg:
        for path in (Path(arg), CLIPS_DIR / f"{arg}.json"):
            if path.exists():
                return path
        sys.exit(f"Clip list not found: {arg}")
    files = sorted(CLIPS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No clip lists yet. Run find_clips.py first.")
    return files[-1]


def find_video(video_id):
    for path in VIDEO_DIR.glob(f"{video_id}.*"):
        if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}:
            return path
    sys.exit(f"Video for '{video_id}' not found in {VIDEO_DIR}/")


def slug(text, limit=40):
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return text[:limit].strip("-") or "clip"


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return w, h, fps


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------- The "brain": what should the camera look at? ----------
def pick_target(model, frame, w, h):
    """Return (center_x, center_y, window_width) to focus on, or None."""
    base_w = h * ASPECT                       # Normal vertical crop (full height)
    result = model(frame, imgsz=640, conf=0.35, classes=[PERSON, PHONE], verbose=False)[0]

    phones, people = [], []
    for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if int(cls) == PHONE and area > 0.005 * w * h:
            phones.append(box)
        elif int(cls) == PERSON and area > 0.03 * w * h:
            people.append(box)

    if phones:
        # Box around ALL phones (if several are lined up, show them all)
        x1 = min(b[0] for b in phones); y1 = min(b[1] for b in phones)
        x2 = max(b[2] for b in phones); y2 = max(b[3] for b in phones)
        bw, bh = x2 - x1, y2 - y1
        win_w = max(bw * 1.5, bh * 1.5 * ASPECT)   # Leave space around the phone
        win_w = max(win_w, base_w / MAX_ZOOM)      # Not too zoomed (keeps it sharp)
        win_w = min(win_w, w)                      # Max = full width (edges get extended)
        return (x1 + x2) / 2, (y1 + y2) / 2, win_w

    if people:
        x1, y1, x2, y2 = max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return (x1 + x2) / 2, h / 2, base_w        # Follow the biggest person sideways

    return None


# ---------- Drawing one vertical frame ----------
def render(frame, cx, cy, win_w, w, h):
    """Cut a 9:16 window out of the frame. If it goes past the edges, extend them with blur."""
    win_h = win_w / ASPECT
    cx = clamp(cx, win_w / 2, w - win_w / 2) if win_w <= w else w / 2
    cy = clamp(cy, win_h / 2, h - win_h / 2) if win_h <= h else h / 2
    x0, y0 = cx - win_w / 2, cy - win_h / 2
    s = OUT_W / win_w                              # Zoom factor
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])

    inside = x0 >= 0 and y0 >= 0 and x0 + win_w <= w and y0 + win_h <= h
    if inside:                                     # Simple zoom crop (fast)
        return cv2.warpAffine(frame, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)

    # Window bigger than the video: make a blurred "extended edges" background
    small = cv2.resize(frame, (w // 4, h // 4))
    Ms = np.float32([[s, 0, -x0 * s / 4], [0, s, -y0 * s / 4]])
    bg = cv2.warpAffine(small, Ms, (OUT_W // 4, OUT_H // 4), borderMode=cv2.BORDER_REFLECT)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    bg = cv2.resize(bg, (OUT_W, OUT_H))
    bg = (bg * 0.7).astype(np.uint8)               # Slightly darker so the real video stands out

    fg = cv2.warpAffine(frame, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)
    rx0, rx1 = max(0, round(-x0 * s)), min(OUT_W, round((w - x0) * s))
    ry0, ry1 = max(0, round(-y0 * s)), min(OUT_H, round((h - y0) * s))
    bg[ry0:ry1, rx0:rx1] = fg[ry0:ry1, rx0:rx1]    # Sharp real video on top
    return bg


# ---------- Making one clip ----------
def reframe_clip(model, video, start, end, out, w, h, fps):
    dur = end - start
    total = int(dur * fps)
    default = (w / 2, h / 2, h * ASPECT)           # Center crop when nothing is found

    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", str(video), "-t", f"{dur:.2f}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps}", "-i", "-",
         "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(video),
         "-map", "0:v", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)

    frame_bytes = w * h * 3
    target, cam, prev_small, n = default, None, None, 0

    while True:
        raw = reader.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)

        # Scene change? (compare a tiny grey version with the previous frame)
        small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.int16)
        cut = prev_small is None or np.abs(small - prev_small).mean() > CUT_THRESHOLD
        prev_small = small

        if cut or n % DETECT_EVERY == 0:
            found = pick_target(model, frame, w, h)
            if found is None:
                found = default if cut else target   # Keep looking at the same place
            moved = abs(found[0] - target[0]) > DEADZONE * w
            rezoom = abs(found[2] - target[2]) > 0.1 * target[2]
            if cut or moved or rezoom:
                target = found

        if cut or cam is None:
            cam = target                              # Jump instantly on a new scene
        else:
            cam = tuple(c + SMOOTH * (t - c) for c, t in zip(cam, target))  # Smooth glide

        writer.stdin.write(render(frame, *cam, w, h).tobytes())
        n += 1
        if n % int(fps) == 0:
            print(f"\r   {min(100, n * 100 // max(total, 1))}%", end="", flush=True)

    writer.stdin.close()
    writer.wait()
    reader.wait()
    print("\r   100%")


def main():
    clip_list = find_clip_list(sys.argv[1] if len(sys.argv) > 1 else None)
    video_id = clip_list.stem
    video = find_video(video_id)
    clips = json.loads(clip_list.read_text(encoding="utf-8"))
    w, h, fps = video_info(video)

    out_folder = OUT_DIR / f"{video_id}_smart"
    out_folder.mkdir(parents=True, exist_ok=True)

    print(f"Video: {video}  ({w}x{h}, {fps:.0f} fps)")
    print("Loading AI vision model...")
    model = YOLO("yolo11n.pt")                      # Small, fast model (downloads once)

    for i, c in enumerate(clips, start=1):
        out = out_folder / f"{i:02d}_{slug(c.get('title', 'clip'))}.mp4"
        print(f"[{i}/{len(clips)}] {c['length']}s  {c.get('title', '')}")
        reframe_clip(model, video, float(c["start"]), float(c["end"]), out, w, h, fps)

    print(f"\nDone. Smart clips saved in: {out_folder}/")


if __name__ == "__main__":
    main()
