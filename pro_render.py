"""
Clip Studio - Lesson 4: PRO Render
- Transcript-aware zoom: AI plans WHAT to show, YOLO-World finds it
- Critically-damped spring camera (smooth, no overshoot, instant on scene cuts)
- Zoom punches on key words
- Animated word-by-word captions + hook title (ASS subtitles)
- Loudness-normalised audio (-14 LUFS, Shorts/Reels standard)

Usage:
    python pro_render.py                  (newest clip list, all clips)
    python pro_render.py HVLUtJWlcJY      (one video, all clips)
    python pro_render.py HVLUtJWlcJY 3    (only clip #3 - fast testing)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from ultralytics import YOLO

# Reuse the tested parts of Lesson 3.5
from reframe import (render, find_clip_list, find_video, slug, video_info,
                     ASPECT, OUT_W, OUT_H, CUT_THRESHOLD)

load_dotenv()

# ---------- Settings ----------
TRANSCRIPT_DIR = Path("data/transcripts")
PLAN_DIR = Path("data/plans")          # Cached AI camera plans (saves tokens)
OUT_DIR = Path("data/output")
LLM = "openai/gpt-oss-120b"
VISION = "yolov8s-worldv2.pt"          # YOLO-World: finds ANY object you name in text
DETECT_EVERY = 4                       # Run vision every N frames
CONF = 0.15                            # YOLO-World needs a lower confidence
SPRING = 6.0                           # Camera stiffness (higher = snappier, lower = floaty)
DEADZONE = 0.03                        # Ignore target moves under 3% of width
MAX_ZOOM = 2.4                         # Max zoom on small objects
PUNCH = 0.10                           # Zoom punch strength (10%)
PUNCH_LEN = 0.45                       # Zoom punch length (seconds)
FONT = "DejaVu Sans"
FONT_SIZE = 92
HIGHLIGHT = "&H00FFFF&"                # Yellow (ASS colours are BGR)
WORDS_PER_LINE = 3
HOOK_SECONDS = 3.0
LOUDNESS = "loudnorm=I=-14:TP=-1.5:LRA=11"

PLAN_PROMPT = """You direct the camera for a vertical short video cut from a horizontal video.
You get the clip transcript; each word has its time in seconds from the clip start.
Decide WHAT must be on screen at each moment, based on what the speaker talks about.

Reply ONLY with JSON:
{"objects": ["up to 6 concrete things an object detector can find, e.g. 'flip phone', 'smartphone', 'laptop'"],
 "focus": [{"start": 0.0, "end": 4.2, "target": "one of objects, or 'speaker'"}],
 "emphasis": [3.1, 9.8]}
Rules:
- focus covers the whole clip in order with no gaps.
- Choose an object when the speaker names or describes a visible thing; 'speaker' for ideas/opinions.
- emphasis = start times of the 2-6 punchiest words (numbers, surprises, key names).
- objects are plain English physical things, 1-3 words, lowercase."""


# ---------- Transcript words ----------
def load_words(video_id: str) -> list[dict]:
    """Return [{'w': word, 's': start, 'e': end}] for the whole video."""
    path = TRANSCRIPT_DIR / f"{video_id}.json"
    if not path.exists():
        sys.exit(f"Transcript not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("words") or [w for s in data.get("segments", []) for w in s.get("words", [])]

    words = []
    for w in raw:
        text = str(w.get("word", w.get("text", ""))).strip()
        if text and "start" in w and "end" in w:
            words.append({"w": text, "s": float(w["start"]), "e": float(w["end"])})
    if words:
        return words

    # Fallback: no word times saved -> spread each segment's words evenly
    for seg in data.get("segments", []):
        parts = seg["text"].split()
        step = (seg["end"] - seg["start"]) / max(len(parts), 1)
        words += [{"w": p, "s": seg["start"] + i * step, "e": seg["start"] + (i + 1) * step}
                  for i, p in enumerate(parts)]
    return words


# ---------- AI camera plan ----------
def make_plan(client: Groq, video_id: str, n: int, words: list[dict]) -> dict:
    path = PLAN_DIR / f"{video_id}_{n:02d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    plan = {"objects": ["cell phone"], "focus": [], "emphasis": []}
    if not words:
        return plan
    text = " ".join(f"[{w['s']:.1f}]{w['w']}" for w in words)
    try:
        r = client.chat.completions.create(
            model=LLM,
            messages=[{"role": "system", "content": PLAN_PROMPT},
                      {"role": "user", "content": text}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw = json.loads(r.choices[0].message.content or "{}")
        objects = [str(o).lower().strip() for o in raw.get("objects", []) if str(o).strip()][:6]
        focus = [{"start": float(f["start"]), "end": float(f["end"]),
                  "target": str(f.get("target", "speaker")).lower().strip()}
                 for f in raw.get("focus", []) if isinstance(f, dict) and "start" in f and "end" in f]
        emphasis = [float(e) for e in raw.get("emphasis", []) if isinstance(e, (int, float))][:8]
        plan = {"objects": objects or plan["objects"], "focus": focus, "emphasis": emphasis}
    except Exception as error:                     # Never crash the render over a plan
        print(f"   AI plan failed ({error.__class__.__name__}), using default focus.")
        return plan                                # Don't cache failures

    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def focus_at(plan: dict, t: float):
    for f in plan["focus"]:
        if f["start"] <= t < f["end"]:
            return f["target"]
    return None


def punch(t: float, times: list[float]) -> float:
    """0..1 smooth bump right after each emphasis word."""
    best = 0.0
    for e in times:
        x = (t - e) / PUNCH_LEN
        if 0 <= x < 1:
            best = max(best, math.sin(math.pi * x))
    return best


# ---------- Vision: find what the plan wants ----------
def detect(model, frame, want, w, h):
    """Return (center_x, center_y, window_width) or None."""
    base_w = h * ASPECT
    r = model.predict(frame, imgsz=640, conf=CONF, verbose=False)[0]

    found = []
    for box, cls, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        name = r.names[int(cls)]
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area > (0.03 if name == "person" else 0.004) * w * h:
            found.append((box, name, p))
    people = [f for f in found if f[1] == "person"]
    things = [f for f in found if f[1] != "person"]

    def frame_things(group):
        x1 = min(f[0][0] for f in group); y1 = min(f[0][1] for f in group)
        x2 = max(f[0][2] for f in group); y2 = max(f[0][3] for f in group)
        win = max((x2 - x1) * 1.6, (y2 - y1) * 1.6 * ASPECT, base_w / MAX_ZOOM)
        return (x1 + x2) / 2, (y1 + y2) / 2, min(win, w)   # Wider than video -> edges extended

    def frame_person():
        x1, y1, x2, y2 = max(people, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))[0]
        return (x1 + x2) / 2, y1 + 0.22 * (y2 - y1), base_w  # Aim at the face area

    if want == "speaker":
        return frame_person() if people else None
    if things:
        pool = [f for f in things if f[1] == want] or things   # Exact match first
        best = max(pool, key=lambda f: f[2])
        group = [f for f in pool if f[1] == best[1] and f[2] >= 0.6 * best[2]]
        return frame_things(group)
    return frame_person() if people else None


# ---------- Spring camera ----------
class Camera:
    """Critically-damped spring: moves like a real operator, never overshoots."""
    def __init__(self, start):
        self.pos = np.array(start, float)
        self.vel = np.zeros(3)

    def jump(self, target):
        self.pos = np.array(target, float)
        self.vel[:] = 0

    def step(self, target, dt):
        acc = SPRING ** 2 * (np.array(target, float) - self.pos) - 2 * SPRING * self.vel
        self.vel += acc * dt
        self.pos += self.vel * dt
        return self.pos


# ---------- Captions (ASS) ----------
def ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def build_ass(words: list[dict], title: str, dur: float, path: Path) -> None:
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {OUT_W}\nPlayResY: {OUT_H}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{FONT},{FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
        "1,0,0,0,100,100,0,0,1,7,3,2,60,60,560,1\n"
        f"Style: Hook,{FONT},64,&H00000000,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,"
        "1,0,0,0,100,100,0,0,3,18,0,8,80,80,220,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    # Group words into short lines (break on pauses and punctuation)
    lines, cur = [], []
    for w in words:
        if cur and (len(cur) >= WORDS_PER_LINE or w["s"] - cur[-1]["e"] > 0.6
                    or cur[-1]["w"][-1] in ".?!,"):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)

    events = []
    for line in lines:
        line_end = min(line[-1]["e"] + 0.15, dur)
        for i, w in enumerate(line):
            s = max(0.0, w["s"])
            e = line[i + 1]["s"] if i + 1 < len(line) else line_end
            if e <= s:
                continue
            parts = []
            for j, x in enumerate(line):
                t = esc(x["w"].upper())
                if j == i:   # Active word: yellow + pop animation
                    t = ("{\\c" + HIGHLIGHT + "\\fscx80\\fscy80\\t(0,80,\\fscx112\\fscy112)}"
                         + t + "{\\r}")
                parts.append(t)
            events.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{' '.join(parts)}")

    if title:
        events.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(HOOK_SECONDS, dur))},Hook,,0,0,0,,"
                      "{\\fad(150,300)}" + esc(title.upper()))

    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


# ---------- Render one clip ----------
def render_clip(model, video, clip, plan, ass, out, w, h, fps):
    start, end = float(clip["start"]), float(clip["end"])
    dur, dt = end - start, 1 / fps
    total = int(dur * fps)
    model.set_classes(list(dict.fromkeys(plan["objects"] + ["person"])))

    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", str(video), "-t", f"{dur:.2f}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps}", "-i", "-",
         "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(video),
         "-map", "0:v", "-map", "1:a?",
         "-vf", f"subtitles={ass.as_posix()}",
         "-af", LOUDNESS, "-ar", "48000",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)

    frame_bytes = w * h * 3
    default = (w / 2, h / 2, h * ASPECT)
    target, cam = default, Camera(default)
    prev, last_want, n = None, None, 0

    while True:
        raw = reader.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        t = n * dt

        small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.int16)
        cut = prev is None or np.abs(small - prev).mean() > CUT_THRESHOLD
        prev = small

        want = focus_at(plan, t)
        if cut or n % DETECT_EVERY == 0 or want != last_want:
            found = detect(model, frame, want, w, h)
            if found is None:
                found = default if cut else target
            changed = want != last_want
            if (cut or changed or abs(found[0] - target[0]) > DEADZONE * w
                    or abs(found[2] - target[2]) > 0.1 * target[2]):
                target = found
            last_want = want

        if cut:
            cam.jump(target)
        cx, cy, win = cam.step(target, dt)
        win *= 1 - PUNCH * punch(t, plan["emphasis"])

        try:
            writer.stdin.write(render(frame, cx, cy, win, w, h).tobytes())
        except BrokenPipeError:
            print("\n   FFmpeg stopped early - see the error above.")
            break
        n += 1
        if n % int(fps) == 0:
            print(f"\r   {min(100, n * 100 // max(total, 1))}%", end="", flush=True)

    try:
        writer.stdin.close()
    except BrokenPipeError:
        pass
    writer.wait()
    reader.wait()
    print("\r   100%")


def main():
    clip_list = find_clip_list(sys.argv[1] if len(sys.argv) > 1 else None)
    only = int(sys.argv[2]) if len(sys.argv) > 2 else None
    vid = clip_list.stem
    video = find_video(vid)
    clips = json.loads(clip_list.read_text(encoding="utf-8"))
    words = load_words(vid)
    w, h, fps = video_info(video)

    out_folder = OUT_DIR / f"{vid}_pro"
    out_folder.mkdir(parents=True, exist_ok=True)
    PLAN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Video: {video}  ({w}x{h}, {fps:.0f} fps)  |  {len(words)} words")
    print("Loading YOLO-World...")
    model = YOLO(VISION)
    client = Groq()

    for n, c in enumerate(clips, start=1):
        if only and n != only:
            continue
        start, end = float(c["start"]), float(c["end"])
        cw = [{"w": x["w"], "s": x["s"] - start, "e": x["e"] - start}
              for x in words if x["s"] >= start - 0.05 and x["e"] <= end + 0.1]

        print(f"[{n}/{len(clips)}] {c.get('length', round(end - start, 1))}s  {c.get('title', '')}")
        plan = make_plan(client, vid, n, cw)
        print(f"   Looking for: {', '.join(plan['objects'])}  |  "
              f"{len(plan['focus'])} shots, {len(plan['emphasis'])} punches")

        ass = out_folder / f"{n:02d}.ass"
        build_ass(cw, c.get("title", ""), end - start, ass)
        out = out_folder / f"{n:02d}_{slug(c.get('title', 'clip'))}.mp4"
        render_clip(model, video, c, plan, ass, out, w, h, fps)

    print(f"\nDone. PRO clips saved in: {out_folder}/")


if __name__ == "__main__":
    main()
