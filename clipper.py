"""
Clip Studio - Lesson 5: clipper.py  (link -> finished clips in one command)

Usage:
    python -u clipper.py "https://www.youtube.com/watch?v=XXXX"
    python -u clipper.py HVLUtJWlcJY            (existing video)
    python -u clipper.py HVLUtJWlcJY --only 8   (one clip, fast test)
    Flags: --no-tight (keep silences)  --no-broll  --refind (pick clips again)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from groq import Groq
from ultralytics import YOLO

from reframe import find_video, slug, video_info
from pro_render import (load_words, make_plan, build_ass, render_clip,
                        VISION, LLM, HOOK_SECONDS, TRANSCRIPT_DIR, PLAN_DIR)

load_dotenv()

# ---------- Settings ----------
CLIPS_DIR = Path("data/clips")
WORK_DIR = Path("data/work")            # Temporary files
BROLL_DIR = Path("data/broll")          # Downloaded stock clips (cached)
OUT_DIR = Path("data/output")
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "hmm", "mm", "ah", "eh"}
MAX_GAP = 0.35                          # Silences longer than this are cut
PAD = 0.08                              # Air kept around each word
MIN_KEEP = 0.25                         # Drop tiny leftover pieces
FADE = 0.015                            # Micro audio fade at each cut (no clicks)
BROLL_H = 1150                          # B-roll covers the top part only (captions stay visible)
YT_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|live/)([\w-]{11})")

BROLL_PROMPT = f"""You add stock-footage B-roll to a vertical short video.
You get the clip transcript; each word has its time in seconds.
Reply ONLY with JSON: {{"broll": [{{"start": 5.0, "end": 8.0, "query": "old mobile phone"}}]}}
Rules:
- 0 to 2 items, each 2 to 4 seconds long, start after {HOOK_SECONDS} seconds.
- Only where the speaker talks about something stock footage shows well
  (places, history, crowds, money, technology in general, emotions).
- NEVER cover moments where a specific product or the speaker's own demo is shown.
- query = 2-4 simple English words for a stock video search.
- Return {{"broll": []}} if B-roll would not help."""


# ---------- Helpers ----------
def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"Step failed: {cmd[1]}")


def ffmpeg(cmd: list[str], what: str) -> bool:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"   {what} failed:\n{r.stderr[-800:]}")
        return False
    return True


def word_key(text: str) -> str:
    return re.sub(r"[^a-z']", "", text.lower())


# ---------- 1-2: Transcribe + find clips ----------
def get_video_id(arg: str) -> str:
    if not arg.startswith("http"):
        return arg
    m = YT_ID.search(arg)
    if m and (TRANSCRIPT_DIR / f"{m.group(1)}.json").exists():
        print(f"Transcript already exists for {m.group(1)}, skipping transcription.")
        return m.group(1)
    run([sys.executable, "transcribe.py", arg])
    if m:
        return m.group(1)
    files = sorted(TRANSCRIPT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("Transcription produced no file.")
    return files[-1].stem


# ---------- 3: Tighten (remove silences + fillers) ----------
def keep_ranges(words: list[dict], start: float, end: float) -> list[list[float]]:
    ranges, cut_next = [], False
    for w in words:
        if w["s"] < start - 0.05 or w["e"] > end + 0.1:
            continue
        if word_key(w["w"]) in FILLERS:
            cut_next = True                       # Force a cut where the filler was
            continue
        a, b = max(start, w["s"] - PAD), min(end, w["e"] + PAD)
        if ranges and not cut_next and a - ranges[-1][1] <= MAX_GAP:
            ranges[-1][1] = max(ranges[-1][1], b)  # Short pause: keep it
        else:
            if ranges:
                a = max(a, ranges[-1][1])          # Never overlap the previous piece
            if b > a:
                ranges.append([a, b])
        cut_next = False
    return [r for r in ranges if r[1] - r[0] >= MIN_KEEP]


def make_tight(video: Path, ranges: list[list[float]], out: Path) -> bool:
    base, span = ranges[0][0], ranges[-1][1] - ranges[0][0]
    parts, labels = [], ""
    for i, (a, b) in enumerate(ranges):
        a0, b0, length = a - base, b - base, b - a
        parts.append(f"[0:v]trim=start={a0:.3f}:end={b0:.3f},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim=start={a0:.3f}:end={b0:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={FADE},afade=t=out:st={max(0, length - FADE):.3f}:d={FADE}[a{i}]")
        labels += f"[v{i}][a{i}]"
    parts.append(f"{labels}concat=n={len(ranges)}:v=1:a=1[v][a]")
    return ffmpeg(["ffmpeg", "-y", "-v", "error", "-ss", f"{base:.3f}", "-t", f"{span + 0.2:.3f}",
                   "-i", str(video), "-filter_complex", ";".join(parts),
                   "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
                   "-crf", "14", "-c:a", "aac", "-b:a", "192k", str(out)], "Tighten")


def remap(words: list[dict], ranges: list[list[float]]) -> list[dict]:
    """Move word times onto the new, tightened timeline."""
    out, offset = [], 0.0
    for a, b in ranges:
        for w in words:
            if w["s"] >= a - 0.01 and w["e"] <= b + 0.01 and word_key(w["w"]) not in FILLERS:
                out.append({"w": w["w"], "s": offset + max(0.0, w["s"] - a),
                            "e": offset + min(b, w["e"]) - a})
        offset += b - a
    return out


# ---------- 5: B-roll ----------
def broll_plan(client: Groq, vid: str, n: int, words: list[dict], dur: float) -> list[dict]:
    path = PLAN_DIR / f"{vid}_broll_{n:02d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        r = client.chat.completions.create(
            model=LLM, temperature=0.3, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": BROLL_PROMPT},
                      {"role": "user", "content": " ".join(f"[{w['s']:.1f}]{w['w']}" for w in words)}])
        raw = json.loads(r.choices[0].message.content or "{}").get("broll", [])
    except Exception as error:
        print(f"   B-roll plan failed ({error.__class__.__name__}), skipping.")
        return []
    items = []
    for b in raw if isinstance(raw, list) else []:
        try:
            st, en, q = float(b["start"]), float(b["end"]), str(b["query"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        en = min(en, dur - 0.3)
        if st >= HOOK_SECONDS and 1.5 <= en - st <= 5 and q:
            if all(en <= i["start"] or st >= i["end"] for i in items):
                items.append({"start": st, "end": en, "query": q})
    path.write_text(json.dumps(items[:2], indent=2), encoding="utf-8")
    return items[:2]


def pexels(query: str) -> Path | None:
    path = BROLL_DIR / f"{slug(query)}.mp4"
    if path.exists():
        return path
    try:
        r = httpx.get("https://api.pexels.com/videos/search",
                      params={"query": query, "orientation": "portrait", "per_page": 5},
                      headers={"Authorization": os.environ["PEXELS_API_KEY"]}, timeout=20)
        r.raise_for_status()
        for v in r.json().get("videos", []):
            files = [f for f in v.get("video_files", [])
                     if f.get("file_type") == "video/mp4" and f.get("width") and f.get("height")
                     and f["height"] >= f["width"] and f["height"] <= 2000]
            if not files:
                continue
            best = max(files, key=lambda f: f["height"])
            BROLL_DIR.mkdir(parents=True, exist_ok=True)
            with httpx.stream("GET", best["link"], timeout=60, follow_redirects=True) as s:
                s.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in s.iter_bytes():
                        fh.write(chunk)
            return path
    except Exception as error:
        print(f"   Pexels failed for '{query}' ({error.__class__.__name__}).")
        path.unlink(missing_ok=True)
    return None


def add_broll(src: Path, items: list[tuple[Path, float, float]], out: Path) -> bool:
    cmd, chains, last = ["ffmpeg", "-y", "-v", "error", "-i", str(src)], [], "0:v"
    for i, (p, st, en) in enumerate(items, start=1):
        cmd += ["-i", str(p)]
        chains.append(
            f"[{i}:v]trim=duration={en - st:.2f},setpts=PTS-STARTPTS+{st:.2f}/TB,"
            f"scale=1080:{BROLL_H}:force_original_aspect_ratio=increase,crop=1080:{BROLL_H},"
            f"format=yuva420p,fade=t=in:st={st:.2f}:d=0.2:alpha=1,"
            f"fade=t=out:st={en - 0.2:.2f}:d=0.2:alpha=1[b{i}]")
        chains.append(f"[{last}][b{i}]overlay=0:0:eof_action=pass:"
                      f"enable='between(t,{st:.2f},{en:.2f})'[o{i}]")
        last = f"o{i}"
    cmd += ["-filter_complex", ";".join(chains), "-map", f"[{last}]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", str(out)]
    return ffmpeg(cmd, "B-roll")


# ---------- Pipeline ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="YouTube link or video ID")
    ap.add_argument("--only", type=int, help="Render only clip number N")
    ap.add_argument("--no-tight", action="store_true")
    ap.add_argument("--no-broll", action="store_true")
    ap.add_argument("--refind", action="store_true")
    args = ap.parse_args()

    vid = get_video_id(args.source)
    clip_file = CLIPS_DIR / f"{vid}.json"
    if args.refind or not clip_file.exists():
        run([sys.executable, "find_clips.py", vid])
    clips = json.loads(clip_file.read_text(encoding="utf-8"))
    video, words = find_video(vid), load_words(vid)
    use_broll = not args.no_broll and bool(os.getenv("PEXELS_API_KEY"))
    if not args.no_broll and not use_broll:
        print("No PEXELS_API_KEY in .env - B-roll off.")

    work, out_folder = WORK_DIR / vid, OUT_DIR / f"{vid}_final"
    for d in (work, out_folder, PLAN_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO-World...")
    model, client = YOLO(VISION), Groq()

    for n, c in enumerate(clips, start=1):
        if args.only and n != args.only:
            continue
        start, end, title = float(c["start"]), float(c["end"]), c.get("title", "")
        print(f"\n[{n}/{len(clips)}] {title}")

        ranges = [[start, end]] if args.no_tight else (keep_ranges(words, start, end) or [[start, end]])
        tight = work / f"{n:02d}_tight.mp4"
        if not make_tight(video, ranges, tight):
            continue
        cw = remap(words, ranges)
        dur = sum(b - a for a, b in ranges)
        print(f"   Tightened {end - start:.1f}s -> {dur:.1f}s ({len(ranges) - 1} cuts)")

        plan = make_plan(client, f"{vid}_tight" if not args.no_tight else vid, n, cw)
        print(f"   Looking for: {', '.join(plan['objects'])}")
        ass = work / f"{n:02d}.ass"
        build_ass(cw, title, dur, ass)
        tw, th, tfps = video_info(tight)
        base = work / f"{n:02d}_pro.mp4"
        render_clip(model, tight, {"start": 0, "end": dur}, plan, ass, base, tw, th, tfps)

        final = out_folder / f"{n:02d}_{slug(title)}.mp4"
        items = []
        if use_broll:
            for b in broll_plan(client, vid, n, cw, dur):
                p = pexels(b["query"])
                if p:
                    items.append((p, b["start"], b["end"]))
                    print(f"   B-roll: '{b['query']}' at {b['start']:.1f}-{b['end']:.1f}s")
        if not (items and add_broll(base, items, final)):
            shutil.copy(base, final)
        print(f"   Saved: {final}")

    print(f"\nDone. Final clips in: {out_folder}/")


if __name__ == "__main__":
    main()
