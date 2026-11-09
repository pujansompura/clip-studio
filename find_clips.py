"""
Clip Studio - Lesson 2 (v3)
Read a transcript and let AI pick the best short clips.

Usage:
    python find_clips.py                 (uses the newest transcript)
    python find_clips.py HVLUtJWlcJY     (uses data/transcripts/HVLUtJWlcJY.json)
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIError

load_dotenv()

# ---------- Settings ----------
MODEL = "openai/gpt-oss-120b"        # Free on Groq, good at reasoning
TRANSCRIPT_DIR = Path("data/transcripts")
CLIPS_DIR = Path("data/clips")
MIN_LEN = 15                          # Shortest clip (seconds)
MAX_LEN = 60                          # Longest clip (seconds)
GRACE = 10                            # Extra seconds allowed so a sentence can finish
CHUNK_CHARS = 12000                   # Long transcripts are sent in pieces this size
OVERLAP_LINES = 20                    # Lines repeated between pieces (stories on the border aren't lost)
MAX_OVERLAP_CHARS = CHUNK_CHARS // 4  # Repeated part can never be more than 1/4 of a piece
MIN_SCORE = 7                         # Drop clips the AI rated below this
MAX_CLIPS = 8                         # Keep only the best N clips in total
RETRIES = 3                           # How many times to try each piece

SYSTEM_PROMPT = f"""You are an expert short-form video editor (YouTube Shorts, Instagram Reels, TikTok).
You receive a transcript where each line is: [start-end] text  (times in seconds).

Find the best moments to turn into viral short clips. Rules:
- Each clip must be {MIN_LEN} to {MAX_LEN} seconds long.
- Each clip must make sense on its own, without the rest of the video.
- Start at the beginning of a sentence. End when the thought is complete.
- The first 3 seconds must grab attention (a hook).
- Only use start/end times that appear in the transcript.
- Clips must not overlap.
- Be strict with scores: 9-10 = truly viral, 7-8 = good, 6 or below = average.
- Prefer quality over quantity: return 0 to 4 clips.

Reply ONLY with JSON in exactly this shape:
{{"clips": [{{
  "start": 12.5,
  "end": 48.0,
  "score": 8,
  "title": "Short catchy title, max 60 characters",
  "hook": "The first sentence viewers hear",
  "category": "funny | informative | emotional | surprising | story | tip",
  "reason": "One sentence on why this will perform well"
}}]}}"""


def find_transcript(arg: str | None) -> Path:
    """Work out which transcript file to use."""
    if arg:
        path = Path(arg)
        if path.exists():
            return path
        path = TRANSCRIPT_DIR / f"{arg}.json"     # Allow just the video ID
        if path.exists():
            return path
        sys.exit(f"Transcript not found: {arg}")

    files = sorted(TRANSCRIPT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("No transcripts yet. Run transcribe.py first.")
    return files[-1]                              # Newest one


def build_chunks(segments: list) -> list[str]:
    """Group '[12.5-18.0] text' lines into pieces, repeating some lines between pieces."""
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text'].strip()}" for s in segments]
    chunks, current, size = [], [], 0
    for line in lines:
        if size + len(line) > CHUNK_CHARS and current:
            chunks.append("\n".join(current))
            carry = current[-OVERLAP_LINES:]      # Carry the end of this piece into the next
            # FIX 1: if the carried lines are too long, drop the oldest ones
            while carry and sum(len(l) + 1 for l in carry) > MAX_OVERLAP_CHARS:
                carry.pop(0)
            current = carry
            size = sum(len(l) + 1 for l in current)
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def ask_ai(client: Groq, chunk: str) -> list:
    """Send one piece of transcript to the AI and get clip ideas back."""
    for attempt in range(1, RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": chunk},
                ],
                response_format={"type": "json_object"},  # Force a JSON reply
                temperature=0.3,                          # Low = more consistent
            )
            content = response.choices[0].message.content
            if not content:                               # FIX 2: empty reply
                raise ValueError("empty reply")
            reply = json.loads(content)
            clips = reply.get("clips", [])
            return clips if isinstance(clips, list) else []

        except RateLimitError:                            # Must come BEFORE APIError
            print("   Free limit reached, waiting 60 seconds...")
            time.sleep(60)
        except APIError as error:                         # FIX 2: server/network errors
            print(f"   Groq error (try {attempt}/{RETRIES}): {error.__class__.__name__}, waiting 10s...")
            time.sleep(10)
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            print(f"   AI reply was empty or broken (try {attempt}/{RETRIES}), retrying...")

    print("   Skipping this piece after all retries failed.")
    return []                                     # Don't crash, keep the other pieces' clips


def nearest(value: float, options: list[float]) -> float:
    """Return the number in options closest to value."""
    return min(options, key=lambda x: abs(x - value))


def clean_clips(raw: list, segments: list) -> list:
    """Check the AI's work: fix times, drop weak/bad clips, remove overlaps."""
    seg_starts = [s["start"] for s in segments]
    seg_ends = [s["end"] for s in segments]

    good = []
    for clip in raw:
        if not isinstance(clip, dict):
            continue                              # Skip anything that isn't a proper clip
        try:
            start = float(clip["start"])
            end = float(clip["end"])
            score = int(float(clip.get("score", 0)))
        except (KeyError, ValueError, TypeError):
            continue                              # Skip clips with broken data

        start = nearest(start, seg_starts)        # Snap to the nearest real sentence start
        end = nearest(end, seg_ends)              # Snap to the nearest real sentence end

        length = end - start
        if length < MIN_LEN or length > MAX_LEN + GRACE:
            continue
        if score < MIN_SCORE:
            continue

        good.append({**clip, "start": round(start, 2), "end": round(end, 2),
                     "score": score, "length": round(length, 1)})

    # Best scores first; skip anything overlapping a better clip; stop at MAX_CLIPS
    good.sort(key=lambda c: c["score"], reverse=True)
    kept = []
    for clip in good:
        if all(clip["end"] <= k["start"] or clip["start"] >= k["end"] for k in kept):
            kept.append(clip)
        if len(kept) == MAX_CLIPS:
            break
    return sorted(kept, key=lambda c: c["start"])  # Back in video order


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not found. Check your .env file.")

    path = find_transcript(sys.argv[1] if len(sys.argv) > 1 else None)
    segments = json.loads(path.read_text(encoding="utf-8")).get("segments", [])
    if not segments:
        sys.exit("Transcript is empty.")

    chunks = build_chunks(segments)
    print(f"Transcript: {path}  ({len(segments)} lines, {len(chunks)} piece(s))")

    client = Groq()
    raw = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"AI reading piece {i}/{len(chunks)}...")
        raw.extend(ask_ai(client, chunk))

    clips = clean_clips(raw, segments)
    print(f"AI suggested {len(raw)} clip(s), kept {len(clips)} after checks.")
    if not clips:
        sys.exit(f"No clips passed. Try lowering MIN_SCORE (now {MIN_SCORE}).")

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    out = CLIPS_DIR / path.name
    out.write_text(json.dumps(clips, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nTop {len(clips)} clip(s):\n")
    for n, c in enumerate(clips, start=1):
        print(f"#{n}  [{fmt(c['start'])} - {fmt(c['end'])}]  {c['length']}s  "
              f"Score {c['score']}/10  ({c.get('category', '-')})")
        print(f"    Title : {c.get('title', '')}")
        print(f"    Hook  : {c.get('hook', '')}")
        print(f"    Why   : {c.get('reason', '')}\n")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
