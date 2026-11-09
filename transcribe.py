"""
Clip Studio - Lesson 1
Turn a YouTube link OR a video file into a timestamped transcript.

Usage:
    python transcribe.py "https://www.youtube.com/watch?v=XXXX"
    python transcribe.py videos/test.mp4
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

load_dotenv()  # Loads GROQ_API_KEY from the .env file

# ---------- Settings ----------
MAX_MB = 25                        # Groq free tier limit per audio file
VIDEO_DIR = Path("videos")         # Where downloaded videos are saved
OUT_DIR = Path("data/transcripts") # Where audio + transcripts are saved
COOKIE_FILE = Path("cookies.txt")  # Your YouTube login (helps pass the bot check)


def download_youtube(url: str) -> Path:
    """Download a YouTube video (max 1080p) into videos/ and return its file path."""
    VIDEO_DIR.mkdir(exist_ok=True)

    options = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]",  # Best quality up to 1080p
        "merge_output_format": "mp4",                      # Join video + audio into one .mp4
        "outtmpl": str(VIDEO_DIR / "%(id)s.%(ext)s"),      # Name the file by its YouTube ID
        "noplaylist": True,                                # Only this video, not the playlist
        "quiet": False,                                    # Show download progress
    }

    # Use cookies only if the file exists
    if COOKIE_FILE.exists():
        options["cookiefile"] = str(COOKIE_FILE)
        print("   Using cookies.txt")
    else:
        print("   No cookies.txt found - YouTube may block the download")

    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)    # Download + get video details
    except DownloadError as error:
        message = str(error)
        if "not a bot" in message:
            sys.exit(
                "\nYouTube blocked the download (bot check).\n"
                "Fix: export a fresh cookies.txt (Incognito method) and put it in the\n"
                "main clip-studio folder. Or upload a video file into videos/ instead."
            )
        sys.exit(f"\nDownload failed: {message}")

    print(f"   Downloaded: {info.get('title')}")
    return Path(info["requested_downloads"][0]["filepath"])


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """Use FFmpeg to pull a small, speech-quality audio file out of the video."""
    cmd = [
        "ffmpeg", "-y",            # -y = overwrite if file exists
        "-i", str(video_path),     # Input video
        "-vn",                     # No video, audio only
        "-ac", "1",                # Mono
        "-ar", "16000",            # 16 kHz, what Whisper expects
        "-b:a", "32k",             # Low bitrate: about 14 MB per hour
        str(audio_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit("FFmpeg is not installed. Run: sudo apt-get install -y ffmpeg")
    except subprocess.CalledProcessError as error:
        sys.exit(f"FFmpeg failed:\n{error.stderr[-800:]}")


def transcribe(audio_path: Path) -> dict:
    """Send the audio to Whisper on Groq and get text with timestamps back."""
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not found. Check your .env file is saved in the main folder.")

    client = Groq()  # Automatically uses GROQ_API_KEY
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            file=(audio_path.name, f.read()),
            model="whisper-large-v3-turbo",               # Fast, accurate Whisper model
            response_format="verbose_json",               # Include timestamps
            timestamp_granularities=["segment", "word"],  # Sentence AND word timings
        )
    return result.to_dict()


def fmt(seconds: float) -> str:
    """Turn 125.4 into '02:05'."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python transcribe.py "YOUTUBE_LINK"  or  videos/file.mp4')

    source = sys.argv[1]

    # Is it a link or a file?
    if source.startswith("http"):
        print("0/3 Downloading from YouTube...")
        video = download_youtube(source)
    else:
        video = Path(source)
        if not video.exists():
            sys.exit(f"File not found: {video}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audio = OUT_DIR / f"{video.stem}.mp3"

    print("1/3 Extracting audio...")
    extract_audio(video, audio)

    size_mb = audio.stat().st_size / (1024 * 1024)
    if size_mb > MAX_MB:
        sys.exit(f"Audio is {size_mb:.1f} MB (limit {MAX_MB} MB). "
                 "Use a video under ~1.5 hours for now. Splitting comes later.")

    print(f"2/3 Transcribing ({size_mb:.1f} MB)...")
    data = transcribe(audio)

    print("3/3 Saving...")
    json_path = OUT_DIR / f"{video.stem}.json"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    for seg in data.get("segments", []):
        print(f"[{fmt(seg['start'])} - {fmt(seg['end'])}] {seg['text'].strip()}")

    print(f"\nDone. Language: {data.get('language')}")
    print(f"Video: {video}")
    print(f"Transcript: {json_path}")


if __name__ == "__main__":
    main()
