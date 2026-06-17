"""Core download + clipping logic.

Keeps the heavy lifting (yt-dlp + ffmpeg) out of the web layer so it can be
reused/tested independently.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Callable, Optional

# Note: yt_dlp is imported lazily inside download_video() so that the clipping
# helpers (Segment, make_clip) can be reused without the downloader installed.


# --- time parsing ----------------------------------------------------------

def parse_timestamp(value) -> float:
    """Parse a timestamp into seconds.

    Accepts raw seconds (int/float/"42.5") or colon notation:
    "SS", "MM:SS", "HH:MM:SS" (fractional seconds allowed).
    """
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        raise ValueError("empty timestamp")
    if ":" in text:
        seconds = 0.0
        for part in text.split(":"):
            seconds = seconds * 60 + float(part)
        return seconds
    return float(text)


@dataclass
class Segment:
    start: float
    end: float

    @classmethod
    def from_raw(cls, start, end) -> "Segment":
        s = parse_timestamp(start)
        e = parse_timestamp(end)
        if e <= s:
            raise ValueError(f"segment end ({e}) must be after start ({s})")
        return cls(s, e)


# --- download --------------------------------------------------------------

def download_video(
    url: str,
    cache_dir: str,
    progress_hook: Optional[Callable[[dict], None]] = None,
) -> tuple[str, dict]:
    """Download the source video, caching by YouTube id so repeated clip
    operations on the same video skip the download.

    Returns (path_to_file, info_dict).
    """
    import yt_dlp

    os.makedirs(cache_dir, exist_ok=True)

    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    video_id = info["id"]

    # Reuse an already-downloaded copy if present.
    for name in os.listdir(cache_dir):
        if name.startswith(video_id + "."):
            return os.path.join(cache_dir, name), info

    opts = {
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "outtmpl": os.path.join(cache_dir, f"{video_id}.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    if progress_hook:
        opts["progress_hooks"] = [progress_hook]

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    for name in os.listdir(cache_dir):
        if name.startswith(video_id + "."):
            return os.path.join(cache_dir, name), info

    raise RuntimeError("download finished but output file was not found")


# --- clipping --------------------------------------------------------------

def _build_filter(segments: list[Segment]) -> str:
    """Build an ffmpeg filter_complex that trims each segment and concatenates
    them into a single output stream (frame-accurate, single pass)."""
    chains = []
    concat_inputs = []
    for i, seg in enumerate(segments):
        chains.append(
            f"[0:v]trim=start={seg.start}:end={seg.end},"
            f"setpts=PTS-STARTPTS[v{i}]"
        )
        chains.append(
            f"[0:a]atrim=start={seg.start}:end={seg.end},"
            f"asetpts=PTS-STARTPTS[a{i}]"
        )
        concat_inputs.append(f"[v{i}][a{i}]")
    concat = (
        "".join(concat_inputs)
        + f"concat=n={len(segments)}:v=1:a=1[outv][outa]"
    )
    return ";".join(chains) + ";" + concat


def make_clip(
    input_path: str,
    segments: list[Segment],
    output_path: str,
    on_log: Optional[Callable[[str], None]] = None,
) -> str:
    """Extract `segments` from `input_path` and concatenate into one mp4."""
    if not segments:
        raise ValueError("no segments provided")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-filter_complex", _build_filter(segments),
        "-map", "[outv]",
        "-map", "[outa]",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-c:a", "aac",
        "-movflags", "+faststart",
        output_path,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if on_log:
            on_log(line.rstrip())
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg exited with code {code}")
    return output_path
