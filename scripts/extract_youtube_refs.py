#!/usr/bin/env python3
"""
Download a YouTube podcast excerpt locally into .cache/ and transcribe candidate
5.5-10.5s solo speaker reference segments for refs_local/.

Note: refs_local/ and .cache/ are gitignored so third-party YouTube audio is
never committed to the public repository.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
REFS_LOCAL_DIR = ROOT / "refs_local"


def ensure_ffmpeg_shim() -> Path:
    import shutil
    import tempfile

    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    shim_dir = Path(tempfile.gettempdir()) / "mc_ai_sandbox_ffmpeg_shim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    link = shim_dir / "ffmpeg"
    if not link.exists():
        try:
            link.symlink_to(exe)
        except OSError:
            shutil.copy2(exe, link)
    return link


def download_section(url: str, section: str, out_wav: Path) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = ensure_ffmpeg_shim()
    cmd = [
        "uvx",
        "yt-dlp",
        "--ffmpeg-location",
        str(ffmpeg_bin),
        "-f",
        "251/140/bestaudio",
        "--download-sections",
        f"*{section}",
        "-x",
        "--audio-format",
        "wav",
        "--postprocessor-args",
        "ffmpeg:-ar 24000 -ac 1",
        "-o",
        str(out_wav.with_suffix(".%(ext)s")),
        url,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def normalize_clip(wav: np.ndarray, target_peak: float = 0.84) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav * (target_peak / peak)
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def save_slice(src_wav: Path, start: float, end: float, out_name: str, text: str) -> None:
    audio, sr = sf.read(str(src_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 24000:
        audio = resample_poly(audio, 24000, sr).astype(np.float32)
        sr = 24000
    chunk = audio[int(start * sr) : int(end * sr)]
    chunk = normalize_clip(chunk)
    REFS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    wav_out = REFS_LOCAL_DIR / f"{out_name}.wav"
    txt_out = REFS_LOCAL_DIR / f"{out_name}.txt"
    sf.write(str(wav_out), chunk, sr, subtype="PCM_16")
    txt_out.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"Saved {wav_out} ({len(chunk)/sr:.2f}s) | {text.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract local YouTube podcast reference clips")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download a time window from YouTube")
    dl.add_argument("url")
    dl.add_argument("--section", default="00:03:00-00:09:00")
    dl.add_argument("--out", default=str(CACHE_DIR / "youtube_ABuowzxhezc.wav"))

    sl = sub.add_parser("slice", help="Slice a verified speaker segment into refs_local/")
    sl.add_argument("--src", required=True)
    sl.add_argument("--start", type=float, required=True)
    sl.add_argument("--end", type=float, required=True)
    sl.add_argument("--name", required=True)
    sl.add_argument("--text", required=True)

    args = parser.parse_args()
    if args.cmd == "download":
        download_section(args.url, args.section, Path(args.out))
    elif args.cmd == "slice":
        save_slice(Path(args.src), args.start, args.end, args.name, args.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
