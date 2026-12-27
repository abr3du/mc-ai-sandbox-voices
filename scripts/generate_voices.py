#!/usr/bin/env python3
"""
Local German zero-shot voice cloning pipeline using F5-TTS German.

Reads:
  - config/lines.json     (52 Minecraft Chaos Village lines + persona mapping)
  - refs/<persona>.wav    (6-12s Kiezdeutsch / Fack ju Göhte reference voice clips)
  - refs/<persona>.txt    (exact German transcript of each reference clip)

Outputs:
  - assets/mc_ai_sandbox/sounds/chaos/<key>.ogg  (24 kHz mono OGG Vorbis)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

# Ensure pydub / f5-tts can always find an ffmpeg binary (no Homebrew required).
_FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
_FFMPEG_DIR = str(Path(_FFMPEG_EXE).parent)
os.environ["PATH"] = _FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Provide an `ffmpeg` symlink in a temp dir if imageio_ffmpeg's binary has a platform suffix.
_FFMPEG_SHIM_DIR = Path(tempfile.gettempdir()) / "mc_ai_sandbox_ffmpeg_shim"
_FFMPEG_SHIM_DIR.mkdir(parents=True, exist_ok=True)
_FFMPEG_LINK = _FFMPEG_SHIM_DIR / "ffmpeg"
if not _FFMPEG_LINK.exists():
    try:
        _FFMPEG_LINK.symlink_to(_FFMPEG_EXE)
    except OSError:
        shutil.copy2(_FFMPEG_EXE, _FFMPEG_LINK)
os.environ["PATH"] = str(_FFMPEG_SHIM_DIR) + os.pathsep + os.environ["PATH"]

from pydub import AudioSegment  # noqa: E402

AudioSegment.converter = str(_FFMPEG_LINK)

import torch  # noqa: E402
import torchaudio  # noqa: E402

# Avoid torchaudio 2.11+ torchcodec dylib requirement (no Homebrew ffmpeg needed).
def _soundfile_torchaudio_load(uri, *args, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr

torchaudio.load = _soundfile_torchaudio_load

from f5_tts.api import F5TTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LINES_PATH = ROOT / "config" / "lines.json"
REFS_DIR = ROOT / "refs"
OUT_DIR = ROOT / "assets" / "mc_ai_sandbox" / "sounds" / "chaos"

MODELS = {
    "aihpi": {
        "repo_id": "aihpi/F5-TTS-German",
        "ckpt_filename": "F5TTS_Base/model_420000.safetensors",
        "vocab_filename": "vocab.txt",
        "arch": "F5TTS_Base",
    },
    "hvoss": {
        "repo_id": "hvoss-techfak/F5-TTS-German",
        "ckpt_filename": "model_f5tts_german.safetensors",
        "vocab_filename": "vocab.txt",
        "arch": "F5TTS_Base",
    },
}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def postprocess_audio(wav: np.ndarray, sr: int, target_sr: int = 24000) -> np.ndarray:
    """Convert to mono float32, trim silence, normalize to -1.5 dBFS, resample to 24 kHz."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    # Trim leading/trailing silence below -42 dB with 60ms padding
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        thresh = peak * 10 ** (-42.0 / 20.0)
        idx = np.where(np.abs(wav) > thresh)[0]
        if idx.size > 0:
            pad = int(0.06 * sr)
            start = max(0, int(idx[0]) - pad)
            end = min(len(wav), int(idx[-1]) + pad)
            wav = wav[start:end]

    if sr != target_sr and wav.size > 0:
        wav = resample_poly(wav, target_sr, sr).astype(np.float32)

    # Peak normalize to -1.5 dBFS (~0.84) for punchy 3D Minecraft positional playback
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav * (0.84 / peak)

    return np.clip(wav, -1.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Minecraft German voices with F5-TTS German")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="aihpi", help="German F5-TTS checkpoint")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--nfe-step", type=int, default=32, help="Flow matching ODE steps (default: 32)")
    parser.add_argument("--cfg-strength", type=float, default=2.2, help="Classifier-free guidance strength")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--only", nargs="*", help="Only generate specific clip keys (e.g. ex_0_a weiche_f)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing .ogg files")
    args = parser.parse_args()

    lines = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    if args.only:
        missing = [k for k in args.only if k not in lines]
        if missing:
            print(f"Unknown keys: {missing}", file=sys.stderr)
            return 1
        keys = args.only
    else:
        keys = list(lines.keys())

    # Verify all required reference files exist
    needed_personas = sorted({lines[k]["persona"] for k in keys})
    refs: dict[str, tuple[Path, str]] = {}
    for p in needed_personas:
        wav_path = REFS_DIR / f"{p}.wav"
        txt_path = REFS_DIR / f"{p}.txt"
        if not wav_path.exists() or not txt_path.exists():
            print(
                f"Missing reference files for persona '{p}': expected {wav_path} and {txt_path}.\n"
                f"Run `uv run python scripts/generate_refs.py` first or drop in your own .wav/.txt pair.",
                file=sys.stderr,
            )
            return 1
        refs[p] = (wav_path, txt_path.read_text(encoding="utf-8").strip())

    cfg = MODELS[args.model]
    print(f"Downloading / loading F5-TTS German ({cfg['repo_id']})...")
    ckpt_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["ckpt_filename"])
    vocab_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["vocab_filename"])

    device = pick_device(args.device)
    print(f"Initializing F5TTS(model={cfg['arch']}, device={device})...")
    f5tts = F5TTS(
        model=cfg["arch"],
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, key in enumerate(keys, 1):
        out_path = OUT_DIR / f"{key}.ogg"
        if out_path.exists() and not args.overwrite:
            print(f"[{i:02d}/{len(keys):02d}] Skipping existing {key}.ogg (use --overwrite to regenerate)")
            continue

        entry = lines[key]
        persona = entry["persona"]
        gen_text = entry["text"]
        speed = float(entry.get("speed", 1.0))
        ref_wav, ref_text = refs[persona]

        print(f"[{i:02d}/{len(keys):02d}] {key} ({persona}, speed={speed}): {gen_text}")
        wav, sr, _ = f5tts.infer(
            ref_file=str(ref_wav),
            ref_text=ref_text,
            gen_text=gen_text,
            speed=speed,
            nfe_step=args.nfe_step,
            cfg_strength=args.cfg_strength,
            remove_silence=False,
            seed=args.seed + i,
            show_info=lambda *a, **kw: None,
        )

        wav_24k = postprocess_audio(wav, sr, target_sr=24000)
        sf.write(str(out_path), wav_24k, 24000, format="OGG", subtype="VORBIS")
        dur = len(wav_24k) / 24000.0
        print(f"         -> wrote {out_path.name} ({dur:.2f}s, {out_path.stat().st_size // 1024} KB)")

    print(f"\nDone! Generated {len(keys)} voice clips in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
