#!/usr/bin/env python3
"""
Local German zero-shot voice cloning pipeline.

Supports three engines:
  - f5-aihpi   : aihpi/F5-TTS-German (F5TTS_Base/model_420000.safetensors)
  - f5-hvoss   : hvoss-techfak/F5-TTS-German (model_f5tts_german.safetensors)
  - qwen3-base : mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit (Apple Silicon MLX)

Reference resolution order per persona:
  1. refs_local/<persona>.wav + .txt  (gitignored local recordings / YouTube excerpts)
  2. refs/<persona>.wav + .txt        (committed synthetic references)

Outputs:
  - assets/mc_ai_sandbox/sounds/chaos/<key>.ogg (or --out-dir)  (24 kHz mono OGG Vorbis)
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
from scipy.signal import resample_poly

# Ensure pydub / f5-tts can always find an ffmpeg binary (no Homebrew required).
_FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
_FFMPEG_DIR = str(Path(_FFMPEG_EXE).parent)
os.environ["PATH"] = _FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_FFMPEG_SHIM_DIR = Path(tempfile.gettempdir()) / "mc_ai_sandbox_ffmpeg_shim"
_FFMPEG_SHIM_DIR.mkdir(parents=True, exist_ok=True)
_FFMPEG_LINK = _FFMPEG_SHIM_DIR / "ffmpeg"
if not _FFMPEG_LINK.exists():
    try:
        _FFMPEG_LINK.symlink_to(_FFMPEG_EXE)
    except OSError:
        shutil.copy2(_FFMPEG_EXE, _FFMPEG_LINK)
os.environ["PATH"] = str(_FFMPEG_SHIM_DIR) + os.pathsep + os.environ["PATH"]

ROOT = Path(__file__).resolve().parent.parent
LINES_PATH = ROOT / "config" / "lines.json"
REFS_LOCAL_DIR = ROOT / "refs_local"
REFS_DIR = ROOT / "refs"
DEFAULT_OUT_DIR = ROOT / "assets" / "mc_ai_sandbox" / "sounds" / "chaos"

F5_MODELS = {
    "f5-aihpi": {
        "repo_id": "aihpi/F5-TTS-German",
        "ckpt_filename": "F5TTS_Base/model_420000.safetensors",
        "vocab_filename": "vocab.txt",
        "arch": "F5TTS_Base",
    },
    "f5-hvoss": {
        "repo_id": "hvoss-techfak/F5-TTS-German",
        "ckpt_filename": "model_f5tts_german.safetensors",
        "vocab_filename": "vocab.txt",
        "arch": "F5TTS_Base",
    },
}
QWEN3_BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"


def resolve_ref(persona: str) -> tuple[Path, Path]:
    for d in (REFS_LOCAL_DIR, REFS_DIR):
        wav_path = d / f"{persona}.wav"
        txt_path = d / f"{persona}.txt"
        if wav_path.exists() and txt_path.exists():
            return wav_path, txt_path
    raise FileNotFoundError(
        f"Missing reference files for persona '{persona}'. "
        f"Checked {REFS_LOCAL_DIR} and {REFS_DIR}."
    )


def postprocess_audio(wav: np.ndarray, sr: int, target_sr: int = 24000) -> np.ndarray:
    """Convert to mono float32, trim silence, normalize to -1.5 dBFS, resample to 24 kHz."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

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

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav * (0.84 / peak)

    return np.clip(wav, -1.0, 1.0)


def load_f5_engine(engine: str, requested_device: str):
    from pydub import AudioSegment

    AudioSegment.converter = str(_FFMPEG_LINK)

    import torch
    import torchaudio
    from huggingface_hub import hf_hub_download

    def _soundfile_torchaudio_load(uri, *args, **kwargs):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _soundfile_torchaudio_load
    from f5_tts.api import F5TTS

    if requested_device != "auto":
        device = requested_device
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    cfg = F5_MODELS[engine]
    print(f"Downloading / loading {engine} ({cfg['repo_id']})...")
    ckpt_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["ckpt_filename"])
    vocab_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["vocab_filename"])
    print(f"Initializing F5TTS(model={cfg['arch']}, device={device})...")
    return F5TTS(
        model=cfg["arch"],
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )


def infer_f5(f5tts, ref_wav: Path, ref_text: str, gen_text: str, speed: float, nfe_step: int, cfg_strength: float, seed: int):
    wav, sr, _ = f5tts.infer(
        ref_file=str(ref_wav),
        ref_text=ref_text,
        gen_text=gen_text,
        speed=speed,
        nfe_step=nfe_step,
        cfg_strength=cfg_strength,
        remove_silence=False,
        seed=seed,
        show_info=lambda *a, **kw: None,
    )
    return wav, sr


def load_qwen3_base_engine(model_id: str):
    from mlx_audio.tts.utils import load_model

    print(f"Loading Qwen3-TTS Base MLX model: {model_id}...")
    return load_model(model_id)


def infer_qwen3_base(model, ref_wav: Path, ref_text: str, gen_text: str, speed: float):
    chunks = []
    sr = 24000
    for result in model.generate(
        text=gen_text,
        ref_audio=str(ref_wav),
        ref_text=ref_text,
        lang_code="German",
        speed=speed,
    ):
        chunks.append(np.array(result.audio, dtype=np.float32).squeeze())
        sr = int(result.sample_rate)
    if not chunks:
        raise RuntimeError(f"No audio generated for: {gen_text}")
    wav = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    return wav, sr


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Minecraft German voices via zero-shot cloning")
    parser.add_argument(
        "--engine",
        choices=["f5-aihpi", "f5-hvoss", "qwen3-base"],
        default="qwen3-base",
        help="Voice cloning engine (default: qwen3-base)",
    )
    parser.add_argument(
        "--model",
        choices=["aihpi", "hvoss"],
        default=None,
        help="Legacy alias for --engine f5-aihpi / f5-hvoss",
    )
    parser.add_argument("--qwen-model", default=QWEN3_BASE_MODEL, help="HuggingFace ID for qwen3-base engine")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu (F5-TTS only)")
    parser.add_argument("--nfe-step", type=int, default=32, help="F5-TTS ODE steps")
    parser.add_argument("--cfg-strength", type=float, default=2.0, help="F5-TTS CFG strength")
    parser.add_argument("--speed", type=float, default=None, help="Override per-line speed")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (F5-TTS)")
    parser.add_argument("--only", nargs="*", help="Only generate specific clip keys")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for .ogg clips")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing .ogg files")
    args = parser.parse_args()

    engine = f"f5-{args.model}" if args.model else args.engine
    lines = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    if args.only:
        missing = [k for k in args.only if k not in lines]
        if missing:
            print(f"Unknown keys: {missing}", file=sys.stderr)
            return 1
        keys = args.only
    else:
        keys = list(lines.keys())

    needed_personas = sorted({lines[k]["persona"] for k in keys})
    refs: dict[str, tuple[Path, str]] = {}
    for p in needed_personas:
        wav_path, txt_path = resolve_ref(p)
        refs[p] = (wav_path, txt_path.read_text(encoding="utf-8").strip())
        print(f"Ref '{p}': {wav_path.relative_to(ROOT)}")

    if engine in F5_MODELS:
        model_obj = load_f5_engine(engine, args.device)
    else:
        model_obj = load_qwen3_base_engine(args.qwen_model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, key in enumerate(keys, 1):
        out_path = out_dir / f"{key}.ogg"
        if out_path.exists() and not args.overwrite:
            print(f"[{i:02d}/{len(keys):02d}] Skipping existing {key}.ogg (use --overwrite)")
            continue

        entry = lines[key]
        persona = entry["persona"]
        gen_text = entry["text"]
        speed = float(args.speed if args.speed is not None else entry.get("speed", 1.0))
        ref_wav, ref_text = refs[persona]

        print(f"[{i:02d}/{len(keys):02d}] {key} ({persona}, engine={engine}, speed={speed}): {gen_text}")
        if engine in F5_MODELS:
            wav, sr = infer_f5(model_obj, ref_wav, ref_text, gen_text, speed, args.nfe_step, args.cfg_strength, args.seed + i)
        else:
            wav, sr = infer_qwen3_base(model_obj, ref_wav, ref_text, gen_text, speed)

        wav_24k = postprocess_audio(wav, sr, target_sr=24000)
        sf.write(str(out_path), wav_24k, 24000, format="OGG", subtype="VORBIS")
        dur = len(wav_24k) / 24000.0
        print(f"         -> wrote {out_path.name} ({dur:.2f}s, {out_path.stat().st_size // 1024} KB)")

    print(f"\nDone! Generated {len(keys)} voice clips in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
