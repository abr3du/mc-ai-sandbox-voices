#!/usr/bin/env python3
"""
Generate local Kiezdeutsch / Fack ju Göhte character reference voice clips (.wav + .txt)
using Qwen3-TTS VoiceDesign on Apple Silicon (MLX).

These reference clips are saved to `refs/<persona>.wav` and `refs/<persona>.txt` and fed into
`scripts/generate_voices.py` (F5-TTS German zero-shot voice cloning). You can replace any
`refs/<persona>.wav` + `.txt` with your own recording at any time!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model

ROOT = Path(__file__).resolve().parent.parent
PERSONAS_PATH = ROOT / "config" / "personas.json"
REFS_DIR = ROOT / "refs"
DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"


def trim_and_normalize(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        thresh = peak * 10 ** (-40.0 / 20.0)
        idx = np.where(np.abs(wav) > thresh)[0]
        if idx.size > 0:
            pad = int(0.08 * sr)
            wav = wav[max(0, int(idx[0]) - pad) : min(len(wav), int(idx[-1]) + pad)]
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-6:
            wav = wav * (0.88 / peak)
    return np.clip(wav, -1.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Kiezdeutsch reference voice clips via Qwen3-TTS MLX")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace MLX VoiceDesign model ID")
    parser.add_argument("--only", nargs="*", help="Only generate specific personas")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing reference clips")
    args = parser.parse_args()

    personas = json.loads(PERSONAS_PATH.read_text(encoding="utf-8"))
    keys = args.only if args.only else list(personas.keys())
    unknown = [k for k in keys if k not in personas]
    if unknown:
        print(f"Unknown personas: {unknown}", file=sys.stderr)
        return 1

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading Qwen3-TTS VoiceDesign model: {args.model}")
    model = load_model(args.model)

    for key in keys:
        wav_path = REFS_DIR / f"{key}.wav"
        txt_path = REFS_DIR / f"{key}.txt"
        if wav_path.exists() and not args.overwrite:
            print(f"Skipping existing {wav_path.name} (use --overwrite to regenerate)")
            continue

        spec = personas[key]
        print(f"\nGenerating persona '{key}': {spec['description']}")
        chunks = []
        sr = 24000
        for result in model.generate_voice_design(
            text=spec["ref_text"],
            instruct=spec["instruct"],
            language="German",
        ):
            chunks.append(np.array(result.audio, dtype=np.float32).squeeze())
            sr = int(result.sample_rate)

        if not chunks:
            print(f"ERROR: No audio produced for {key}", file=sys.stderr)
            return 1

        audio = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        audio = trim_and_normalize(audio, sr)
        sf.write(str(wav_path), audio, sr, subtype="PCM_16")
        txt_path.write_text(spec["ref_text"].strip() + "\n", encoding="utf-8")
        print(f"  -> saved {wav_path.name} ({len(audio) / sr:.2f}s @ {sr} Hz)")

    print(f"\nAll reference clips ready in {REFS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
