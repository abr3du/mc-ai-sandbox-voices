#!/usr/bin/env python3
"""
Local German zero-shot voice cloning pipeline supporting two backends:
  - f5          : F5-TTS German (default; uses refs/<persona>.wav + .txt)
  - chatterbox  : Chatterbox Multilingual (resemble-ai/chatterbox; supports
                  cross-lingual accent transfer from Syrian Arabic / Ukrainian /
                  German refs/<persona>.wav WITHOUT requiring a .txt transcript)

Reads:
  - config/personas.json  (8 personas: ~67% Syrian/Ukrainian youth + German youth + staff)
  - config/lines.json     (94 Minecraft Chaos Village lines + persona mapping)
  - refs/<persona>.wav    (6-12s reference voice clips)
  - refs/<persona>.txt    (required for --engine f5 only)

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
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PERSONAS_PATH = ROOT / "config" / "personas.json"
LINES_PATH = ROOT / "config" / "lines.json"
REFS_DIR = ROOT / "refs"
OUT_DIR = ROOT / "assets" / "mc_ai_sandbox" / "sounds" / "chaos"

F5_MODELS = {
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


def setup_ffmpeg_shim() -> None:
    """Ensure pydub / f5-tts can always find an ffmpeg binary (no Homebrew required)."""
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = str(Path(ffmpeg_exe).parent)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    shim_dir = Path(tempfile.gettempdir()) / "mc_ai_sandbox_ffmpeg_shim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    link_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ffmpeg_link = shim_dir / link_name
    if not ffmpeg_link.exists():
        try:
            ffmpeg_link.symlink_to(ffmpeg_exe)
        except OSError:
            shutil.copy2(ffmpeg_exe, ffmpeg_link)
    os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ["PATH"]

    try:
        from pydub import AudioSegment

        AudioSegment.converter = str(ffmpeg_link)
    except ImportError:
        pass


def pick_device(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def postprocess_audio(wav: Any, sr: int, target_sr: int = 24000) -> Any:
    """Convert to mono float32, trim silence, normalize to -1.5 dBFS, resample to 24 kHz."""
    import numpy as np
    from scipy.signal import resample_poly

    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()

    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=0 if wav.shape[0] < wav.shape[-1] else -1)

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


def run_f5(
    args: argparse.Namespace,
    keys: list[str],
    lines: dict[str, Any],
    refs: dict[str, tuple[Path, str]],
) -> int:
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import hf_hub_download

    setup_ffmpeg_shim()

    # Avoid torchaudio 2.11+ torchcodec dylib requirement (no Homebrew ffmpeg needed).
    def _soundfile_torchaudio_load(uri, *a, **kw):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _soundfile_torchaudio_load

    try:
        from f5_tts.api import F5TTS
    except ImportError:
        print("f5-tts is not installed. Run `uv sync --python 3.12` first.", file=sys.stderr)
        return 1

    cfg = F5_MODELS[args.model]
    print(f"Downloading / loading F5-TTS German ({cfg['repo_id']})...")
    ckpt_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["ckpt_filename"])
    vocab_file = hf_hub_download(repo_id=cfg["repo_id"], filename=cfg["vocab_filename"])

    device = pick_device(args.device, torch)
    print(f"Initializing F5TTS(model={cfg['arch']}, device={device})...")
    f5tts = F5TTS(
        model=cfg["arch"],
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        device=device,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = 0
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
        generated += 1

    print(f"\nDone! Generated {generated} voice clip(s) (of {len(keys)} requested) in {OUT_DIR}")
    return 0


def run_chatterbox(
    args: argparse.Namespace,
    keys: list[str],
    lines: dict[str, Any],
    personas: dict[str, Any],
    refs: dict[str, Path],
) -> int:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import soundfile as sf
    import torch

    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    except ImportError:
        print(
            "chatterbox-tts is not installed. Install it with:\n"
            "  uv sync --extra chatterbox\n"
            "or:\n"
            "  pip install chatterbox-tts",
            file=sys.stderr,
        )
        return 1

    device = pick_device(args.device, torch)
    print(f"Loading ChatterboxMultilingualTTS (device={device})...")
    if device in ("cpu", "mps"):
        _orig_torch_load = torch.load

        def _safe_torch_load(*largs, **lkwargs):
            lkwargs.setdefault("map_location", torch.device(device))
            return _orig_torch_load(*largs, **lkwargs)

        torch.load = _safe_torch_load
        try:
            model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        finally:
            torch.load = _orig_torch_load
    else:
        model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    model_sr = int(getattr(model, "sr", 24000))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = 0
    for i, key in enumerate(keys, 1):
        out_path = OUT_DIR / f"{key}.ogg"
        if out_path.exists() and not args.overwrite:
            print(f"[{i:02d}/{len(keys):02d}] Skipping existing {key}.ogg (use --overwrite to regenerate)")
            continue

        entry = lines[key]
        persona_id = entry["persona"]
        persona_cfg = personas.get(persona_id, {})
        gen_text = entry["text"]
        ref_wav = refs[persona_id]

        exaggeration = (
            args.exaggeration
            if args.exaggeration is not None
            else float(persona_cfg.get("exaggeration", 0.55))
        )
        cfg_weight = (
            args.cfg_weight
            if args.cfg_weight is not None
            else float(persona_cfg.get("cfg_weight", 0.50))
        )

        print(
            f"[{i:02d}/{len(keys):02d}] {key} ({persona_id}, exag={exaggeration:.2f}, cfg={cfg_weight:.2f}): {gen_text}"
        )
        wav = model.generate(
            gen_text,
            language_id="de",
            audio_prompt_path=str(ref_wav),
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )

        wav_24k = postprocess_audio(wav, model_sr, target_sr=24000)
        sf.write(str(out_path), wav_24k, 24000, format="OGG", subtype="VORBIS")
        dur = len(wav_24k) / 24000.0
        print(f"         -> wrote {out_path.name} ({dur:.2f}s, {out_path.stat().st_size // 1024} KB)")
        generated += 1

    print(f"\nDone! Generated {generated} voice clip(s) (of {len(keys)} requested) in {OUT_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Minecraft German voices with F5-TTS German or Chatterbox Multilingual"
    )
    parser.add_argument(
        "--engine",
        choices=["f5", "chatterbox"],
        default="f5",
        help="Voice cloning backend: 'f5' (default) or 'chatterbox' (cross-lingual accent transfer)",
    )
    parser.add_argument("--model", choices=list(F5_MODELS.keys()), default="aihpi", help="German F5-TTS checkpoint")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--nfe-step", type=int, default=32, help="[f5] Flow matching ODE steps (default: 32)")
    parser.add_argument("--cfg-strength", type=float, default=2.2, help="[f5] Classifier-free guidance strength")
    parser.add_argument("--seed", type=int, default=42, help="[f5] Base random seed")
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=None,
        help="[chatterbox] Override per-persona emotion exaggeration (0.0-1.5)",
    )
    parser.add_argument(
        "--cfg-weight",
        type=float,
        default=None,
        help="[chatterbox] Override per-persona CFG weight (0.0-1.0)",
    )
    parser.add_argument("--only", nargs="*", help="Only generate specific clip keys (e.g. ex_0_a weiche_sy_m)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing .ogg files")
    args = parser.parse_args()

    personas = json.loads(PERSONAS_PATH.read_text(encoding="utf-8"))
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
    unknown_personas = [p for p in needed_personas if p not in personas]
    if unknown_personas:
        print(f"Lines reference unknown personas not in personas.json: {unknown_personas}", file=sys.stderr)
        return 1

    if args.engine == "chatterbox":
        wav_refs: dict[str, Path] = {}
        for p in needed_personas:
            wav_path = REFS_DIR / f"{p}.wav"
            if not wav_path.exists():
                print(
                    f"Missing reference audio for persona '{p}': expected {wav_path}.\n"
                    f"Drop in a clean 6-12s .wav (German, Ukrainian, or Syrian Arabic) or run generate_refs.py.",
                    file=sys.stderr,
                )
                return 1
            wav_refs[p] = wav_path
        return run_chatterbox(args, keys, lines, personas, wav_refs)

    f5_refs: dict[str, tuple[Path, str]] = {}
    for p in needed_personas:
        wav_path = REFS_DIR / f"{p}.wav"
        txt_path = REFS_DIR / f"{p}.txt"
        if not wav_path.exists() or not txt_path.exists():
            print(
                f"Missing reference files for persona '{p}': expected {wav_path} and {txt_path}.\n"
                f"Run `uv run python scripts/generate_refs.py` first, drop in your own .wav/.txt pair,\n"
                f"or use `--engine chatterbox` (requires only .wav).",
                file=sys.stderr,
            )
            return 1
        f5_refs[p] = (wav_path, txt_path.read_text(encoding="utf-8").strip())
    return run_f5(args, keys, lines, f5_refs)


if __name__ == "__main__":
    raise SystemExit(main())
