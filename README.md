# MC AI Sandbox German Voices (F5-TTS German Zero-Shot Cloning)

Local German zero-shot voice cloning pipeline for the **MC AI Sandbox** Minecraft 26.4.1 3D positional voice resource pack, featuring expressive **Kiezdeutsch / Fack ju Göhte**-style character voices instead of generic TTS.

## Architecture

1. **Kiezdeutsch Character Reference Voices (`refs/`)**
   - 6 distinct schoolyard personas (`chantal_f`, `zeki_m`, `ayla_f`, `mert_m`, `lehrerin_f`, `direktor_m`) defined in [`config/personas.json`](config/personas.json).
   - Generated locally on Apple Silicon via `Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` (`mlx-audio`), or drop in your own 6–12 second `.wav` + `.txt` reference clips in `refs/` to clone any voice!
2. **Zero-Shot German Voice Cloning (`scripts/generate_voices.py`)**
   - Uses [`aihpi/F5-TTS-German`](https://huggingface.co/aihpi/F5-TTS-German) (`F5TTS_Base/model_420000.safetensors`, trained on Emilia_DE + Common Voice) via `f5-tts` on local GPU (`mps` / `cuda` / `cpu`), with optional `--model hvoss` (`hvoss-techfak/F5-TTS-German`).
   - Synthesizes all 52 lines in [`config/lines.json`](config/lines.json) into 24 kHz mono OGG Vorbis clips under `assets/mc_ai_sandbox/sounds/chaos/`.
3. **Minecraft Resource Pack Builder (`scripts/build_pack.py`)**
   - Generates `pack.mcmeta` (`min_format: 104`, `max_format: 104`), `assets/mc_ai_sandbox/sounds.json` (3D positional attenuation distance 36), and packages `dist/chaos-voice-pack.zip` with SHA1/SHA256 checksums.

## Quick Start (Local)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12 and a bundled `ffmpeg` via `imageio-ffmpeg` are handled automatically).

```bash
# 1. Install dependencies
uv sync --python 3.12

# 2. (Optional) Regenerate Kiezdeutsch reference voices in refs/ via Qwen3-TTS MLX
uv run python scripts/generate_refs.py --overwrite

# 3. Clone all 52 voice clips locally with F5-TTS German
uv run python scripts/generate_voices.py --overwrite

#    Or regenerate specific lines / switch German checkpoint:
uv run python scripts/generate_voices.py --only ex_0_a ex_0_b --overwrite
uv run python scripts/generate_voices.py --model hvoss --overwrite

# 4. Package the Minecraft 26.4.1 resource pack zip + SHA1
uv run python scripts/build_pack.py --version v3
```

## Customizing Voices

To clone your own voice (or any custom Kiezdeutsch speaker):
1. Replace `refs/<persona>.wav` with a clean 6–12 second mono recording.
2. Put the exact German transcript in `refs/<persona>.txt`.
3. Re-run `uv run python scripts/generate_voices.py --overwrite && uv run python scripts/build_pack.py`.
