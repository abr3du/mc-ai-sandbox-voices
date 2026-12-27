# MC AI Sandbox German Voices (v4 — Local Zero-Shot Cloning)

Local German zero-shot voice cloning pipeline for the **MC AI Sandbox** Minecraft 26.4.1 3D positional voice resource pack, tuned for grounded, close-mic Kiezdeutsch / podcast-style voices instead of generic TTS or theatrical cartoon acting.

## Architecture

1. **Reference Voices (`refs_local/` & `refs/`)**
   - Resolution order per persona: `refs_local/<persona>.wav + .txt` (gitignored local recordings / YouTube excerpts) first, then `refs/<persona>.wav + .txt` (committed synthetic references).
   - **Male Kiezdeutsch personas (`modouzi_m`, `nizar_m`, `shayan_m`):** Extracted locally into gitignored `refs_local/` from a German podcast episode via [`scripts/extract_youtube_refs.py`](scripts/extract_youtube_refs.py) (third-party YouTube audio is never committed to this public repo).
   - **Female close-mic personas (`chantal_f`, `ayla_f`, `lehrerin_f`):** Committed in `refs/`, generated locally on Apple Silicon via `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` using calm, natural studio-podcast prompts.
2. **Zero-Shot Voice Cloning (`scripts/generate_voices.py`)**
   - Default engine: **`qwen3-base`** (`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` on Apple Silicon MLX) — selected after A/B listening tests against `f5-aihpi` and `f5-hvoss` for best word fidelity, close-mic warmth, and natural Kiezdeutsch prosody.
   - Alternative F5-TTS German engines also supported: `--engine f5-aihpi` (`aihpi/F5-TTS-German`) and `--engine f5-hvoss` (`hvoss-techfak/F5-TTS-German`).
   - Synthesizes all 52 lines in [`config/lines.json`](config/lines.json) into 24 kHz mono OGG Vorbis clips under `assets/mc_ai_sandbox/sounds/chaos/`.
3. **Minecraft Resource Pack Builder (`scripts/build_pack.py`)**
   - Generates `pack.mcmeta` (`min_format: 104`, `max_format: 104`), `assets/mc_ai_sandbox/sounds.json` (3D positional attenuation distance 36), and packages `dist/chaos-voice-pack.zip` with SHA1/SHA256 checksums.

## Quick Start (Local)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12 and a bundled `ffmpeg` via `imageio-ffmpeg` are handled automatically).

```bash
# 1. Install dependencies
uv sync --python 3.12

# 2. Extract your local Kiezdeutsch reference clips into refs_local/ (gitignored)
uv run python scripts/extract_youtube_refs.py download "https://www.youtube.com/watch?v=ABuowzxhezc" --section 00:03:00-00:09:00
uv run python scripts/extract_youtube_refs.py slice --src .cache/youtube_ABuowzxhezc.wav --start 165.40 --end 171.55 --name modouzi_m --text "Man hat vor nichts Angst, aber wiederum hat man Angst, dass man wieder da landet, weißte meine? Und so ist halt diese Paranoia, was Höhenflüge betrifft oder was so Sachen."
uv run python scripts/extract_youtube_refs.py slice --src .cache/youtube_ABuowzxhezc.wav --start 299.90 --end 306.72 --name shayan_m --text "Bruder, er war ja damals schon, Bruder, eine Erscheinung. Das ist nicht jetzt, guck mal, er sieht sehr, sehr stylisch aus, er sieht aus wie ein Star."
uv run python scripts/extract_youtube_refs.py slice --src .cache/youtube_ABuowzxhezc.wav --start 360.34 --end 364.80 --name nizar_m --text "Und noch weitere Gäste, die wir euch doch nicht nennen aus marketingtechnischen Gründen."

# 3. (Optional) Regenerate calm close-mic female references in refs/
uv run python scripts/generate_refs.py --only chantal_f ayla_f lehrerin_f --overwrite

# 4. Clone all 52 voice clips locally with Qwen3-TTS Base MLX (or --engine f5-aihpi / f5-hvoss)
uv run python scripts/generate_voices.py --engine qwen3-base --overwrite

# 5. Package the Minecraft 26.4.1 resource pack zip + SHA1
uv run python scripts/build_pack.py --version v4
```

## Customizing Voices

Drop any clean 5–10 second mono `.wav` + exact verbatim `.txt` transcript into `refs_local/<persona>.wav` / `.txt` (it overrides `refs/` automatically), then re-run `uv run python scripts/generate_voices.py --overwrite && uv run python scripts/build_pack.py --version v4`.
