# MC AI Sandbox German Voices (2026 Multilingual Youth Voice Pack)

Local German zero-shot voice cloning pipeline for the **MC AI Sandbox** Minecraft 26.4.1 3D positional voice resource pack, reflecting a contemporary **2026 German schoolyard** (~67% Syrian-German and Ukrainian-German student personas, plus local German teens and school staff).

## Personas (`config/personas.json`)

8 distinct personas used across **94 voice clips** in [`config/lines.json`](config/lines.json) (48 persona-aware theme clips + 16 per-persona reactions + 26 exact `FALLBACK_EXCHANGES` lines + 4 PA announcements):

| Persona ID | Group | Description |
|---|---|---|
| `tarik_sy_m` | `syrian_youth` | Syrian-German teen boy (15–17), Levantine-accented German + 2026 slang |
| `layla_sy_f` | `syrian_youth` | Syrian-German teen girl (15–17), expressive bilingual German-Levantine cadence |
| `danylo_ua_m` | `ukrainian_youth` | Ukrainian-German teen boy (15–17), light Ukrainian accent, gaming/IT vibe |
| `sofia_ua_f` | `ukrainian_youth` | Ukrainian-German teen girl (15–17), clear sarcastic Ukrainian-accented German |
| `jonas_de_m` | `german_youth` | Local German teen boy (15–17), contemporary 2026 schoolyard slang |
| `mia_de_f` | `german_youth` | Local German teen girl (15–17), contemporary TikTok-DE schoolyard tone |
| `lehrerin_f` | `staff` | Exasperated German teacher (30s) — phone bans, ChatGPT homework |
| `direktor_m` | `staff` | Fed-up booming German principal (40s–50s) — PA announcements, WLAN, chemistry smoke |

Inspect all personas and current reference file status:

```bash
uv run python scripts/generate_refs.py --list
```

## Recommended Open Speech Datasets for Reference Clips (`refs/`)

Because `Qwen3-TTS-VoiceDesign` does not natively cover Arabic or Ukrainian, and `F5-TTS-German` can neutralize L2 accents, dropping **clean 6–12 s mono `.wav` clips** from real speakers gives far more authentic results with **Chatterbox Multilingual**:

- **Syrian / Levantine Arabic youth (`tarik_sy_m`, `layla_sy_f`):**
  - [Mozilla Common Voice](https://commonvoice.mozilla.org/) (`de` filtered by Arabic accent, or `ar` young speakers for cross-lingual cloning)
  - Hugging Face: `oddadmix/arabic-audio-collection-syrian-podcast` (~116 h Syrian Arabic speech)
  - Hugging Face: `SpeechDataAI/levantine-arabic-conversational-speech`
- **Ukrainian youth (`danylo_ua_m`, `sofia_ua_f`):**
  - [Mozilla Common Voice](https://commonvoice.mozilla.org/) (`de` filtered by Ukrainian/Russian accent, or `uk` young speakers)
  - Hugging Face: `patriotyk/HolosTTS` (open-source multi-speaker Ukrainian TTS dataset)
  - Hugging Face: `google/fleurs` (`uk_ua` split)
- **Local German youth & staff (`jonas_de_m`, `mia_de_f`, `lehrerin_f`, `direktor_m`):**
  - [Mozilla Common Voice](https://commonvoice.mozilla.org/) (`de`, filtered by age bracket)
  - [BAS — RVG-J](https://www.bas.uni-muenchen.de/Bas/) (German juvenile speech corpus, CLARIN research access)

## Voice Cloning Backends (`scripts/generate_voices.py`)

1. **Chatterbox Multilingual (`--engine chatterbox`, recommended for authentic accents):**
   - Uses `resemble-ai/chatterbox` (MIT license) with native German (`de`), Arabic (`ar`), and Russian (`ru`) support and **cross-lingual zero-shot cloning**.
   - Requires **only `refs/<persona>.wav`** (no `.txt` transcript needed!), so you can feed real Syrian Arabic or Ukrainian speaker clips and generate natural German lines with subtle accent color and per-persona `exaggeration` / `cfg_weight`.
2. **F5-TTS German (`--engine f5`, default):**
   - Uses [`aihpi/F5-TTS-German`](https://huggingface.co/aihpi/F5-TTS-German) (or `--model hvoss`).
   - Requires both `refs/<persona>.wav` and exact German transcript `refs/<persona>.txt`.

## Quick Start (Local)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12).

```bash
# 1. Install base dependencies (or add `--extra chatterbox` for cross-lingual accent cloning)
uv sync --python 3.12
uv sync --python 3.12 --extra chatterbox

# 2. Check persona roster & ref files
uv run python scripts/generate_refs.py --list

# 3. (Optional) Generate missing German ref clips via Qwen3-TTS MLX (Apple Silicon)
uv run python scripts/generate_refs.py --overwrite

# 4a. Recommended: Clone all 94 lines with Chatterbox Multilingual (cross-lingual accents)
uv run python scripts/generate_voices.py --engine chatterbox --overwrite

# 4b. Or clone with F5-TTS German (default)
uv run python scripts/generate_voices.py --engine f5 --overwrite

# 5. Package the Minecraft 26.4.1 resource pack zip + legacy aliases + SHA1
uv run python scripts/build_pack.py --version v5
```

## Publishing `v5` to `mc-ai-sandbox`

1. Upload `dist/chaos-voice-pack.zip` to a fresh GitHub Release tag (use the same new tag with `--version`) on `abr3du/mc-ai-sandbox-voices`.
2. Copy the printed `url`, `sha1`, and `persona_keys=true` block into `mc-ai-sandbox/src/main/resources/chaos_voice_pack.properties`.
3. Note: `build_pack.py` also generates backward-compatible `chaos.<theme>_f/_m` and `chaos.react_f/_m_*` aliases in `sounds.json`, so older mod versions continue working with the `v5` pack.
