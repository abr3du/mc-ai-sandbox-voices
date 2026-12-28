# TODO — Generate & Publish `v4` 2026 Youth Voices on Apple Silicon

Branch: **`feat/youth-culture-2026-voices`**

The 8 personas (`~67%` Syrian/Ukrainian-German youth + local German teens + school staff), all **94 lines** in `config/lines.json`, the Chatterbox Multilingual backend, and all **6 real Hugging Face reference `.wav` clips** (plus existing `lehrerin_f.wav` & `direktor_m.wav`) are already committed in `refs/`:

- `tarik_sy_m.wav` (5.94 s, F0 = 129.7 Hz) — `oddadmix/arabic-audio-collection-syrian-podcast`
- `layla_sy_f.wav` (7.90 s, F0 = 179.1 Hz) — `oddadmix/arabic-audio-collection-syrian-podcast`
- `danylo_ua_m.wav` (7.51 s, F0 = 117.6 Hz) — `mort666/cv_corpus_v22` (`uk`, age `teens`)
- `sofia_ua_f.wav` (7.43 s, F0 = 228.6 Hz) — `mort666/cv_corpus_v22` (`uk`, age `twenties`)
- `jonas_de_m.wav` (9.85 s, F0 = 149.1 Hz) — `ylacombe/cml-tts` (`german`)
- `mia_de_f.wav` (9.07 s, F0 = 191.2 Hz) — `ylacombe/cml-tts` (`german`)
- `lehrerin_f.wav` & `direktor_m.wav` — existing staff refs

---

## 1. Pull the branch

```bash
git fetch origin
git checkout feat/youth-culture-2026-voices
git pull
```

---

## 2A. Option A (Recommended) — Chatterbox Multilingual on Apple Silicon MPS

Preserves authentic Syrian Arabic & Ukrainian accents via cross-lingual zero-shot cloning (uses only `refs/<persona>.wav`, no `.txt` needed).

```bash
# 1. Create Python 3.11 venv and install Chatterbox deps
uv venv .venv-chatterbox --python 3.11
uv pip install --python .venv-chatterbox/bin/python \
  "numpy>=1.24.0,<1.26.0" scipy soundfile huggingface-hub \
  resemble-perth chatterbox-tts "torchvision==0.21.0"

# 2. Quick 8-clip preview (1 per persona)
.venv-chatterbox/bin/python scripts/generate_voices.py \
  --engine chatterbox --device mps --overwrite \
  --only weiche_sy_m ex_0_a ex_1_a ex_1_b weiche_de_m ex_11_a ex_2_a ex_4_a

# 3. Listen to the preview clips
for f in weiche_sy_m ex_0_a ex_1_a ex_1_b weiche_de_m ex_11_a ex_2_a ex_4_a; do
  echo "Playing $f.ogg..."
  afplay "assets/mc_ai_sandbox/sounds/chaos/$f.ogg" 2>/dev/null || open "assets/mc_ai_sandbox/sounds/chaos/$f.ogg"
done

# 4. Generate all 94 v4 voice clips on MPS
.venv-chatterbox/bin/python scripts/generate_voices.py \
  --engine chatterbox --device mps --overwrite
```

> Tip: If you want to swap in a different/higher-pitched female Syrian clip for `layla_sy_f.wav`, just replace `refs/layla_sy_f.wav` (6–10 s mono) and re-run with `--only ex_0_a ...` or full `--overwrite`.

---

## 2B. Option B — F5-TTS German + Qwen3-TTS MLX on Apple Silicon

```bash
uv sync --python 3.12
uv run python scripts/generate_refs.py --overwrite
uv run python scripts/generate_voices.py --engine f5 --device mps --overwrite
```

---

## 3. Build `v4` Minecraft 26.4.1 Resource Pack + SHA1

```bash
.venv-chatterbox/bin/python scripts/build_pack.py --version v4
# (or: uv run python scripts/build_pack.py --version v4)
```

This generates `dist/chaos-voice-pack.zip` (with 94 clips + 22 backward-compatible legacy alias sound events), updates `pack.mcmeta` & `assets/mc_ai_sandbox/sounds.json`, and prints the exact `chaos_voice_pack.properties` block (`url`, `sha1`, `persona_keys=true`).

---

## 4. Commit `.ogg` Clips & Publish GitHub Release `v4`

```bash
git add assets/ pack.mcmeta
git commit -m "feat: generate v4 2026 multilingual youth voice clips"
git push

gh release create v4 dist/chaos-voice-pack.zip \
  --title "v4 — 2026 Multilingual Youth Voices (94 clips)" \
  --notes "8 personas (~67% Syrian/Ukrainian youth + local German youth + staff), 94 clips, legacy aliases included."
```

---

## 5. Activate `v4` in `mc-ai-sandbox`

1. Paste the printed `url`, `sha1`, and `persona_keys=true` into `mc-ai-sandbox/src/main/resources/chaos_voice_pack.properties`.
2. Run `./gradlew build` in `mc-ai-sandbox`.
3. Commit/PR & merge to deploy live.
