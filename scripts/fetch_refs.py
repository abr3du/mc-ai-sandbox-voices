#!/usr/bin/env python3
"""
Fetch 6 real reference voice clips (.wav, 24 kHz mono PCM_16, 6-10s) from verified
public Hugging Face datasets into refs/ for the 2026 multilingual youth personas:
  - tarik_sy_m.wav, layla_sy_f.wav  <- oddadmix/arabic-audio-collection-syrian-podcast
  - danylo_ua_m.wav, sofia_ua_f.wav <- mort666/cv_corpus_v22 (config=uk, teens/twenties)
  - jonas_de_m.wav, mia_de_f.wav    <- ylacombe/cml-tts (config=german)

Leaves existing lehrerin_f.wav and direktor_m.wav untouched unless --overwrite-staff.
Requires ffmpeg on PATH (plus numpy & soundfile).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
REFS_DIR = ROOT / "refs"
TARGET_SR = 24000
MAX_SECONDS = 10.0
MIN_SINGLE_SECONDS = 5.5
HF_ROWS_BASE = "https://datasets-server.huggingface.co/rows"


def hf_get_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{HF_ROWS_BASE}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 mc-ai-sandbox-voices/0.4"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in data.get("rows", [])]


def download_audio_to_wav24k(audio_url: str, tmp_dir: Path, stem: str) -> tuple[np.ndarray, int]:
    raw_path = tmp_dir / f"{stem}.raw"
    wav_path = tmp_dir / f"{stem}.wav"
    req = urllib.request.Request(audio_url, headers={"User-Agent": "Mozilla/5.0 mc-ai-sandbox-voices/0.4"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_path.write_bytes(resp.read())

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return wav, sr


def trim_normalize_cap(wav: np.ndarray, sr: int, max_s: float = MAX_SECONDS) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        thresh = peak * 10 ** (-40.0 / 20.0)
        idx = np.where(np.abs(wav) > thresh)[0]
        if idx.size > 0:
            pad = int(0.08 * sr)
            wav = wav[max(0, int(idx[0]) - pad) : min(len(wav), int(idx[-1]) + pad)]
    max_samples = int(max_s * sr)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        # Peak normalize to -1.5 dBFS (~0.84)
        wav = wav * (0.84 / peak)
    return np.clip(wav, -1.0, 1.0)


def estimate_median_f0(wav: np.ndarray, sr: int) -> float:
    """Simple autocorrelation median F0 estimator over voiced frames (65-350 Hz)."""
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    if len(wav) < frame_len:
        return 0.0
    min_lag = max(1, int(sr / 350.0))
    max_lag = min(frame_len - 1, int(sr / 65.0))
    rms_all = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
    energy_thresh = max(0.015, rms_all * 0.45)

    f0s: list[float] = []
    window = np.hanning(frame_len).astype(np.float32)
    for start in range(0, len(wav) - frame_len, hop):
        frame = wav[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < energy_thresh:
            continue
        x = (frame - np.mean(frame)) * window
        ac = np.correlate(x, x, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8:
            continue
        seg = ac[min_lag:max_lag]
        if seg.size == 0:
            continue
        peak_idx = int(np.argmax(seg))
        corr = float(seg[peak_idx] / ac[0])
        if corr >= 0.45:
            lag = min_lag + peak_idx
            f0s.append(float(sr) / lag)

    if len(f0s) < 5:
        return 0.0
    return float(np.median(f0s))


def get_audio_url(row: dict[str, Any]) -> str | None:
    audio = row.get("audio")
    if isinstance(audio, list) and audio and isinstance(audio[0], dict):
        return audio[0].get("src")
    if isinstance(audio, dict):
        return audio.get("src")
    return None


def save_ref(name: str, wav: np.ndarray, sr: int, source_info: str, f0: float) -> None:
    out_wav = REFS_DIR / f"{name}.wav"
    sf.write(str(out_wav), wav, sr, subtype="PCM_16")
    dur = len(wav) / float(sr)
    rms = float(np.sqrt(np.mean(wav ** 2)))
    print(f"SAVED {out_wav.name:<16} | {dur:5.2f}s | F0={f0:5.1f} Hz | RMS={rms:.3f} | {source_info}")


def fetch_ukrainian(tmp_dir: Path, overwrite: bool) -> dict[str, bool]:
    needed = {
        "danylo_ua_m": "male_masculine",
        "sofia_ua_f": "female_feminine",
    }
    found: dict[str, bool] = {}
    for k in list(needed):
        if (REFS_DIR / f"{k}.wav").exists() and not overwrite:
            print(f"Skipping existing {k}.wav")
            found[k] = True
            del needed[k]
    if not needed:
        return found

    print("\nScanning mort666/cv_corpus_v22 (uk/train) for young male & female speakers...")
    by_speaker: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for offset in range(0, 1200, 100):
        rows = hf_get_rows("mort666/cv_corpus_v22", "uk", "train", offset, 100)
        if not rows:
            break
        for r in rows:
            age = r.get("age", "")
            gender = r.get("gender", "")
            if age not in ("teens", "twenties"):
                continue
            if gender not in needed.values():
                continue
            cid = str(r.get("client_id", ""))
            url = get_audio_url(r)
            if cid and url:
                by_speaker.setdefault((gender, cid), []).append(r)

        # Check if we already have candidates for every needed gender (prefer teens first)
        for target_name, target_gender in list(needed.items()):
            candidates = [
                (cid, recs)
                for (g, cid), recs in by_speaker.items()
                if g == target_gender
            ]
            # Sort: teens first, then speakers with >=2 clips for nice 6.5-10s duration
            candidates.sort(
                key=lambda item: (
                    0 if any(x.get("age") == "teens" for x in item[1]) else 1,
                    -len(item[1]),
                )
            )
            if not candidates:
                continue
            # Only attempt once we've collected >=2 clips for a speaker, or after offset >= 400
            best_cid, best_recs = candidates[0]
            if len(best_recs) < 2 and offset < 400:
                continue
            pieces: list[np.ndarray] = []
            total_dur = 0.0
            for j, rec in enumerate(best_recs[:3]):
                u = get_audio_url(rec)
                if not u:
                    continue
                try:
                    w, sr = download_audio_to_wav24k(u, tmp_dir, f"{target_name}_{j}")
                except Exception as exc:
                    print(f"  warn: download failed for {target_name}: {exc}")
                    continue
                w = trim_normalize_cap(w, sr, max_s=MAX_SECONDS)
                if len(w) / sr < 1.5:
                    continue
                if pieces:
                    pieces.append(np.zeros(int(0.2 * sr), dtype=np.float32))
                pieces.append(w)
                total_dur = sum(len(p) for p in pieces) / sr
                if total_dur >= 6.5:
                    break
            if pieces and total_dur >= MIN_SINGLE_SECONDS:
                combined = trim_normalize_cap(np.concatenate(pieces), TARGET_SR, max_s=MAX_SECONDS)
                f0 = estimate_median_f0(combined, TARGET_SR)
                age_tag = best_recs[0].get("age", "?")
                save_ref(
                    target_name,
                    combined,
                    TARGET_SR,
                    f"mort666/cv_corpus_v22 uk age={age_tag} client={best_cid[:8]}",
                    f0,
                )
                found[target_name] = True
                del needed[target_name]
        if not needed:
            break

    for target_name in needed:
        print(f"FAILED to find clean Ukrainian clip for {target_name}", file=sys.stderr)
        found[target_name] = False
    return found


def fetch_by_f0(
    tmp_dir: Path,
    overwrite: bool,
    dataset: str,
    config: str,
    split: str,
    speaker_field: str,
    male_target: str,
    female_target: str,
    male_range: tuple[float, float],
    female_range: tuple[float, float],
    max_offset: int = 800,
    offset_step: int = 100,
) -> dict[str, bool]:
    needed: dict[str, tuple[float, float]] = {}
    found: dict[str, bool] = {}
    for name, rng in ((male_target, male_range), (female_target, female_range)):
        if (REFS_DIR / f"{name}.wav").exists() and not overwrite:
            print(f"Skipping existing {name}.wav")
            found[name] = True
        else:
            needed[name] = rng
    if not needed:
        return found

    print(f"\nScanning {dataset} ({config}/{split}) for male {male_range} & female {female_range} speakers...")
    seen_speakers: set[str] = set()
    for offset in range(0, max_offset, offset_step):
        rows = hf_get_rows(dataset, config, split, offset, min(100, offset_step))
        if not rows:
            break
        for idx, r in enumerate(rows):
            if not needed:
                break
            dur = float(r.get("duration") or 0.0)
            if not (6.0 <= dur <= 11.5):
                continue
            spk = str(r.get(speaker_field, f"row_{offset}_{idx}"))
            if spk in seen_speakers:
                continue
            url = get_audio_url(r)
            if not url:
                continue
            seen_speakers.add(spk)
            try:
                w, sr = download_audio_to_wav24k(url, tmp_dir, f"{config}_{offset}_{idx}")
            except Exception as exc:
                print(f"  warn: download failed ({spk}): {exc}")
                continue
            w = trim_normalize_cap(w, sr, max_s=MAX_SECONDS)
            actual_dur = len(w) / sr
            if actual_dur < MIN_SINGLE_SECONDS:
                continue
            f0 = estimate_median_f0(w, sr)
            if f0 <= 0:
                continue
            print(f"  probe offset={offset:4d} spk={spk[:16]:<16} dur={actual_dur:4.2f}s F0={f0:5.1f} Hz")
            for target_name, (lo, hi) in list(needed.items()):
                if lo <= f0 <= hi:
                    save_ref(
                        target_name,
                        w,
                        sr,
                        f"{dataset} ({config}) {speaker_field}={spk[:14]}",
                        f0,
                    )
                    found[target_name] = True
                    del needed[target_name]
                    break
        if not needed:
            break

    for target_name in needed:
        print(f"FAILED to find speaker matching {needed[target_name]} Hz in {dataset} for {target_name}", file=sys.stderr)
        found[target_name] = False
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch real reference .wav clips from Hugging Face datasets")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing 6 teen reference clips")
    args = parser.parse_args()

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="mc_voice_refs_") as td:
        tmp_dir = Path(td)
        results.update(fetch_ukrainian(tmp_dir, args.overwrite))
        results.update(
            fetch_by_f0(
                tmp_dir,
                args.overwrite,
                dataset="oddadmix/arabic-audio-collection-syrian-podcast",
                config="default",
                split="train",
                speaker_field="original_video_id",
                male_target="tarik_sy_m",
                female_target="layla_sy_f",
                male_range=(90.0, 155.0),
                female_range=(175.0, 275.0),
                max_offset=24000,
                offset_step=1500,
            )
        )
        results.update(
            fetch_by_f0(
                tmp_dir,
                args.overwrite,
                dataset="ylacombe/cml-tts",
                config="german",
                split="train",
                speaker_field="speaker_id",
                male_target="jonas_de_m",
                female_target="mia_de_f",
                male_range=(95.0, 155.0),
                female_range=(185.0, 275.0),
                max_offset=600,
            )
        )

    print("\nSummary:")
    for k, ok in sorted(results.items()):
        print(f"  {k:<14}: {'OK' if ok else 'MISSING'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
