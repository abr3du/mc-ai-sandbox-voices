#!/usr/bin/env python3
"""
Package the generated German voice clips into a Minecraft 26.4.1 resource pack zip
(chaos-voice-pack.zip) with pack.mcmeta, assets/mc_ai_sandbox/sounds.json (including
backward-compatible legacy aliases), and SHA1/SHA256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINES_PATH = ROOT / "config" / "lines.json"
ASSETS_DIR = ROOT / "assets" / "mc_ai_sandbox"
SOUNDS_DIR = ASSETS_DIR / "sounds" / "chaos"
DIST_DIR = ROOT / "dist"

THEMES = ("weiche", "kalb", "kack", "chemie", "blitz", "mob", "kiosk", "disco")

LEGACY_REACT_ALIASES = {
    "react_f_0": "react_layla_sy_f_0",
    "react_f_1": "react_sofia_ua_f_0",
    "react_f_2": "react_mia_de_f_0",
    "react_m_0": "react_tarik_sy_m_0",
    "react_m_1": "react_danylo_ua_m_0",
    "react_m_2": "react_jonas_de_m_0",
}


def build_legacy_aliases(lines: dict, attenuation: int) -> dict:
    """Build backward-compatible chaos.<theme>_f/_m and chaos.react_f/_m_* aliases."""
    aliases: dict = {}
    for theme in THEMES:
        f_targets = [f"{theme}_sy_f", f"{theme}_ua_f", f"{theme}_de_f"]
        m_targets = [f"{theme}_sy_m", f"{theme}_ua_m", f"{theme}_de_m"]
        missing = [t for t in f_targets + m_targets if t not in lines]
        if missing:
            raise ValueError(f"Missing keys for legacy theme aliases '{theme}': {missing}")
        aliases[f"chaos.{theme}_f"] = {
            "sounds": [
                {"name": f"mc_ai_sandbox:chaos/{t}", "attenuation_distance": attenuation}
                for t in f_targets
            ]
        }
        aliases[f"chaos.{theme}_m"] = {
            "sounds": [
                {"name": f"mc_ai_sandbox:chaos/{t}", "attenuation_distance": attenuation}
                for t in m_targets
            ]
        }

    for legacy_key, target_key in LEGACY_REACT_ALIASES.items():
        if target_key not in lines:
            raise ValueError(f"Missing target key '{target_key}' for legacy alias '{legacy_key}'")
        aliases[f"chaos.{legacy_key}"] = {
            "sounds": [
                {"name": f"mc_ai_sandbox:chaos/{target_key}", "attenuation_distance": attenuation}
            ]
        }
    return aliases


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Minecraft chaos-voice-pack.zip")
    parser.add_argument("--version", default="v5", help="Pack version label (default: v5)")
    parser.add_argument("--attenuation", type=int, default=36, help="3D positional attenuation distance")
    parser.add_argument("--output", default=str(DIST_DIR / "chaos-voice-pack.zip"), help="Output zip path")
    args = parser.parse_args()

    lines = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    missing = [k for k in lines if not (SOUNDS_DIR / f"{k}.ogg").exists()]
    if missing:
        print(f"Missing {len(missing)} .ogg clips: {missing[:10]}", file=sys.stderr)
        return 1

    pack_mcmeta = {
        "pack": {
            "description": f"Chaos Village Deutsche 3D-Stimmen {args.version} (2026 Multilingual Youth Voices, MC 26.4.1)",
            "min_format": 104,
            "max_format": 104,
        }
    }

    sounds_json = {
        f"chaos.{key}": {
            "sounds": [
                {
                    "name": f"mc_ai_sandbox:chaos/{key}",
                    "attenuation_distance": args.attenuation,
                }
            ]
        }
        for key in lines
    }
    sounds_json.update(build_legacy_aliases(lines, args.attenuation))

    # Also write pack.mcmeta and sounds.json into the repo tree for transparency
    (ROOT / "pack.mcmeta").write_text(json.dumps(pack_mcmeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "sounds.json").write_text(
        json.dumps(sounds_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    out_zip = Path(args.output)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Keep local timestamps and file permissions out of the resource pack checksum.
    with zipfile.ZipFile(out_zip, "w") as zf:
        files = [ROOT / "pack.mcmeta", ASSETS_DIR / "sounds.json"]
        files.extend(SOUNDS_DIR / f"{key}.ogg" for key in lines)
        for path in files:
            entry = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            zf.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

    data = out_zip.read_bytes()
    sha1 = hashlib.sha1(data).hexdigest()
    sha256 = hashlib.sha256(data).hexdigest()
    print(f"Built {out_zip} ({len(data):,} bytes, {len(lines)} clips, {len(sounds_json)} sound events)")
    print(f"SHA1:   {sha1}")
    print(f"SHA256: {sha256}")
    print("\nReady-to-copy src/main/resources/chaos_voice_pack.properties:")
    print(f"url=https://github.com/abr3du/mc-ai-sandbox-voices/releases/download/{args.version}/chaos-voice-pack.zip")
    print(f"sha1={sha1}")
    print("persona_keys=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
