#!/usr/bin/env python3
"""
Package the generated German voice clips into a Minecraft 26.4.1 resource pack zip
(chaos-voice-pack.zip) with pack.mcmeta, assets/mc_ai_sandbox/sounds.json, and SHA1.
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Minecraft chaos-voice-pack.zip")
    parser.add_argument("--version", default="v3", help="Pack version label (default: v3)")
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
            "description": f"Chaos Village Deutsche 3D-Stimmen {args.version} (Kiezdeutsch Podcast Cloning, MC 26.4.1)",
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

    # Also write pack.mcmeta and sounds.json into the repo tree for transparency
    (ROOT / "pack.mcmeta").write_text(json.dumps(pack_mcmeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "sounds.json").write_text(
        json.dumps(sounds_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    out_zip = Path(args.output)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "pack.mcmeta", "pack.mcmeta")
        zf.write(ASSETS_DIR / "sounds.json", "assets/mc_ai_sandbox/sounds.json")
        for key in lines:
            ogg_path = SOUNDS_DIR / f"{key}.ogg"
            zf.write(ogg_path, f"assets/mc_ai_sandbox/sounds/chaos/{key}.ogg")

    data = out_zip.read_bytes()
    sha1 = hashlib.sha1(data).hexdigest()
    sha256 = hashlib.sha256(data).hexdigest()
    print(f"Built {out_zip} ({len(data):,} bytes, {len(lines)} clips)")
    print(f"SHA1:   {sha1}")
    print(f"SHA256: {sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
