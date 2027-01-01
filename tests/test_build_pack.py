"""Run with python3 -m unittest discover -s tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


class VoicePackTest(unittest.TestCase):
    def test_v5_events_and_repeatability(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "scripts").mkdir()
            script = Path("scripts/build_pack.py")
            shutil.copyfile(root / script, work / script)
            (work / "config").mkdir()
            lines = Path("config/lines.json")
            shutil.copyfile(root / lines, work / lines)
            clips = work / "assets/mc_ai_sandbox/sounds/chaos"
            clips.mkdir(parents=True)
            # Packaging only needs bytes. Keep the test independent of generated audio.
            keys = json.loads((work / lines).read_text(encoding="utf-8"))
            for key in keys:
                (clips / f"{key}.ogg").write_bytes(key.encode())

            def build():
                subprocess.run([sys.executable, str(script)], cwd=work, check=True,
                               stdout=subprocess.DEVNULL)
                return (work / "dist/chaos-voice-pack.zip").read_bytes()

            first = build()
            for clip in clips.glob("*.ogg"):
                os.utime(clip, (1000000000, 1000000000))
                clip.chmod(0o600)
            self.assertEqual(first, build())
            with zipfile.ZipFile(work / "dist/chaos-voice-pack.zip") as pack:
                self.assertIn("v5", json.loads(pack.read("pack.mcmeta"))["pack"]["description"])
                events = json.loads(pack.read("assets/mc_ai_sandbox/sounds.json"))
                for key in keys:
                    self.assertIn(f"chaos.{key}", events)
                for event in events.values():
                    self.assertTrue(event["sounds"])
                    for sound in event["sounds"]:
                        namespace, path = sound["name"].split(":")
                        self.assertIn(f"assets/{namespace}/sounds/{path}.ogg", pack.namelist())
