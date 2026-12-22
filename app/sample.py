"""Build a private, local recording and index from the same utterances."""
import json
import subprocess
import tempfile
import wave
from pathlib import Path

from app.models import Segment
from app.retrieval.index import SegmentIndex

SAMPLE = Path("data/local/night")
LINES = [
    "Welcome to Field Notes. Tonight we're heading beyond the city lights for a first look at the night sky.",
    "For a darker sky, leave downtown behind. Look for a public park with an open horizon and check the closing time.",
    "A bright moon washes out faint stars. Plan your trip near a new moon if you're hoping to see the Milky Way.",
    "Give your eyes twenty minutes to adjust. Use a dim red flashlight to read a map and keep your phone in your pocket.",
    "Start with the Big Dipper. The two stars on the far edge of its bowl point toward Polaris, the North Star.",
    "Binoculars are easier to carry than a telescope. Rest your elbows on a picnic table to steady the view.",
    "To photograph star trails, put your camera on a tripod. Take a series of long exposures without moving the camera.",
    "Meteors can appear anywhere in the sky. Lie back on a blanket and let your gaze soften instead of watching one spot.",
    "If your lens fogs up, moisture has condensed on the glass. A small heater strap can keep the lens just above the dew point.",
    "Before you leave, sketch what you saw. Mark the time and direction so you can compare your drawing on the next clear night.",
]


def build():
    from app.retrieval.embed import embed_segments

    SAMPLE.mkdir(parents=True, exist_ok=True)
    segments = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "lines.json").write_text(json.dumps(LINES), encoding="ascii")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", """
            $ErrorActionPreference = 'Stop'
            Add-Type -AssemblyName System.Speech
            $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
            $i = 0
            foreach ($line in (Get-Content lines.json -Raw | ConvertFrom-Json)) {
                $voice.SetOutputToWaveFile((Join-Path (Get-Location) "$i.wav"))
                $voice.Speak($line)
                $voice.SetOutputToNull()
                $i++
            }
            $voice.Dispose()
        """], cwd=root, check=True, timeout=90)
        with wave.open(str(SAMPLE / "audio.wav"), "wb") as out:
            for i, text in enumerate(LINES):
                with wave.open(str(root / f"{i}.wav"), "rb") as part:
                    if not i:
                        out.setparams(part.getparams())
                    rate = part.getframerate()
                    start = out.tell() / rate
                    out.writeframes(part.readframes(part.getnframes()))
                    segments.append(Segment(f"night_{i}", "night", start, out.tell()/rate,
                                            text, {"speaker": "Narrator"}))
    embed_segments(segments)
    index = SegmentIndex()
    index.build(segments)
    index.save(SAMPLE)


if __name__ == "__main__":
    build()
