"""Generate local SAPI voice-over clips from submission/voiceover_script.json (Windows)."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

from pawfund.paths import SUBMISSION


def main():
    script = json.loads((SUBMISSION / "voiceover_script.json").read_text(encoding="utf-8"))
    work = SUBMISSION / "demo_video_work" / "audio"
    work.mkdir(parents=True, exist_ok=True)
    timings = []
    for sc in script["scenes"]:
        txt = work / f"{sc['id']}.txt"
        ps = work / "synth.ps1"
        wav = work / f"{sc['id']}.wav"
        txt.write_text(sc["text"], encoding="utf-8")
        voice = script.get("voice", "Microsoft Zira Desktop").replace("'", "''")
        ps.write_text(
            "Add-Type -AssemblyName System.Speech\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            f"$s.SelectVoice('{voice}')\n"
            f"$s.Rate = {int(script.get('rate', 1))}\n"
            f"$s.SetOutputToWaveFile('{str(wav).replace(chr(39), chr(39)*2)}')\n"
            f"$s.Speak((Get-Content -Raw -Encoding UTF8 '{str(txt).replace(chr(39), chr(39)*2)}'))\n"
            "$s.Dispose()\n",
            encoding="utf-8",
        )
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps)], check=True)
        with wave.open(str(wav), "rb") as w:
            dur = w.getnframes() / float(w.getframerate())
            sr = w.getframerate()
        timings.append({"id": sc["id"], "title": sc["title"], "wav": str(wav), "duration": round(dur, 3),
                        "sample_rate": sr, "text": sc["text"]})
        print(sc["id"], round(dur, 2), "s")
    total = sum(t["duration"] for t in timings)
    (work / "timings.json").write_text(json.dumps({"total": round(total, 3), "scenes": timings}, indent=2), encoding="utf-8")
    print("TOTAL", round(total, 2), "s")


if __name__ == "__main__":
    main()
