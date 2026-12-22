"""Generate the original instrumental background track for the PawFund demo.

No samples, loops or copyrighted music are used: every note is synthesised here
with NumPy.  The track is an upbeat-but-soft 94 BPM piece in C major (C-G-Am-F
family, with a contrasting bridge), built for a 2:42 product walkthrough with
no voice-over.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from pawfund.paths import SUBMISSION

SR = 44100
BPM = 94.0
BEAT = 60.0 / BPM
BAR = 4.0 * BEAT
CAPTION_PATH = SUBMISSION / "video_captions.json"
OUT_DIR = SUBMISSION / "demo_video_work" / "music"
OUT = OUT_DIR / "pawfund_bgm.wav"
RNG = np.random.default_rng(2027)


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


CHORDS = {
    # Warm mid-register voicings for pads and electric-piano arpeggios.
    "C": {"pad": [48, 52, 55, 60, 64], "arp": [60, 64, 67, 72, 76], "bass": 36},
    "G": {"pad": [43, 47, 50, 55, 59], "arp": [59, 62, 67, 71, 74], "bass": 43},
    "Am": {"pad": [45, 48, 52, 57, 60], "arp": [57, 60, 64, 69, 72], "bass": 45},
    "F": {"pad": [41, 45, 48, 53, 57], "arp": [53, 57, 60, 65, 69], "bass": 41},
}
PROG_MAIN = ["C", "G", "Am", "F"]
PROG_BRIDGE = ["F", "C", "G", "Am"]
PROG_ALT = ["C", "Am", "F", "G"]


def chord_for_bar(bar: int) -> str:
    if 36 <= bar < 50:
        return PROG_BRIDGE[bar % 4]
    if 54 <= bar < 60:
        return PROG_ALT[bar % 4]
    return PROG_MAIN[bar % 4]


def env_ar(n: int, attack: float, release: float) -> np.ndarray:
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    e = np.ones(n, dtype=np.float64)
    a = min(a, n)
    e[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    r = min(r, n)
    e[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return e


def add(mix: np.ndarray, start: float, sound: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Add a mono sound to the stereo mix with equal-power panning."""
    i = int(round(start * SR))
    if i >= mix.shape[0]:
        return
    n = min(len(sound), mix.shape[0] - i)
    if n <= 0:
        return
    theta = (pan + 1.0) * math.pi / 4.0
    mix[i : i + n, 0] += sound[:n] * math.cos(theta) * gain
    mix[i : i + n, 1] += sound[:n] * math.sin(theta) * gain


def pad_sound(midi: float, duration: float, detune: float = 0.0) -> np.ndarray:
    n = int(duration * SR)
    t = np.arange(n) / SR
    f = hz(midi) + detune
    lfo = 1.0 + 0.0008 * np.sin(2 * np.pi * 0.19 * t + midi * 0.1)
    # Soft triangle/sine blend rather than a harsh saw.
    y = (
        0.70 * np.sin(2 * np.pi * f * t * lfo)
        + 0.20 * np.sin(2 * np.pi * 2 * f * t + 0.03 * np.sin(2 * np.pi * 0.11 * t))
        + 0.07 * np.sin(2 * np.pi * 3 * f * t)
        + 0.03 * np.sin(2 * np.pi * 4 * f * t + midi)
    )
    return y * env_ar(n, 0.55, 0.55)


def epiano(freq: float, duration: float, bright: float = 0.75) -> np.ndarray:
    n = int(duration * SR)
    t = np.arange(n) / SR
    # A gentle two-operator FM electric-piano voice.
    index = bright * np.exp(-t / 0.14)
    mod = np.sin(2 * np.pi * 2.0 * freq * t + 0.2) * index
    body = np.sin(2 * np.pi * freq * t + mod)
    body += 0.16 * np.sin(2 * np.pi * 2.0 * freq * t) * np.exp(-t / 0.20)
    env = np.minimum(t / 0.006, 1.0) * np.exp(-t / 0.42)
    return body * env


def bass_sound(freq: float, duration: float) -> np.ndarray:
    t = np.arange(int(duration * SR)) / SR
    env = np.minimum(t / 0.018, 1.0) * (0.72 + 0.28 * np.exp(-t / 0.35)) * np.exp(-t / 0.85)
    y = 0.78 * np.sin(2 * np.pi * freq * t) + 0.16 * np.sin(2 * np.pi * 2 * freq * t + 0.05)
    y += 0.05 * np.sin(2 * np.pi * 3 * freq * t)
    return y * env


def bell_sound(freq: float, duration: float) -> np.ndarray:
    t = np.arange(int(duration * SR)) / SR
    env = np.minimum(t / 0.012, 1.0) * np.exp(-t / 0.58)
    y = (
        np.sin(2 * np.pi * freq * t + 0.45 * np.exp(-t / 0.08) * np.sin(2 * np.pi * 2.0 * freq * t))
        + 0.18 * np.sin(2 * np.pi * 2.005 * freq * t) * np.exp(-t / 0.23)
    )
    return y * env


def kick_sound(amp: float = 0.24) -> np.ndarray:
    n = int(0.34 * SR)
    t = np.arange(n) / SR
    f = 45.0 + 70.0 * np.exp(-t * 36.0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(phase) * np.exp(-t / 0.12)
    y[: int(0.006 * SR)] *= np.linspace(0, 1, int(0.006 * SR))
    return y * amp


def snare_sound(amp: float = 0.085) -> np.ndarray:
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    noise = RNG.normal(0, 1, n)
    sos = butter(2, [900, 4200], btype="bandpass", fs=SR, output="sos")
    noise = sosfilt(sos, noise)
    y = 0.9 * noise * np.exp(-t / 0.075)
    y += 0.22 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.05)
    return y * amp


def shaker_sound(amp: float = 0.035, accent: bool = False) -> np.ndarray:
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    noise = RNG.normal(0, 1, n)
    sos = butter(2, 5200, btype="highpass", fs=SR, output="sos")
    noise = sosfilt(sos, noise)
    env = np.minimum(t / 0.012, 1.0) * np.exp(-t / (0.045 if accent else 0.034))
    return noise * env * amp * (1.5 if accent else 1.0)


def add_chord(mix: np.ndarray, bar: int, chord: dict, gain: float, high: bool = False):
    start = bar * BAR
    dur = BAR + 0.28
    for idx, m in enumerate(chord["pad"]):
        octave = 12 if high else 0
        pan = -0.28 + 0.18 * (idx % 3)
        g = gain / max(1.0, len(chord["pad"]) * 0.72)
        add(mix, start, pad_sound(m + octave, dur, detune=-0.13 + 0.07 * idx), pan=pan, gain=g)
        add(mix, start, pad_sound(m + octave, dur, detune=0.11 + 0.03 * idx), pan=-pan * 0.65, gain=g * 0.55)


MOTIF_A = [
    (0, 76, 1.0), (1, 74, 0.5), (1.5, 72, 0.5), (2, 69, 1.0), (3, 72, 0.5), (3.5, 74, 0.5),
    (4, 76, 1.5), (5.5, 79, 0.5), (6, 76, 1.0), (7, 72, 0.5), (7.5, 74, 0.5),
    (8, 72, 1.0), (9, 69, 0.5), (9.5, 67, 0.5), (10, 69, 1.0), (11, 72, 0.5), (11.5, 74, 0.5),
    (12, 76, 1.5), (13.5, 74, 0.5), (14, 72, 1.5),
]
MOTIF_B = [
    (0, 79, 1.0), (1, 76, 0.5), (1.5, 74, 0.5), (2, 72, 1.0), (3, 74, 0.5), (3.5, 76, 0.5),
    (4, 79, 1.5), (5.5, 81, 0.5), (6, 79, 1.0), (7, 76, 0.5), (7.5, 74, 0.5),
    (8, 72, 1.0), (9, 74, 0.5), (9.5, 76, 0.5), (10, 79, 1.0), (11, 76, 0.5), (11.5, 74, 0.5),
    (12, 72, 1.5), (13.5, 69, 0.5), (14, 72, 1.5),
]


def add_melody(mix: np.ndarray, phrase_start_bar: int, motif: list, gain: float = 0.085):
    for off, midi, dur_beats in motif:
        start = (phrase_start_bar * BAR) + off * BEAT
        sound = bell_sound(hz(midi), dur_beats * BEAT + 0.45)
        add(mix, start, sound, pan=0.06, gain=gain)
        # A quiet octave-below double thickens the phrase without becoming a lead vocal substitute.
        add(mix, start + 0.018, bell_sound(hz(midi - 12), dur_beats * BEAT + 0.35), pan=-0.12, gain=gain * 0.22)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(CAPTION_PATH.read_text(encoding="utf-8"))
    target_duration = sum(float(s["duration"]) for s in spec["scenes"])
    n = int(math.ceil(target_duration * SR))
    mix = np.zeros((n, 2), dtype=np.float64)
    bars = int(math.ceil(target_duration / BAR))
    print(f"composing {target_duration:.2f}s, {bars} bars at {BPM:.0f} BPM")

    for bar in range(bars):
        chord_name = chord_for_bar(bar)
        chord = CHORDS[chord_name]
        section = "intro" if bar < 4 else "A" if bar < 20 else "B" if bar < 36 else "C" if bar < 50 else "D" if bar < 60 else "outro"
        # Warm pad continuously, with small ensemble variations per section.
        add_chord(mix, bar, chord, gain={"intro": 0.135, "A": 0.105, "B": 0.105, "C": 0.11, "D": 0.115, "outro": 0.14}[section])
        if section in ("B", "C", "D"):
            add_chord(mix, bar, chord, gain=0.045 if section != "C" else 0.062, high=True)

        # Bass from A onward.
        if section != "intro":
            root = chord["bass"]
            if section in ("A",):
                pattern = [(0, 1.35, 0), (2.5, 1.05, 0)]
            elif section in ("B", "C"):
                pattern = [(0, 1.25, 0), (1.5, 0.55, 7), (2.5, 0.95, 0), (3.5, 0.4, 0)]
            elif section == "D":
                pattern = [(0, 1.25, 0), (1.5, 0.55, 7), (2.5, 0.95, 0)]
            else:
                pattern = [(0, 2.4, 0)]
            for off_beat, dur_beats, interval in pattern:
                add(mix, bar * BAR + off_beat * BEAT, bass_sound(hz(root + interval), dur_beats * BEAT + 0.12),
                    pan=0.0, gain=0.19 if section != "outro" else 0.14)

        # Electric-piano arpeggio.
        tones = chord["arp"]
        if section == "intro":
            step_idx = [(0, 0), (2, 2), (3.0, 3)] if bar < 2 else [(0, 0), (1.5, 2), (2, 1), (3, 3)]
        elif section == "outro":
            step_idx = [(0, 0), (1.5, 2), (2.5, 1)]
        elif section == "D" and bar < 54:
            step_idx = [(0, 0), (1.5, 2), (2.5, 3)]
        else:
            pattern = [0, 1, 2, 3, 2, 1, 2, 4]
            step_idx = [(j * 0.5, n) for j, n in enumerate(pattern) if not (section == "B" and (bar % 4 == 3) and j > 5)]
        for j, (off_beat, idx) in enumerate(step_idx):
            midi = tones[idx] + (12 if (section in ("C", "D") and j % 4 == 3) else 0)
            sound = epiano(hz(midi), 0.64, bright=0.6 + 0.07 * (j % 3))
            pan = (-0.25 if j % 2 == 0 else 0.25) * (0.7 if section == "intro" else 1.0)
            add(mix, bar * BAR + off_beat * BEAT, sound, pan=pan, gain=0.18 if section in ("intro", "outro") else 0.135)

        # Light rhythm section.
        if section in ("A", "B", "C", "D"):
            kick_beats = [0, 2] if section == "A" else [0, 1.5, 2.5] if section == "D" else [0, 2]
            for b in kick_beats:
                add(mix, bar * BAR + b * BEAT, kick_sound(), pan=0.0, gain=0.19 if section != "A" else 0.15)
            if section in ("B", "C", "D"):
                for b in (1, 3):
                    add(mix, bar * BAR + b * BEAT, snare_sound(), pan=0.04, gain=1.0)
            shaker_gain = 0.026 if section == "A" else 0.035
            for j in range(8):
                off_beat = j * 0.5
                accent = (j % 2 == 1)
                add(mix, bar * BAR + off_beat * BEAT, shaker_sound(accent=accent), pan=0.18 if j % 2 else -0.12,
                    gain=shaker_gain)
        if 54 <= bar < 60:  # brighter bridge lift
            for b in (0, 2):
                add(mix, bar * BAR + b * BEAT, kick_sound(), pan=0.0, gain=0.07)

    # Melody phrases: a gentle 4-bar call, then 4 bars where arrangement breathes.
    for bar in range(4, bars):
        if bar % 8 < 4 and (bar < 50 or 54 <= bar < 60):
            motif = MOTIF_B if (36 <= bar < 44 or 54 <= bar < 60) else MOTIF_A
            add_melody(mix, bar, motif, gain=0.075 if 36 <= bar < 50 else 0.086)

    # A warm, quiet noise swell into the B and bridge sections.
    for edge_bar in (20, 36, 54):
        length = int(1.7 * SR)
        t = np.arange(length) / SR
        noise = RNG.normal(0, 1, length)
        sos = butter(2, [900, 5000], btype="bandpass", fs=SR, output="sos")
        swell = sosfilt(sos, noise) * (np.linspace(0, 1, length) ** 2.2) * np.exp(-np.linspace(0, 1, length) * 0.8)
        add(mix, edge_bar * BAR - 1.7, swell, pan=0.0, gain=0.035)

    # Subtle stereo room: convolve with a short decayed-noise impulse response.
    ir_rng = np.random.default_rng(17)
    ir_len = int(1.15 * SR)
    ir_t = np.arange(ir_len) / SR
    ir = ir_rng.normal(0, 1, ir_len) * np.exp(-ir_t / 0.23)
    ir[: int(0.007 * SR)] = 0
    ir = sosfilt(butter(2, 5000, btype="lowpass", fs=SR, output="sos"), ir)
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    wet = np.column_stack([
        fftconvolve(mix[:, 0], ir, mode="same"),
        fftconvolve(mix[:, 1], np.roll(ir, 41), mode="same"),
    ])
    mix = mix + 0.17 * wet
    # Trim to the caption timeline.
    n_target = int(round(target_duration * SR))
    mix = mix[:n_target]
    # Fade edges softly so a video player never clicks.
    fade_in = int(0.9 * SR)
    fade_out = int(4.2 * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None] ** 2
    mix[-fade_out:] *= (np.cos(np.linspace(0, np.pi / 2, fade_out)) ** 2)[:, None]
    peak = float(np.max(np.abs(mix)))
    rms = float(np.sqrt(np.mean(mix ** 2)))
    mix *= 0.88 / max(peak, 1e-9)
    print(f"peak before {peak:.3f}, rms before {rms:.4f}; normalised peak 0.88")
    pcm = np.int16(np.clip(mix, -1, 1) * 32767)
    with wave.open(str(OUT), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    (OUT_DIR / "music_notes.json").write_text(json.dumps({
        "title": "PawFund walkthrough — original instrumental",
        "procedural_generator": "scripts/make_music.py",
        "license": "Original work created for this project (CC BY 4.0 documentation assets); no third-party samples.",
        "bpm": BPM, "key": "C major", "duration_sec": target_duration, "sample_rate": SR,
        "channels": 2, "no_voiceover": True,
    }, indent=2), encoding="utf-8")
    print("wrote", OUT, round(OUT.stat().st_size / 1e6, 2), "MB", "duration", round(target_duration, 3))


if __name__ == "__main__":
    main()
