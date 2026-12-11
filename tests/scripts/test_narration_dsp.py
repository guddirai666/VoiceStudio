"""Contract tests for scripts/narration_dsp.py — offline voiceover post-processing.

Pins the behaviour the script promises to a narration pipeline:
- a pitch shift changes pitch, not duration (and ``--slow`` changes only duration),
- assembling lines joins them with exactly the requested gaps,
- loudness normalisation actually levels takes generated at different volumes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "narration_dsp.py"
RATE = 24000


@pytest.fixture(scope="module")
def dsp():
    spec = importlib.util.spec_from_file_location("narration_dsp", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["narration_dsp"] = mod
    spec.loader.exec_module(mod)
    return mod


def tone(freq: float, seconds: float, amplitude: float = 0.5, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(rate * seconds), dtype=np.float32) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def estimated_freq(samples: np.ndarray, rate: int = RATE) -> float:
    window = samples[len(samples) // 3: len(samples) // 3 + 16384]
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    freqs = np.fft.rfftfreq(len(window), 1 / rate)
    return float(freqs[int(np.argmax(spectrum))])


def test_pitch_shift_raises_pitch_and_keeps_length(dsp):
    source = tone(220.0, 2.0)
    shifted = dsp.pitch_shift(source, RATE, semitones=3)
    assert estimated_freq(shifted) == pytest.approx(220.0 * 2 ** (3 / 12), rel=0.02)
    assert len(shifted) == pytest.approx(len(source), rel=0.01)


def test_slow_changes_duration_not_pitch(dsp):
    source = tone(220.0, 2.0)
    stretched = dsp.pitch_shift(source, RATE, semitones=0, slow=1.25)
    assert len(stretched) == pytest.approx(len(source) * 1.25, rel=0.01)
    assert estimated_freq(stretched) == pytest.approx(220.0, rel=0.01)


def test_normalize_matches_loud_takes(dsp):
    win = 4096
    loud = np.random.default_rng(0).standard_normal(win * 4).astype(np.float32) * 0.5
    quiet = loud * 0.1
    levels = [dsp.active_rms(dsp.normalize(take, RATE, -20.0), RATE) for take in (loud, quiet)]
    assert levels[0] == pytest.approx(levels[1], rel=0.05)
    assert 20 * np.log10(levels[0]) == pytest.approx(-20.0, abs=1.0)


def test_trim_silence_removes_edge_room(dsp):
    source = np.concatenate([
        np.zeros(RATE // 2, dtype=np.float32), tone(220.0, 1.0), np.zeros(RATE // 2, dtype=np.float32),
    ])
    trimmed = dsp.trim_silence(source, RATE)
    assert len(trimmed) == pytest.approx(RATE, rel=0.1)


def test_assemble_joins_lines_with_exact_gaps(dsp, tmp_path):
    paths = []
    for index, seconds in enumerate((0.5, 0.5, 0.5)):
        path = tmp_path / f"line{index}.wav"
        dsp.write_wav(path, tone(220.0, seconds), RATE)
        paths.append(path)
    script = tmp_path / "script.json"
    script.write_text(json.dumps([
        {"path": str(paths[0]), "gap_ms": 300},
        {"path": str(paths[1]), "gap_ms": 500},
        {"path": str(paths[2])},
    ]), encoding="utf-8")
    output = tmp_path / "mix.wav"
    assert dsp.main(["assemble", str(script), str(output)]) == 0
    mixed, rate = dsp.read_wav(output)
    assert rate == RATE
    speech = 3 * 0.5
    assert len(mixed) / rate == pytest.approx(speech + 0.8, abs=0.12)
    assert dsp.speech_end(mixed, rate) <= len(mixed)
