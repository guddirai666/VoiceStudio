"""Narrator-voice post-processing for offline voiceover scripts.

Two adjustments a script writer asks for after a take is generated:

* **pitch** — shift the whole take up or down in semitones without changing its
  length (``--semitones``), e.g. a small lift so a line lands livelier.
* **pace** — slow the delivery down (``--slow``) for a relaxed read, or speed it
  up for a tighter cut, again without changing pitch.

Both are pure-numpy DSP: a cubic resample changes pitch and duration together,
then an overlap-add WSOLA stretch restores the requested duration. No ffmpeg,
sox or rubberband binary is required, which keeps the step usable on the
packaged runtimes where those are not vendored.

``assemble`` covers the other half of the job: level-normalise each generated
line (per-line loudness varies a lot between takes), join them with exact gaps,
and report the running time so a script can hit a target duration.

Usage::

    python scripts/narration_dsp.py process in.wav out.wav --semitones 2 --slow 1.06
    python scripts/narration_dsp.py assemble script.json out.wav --semitones 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave

import numpy as np

DEFAULT_FRAME = 2048
DEFAULT_HOP = 512
DEFAULT_TOLERANCE = 384
_SEARCH_STEP = 8
_FRAME_MS = 50


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV as mono float32 in [-1, 1]; multichannel input is downmixed."""
    with wave.open(str(path), 'rb') as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit PCM WAV is supported, got {width * 8}-bit")
    data = np.frombuffer(frames, dtype='<i2').astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((clipped * 32767.0).astype('<i2').tobytes())


def resample(samples: np.ndarray, factor: float) -> np.ndarray:
    """Catmull-Rom resample by ``factor`` — >1 shortens the clip and raises pitch."""
    if factor <= 0:
        raise ValueError('resample factor must be positive')
    if abs(factor - 1.0) < 1e-6:
        return samples.copy()
    n_out = int(round(len(samples) / factor))
    if n_out < 2:
        return samples[:1].copy()
    pos = np.arange(n_out, dtype=np.float64) * factor
    base = np.floor(pos).astype(np.int64)
    frac = (pos - base).astype(np.float32)

    def tap(offset: int) -> np.ndarray:
        return samples[np.clip(base + offset, 0, len(samples) - 1)]

    p0, p1, p2, p3 = tap(-1), tap(0), tap(1), tap(2)
    out = 0.5 * (
        2 * p1
        + (-p0 + p2) * frac
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * frac ** 2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * frac ** 3
    )
    return out.astype(np.float32)


def time_stretch(
    samples: np.ndarray,
    alpha: float,
    frame: int = DEFAULT_FRAME,
    hop: int = DEFAULT_HOP,
    tolerance: int = DEFAULT_TOLERANCE,
) -> np.ndarray:
    """WSOLA time stretch; ``alpha`` > 1 lengthens the clip without moving pitch.

    Each synthesis frame is matched to the previous frame by a cross-correlation
    search around its nominal analysis position, which keeps voiced periods
    aligned and avoids the comb-filtering warble of plain overlap-add.
    """
    if alpha <= 0:
        raise ValueError('time stretch factor must be positive')
    if abs(alpha - 1.0) < 1e-6 or len(samples) <= frame:
        return samples.copy()
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)
    analysis_hop = hop / alpha
    target = int(round(len(samples) * alpha))
    # One frame past the target keeps a full overlap at the tail; the result is
    # cut back to `target` so callers get the duration they asked for.
    n_frames = max(2, int(np.ceil((target + frame) / hop)))
    total = n_frames * hop + frame
    acc = np.zeros(total, dtype=np.float64)
    weight = np.zeros(total, dtype=np.float64)
    previous = 0
    for index in range(n_frames):
        nominal = min(int(index * analysis_hop), len(samples) - frame)
        if index == 0:
            best = 0
        else:
            reference = samples[previous:previous + hop]
            lo = max(0, min(nominal, len(samples) - frame) - tolerance)
            hi = min(len(samples) - frame, nominal + tolerance)
            best, best_score = lo, -np.inf
            for candidate in range(lo, hi + 1, _SEARCH_STEP):
                score = float(np.dot(reference, samples[candidate:candidate + hop]))
                if score > best_score:
                    best, best_score = candidate, score
        chunk = samples[best:best + frame]
        if len(chunk) < frame:
            chunk = np.pad(chunk, (0, frame - len(chunk)))
        start = index * hop
        acc[start:start + frame] += chunk * window
        weight[start:start + frame] += window
        previous = best + hop
    weight[weight < 1e-4] = 1.0
    return (acc / weight)[:target].astype(np.float32)


def trim_silence(
    samples: np.ndarray, rate: int, threshold_db: float = -45.0, pad_ms: float = 25.0
) -> np.ndarray:
    """Drop leading and trailing silence, keeping ``pad_ms`` of room around speech."""
    if len(samples) == 0:
        return samples
    threshold = 10 ** (threshold_db / 20.0) * float(np.max(np.abs(samples)) or 1e-9)
    voiced = np.flatnonzero(np.abs(samples) > threshold)
    if len(voiced) == 0:
        return samples[:0]
    pad = int(rate * pad_ms / 1000)
    return samples[max(0, voiced[0] - pad): min(len(samples), voiced[-1] + pad)]


def active_rms(samples: np.ndarray, rate: int) -> float:
    """RMS level of the spoken frames only, so pauses do not dilute loudness."""
    win = max(1, int(rate * _FRAME_MS / 1000))
    n = len(samples) // win
    if n == 0:
        return float(np.sqrt((samples.astype(np.float64) ** 2).mean())) if len(samples) else 0.0
    power = np.sqrt((samples[: n * win].reshape(n, win) ** 2).mean(axis=1))
    level = 20 * np.log10(power + 1e-9)
    voiced = power[level > level.max() - 25.0]
    return float(np.sqrt((voiced.astype(np.float64) ** 2).mean()))


def normalize(samples: np.ndarray, rate: int, target_db: float = -20.0) -> np.ndarray:
    """Scale speech to ``target_db`` RMS, then clamp to leave output headroom.

    Peak normalisation makes a dynamic read either shout or vanish; RMS over the
    spoken frames keeps a take at a steady perceived level, which is what a
    narration mix needs when several generated lines are joined.
    """
    current = active_rms(samples, rate)
    if current < 1e-6:
        return samples
    scaled = samples * (10 ** (target_db / 20.0) / current)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def fade(samples: np.ndarray, rate: int, ms: float = 12.0) -> np.ndarray:
    """Short linear fade in/out so trimmed clip edges never click."""
    length = max(1, int(rate * ms / 1000))
    if len(samples) < 2 * length:
        return samples
    ramp = np.linspace(0.0, 1.0, length, dtype=np.float32)
    out = samples.copy()
    out[:length] *= ramp
    out[-length:] *= ramp[::-1]
    return out


def pitch_shift(
    samples: np.ndarray,
    rate: int,
    semitones: float,
    slow: float = 1.0,
    frame: int = DEFAULT_FRAME,
    hop: int = DEFAULT_HOP,
) -> np.ndarray:
    """Shift pitch by ``semitones`` and optionally lengthen the take by ``slow``."""
    if semitones == 0 and slow == 1.0:
        return samples.copy()
    factor = 2.0 ** (semitones / 12.0)
    resampled = resample(samples, factor)
    return time_stretch(resampled, slow * factor, frame=frame, hop=hop)


def speech_end(samples: np.ndarray, rate: int) -> int:
    """Sample index where the last spoken window ends.

    A generated line can end on a long quiet tail; gaps are measured from the
    last window whose level is within 25 dB of the line's loudest window, so a
    trailing breath does not silently lengthen the pause.
    """
    win = max(1, int(rate * _FRAME_MS / 1000))
    n = len(samples) // win
    if n == 0:
        return len(samples)
    power = np.sqrt((samples[: n * win].reshape(n, win) ** 2).mean(axis=1))
    level = 20 * np.log10(power + 1e-9)
    voiced = np.flatnonzero(level > level.max() - 25.0)
    if len(voiced) == 0:
        return len(samples)
    return min(len(samples), int((voiced[-1] + 1) * win))


def assemble(
    lines: list[dict],
    rate: int | None = None,
    semitones: float = 0.0,
    slow: float = 1.0,
    target_db: float = -20.0,
) -> tuple[np.ndarray, int]:
    """Join ``lines`` (``{"path", "gap_ms"?}``) into one track with exact gaps.

    Every line is trimmed, pitch/pace adjusted, then loudness-normalised to
    ``target_db`` RMS so takes from different generations sit at one level. ``gap_ms``
    is the pause *after* that line; the final line's gap is ignored.
    """
    pieces: list[np.ndarray] = []
    out_rate = rate
    for index, line in enumerate(lines):
        samples, line_rate = read_wav(line['path'])
        if out_rate is None:
            out_rate = line_rate
        elif line_rate != out_rate:
            raise ValueError(
                f"{line['path']}: sample rate {line_rate} Hz does not match {out_rate} Hz"
            )
        samples = trim_silence(samples, line_rate)
        samples = pitch_shift(samples, line_rate, semitones, slow)
        samples = normalize(samples, line_rate, target_db)
        samples = fade(samples, line_rate)
        pieces.append(samples)
        gap = float(line.get('gap_ms', 0.0)) if index < len(lines) - 1 else 0.0
        if gap > 0:
            pieces.append(np.zeros(int(line_rate * gap / 1000), dtype=np.float32))
    if out_rate is None:
        raise ValueError('no lines to assemble')
    return np.concatenate(pieces), out_rate


def _apply(args, samples: np.ndarray, rate: int) -> np.ndarray:
    if args.trim:
        samples = trim_silence(samples, rate)
    samples = pitch_shift(samples, rate, args.semitones, args.slow)
    if args.normalize_db is not None:
        samples = normalize(samples, rate, args.normalize_db)
    return fade(samples, rate)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)

    process = sub.add_parser('process', help='pitch/pace/normalise one clip')
    process.add_argument('input')
    process.add_argument('output')

    mix = sub.add_parser('assemble', help='join per-line clips with exact gaps')
    mix.add_argument('script', help='JSON: [{"path": ..., "gap_ms": ...}, ...]')
    mix.add_argument('output')

    for command in (process, mix):
        command.add_argument('--semitones', type=float, default=0.0,
                             help='pitch shift in semitones; positive is higher')
        command.add_argument('--slow', type=float, default=1.0,
                             help='duration multiplier after the pitch shift; >1 is slower')
        command.add_argument('--normalize-db', type=float, default=None,
                             help='speech level in dBFS RMS, e.g. -20')
    process.add_argument('--trim', action='store_true', help='trim edge silence')
    args = parser.parse_args(argv)
    if args.slow <= 0:
        parser.error('--slow must be positive')

    if args.command == 'process':
        samples, rate = read_wav(args.input)
        samples = _apply(args, samples, rate)
        write_wav(args.output, samples, rate)
        print(f'{args.output}: {len(samples) / rate:.2f}s @ {rate} Hz')
        return 0

    lines = json.loads(Path(args.script).read_text(encoding='utf-8'))
    if not isinstance(lines, list) or not lines:
        parser.error(f'{args.script}: expected a non-empty JSON list of lines')
    target_db = -20.0 if args.normalize_db is None else args.normalize_db
    samples, rate = assemble(lines, semitones=args.semitones, slow=args.slow,
                             target_db=target_db)
    write_wav(args.output, samples, rate)
    print(f'{args.output}: {len(samples) / rate:.2f}s @ {rate} Hz from {len(lines)} lines')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
