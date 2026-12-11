# Airplane-window script — narrator mix

Preview: `prototype/window_hole_pitch+3_slow.wav` (61.7 s, male voice, +3 semitones,
slowed 10.5 %, lines levelled to −20 dBFS RMS, 0.45 s pause after line 2 and line 13).

## Rebuild

Per-line takes are generated with the male voice, then joined by the repo script:

```bash
python scripts/narration_dsp.py assemble narration/build/script.json out.wav \
    --semitones 3 --slow 1.105
python scripts/narration_dsp.py process take.wav line.wav --semitones 2 --trim \
    --normalize-db -20
```

`script.json` lists each take with the pause **after** it in milliseconds; the last
entry's gap is ignored. Every line is trimmed, pitch/pace adjusted, and
loudness-normalised, so takes generated at different volumes join cleanly.

Helper takes live in `narration/build/` (git-ignored, regenerable).
