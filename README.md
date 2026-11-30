# Vibration Trend Classification

make.fun entry for the *Vibration Trend Classification and Onset Estimation*
bounty (`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

`main.py` (Python 3.13, standard library only) reads each `*.in` JSON file in
`MAKEFUN_INPUT_DIR` (default `/input`) — `{"timestamps": [...], "values": [...]}`
— and writes `{"label": ..., "onset_time": ...}` to the matching `*.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

## Approach

1. **Active readings**: sustained low/floor stretches are excluded; isolated
   dips and glitches stay active.
2. **Rules A/B**: fewer than 15 active readings, or an active span under 14
   days, yields `insufficient_data`.
3. **Profile**: a local high-level profile (time-capped q80 of nearest
   neighbours) tracks the operating envelope while ignoring recurring low
   modes; a sliding time-windowed median (Fenwick tree) gives a robust causal
   baseline.
4. **Excursion regions** where profile exceeds baseline are classified as
   persistent (level stays up → `step_stable` or `sustained_rise` by end-trend)
   or temporary (level falls back → `spike_recovery`). Lone-reading excursions
   are treated as sensor glitches.
5. **Onset**: first sustained crossing of baseline + margin near the dominant
   excursion.
6. **Rule C**: a clear upward departure confined to the last few active
   readings yields `insufficient_data`; anything else is `no_change`.

## Layout

- `main.py` — the whole entrypoint.
- `.makefun/owner.json` — bounty owner wallet.
- `LICENSE` — MIT.
