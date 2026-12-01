# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/abyc2255/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/abyc2255/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty "Vibration Trend Classification and Onset Estimation"](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) ($20, one place).

## Task

Read one irregularly sampled vibration series and:

1. classify its trend as `sustained_rise`, `step_stable`, `spike_recovery`,
   `no_change`, or `insufficient_data`;
2. estimate the onset time of the baseline change (when the label is a
   change label).

## Usage

`main.py` (Python 3.13 standard library only, no dependencies) reads one
JSON line from `MAKEFUN_INPUT_DIR/<id>.in` (`{"timestamps": [...],
"values": [...]}`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR/<id>.out`.

## How it works

All analysis is done in log10 amplitude space, so multiplicative changes
are additive.

1. **Floor detection.** Inactive-sensor readings sit far below the active
   baseline and recur across the series. The largest multiplicative gap
   between sorted values is taken as the floor/active split when the
   lower cluster is low in absolute terms, or recurs in at least three
   separate time blocks.
2. **De-glitching.** A reading that disagrees with *both* neighbouring
   readings by more than 2.5x is dropped (first/last readings are never
   dropped — a genuine tail departure sits exactly there).
3. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data`.
4. **Baseline and split scan.** The baseline is the 25th percentile of
   centred 5-point rolling medians. The split maximising the post-minus-pre
   mean log level is tested against a noise-based significance threshold
   and a local-jump guard (a real change must move the level locally, not
   just on average — this rejects slow drift and cycle aliasing).
5. **Spike scan.** A 3-point rolling median is scanned for a brief
   excursion (peak at least 0.20 dex above baseline) with a sustained
   recovery to baseline afterwards.
6. **Shape.** A confirmed change is a spike if the late post-onset level
   returns to baseline, a sustained rise if the level keeps climbing after
   onset (early-vs-late post gain or fitted log-slope), otherwise a stable
   step. A recurrence guard rejects a "change" that merely returns to an
   earlier high regime.
7. **Rule C.** A clear departure confined to the last 2–5 readings, with
   under 7 days from its midpoint to the end, means `insufficient_data`.
8. **Onset.** Midpoint between the last baseline reading and the first
   clearly elevated reading (5-reading persistence), refined by a line fit
   of the early rise extrapolated back to the baseline, and clamped near
   the best split for steps / near the spike run for spikes.

## Local validation

- Kit dev cases: **8/8 pass** against the kit's reference checker
  (dev-1 onset 40.55 vs reference 42.09; dev-4 73.84 vs 74.09; dev-6 49.2
  vs 50.99; dev-7 37.7 vs 38.99 — all within the 4-day tolerance).
- Synthetic hidden-case simulation (22 generated cases per seed, mimicking
  the generator: linear/exponential/two-stage rises, big/small steps,
  spikes, no-change with drift/cycle/floor/transient/glitch/gap,
  insufficient-data rules A/B/C): **211/220 pass across 10 seeds (96%)**.
- 30,000-reading input runs in ~0.2 s (limit 1.2 s per case).
- Edge cases (4 readings, identical values, all-floor readings, spike at
  the very end, 3650-day span, values up to 1e6) all run cleanly with a
  valid single-line JSON output.

## Known limitations

- Very short spikes (about 5 days, sine-shaped, 2x peak, sparsely sampled)
  can be missed — the smoothed peak falls below the spike threshold.
- Sparse rises sampled near the cycle period can alias, pulling the onset
  early.
- A series whose readings are *all* floor readings (no active readings at
  all) has no multiplicative gap to detect, so it is not recognised as
  insufficient_data.

## License

MIT — see [LICENSE](LICENSE).
