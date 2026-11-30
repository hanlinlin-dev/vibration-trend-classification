# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". `main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`); each file is one JSON object with `timestamps`
(elapsed days) and `values` (positive amplitudes). For each input it
writes a same-stem `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`) holding one JSON object with `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

How it works, in short: low inactive floor readings are separated from
the active series; rules A and B (too few active readings, too short an
active span) short-circuit to `insufficient_data`; a median-smoothed
scan looks for a spike that peaks and recovers; otherwise the strongest
upward split of binned log-levels separates steps from sustained rises
by post-split climb and transition width, confirmation gates check the
readings on both sides of the onset, and a rule C tail check catches
departures that start too close to the end of the data to judge.

Pure Python 3 standard library, no network, deterministic output.

License: MIT (see `LICENSE`).
