# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty "Vibration Trend Classification and
Onset Estimation" (program/v1, Python 3.13, standard library only).

`main.py` reads each `.in` file (a JSON line with `timestamps` and
`values`) from `MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}`
as a JSON line to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

Approach: split off the sensor's low floor readings (inactive
periods), apply the brief's insufficient-data rules on the active
readings, then on log values detect a recovering elevation
(spike_recovery) or a persistent upward departure — a step if the new
level holds, a sustained rise if the transition is wide or the level
keeps climbing. Onset is refined at reading level (edge contrast for
steps, a forward-median crossing for rises).
