"""The three questions put to every network.

Input always goes to the same cells: the looming detectors LC4 and LPLC2 of one eye. Each
trial has a fresh random strength, so "how much activity is there" is not the answer.

side     A shadow looms on the left or the right. Which side?
order    One pulse on each side. Which came first?
motion   One side, chosen at random, sees a drive that ramps up or the same ramp played
         backwards. Growing or shrinking? Only the timing differs, not the total.
"""
from __future__ import annotations

import numpy as np

WARM, STIM, AFTER = 15, 20, 20          # steps of 20 ms: settle, stimulus, silence
STEPS = WARM + STIM + AFTER
BIN = 5                                 # 100 ms windows for the readout
LOW, HIGH = 0.2, 0.8                    # range of drive strength

TASKS = {
    "side": ("left", "right"),
    "order": ("left first", "right first"),
    "motion": ("shrinking", "growing"),
}


def make_trials(task: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Balanced labels (n,) in {0, 1} and drive (n, STEPS, 2): left and right eye."""
    rng = np.random.default_rng([seed, list(TASKS).index(task)])
    labels = rng.permutation(np.arange(n) % 2)
    drive = np.zeros((n, STEPS, 2), np.float32)
    for i, y in enumerate(labels):
        a, b = rng.uniform(LOW, HIGH, 2)
        if task == "side":
            drive[i, WARM:WARM + STIM, y] = a
        elif task == "order":
            drive[i, WARM:WARM + 8, y] = a
            drive[i, WARM + 12:WARM + 20, 1 - y] = b
        else:
            ramp = np.linspace(0, 1, STIM) * a
            drive[i, WARM:WARM + STIM, rng.integers(2)] = ramp if y else ramp[::-1]
    return labels, drive
