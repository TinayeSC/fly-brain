"""The three kinds of network the benchmark compares.

real     the connectome as measured.
regions  every synapse keeps its sender, sign and strength, but lands on a random neuron
         of the same superclass and side as its true target. Coarse anatomy survives
         (visual projection cells still feed left descending neurons as often as before);
         which individual cell connects to which does not.
random   as above, but the target can be any neuron that receives synapses.

Both controls keep, exactly: the neurons, the number of synapses each neuron sends and
receives, and the total input strength each neuron receives (rows are rescaled after
shuffling). They do not keep the balance of excitation and inhibition per neuron, so
overall firing rates can drift; the benchmark records them. A shuffle can also give a pair
of neurons two connections, or a neuron one onto itself.
"""
from __future__ import annotations

import numpy as np

KINDS = ["real", "regions", "random"]


def rewire(brain, kind: str, seed: int) -> None:
    """Replace the wiring of a freshly loaded CPU FlyBrain in place."""
    if kind == "real":
        return
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if brain.device != "cpu":
        raise ValueError("rewire works on the CPU brain only")
    rng = np.random.default_rng(seed)
    targets, weights = brain.indices, brain.weights
    before = np.bincount(targets, np.abs(weights), brain.n)
    if kind == "random":
        shuffled = rng.permutation(targets)
    else:
        labels = np.char.add(np.char.add(brain.superclass.astype(str), "|"), brain.side.astype(str))
        block = np.unique(labels, return_inverse=True)[1].astype(np.int32)[targets]
        slots = np.argsort(block, kind="stable")          # synapses grouped by target block
        shuffled = np.empty_like(targets)
        ends = np.cumsum(np.bincount(block))
        for start, end in zip(np.r_[0, ends[:-1]], ends):
            here = slots[start:end]
            shuffled[here] = rng.permutation(targets[here])
    after = np.bincount(shuffled, np.abs(weights), brain.n)
    scale = np.divide(before, after, out=np.zeros(brain.n), where=after > 0)
    brain.indices = shuffled.astype(targets.dtype)
    brain.weights = (weights * scale[shuffled]).astype(np.float32)
