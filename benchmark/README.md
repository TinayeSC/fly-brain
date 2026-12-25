# Wiring benchmark

Does the fly's real wiring do better than shuffled copies of itself? Three looming-shadow tasks,
the same input, noise and readout method for every network, and a page to watch it happen.

```sh
python benchmark/run.py live      # watch trials in the browser as they are computed
python benchmark/run.py suite     # all networks, 5 seeds; writes results.json (about 20 min on 4 cores)
python benchmark/run.py report    # print the table again
```

## What one run does

1. Drive the looming detectors LC4 and LPLC2 (311 cells) at a random strength between 0.2 and 0.8.
2. Step the frozen 166,700-neuron brain for 1.1 s: 300 ms rest, 400 ms stimulus, 400 ms silence.
3. Count the spikes of the 1,316 descending neurons in 100 ms windows. Fit one logistic readout
   per window on 100 trials and score it on 60 new ones.

| Task | Question | What differs |
|---|---|---|
| `side` | left or right? | which eye's cells are driven |
| `order` | which side came first? | two pulses, one per side |
| `motion` | growing or shrinking? | a ramp, or the same ramp backwards, on a random side |

| Network | What is kept |
|---|---|
| `real` | everything |
| `regions` | as `random`, plus the class and side of every synapse's target |
| `random` | each neuron's synapse counts in and out, its sign, its total input strength |

Both shuffles preserve degree. They do not preserve each neuron's balance of excitation and
inhibition, so firing rates differ; they are in the results.

## Results

Mean held-out accuracy over 5 seeds (worst to best seed). Guessing gets 50%.

| Task | Network | Last 100 ms of stimulus | First 100 ms after | Same readout on random neurons | Neurons that tell the answers apart | Mean rate |
|---|---|---|---|---|---|---|
| `side` | `real` | 100% (100% to 100%) | 91% (85% to 97%) | 93% | 772 | 1.64 Hz |
| `side` | `regions` | 92% (85% to 97%) | 71% (45% to 80%) | 86% | 459 | 2.39 Hz |
| `side` | `random` | 52% (47% to 57%) | 50% (45% to 53%) | 51% | 93 | 2.11 Hz |
| `order` | `real` | 100% (100% to 100%) | 76% (45% to 85%) | 96% | 1087 | 1.63 Hz |
| `order` | `regions` | 87% (67% to 95%) | 63% (42% to 77%) | 68% | 201 | 2.37 Hz |
| `order` | `random` | 52% (42% to 60%) | 48% (40% to 60%) | 50% | 106 | 2.11 Hz |
| `motion` | `real` | 96% (95% to 98%) | 76% (52% to 87%) | 61% | 138 | 1.63 Hz |
| `motion` | `regions` | 51% (40% to 65%) | 48% (43% to 55%) | 50% | 0 | 2.37 Hz |
| `motion` | `random` | 48% (40% to 55%) | 49% (40% to 62%) | 52% | 3 | 2.10 Hz |

`random` is at chance throughout. `regions` nearly matches the real wiring on `side` and `order`, so
coarse anatomy is enough for those, but is at chance on `motion`, which therefore depends on which
cells connect to which. The real wiring's answers fade within 100 to 200 ms of the stimulus ending.

"Random neurons" is a readout on 1,316 non-input, non-descending cells, during the stimulus. A neuron
"tells the answers apart" when |Welch t| > 5 over all 160 trials; input cells are left out.

## Limits

* The tasks favour the fly. Looming detectors synapse directly on descending neurons such as the
  giant fiber, and shuffling destroys that path. This tests whether the path is specific. It does
  not show that a connectome is a better general-purpose reservoir.
* `order` and `motion` can be solved from the last moments of the stimulus, so they are weak tests
  of memory.
* Gain, tonic drive and noise were calibrated on the real wiring and not retuned for the shuffles.
* There is one connectome. Its seeds vary the trials and noise, while each shuffled seed is also a
  new shuffle.
* The windows were chosen in a pilot on seed 900, which is not in the suite.

## Earlier work

This is a replication on one task, not a new question.

* [Morra & Daley 2022](https://arxiv.org/abs/2201.09359): echo state networks with fly topology beat
  random ones, or had lower variance, on chaotic time series.
* [Costi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12109256/): connectome reservoirs
  resisted overfitting better than standard random ones.
* [Dhiman 2026](https://arxiv.org/html/2604.04033): in trained networks, an early connectome
  advantage vanished under shared random initialisation and degree-preserving rewiring.
* `flytalk.py` in this repository has a scrambled-wiring control on a different task, with mixed results.
