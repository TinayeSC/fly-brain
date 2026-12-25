"""Does the fly's real wiring help? The same tasks on the connectome and on shuffled copies.

    python benchmark/run.py suite            # every network and seed, writes results.json
    python benchmark/run.py live             # watch one round as it is computed, in the browser
    python benchmark/run.py report           # re-print results.json

One run = one network (real, regions or random; see networks.py) and one seed. For each task
(tasks.py) it simulates TRAIN + TEST trials, fits a logistic readout on the descending neurons'
spike counts over the training trials, and scores it on the test trials. The seed fixes the
trials and the background noise, so all three networks face identical input; for the shuffled
networks it also picks the shuffle. The connectome is one wiring, so its seeds differ only in
trials and noise.

One readout is fitted per 100 ms window. Two windows are the headline scores, chosen in a pilot
on seed 900, which is not part of the suite: the last 100 ms of the stimulus ("during") and the
first 100 ms after it ends ("after").
"""
from __future__ import annotations

import argparse
import base64
import functools
import http.server
import json
import os
import sys
import threading
import time
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one thread per network: running several networks side by side is faster than sharing threads
for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from flybrain import FlyBrain  # noqa: E402
from flybrain.data import ensure_data  # noqa: E402
from flybrain.reservoir import Readout  # noqa: E402
from networks import KINDS, rewire  # noqa: E402
from tasks import BIN, STEPS, STIM, TASKS, WARM, make_trials  # noqa: E402

TRAIN, TEST = 100, 60
WINDOWS = STEPS // BIN
DURING, AFTERWARDS = (WARM + STIM) // BIN - 1, (WARM + STIM) // BIN
INFORMATIVE_T = 5.0                      # |t| above which a neuron "tells the answers apart"
OUT = HERE / "out"
SHOWN = 40_000                           # neurons drawn by the page


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def write_json(path: Path, value) -> None:
    """Write whole or not at all, since the page may be reading."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, separators=(",", ":")))
    part.replace(path)


def shown_neurons(brain) -> np.ndarray:
    """Neurons the page draws: every input and descending neuron plus a random sample of the
    rest, among those with a known cell body position."""
    placed = np.isfinite(brain.positions).all(1)
    must = np.zeros(brain.n, bool)
    must[brain.cells(["LC4", "LPLC2", "descending_neuron"])] = True
    rest = np.flatnonzero(placed & ~must)
    extra = np.random.default_rng(0).choice(rest, SHOWN - int((must & placed).sum()), replace=False)
    return np.sort(np.r_[np.flatnonzero(must & placed), extra])


def write_scene(brain, folder: Path) -> None:
    idx = shown_neurons(brain)
    pos = brain.positions[idx]
    low, span = pos.min(0), float(np.ptp(pos, axis=0).max())
    role = np.zeros(brain.n, np.uint8)
    role[brain.cells(["descending_neuron"])] = 3
    role[brain.cells(["DNp01"])] = 4
    for r, side in ((1, "L"), (2, "R")):
        role[brain.cells(["LC4", "LPLC2"], side)] = r
    write_json(folder / "scene.json", [{
        "neurons": brain.n, "shown": len(idx), "pos": b64(((pos - low) / span * 65535).astype("<u2")),
        "role": b64(role[idx]), "tasks": TASKS, "warm": WARM, "stim": STIM, "steps": STEPS, "bin": BIN,
        "train": TRAIN, "test": TEST}])


def separation(count, total, square) -> np.ndarray:
    """Welch t per neuron: how differently it fires for the two answers in the last 100 ms of
    the stimulus, over all trials. Arrays are (2, n)."""
    n = count[:, None]
    mean = total / n
    var = (square / n - mean ** 2) * n / (n - 1)
    # a neuron that never varies gets the variance of a single stray spike
    return (mean[1] - mean[0]) / np.sqrt((np.maximum(var, 1 / n) / n).sum(0))


def keep_pace(folder: Path, place: int, lead: int = 4, patience: float = 120) -> None:
    """Live view only: wait until no other network is more than `lead` trials behind."""
    until = time.time() + patience
    while time.time() < until:
        try:
            others = [json.loads((folder / f"progress-{k}.json").read_text())[0] for k in KINDS]
            if place - min(list(TASKS).index(p["task"]) * (TRAIN + TEST) + p["trial"] for p in others) <= lead:
                return
        except FileNotFoundError:
            if place <= lead:
                return
        time.sleep(0.05)


def run_network(kind: str, seed: int, folder: str | None = None, keep: int = 0, live: bool = False) -> dict:
    """All tasks on one network. With `folder`, the first `keep` test trials (every trial if
    `live`) are written there for the page."""
    began = time.time()
    folder = Path(folder) if folder else None
    brain = FlyBrain(sensory_input=False, device="cpu")
    rewire(brain, kind, seed)
    eyes = [brain.cells(["LC4", "LPLC2"], side) for side in "LR"]
    down = brain.cells(["descending_neuron"])
    # control for the choice of readout: as many neurons picked at random, never input cells
    others = np.setdiff1d(np.arange(brain.n), np.concatenate([*eyes, down]))
    anywhere = np.random.default_rng([seed, 77]).choice(others, len(down), replace=False)
    readers = {"descending": down, "anywhere": anywhere}
    slots = {}
    for name, idx in readers.items():
        slots[name] = np.full(brain.n, -1)
        slots[name][idx] = np.arange(len(idx))
    giant = [brain.cells(["DNp01"], side) for side in "LR"]
    shown = shown_neurons(brain)
    shown_slot = np.full(brain.n, -1)
    shown_slot[shown] = np.arange(len(shown))
    result = {"kind": kind, "seed": seed, "tasks": {}}

    for t, task in enumerate(TASKS):
        labels, drive = make_trials(task, TRAIN + TEST, seed)
        X = {name: np.zeros((TRAIN + TEST, WINDOWS, len(idx)), np.float32) for name, idx in readers.items()}
        count, total, square = np.zeros(2), np.zeros((2, brain.n)), np.zeros((2, brain.n))
        spikes, readouts, guesses = 0, None, []
        for i, y in enumerate(labels):
            if live:
                keep_pace(folder, t * (TRAIN + TEST) + i)
            brain.reset(seed * 100_000 + t * 1000 + i)
            tally = np.zeros(brain.n, np.int32)
            frames, drawn, fibre = [], [], []
            for s in range(STEPS):
                fired = brain.step(inject=[(eyes[e], drive[i, s, e]) for e in (0, 1) if drive[i, s, e] > 0])
                spikes += len(fired)
                for name, slot in slots.items():
                    hit = slot[fired]
                    X[name][i, s // BIN, hit[hit >= 0]] += 1
                if s // BIN == DURING:
                    tally[fired] += 1
                hit = shown_slot[fired]
                hit = hit[hit >= 0]
                frames.append(len(hit))
                drawn.append(hit)
                fibre.append([int(np.isin(g, fired).sum()) for g in giant])
            count[y] += 1
            total[y] += tally
            square[y] += tally.astype(float) ** 2
            belief = None
            if i >= TRAIN:
                belief = [float(r.predict(X["descending"][i, w])) for w, r in enumerate(readouts)]
                guesses.append(belief)
            if folder and (live or TRAIN <= i < TRAIN + keep):
                write_json(folder / f"{task}-{i}-{kind}.json", [{
                    "kind": kind, "task": task, "trial": i, "label": int(y), "drive": drive[i].round(3).tolist(),
                    "frames": frames, "spikes": b64(np.concatenate(drawn).astype("<u2")), "giant": fibre,
                    "belief": belief and [round(p, 4) for p in belief]}])
            if live:
                right = [int((g[DURING] > 0.5) == labels[TRAIN + k]) for k, g in enumerate(guesses)]
                write_json(folder / f"progress-{kind}.json",
                           [{"task": task, "trial": i, "right": sum(right), "tested": len(right)}])
                (folder / f"{task}-{i - 12}-{kind}.json").unlink(missing_ok=True)
            if i == TRAIN - 1:
                truth = labels[:TRAIN].astype(float)
                readouts = [Readout.fit(X["descending"][:TRAIN, w], truth, "logistic") for w in range(WINDOWS)]
        truth, tested = labels[:TRAIN].astype(float), labels[TRAIN:]
        guesses = np.array(guesses)
        elsewhere = [Readout.fit(X["anywhere"][:TRAIN, w], truth, "logistic").predict(X["anywhere"][TRAIN:, w])
                     for w in (DURING, AFTERWARDS)]
        tvalue = separation(count, total, square)
        told = np.abs(tvalue) > INFORMATIVE_T
        told[np.concatenate(eyes)] = False                # input cells know the answer by construction
        result["tasks"][task] = {
            "accuracy": ((guesses > 0.5) == tested[:, None]).mean(0).round(4).tolist(),
            "anywhere": [round(float(((p > 0.5) == tested).mean()), 4) for p in elsewhere],
            "answers": ((guesses[:, DURING] > 0.5) == tested).astype(int).tolist(),
            "informative": int(told.sum()), "informative_descending": int(told[down].sum()),
            "rate_hz": round(spikes / ((TRAIN + TEST) * STEPS) / brain.n / brain.dt, 3)}
        if folder:
            level = np.clip(np.abs(tvalue[shown]) * 10, 0, 255).astype(np.uint8)
            write_json(folder / f"map-{task}-{kind}.json", [{"t10": b64(level)}])
    result["seconds"] = round(time.time() - began)
    return result


# ---- commands ----------------------------------------------------------------------------

def suite(args) -> None:
    OUT.mkdir(exist_ok=True)
    ensure_data()
    write_scene(FlyBrain(sensory_input=False, device="cpu"), OUT)
    first = args.seeds[0]
    todo = [(kind, seed) for seed in args.seeds for kind in KINDS]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_network, kind, seed, str(OUT) if seed == first else None, args.keep)
                   for kind, seed in todo]
        runs = []
        for f in futures:
            runs.append(f.result())
            print(f"{runs[-1]['kind']:8s} seed {runs[-1]['seed']}  {runs[-1]['seconds']} s", flush=True)
    results = {"train": TRAIN, "test": TEST, "window_ms": BIN * 20, "during": DURING, "after": AFTERWARDS,
               "first_window_ms": -WARM * 20, "recorded_seed": first, "recorded_trials": args.keep, "runs": runs}
    (HERE / "results.json").write_text(json.dumps(results, indent=1))
    report(args)


def report(args) -> None:
    res = json.loads((HERE / "results.json").read_text())
    print(f"\nheld-out accuracy, mean over seeds (range); chance 50%, {res['test']} test trials per seed")
    print(f"{'task':8s}{'network':9s}{'during stimulus':>20s}{'just after':>20s}{'any neurons':>13s}"
          f"{'telling neurons':>17s}{'rate':>9s}")
    for task in TASKS:
        for kind in KINDS:
            rows = [r["tasks"][task] for r in res["runs"] if r["kind"] == kind]
            acc = np.array([r["accuracy"] for r in rows])
            cells = [f"{acc[:, w].mean():.0%} ({acc[:, w].min():.0%}-{acc[:, w].max():.0%})"
                     for w in (res["during"], res["after"])]
            print(f"{task:8s}{kind:9s}{cells[0]:>20s}{cells[1]:>20s}"
                  f"{np.mean([r['anywhere'][0] for r in rows]):>13.0%}"
                  f"{np.mean([r['informative'] for r in rows]):>17.0f}"
                  f"{np.mean([r['rate_hz'] for r in rows]):>6.2f} Hz")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def live(args) -> None:
    """Serve page/ with data/ pointing at a scratch folder that three networks write into."""
    import shutil
    import tempfile
    site = Path(tempfile.mkdtemp(prefix="fly-benchmark-"))
    shutil.copytree(HERE / "page", site, dirs_exist_ok=True)
    data = site / "data"
    data.mkdir(exist_ok=True)
    shutil.copy(HERE / "results.json", data / "results.json")
    ensure_data()
    write_scene(FlyBrain(sensory_input=False, device="cpu"), data)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port),
                                             functools.partial(Handler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/#live"
    print(f"watching at {url}   (Ctrl+C stops)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        with ProcessPoolExecutor(len(KINDS)) as pool:
            jobs = [pool.submit(run_network, kind, args.seed, str(data), 0, True) for kind in KINDS]
            for job in jobs:
                r = job.result()
                print(r["kind"], {t: f"{v['accuracy'][DURING]:.0%}" for t, v in r["tasks"].items()})
        print("finished; the page stays up until Ctrl+C")
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        shutil.rmtree(site, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("suite")
    s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    s.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 1)), help="networks at once, ~1 GB each")
    s.add_argument("--keep", type=int, default=6, help="test trials to record for the page, first seed only")
    s.set_defaults(run=suite)
    v = sub.add_parser("live")
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--port", type=int, default=8779)
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(run=live)
    sub.add_parser("report").set_defaults(run=report)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
