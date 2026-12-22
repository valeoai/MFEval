"""Headless demo of the MFEval evaluation protocol on public data (CPU).

The unmodified eval.py runs through its command line on the four nuScenes v1.0-mini
scenes that belong to the official val split. The numbers below are NOT comparable
with the README/paper tables, which use the 150 val scenes of v1.0-trainval.

Pass criteria (fixed before the first run):
  1. Split. The authors' lapred_gt.json (LaPred on ground-truth agents) holds the
     instance_sample pairs of the whole nuScenes prediction val split. Its class counts
     must equal the Total_GT values of the README exactly (car 7180, bus 611, truck
     1203, all 8994), and every pair in the four mini scenes must be a real annotation
     with the same class, the same position (1 cm) and a full 6 s future.
  2. Known answers. Predictions built from the ground truth must give the metric values
     that follow from the definitions, within 0.0011 (eval.py rounds to 3 decimals).
  3. Cross-check. On the authors' four result files eval.py must agree with the second
     implementation in reference_metrics.py, for every class and metric, within 0.0011.
The ranking of the authors' result files on these scenes is reported, not judged.

Checks 2 and 3 fail, and the criteria were kept. eval.py says that it matches the
predictions with ALL ground-truth vehicles before counting false positives, but its
get_gt_agents() skips vehicles that have no later annotation (their last frame), so
correct detections of those vehicles count as false positives. Two diagnostics, added
after the first run and not part of the criteria, isolate this: the case
'parked_with_future' and a comparison with the same skip in the second implementation.
With docker/last_frame_filter.patch applied to eval.py (not done here), all checks pass.

Environment: MFEVAL_DATA (default /data), MFEVAL_OUT (default: a temporary directory).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter

import numpy as np

from reference_metrics import CLASSES, STEPS, Scenes, evaluate

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("MFEVAL_DATA", "/data")
MINI_VAL = ("scene-0103", "scene-0553", "scene-0796", "scene-0916")
README_GT = {"car": 7180, "bus": 611, "truck": 1203}
KEYS = ("Total_GT", "minADE", "minFDE", "MR_matched", "mAPf")
TOL = 0.0011
FAR = 1000.0
DIAGNOSTIC = "parked_with_future"
# (file, modes, paper mAPf / minADE / minFDE / MR on full val, source)
AUTHOR_RUNS = (
    ("lapred_gt.json", 10, (0.757, 1.213, 2.316, 0.115), "Table III"),
    ("lapred_uniad.json", 10, (0.180, 2.142, 3.424, 0.169), "Table III"),
    ("lapred_ViP3D.json", 10, (0.142, 2.044, 3.173, 0.155), "Table III"),
    ("lapred_uniad.json", 6, (0.143, 2.499, 4.212, 0.237), "Table I"),
    ("lapred_ViP3D.json", 6, (0.113, 2.365, 3.900, 0.224), "Table I"),
    ("ViP3D.json", 6, (0.034, 3.540, 5.943, 0.432), "Table I"),
)


def say(text):
    print("[demo] " + text, flush=True)


def load_results(name):
    with open(os.path.join(DATA, "results", name), encoding="utf-8") as f:
        return json.load(f)["results"]


def make_workdir(work, split):
    """Give eval.py the folder layout it hard-codes; v1.0-trainval points to v1.0-mini."""
    root = os.path.join(work, "data", "nuscenes")
    os.makedirs(os.path.join(root, "maps", "prediction"))
    os.makedirs(os.path.join(work, "examples"))
    src = os.path.join(DATA, "nuscenes")
    os.symlink(os.path.join(src, "v1.0-mini"), os.path.join(root, "v1.0-trainval"))
    for png in os.listdir(os.path.join(src, "maps")):
        if png.endswith(".png"):
            os.symlink(os.path.join(src, "maps", png), os.path.join(root, "maps", png))
    with open(os.path.join(root, "maps", "prediction", "prediction_scenes.json"), "w",
              encoding="utf-8") as f:
        json.dump(split, f)


def run_eval(work, name, modes):
    """Run upstream eval.py from its command line and read the metrics file it writes."""
    cmd = [sys.executable, os.path.join(REPO, "eval.py"),
           "--result_path=./examples/" + name, "--modes=" + str(modes)]
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False)
    log = os.path.join(work, "log_{}_k{}.txt".format(name, modes))
    with open(log, "w", encoding="utf-8") as f:
        f.write(proc.stdout + proc.stderr)
    if proc.returncode:
        say("eval.py failed on {}:\n{}".format(name, proc.stderr[-2000:]))
        sys.exit(1)
    path = os.path.join(work, "examples", "eval_results", "K={}_{}".format(modes, name))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_split(scenes, gt_results):
    counts = Counter(b["class_name"] for boxes in gt_results.values() for b in boxes)
    pairs = [(b["tracking_id"], s) for s, boxes in gt_results.items() for b in boxes]
    ok = len(set(pairs)) == len(pairs) and all(counts[c] == n for c, n in README_GT.items())
    say("split: {} unique pairs in lapred_gt.json; {}".format(
        len(set(pairs)), ", ".join("{} {} (README {})".format(c, counts[c], n)
                                  for c, n in README_GT.items())))
    split, bad = {name: [] for name in MINI_VAL}, 0
    for sample, boxes in gt_results.items():
        name = scenes.scene_of.get(sample)
        if name not in split:
            continue
        for box in boxes:
            split[name].append(box["tracking_id"] + "_" + sample)
            vehicle = scenes.vehicles[sample].get(box["tracking_id"])
            bad += (vehicle is None or vehicle[0] != box["class_name"]
                    or np.abs(vehicle[1] - box["translation"][:2]).max() > 0.01
                    or len(vehicle[2]) != STEPS)
    n = sum(map(len, split.values()))
    say("split: {} pairs in the mini scenes ({}), {} inconsistent with the annotations".format(
        n, ", ".join("{} {}".format(k, len(v)) for k, v in split.items()), bad))
    return ok and n > 0 and bad == 0, split


def expected_ap(points):
    """APf of a precision/recall curve given as (recall, precision) points."""
    recall, precision = zip(*points)
    curve = np.interp(np.linspace(0, 1, 101), recall, precision, right=0)[11:]
    return float(np.clip(curve - 0.1, 0, None).mean() / 0.9)


def known_cases(scenes, challenge):
    """Yield (name, modes, results, expected per class) built from the annotations."""
    gts = [(s, n) + scenes.vehicles[s][n] for n, s in sorted(challenge)
           if scenes.vehicles[s][n][0] in CLASSES]
    count = Counter(g[2] for g in gts)

    def box(gt, shift=0.0, last=0.0, at_t0=0.0, score=0.9, modes=1):
        traj = np.repeat(gt[4][None], modes, axis=0)
        traj[:, :, 0] += shift
        traj[:, -1, 0] += last
        return {"sample_token": gt[0], "class_name": gt[2], "detection_score": score,
                "translation": [gt[3][0] + at_t0, gt[3][1]],
                "traj": traj.tolist(), "traj_prob": [1.0 / modes] * modes}

    def collect(boxes):
        out = {}
        for b in boxes:
            out.setdefault(b["sample_token"], []).append(b)
        return out

    def same(ade, fde, miss, ap):
        return {c: (ade, fde, miss, ap) for c in CLASSES}

    yield "gt_as_prediction", 1, collect(box(g) for g in gts), same(0, 0, 0, 1)
    yield "traj_shift_3m", 1, collect(box(g, shift=3) for g in gts), same(3, 3, 0, 1)
    yield "endpoint_shift_5m", 1, collect(box(g, last=5) for g in gts), same(5 / 12, 5, 1, 0)

    multi = [box(g, modes=10) for g in gts]
    for b in multi:  # nine modes 20 m off; the exact one is the least probable
        for m in range(9):
            b["traj"][m] = [[x + 20.0, y] for x, y in b["traj"][m]]
        b["traj_prob"] = [0.11] * 9 + [0.01]
    yield "exact_mode_of_10_k10", 10, collect(multi), same(0, 0, 0, 1)
    yield "exact_mode_of_10_k1", 1, collect(multi), same(20, 20, 1, 0)

    yield "t0_offset_1m", 1, collect(box(g, at_t0=1) for g in gts), same(0, 0, 0, 1)
    yield ("t0_offset_1000m", 1, collect(box(g, at_t0=FAR) for g in gts),
           same(None, None, None, 0))

    seen, half, kept = Counter(), [], Counter()
    for g in gts:
        if seen[g[2]] % 2 == 0:
            half.append(box(g))
            kept[g[2]] += 1
        seen[g[2]] += 1
    yield "half_missed", 1, collect(half), {
        c: (0, 0, 0, expected_ap([(0, 1), (kept[c] / count[c], 1)])) for c in CLASSES}

    ghosts = [box(g, at_t0=FAR, score=0.95) for g in gts]
    yield "ghost_per_agent", 1, collect([box(g) for g in gts] + ghosts), {
        c: (0, 0, 0, expected_ap([(i / count[c], i / (count[c] + i))
                                  for i in range(count[c] + 1)])) for c in CLASSES}

    parked, last_seen = [], 0
    for s in {s for _, s in challenge}:
        for n, (cls, xy, future) in scenes.vehicles[s].items():
            if cls in CLASSES and (n, s) not in challenge:
                still = np.repeat(xy[None], STEPS, axis=0)
                parked.append((len(future) > 0, box((s, n, cls, xy, still), score=0.95)))
                last_seen += len(future) == 0
    say("known answers: next, {} vehicles outside the challenge are also detected, "
        "{} of them in their last annotated frame".format(len(parked), last_seen))
    yield "parked_detected", 1, collect([box(g) for g in gts] + [b for _, b in parked]), \
        same(0, 0, 0, 1)
    yield DIAGNOSTIC, 1, collect([box(g) for g in gts] + [b for f, b in parked if f]), \
        same(0, 0, 0, 1)


def agree(value, target):
    if value is None or target is None:
        return value is target
    return abs(value - target) <= TOL


def fmt(values):
    return " ".join("{:>6}".format("-" if v is None else "{:.3f}".format(v)) for v in values)


def main():
    start = time.time()
    scenes = Scenes(os.path.join(DATA, "nuscenes", "v1.0-mini"))
    out = os.environ.get("MFEVAL_OUT") or tempfile.mkdtemp(prefix="mfeval_")
    work = tempfile.mkdtemp(prefix="run_", dir=out)

    ok_split, split = check_split(scenes, load_results("lapred_gt.json"))
    say("check 1 (split): " + ("ok" if ok_split else "FAILED"))
    make_workdir(work, split)
    challenge = {tuple(p.split("_")) for pairs in split.values() for p in pairs}
    n_class = Counter(scenes.vehicles[s][n][0] for n, s in challenge)

    say("known answers (car | bus | truck: minADE minFDE MR APf, eval.py then expected)")
    ok_known, n_known = True, 0
    for name, modes, results, expected in known_cases(scenes, challenge):
        with open(os.path.join(work, "examples", name + ".json"), "w", encoding="utf-8") as f:
            json.dump({"results": results}, f)
        got = run_eval(work, name + ".json", modes)
        rows = {c: [got[c][k] for k in KEYS[1:]] for c in CLASSES}
        ok = all(got[c]["Total_GT"] == n_class[c]
                 and all(agree(v, e) for v, e in zip(rows[c], expected[c])) for c in CLASSES)
        if name != DIAGNOSTIC:
            ok_known, n_known = ok_known and ok, n_known + 1
        say("{:<21} {}  {}".format(name, " | ".join(fmt(rows[c]) for c in CLASSES),
                                   ("ok" if ok else "MISMATCH")
                                   + (" (diagnostic)" if name == DIAGNOSTIC else "")))
        say("{:<21} {}".format("  expected", " | ".join(fmt(expected[c]) for c in CLASSES)))
    say("check 2 (known answers, {} cases): {}".format(n_known, "ok" if ok_known else "FAILED"))

    say("authors' result files on 4 of the 150 val scenes: NOT comparable with the paper columns")
    say("{:<18} {:>2}  {:^27} | {:^27}".format("file", "k", "here: mAPf minADE minFDE MR",
                                              "paper, full val"))
    differ, differ_skip, compared = 0, 0, 0
    for name, modes, paper, source in AUTHOR_RUNS:
        link = os.path.join(work, "examples", name)
        if not os.path.exists(link):
            os.symlink(os.path.join(DATA, "results", name), link)
        got = run_eval(work, name, modes)
        results = load_results(name)
        ref = evaluate(scenes, challenge, results, modes)
        ref_skip = evaluate(scenes, challenge, results, modes, need_future=True)
        for cls in CLASSES + ("all",):
            for key in KEYS:
                compared += 1
                differ_skip += not agree(got[cls][key], ref_skip[cls][key])
                if not agree(got[cls][key], ref[cls][key]):
                    differ += 1
                    say("  differs: {} k={} {} {}: eval.py {} reference {:.3f}".format(
                        name, modes, cls, key, got[cls][key], ref[cls][key]))
        row = [got["all"][k] for k in ("mAPf", "minADE", "minFDE", "MR_matched")]
        say("{:<18} {:>2}  {} | {} ({})".format(name, modes, fmt(row), fmt(paper), source))
        say("    APf car/bus/truck {}, GT {}".format(
            fmt(got[c]["mAPf"] for c in CLASSES), got["all"]["Total_GT"]))
    say("check 3 (eval.py vs second implementation, {} values): {}".format(
        compared, "{} differ, FAILED".format(differ) if differ else "ok"))
    say("diagnostic: with the last-frame skip of eval.py, {} of {} values differ".format(
        differ_skip, compared))

    say("outputs in {} ({:.0f} s)".format(work, time.time() - start))
    passed = ok_split and ok_known and not differ
    say("RESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
