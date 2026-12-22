"""Second implementation of the MFEval protocol, written to cross-check eval.py.

It uses only the raw nuScenes JSON tables (no nuscenes-devkit, no code of eval.py)
and follows section III of the paper:
  1. match detections to all vehicles at t=0 (Hungarian, 2 m) and drop those that
     match a vehicle outside the prediction challenge (e.g. parked vehicles);
  2. APf: a true positive needs centre distance < 2 m and minFDE < 4 m; average
     precision over 101 recall points, recall and precision below 10 % clipped;
  3. minADE / minFDE / miss rate on matched agents, at the best-F1 score threshold.
"""
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

CLASS_OF = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.police": "vehicle.emergency.police",
}
CLASSES = ("car", "bus", "truck")
STEPS = 12
MATCH_DIST = 2.0
MISS_DIST = 4.0


class Scenes:
    """Vehicles per sample: instance -> (class, xy at t=0, future xy up to 12 steps)."""

    def __init__(self, table_dir):
        def table(name):
            with open(os.path.join(table_dir, name + ".json"), encoding="utf-8") as f:
                return json.load(f)

        scene_name = {s["token"]: s["name"] for s in table("scene")}
        self.scene_of = {s["token"]: scene_name[s["scene_token"]] for s in table("sample")}
        category = {c["token"]: c["name"] for c in table("category")}
        class_of = {
            i["token"]: CLASS_OF.get(category[i["category_token"]]) for i in table("instance")
        }
        anns = {a["token"]: a for a in table("sample_annotation")}
        self.vehicles = {token: {} for token in self.scene_of}
        for ann in anns.values():
            cls = class_of[ann["instance_token"]]
            if cls is None:
                continue
            future, cur = [], ann
            while cur["next"] and len(future) < STEPS:
                cur = anns[cur["next"]]
                future.append(cur["translation"][:2])
            self.vehicles[ann["sample_token"]][ann["instance_token"]] = (
                cls, np.array(ann["translation"][:2]), np.array(future))


def _distances(a, b):
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def _match(pred_xy, gt_xy):
    """Hungarian matching; returns (pred, gt) index pairs within 2 m."""
    if len(pred_xy) == 0 or len(gt_xy) == 0:
        return []
    dist = _distances(np.array(pred_xy), np.array(gt_xy))
    cost = np.where(dist > MATCH_DIST, 1e4, dist)
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if dist[i, j] <= MATCH_DIST]


def _top_modes(box, k):
    traj = np.array(box["traj"])
    if len(traj) > k:
        traj = traj[np.argsort(box["traj_prob"])[::-1][:k]]
    return traj


def _average_precision(hits, n_gt):
    tp = np.cumsum(hits)
    recall = tp / n_gt
    precision = tp / np.arange(1, len(hits) + 1)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    curve = np.interp(np.linspace(0, 1, 101), recall, precision, right=0)[11:]
    return float(np.clip(curve - 0.1, 0, None).mean() / 0.9), int(np.argmax(f1))


def evaluate(scenes, challenge, results, k, need_future=False):
    """challenge: set of (instance, sample); results: sample -> list of boxes.

    need_future=True copies a detail of eval.py (get_gt_agents): vehicles without any
    later annotation are ignored in step 1, so detections of them stay false positives.
    """
    samples = sorted({s for _, s in challenge})
    kept = {}
    for s in samples:
        boxes = results.get(s, [])
        names = [n for n, v in scenes.vehicles[s].items() if len(v[2]) or not need_future]
        xy = [scenes.vehicles[s][n][1] for n in names]
        parked = {i for i, j in _match([b["translation"][:2] for b in boxes], xy)
                  if (names[j], s) not in challenge}
        kept[s] = [b for i, b in enumerate(boxes) if i not in parked]

    out, pooled, aps = {}, [], []
    for cls in CLASSES:
        gts = {s: [v for n, v in scenes.vehicles[s].items()
                   if v[0] == cls and (n, s) in challenge] for s in samples}
        n_gt = sum(map(len, gts.values()))
        dets = [(s, b) for s in samples for b in kept[s] if b["class_name"] == cls]
        ap, threshold = 0.0, 0.0
        if n_gt and dets:
            # Descending score; among equal scores the later detection comes first.
            order = sorted(range(len(dets)), key=lambda i: (dets[i][1]["detection_score"], i),
                           reverse=True)
            taken, hits = set(), []
            for i in order:
                s, box = dets[i]
                free = [j for j in range(len(gts[s])) if (s, j) not in taken]
                hit = False
                if free:
                    d = [np.linalg.norm(gts[s][j][1] - box["translation"][:2]) for j in free]
                    j = free[int(np.argmin(d))]
                    fde = np.linalg.norm(_top_modes(box, k)[:, -1] - gts[s][j][2][-1], axis=-1).min()
                    hit = min(d) < MATCH_DIST and fde < MISS_DIST
                    if hit:
                        taken.add((s, j))
                hits.append(hit)
            ap, best = _average_precision(np.array(hits, dtype=float), n_gt)
            threshold = dets[order[best]][1]["detection_score"]

        errors = []
        for s in samples:
            boxes = [b for b in kept[s]
                     if b["class_name"] == cls and b["detection_score"] >= threshold]
            for i, j in _match([b["translation"][:2] for b in boxes], [g[1] for g in gts[s]]):
                err = np.linalg.norm(_top_modes(boxes[i], k) - gts[s][j][2], axis=-1)
                errors.append((err.mean(axis=1).min(), err[:, -1].min()))
        aps.append(ap)
        pooled += errors
        out[cls] = _summary(errors, n_gt, ap)
    out["all"] = _summary(pooled, sum(out[c]["Total_GT"] for c in CLASSES), float(np.mean(aps)))
    return out


def _summary(errors, n_gt, ap):
    res = {"Total_GT": n_gt, "minADE": None, "minFDE": None, "MR_matched": None, "mAPf": ap}
    if errors:
        e = np.array(errors)
        res.update(minADE=e[:, 0].mean(), minFDE=e[:, 1].mean(),
                   MR_matched=(e[:, 1] > MISS_DIST).mean())
    return res
