---
venue: ICRA
year: 2024
repo: valeoai__MFEval
url: https://github.com/valeoai/MFEval
commit: 9c41e1f
paper: "Towards Motion Forecasting with Real-World Perception Inputs: Are End-to-End Approaches Competitive?"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.sh, docker/run_demo.py, docker/reference_metrics.py, docker/last_frame_filter.patch
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: downloaded authors' four example result files (599 MB, public Google Drive) + nuScenes v1.0-mini tables and 4 map masks (~40 MB, streamed from the public v1.0-mini.tgz, no account)
demo: unmodified eval.py on the 4 nuScenes-mini scenes in val - split counts against the README, 10 predictions with known answers, and the authors' result files against a second implementation of the metrics
run_command: docker/fetch_data.sh <data> && docker build -t osrr/valeoai__mfeval:demo . && docker run --rm -v <data>:/data:ro osrr/valeoai__mfeval:demo
result: partial
result_detail: "eval.py runs unmodified on 4 of 150 val scenes (353 agents); demo RESULT: FAIL against the criteria fixed beforehand: split counts match the README exactly (8994), 9/10 known-answer cases ok, 117/120 values agree with a second implementation; all misses come from eval.py counting detections of vehicles in their last annotated frame as false positives; README/paper table not reproduced (trainval metadata needs an account, lapred_voxelnext.json not in the Drive folder)"
fixes: no Dockerfile upstream, added python:3.9 image with the README pins; v1.0-trainval path pointed to v1.0-mini in a temporary folder because eval.py hard-codes it; prediction_scenes.json for the 4 scenes rebuilt from the instance tokens in the authors' lapred_gt.json
image_size: 1.1 GB
build_minutes: 2
work_minutes: 20
date: "2026-12-22"
---

## Summary

MFEval is a single evaluation script, `eval.py`. It scores motion forecasts made from real detections with mAPf,
minADE, minFDE and miss rate on the nuScenes prediction val split. There is no training and no GPU.

**The README and paper numbers were not reproduced.** Two things are missing: the nuScenes v1.0-trainval metadata needs an
account, and `lapred_voxelnext.json`, the file of the README example, is not in the authors' Drive folder.

The unmodified `eval.py` was run on the four nuScenes-mini scenes that belong to val (353 of 9041 agent-frames), and checked
in three ways. The class counts of the split match the README exactly. Nine of ten predictions with known answers gave the
expected values. On the authors' result files, 117 of 120 values agree with a second implementation. The misses have one cause:
`eval.py` counts correct detections of vehicles in their last annotated frame as false positives. The criteria were kept, so
the demo prints `RESULT: FAIL`.

## Repository

- HEAD `9c41e1f`, 4 commits: `README.md` and `eval.py`; `data/` and `examples/` hold only download notes.
- `eval.py:710` hard-codes `v1.0-trainval` under `./data/nuscenes/`; `eval.py:262` hard-codes the `val` split, which the
  devkit reads from `maps/prediction/prediction_scenes.json` (part of the nuScenes map expansion).
- Dependencies are pinned in the README: numpy 1.23.5, scipy 1.10.0, nuscenes-devkit 1.1.10.

## Steps

1. **Target.** README example = Table III, LaPred with VoxelNext: mAPf 0.317, minADE 1.669, minFDE 2.914, MR 0.166.
   The Drive folder now lists `lapred_gt.json` (47 MB), `lapred_uniad.json` (185 MB), `lapred_ViP3D.json` (162 MB) and
   `ViP3D.json` (206 MB), all dated 2023-11-24, and no VoxelNext file. So the example command cannot be run as written,
   even with the full dataset.
2. **Metadata.** The full tables need an account and were not fetched. The v1.0-mini
   tables and map masks were streamed from the public `v1.0-mini.tgz`. Four mini scenes are in val: 0103, 0553, 0796, 0916.
3. **Split file.** The map expansion is also behind the nuScenes download page, so it was not fetched. It was not needed:
   `lapred_gt.json` (LaPred on ground-truth agents) stores the instance token of each agent. It has 9041 unique
   instance-sample pairs, and its class counts equal the README's `Total_GT`. The demo builds `prediction_scenes.json` for
   the four scenes from these pairs.
4. **Pass criteria**, written in the docstring of `docker/run_demo.py` before the first run:
   (1) split counts equal the README exactly, and each pair in the mini scenes is an annotation with the same class, the
   same position (1 cm) and a full 6 s future;
   (2) predictions built from the ground truth give the values that follow from the metric definitions, within 0.0011;
   (3) `eval.py` agrees with a second implementation (`docker/reference_metrics.py`, raw tables, no devkit) on the authors'
   four files, within 0.0011. The ranking of the methods on four scenes is reported and not judged.
5. **Build.** First try, 2 min. `eval.py` runs through its command line in a temporary folder where
   `data/nuscenes/v1.0-trainval` is a link to `v1.0-mini`.
6. **Run 1: FAIL.** Check 1 passed. Check 2 failed in one case, `parked_detected`: the ground truth plus a correct detection
   of each of the 1657 car, bus and truck agent-frames outside the challenge should give APf 1.0, and gave
   0.800 / 0.914 / 0.805 (car / bus / truck). Check 3 differed in 3 of 120 values, all mAPf of `lapred_uniad.json`.
7. **Cause.** The comment at `eval.py:300` says that predictions are matched with ALL ground-truth vehicles, so that
   detections of vehicles outside the challenge are not penalised. But `get_gt_agents` skips a vehicle with no later
   annotation (`len(instance_info) == 0`, `eval.py:639`), also with `only_valid=False`. A correct detection of a vehicle in
   its last annotated frame is therefore not filtered and counts as a false positive.
8. **Two diagnostics, added after run 1 and not part of the criteria**, confirm it. Without the 30 last-frame detections,
   the case gives APf 1.0 for all classes. With the same skip in the second implementation, 0 of 120 values differ.
9. **Runs 2, 3 and 4**, with the diagnostics: identical output except for the temporary path and the time (116 to 117 s).
   All print `RESULT: FAIL`.

## Result

Run 2 (`run2.log`), shortened; the columns are minADE, minFDE, MR, APf for car, bus and truck:

```
[demo] split: 9041 unique pairs in lapred_gt.json; car 7180 (README 7180), bus 611 (README 611), truck 1203 (README 1203)
[demo] split: 353 pairs in the mini scenes (scene-0103 43, scene-0553 145, scene-0796 147, scene-0916 18), 0 inconsistent with the annotations
[demo] check 1 (split): ok
[demo] ghost_per_agent        0.000  0.000  0.000  0.264 |  0.000  0.000  0.000  0.264 |  0.000  0.000  0.000  0.264  ok
[demo]   expected             0.000  0.000  0.000  0.264 |  0.000  0.000  0.000  0.264 |  0.000  0.000  0.000  0.264
[demo] known answers: next, 1657 vehicles outside the challenge are also detected, 30 of them in their last annotated frame
[demo] parked_detected        0.000  0.000  0.000  0.800 |  0.000  0.000  0.000  0.914 |  0.000  0.000  0.000  0.805  MISMATCH
[demo]   expected             0.000  0.000  0.000  1.000 |  0.000  0.000  0.000  1.000 |  0.000  0.000  0.000  1.000
[demo] parked_with_future     0.000  0.000  0.000  1.000 |  0.000  0.000  0.000  1.000 |  0.000  0.000  0.000  1.000  ok (diagnostic)
[demo] check 2 (known answers, 10 cases): FAILED
[demo]   differs: lapred_uniad.json k=10 car mAPf: eval.py 0.072 reference 0.074
[demo]   differs: lapred_uniad.json k=10 all mAPf: eval.py 0.144 reference 0.145
[demo]   differs: lapred_uniad.json k=6 car mAPf: eval.py 0.041 reference 0.043
[demo] check 3 (eval.py vs second implementation, 120 values): 3 differ, FAILED
[demo] diagnostic: with the last-frame skip of eval.py, 0 of 120 values differ
[demo] RESULT: FAIL
```

Known-answer cases (each class gave the expected value unless noted):

| Prediction built from the ground truth | Expected | Got |
|---|---|---|
| Ground truth itself | errors 0, APf 1 | same |
| Trajectory shifted 3 m | minADE = minFDE = 3, MR 0, APf 1 | same |
| Last point shifted 5 m | minADE 5/12, minFDE 5, MR 1, APf 0 | same |
| 10 modes, only the least probable is exact, `--modes=10` | errors 0, APf 1 | same |
| The same file, `--modes=1` | errors 20 m, MR 1, APf 0 | same |
| Detection 1 m off at t=0 | errors 0, APf 1 | same |
| Detection 1000 m off at t=0 | no match, APf 0 | same |
| Every second agent missed | APf 0.444 / 0.444 / 0.489 (car / bus / truck) | same |
| One higher-scored false detection per agent | APf 0.264 | same |
| All vehicles outside the challenge also detected | APf 1 | 0.800 / 0.914 / 0.805 |

Authors' result files. **The two sides use different scenes, so this is not a reproduction of the paper's tables:**

| File | k | mAPf, minADE, minFDE, MR here (4 scenes, 353 agents) | Paper, full val (150 scenes) |
|---|---|---|---|
| `lapred_gt` | 10 | 0.615, 1.500, 2.713, 0.181 | 0.757, 1.213, 2.316, 0.115 (Table III) |
| `lapred_uniad` | 10 | 0.144, 3.035, 4.869, 0.302 | 0.180, 2.142, 3.424, 0.169 (Table III) |
| `lapred_ViP3D` | 10 | 0.046, 2.910, 4.584, 0.312 | 0.142, 2.044, 3.173, 0.155 (Table III) |
| `lapred_uniad` | 6 | 0.101, 3.511, 5.909, 0.403 | 0.143, 2.499, 4.212, 0.237 (Table I) |
| `lapred_ViP3D` | 6 | 0.011, 4.535, 7.725, 0.471 | 0.113, 2.365, 3.900, 0.224 (Table I) |
| `ViP3D` | 6 | 0.001, 4.951, 8.058, 0.687 | 0.034, 3.540, 5.943, 0.432 (Table I) |

The mAPf order of the files is the same as in the paper at k = 10 and at k = 6: ground-truth inputs are far better than real
perception, and LaPred on ViP3D detections is better than ViP3D itself. With four scenes this is only an indication.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/valeoai__MFEval.git
cd valeoai__MFEval
docker/fetch_data.sh <data>        # 640 MB; "curl: (23)" at the end of the mini archive is expected
docker build -t osrr/valeoai__mfeval:demo .
docker run --rm -v <data>:/data:ro osrr/valeoai__mfeval:demo
```

The run takes 2 min and ends with `RESULT: FAIL` (exit code 1), for the reason above. To keep the outputs, add
`-e MFEVAL_OUT=/out -v <out>:/out`, with `<out>` writable by uid 1000.

With your own nuScenes download, arranged as in the README, the paper's rows can be checked (not tested here).
`eval.py` writes next to the result file, so `<data>/results` must be writable by uid 1000:

```bash
docker run --rm -v <nuscenes>:/opt/mfeval/data/nuscenes:ro -v <data>/results:/results \
  osrr/valeoai__mfeval:demo python eval.py --result_path=/results/lapred_uniad.json --modes=10
```

## Limitations / notes

- Only 4 of 150 val scenes were evaluated. No mAPf, minADE, minFDE or MR value of the paper was confirmed; only the
  `Total_GT` counts were.
- The effect of the last-frame skip on the published numbers is unknown. On these scenes it changes the mAPf of one of the
  four files, by about 0.002 or less. The `parked_detected` case shows a larger drop because it gives those detections the
  highest scores.
- When no prediction matches, the `all` block reports minADE, minFDE and MR as 0.0 (`eval.py:95`), which looks like a perfect
  score, while the per-class values are `null`. The case `t0_offset_1000m` shows it in the metrics file that `eval.py` writes;
  the demo checks only the per-class values there.
- The second implementation was written after reading `eval.py` and follows its choices where the paper gives no detail (order of
  equal scores, 101-point interpolation, clipping below 10 %, best-F1 threshold). It can find coding errors, not wrong
  conventions.
- The forecasting models (LaPred, AgentFormer, ViP3D, UniAD) are not in this repository and were not run.
- Hardware: 4 cores / 8 threads, 31 GB RAM. CPU only; one `eval.py` process used about 1.4 GB when sampled.
- nuScenes is subject to its own terms of use. No account was used and no upstream file was modified.

## Reviewer note (2026-12-22)

- Repeated on a second computer from the public fork (data downloaded again, image built again): every printed value is the same, including the one mismatch of check 2 and the three of check 3.
- The cause is confirmed in the source: `get_gt_agents` skips vehicles without a later annotation (`eval.py:639`) also when it is called with `only_valid=False`, although the comment before the matching loop says that predictions are matched with ALL ground-truth vehicles.
- The Google Drive folder was listed again: it holds the four files named above and no `lapred_voxelnext.json`.
- A two-line change of `get_gt_agents` was tested afterwards on a copy of `eval.py` (`docker/last_frame_filter.patch`, not applied
  in the image): it takes the category from the annotation at t=0, so vehicles in their last annotated frame stay in the
  list used for filtering. They are not added to the evaluated agents, and the agent counts do not change. With it,
  `parked_detected` gives APf 1.0 for the three classes, 120 of 120 values agree with the second implementation, and the demo
  ends with `RESULT: PASS`. For `lapred_uniad.json` the car APf goes from 0.072 to 0.074 (k = 10) and from 0.041 to 0.043
  (k = 6), and mAPf from 0.144 to 0.145 and from 0.101 to 0.102; the printed values of the other files are the same.
- The result stays `partial`: the script is checked on 4 of 150 scenes, and none of the paper's metric values is confirmed.
