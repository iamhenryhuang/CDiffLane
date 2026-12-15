# When Anchors Meet Cold Diffusion: A Multi-Stage Approach to Lane Detection (ICCV 2025)

## Repository layout
| Path | Contents |
|---|---|
| `configs/CDiffLane/{culane,tusimple}/` | Model and dataset configs. `CDiffLane_culane_dla34_noimgdeg.py` is the "no image degradation" ablation. |
| `libs/` | Model code (`models/`: backbones, `dense_heads/clrernet_head.py` with the cold-diffusion head, `detectors/`), datasets and metrics, training hooks (`core/hook/`), NMS extension. |
| `tools/` | `train.py`, `test.py`, `speed_test.py`, `calculate_frame_diff.py`, and `launch.sh` (detached runs, one folder per run). |
| `tests/` | Unit tests: `python -m pytest tests`. `tests/test_models/test_forward.py` needs a GPU (the NMS op is CUDA-only). |
| `pretrain/` | Released weights and their config dumps (`*.pth.config.txt`). Not in git. |
| `dataset/` | CULane and TuSimple. Not in git. |
| `work_dirs/` | One folder per train/test/speed run, plus `queues/` (the scripts that ran the experiment batches). Not in git. |
| `EXPERIMENTS.md` | Which folder every number below comes from, and the raw results of every run. |
| `paper/` | The ICCV paper and supplementary PDFs. Not in git. |
| `requirement.txt` | A `conda list` dump from the original authors' environment, for reference only. Use `CDiffLane.yml`. |

## Setup
```sh
conda env create -f CDiffLane.yml          # ships CUDA 11.8 nvcc + gcc 11 for building extensions
conda activate CDiffLane

cd libs/models/layers/nms                  # build the NMS extension
rm -rf build dist src/nms.egg-info
TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9" python setup.py install
cd -
```

## Data
Put [CULane](https://xingangpan.github.io/projects/CULane.html) in `dataset/culane/`
(`driver_*` folders, `laneseg_label_w16/`, `list/`), then compute frame differences used to skip
near-duplicate training frames:
```sh
python tools/calculate_frame_diff.py dataset/culane     # -> dataset/culane/list/train_diffs.npz
```
[TuSimple](https://github.com/TuSimple/tusimple-benchmark/issues/3) goes in `dataset/tusimple/`:
`train_set/` (`clips/`, `label_data_*.json`, `seg_label/`), `test_set/clips/`, `test_label.json`.

## Weights
Download the released weights from
[Google Drive](https://drive.google.com/drive/folders/155T4sdOf3PbzrS9q2F7ru7eC75l8uDPu?usp=drive_link)
into `pretrain/` (`cd_lane.pth` is the CULane model).

## Train / Test
`tools/launch.sh` runs detached (survives closing the terminal) and gives each run its own folder
`work_dirs/<train|test>_<config>[_<ckpt>][_<TAG>]_<time>/` with `run.log`, `info.txt` (GPU, git commit,
command), `git.diff`, `status`, plus checkpoints or eval results. `GPU` is the `nvidia-smi` index.
`launch.sh` runs `/home/Henry/miniconda3/envs/CDiffLane/bin/python` by default; on another machine set
`PY=$(which python)`.
```sh
GPU=0 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34.py --seed 0
GPU=0 TAG=thr0.44 tools/launch.sh test configs/CDiffLane/culane/CDiffLane_culane_dla34.py pretrain/cd_lane.pth

GPU=0 tools/launch.sh train configs/CDiffLane/tusimple/CDiffLane_tusimple_r34.py --seed 0
GPU=0 tools/launch.sh test  configs/CDiffLane/tusimple/CDiffLane_tusimple_r34.py <work_dir>/epoch_70.pth
```
Other runs in the result tables: other seeds use `--seed 1` (TuSimple also `--seed 2`), and the
"from `epoch_3_2.pth`" row is
```sh
GPU=0 TAG=init_epoch3_2 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34.py --seed 0 --init-from pretrain/epoch_3_2.pth --init-exclude backbone.theta1
```

- Training: 1 GPU, 15 epochs, batch 16, AdamW lr 6e-4 cosine to 0 (settings stored in `cd_lane.pth`),
  Alg. 1 of the paper, `learned_alpha` frozen for the first 3 epochs. Saves `epoch_15.pth`.
- Test: `conf_threshold` defaults to **0.44**, which matches the paper. Reports F1 at IoU 0.5 / 0.75 and
  mF1 (mean F1 over IoU 0.50:0.05:0.95). 0.41 (the value in `base_CDiffLane.py`) gives F1@50 / F1@75 / Cross 81.28 / 64.85 / 1015 on `cd_lane.pth`
  vs 81.26 / 65.30 / 893 at 0.44. Change with `--cfg-options model.test_cfg.conf_threshold=0.41`.
- TuSimple (no released weights): ResNet-34, 70 epochs, batch 24, AdamW 5e-4 cosine (paper supp. A),
  trained on train+val, evaluated every 10 epochs on the test set with the official Accuracy / FP / FN.
  F1 = 2(1-FP)(1-FN)/((1-FP)+(1-FN)). Test threshold 0.40 and NMS follow CLRNet (not given in the paper).

## Test-time ablations
These `test_cfg` options change inference only (same checkpoint, no retraining):
- `num_steps_test=K` (1..10, default 10): visit K of the 10 steps, evenly spaced from the most
  degraded one: K=1 → [9], K=2 → [9, 0], K=5 → [9, 7, 5, 2, 0]. Lanes jump over skipped steps
  (D(Â⁰, t) has a closed form) and only the visited steps run the backbone, so FPS rises with fewer steps.
- `image_degradation=False` (default True): every step gets the sharp image (step-0 zoom), removing the
  resolution schedule at test time. Unlike the paper's "Cold + None" row (Table 3), the model is not retrained.
  The backbone then runs once and its features are reused for every step.
- `test_steps=[9, 4]` (overrides `num_steps_test`): an explicit list of steps; it must start at 9 and strictly
  decrease. Pass it as `--cfg-options "model.test_cfg.test_steps=[9,4]"`.
- `sampling='eq4'` (default `'direct'`): the anchor update between steps. `'direct'` (this repo's rule):
  A ← D(Â⁰, t_next); `'eq4'` (paper Eq. 4): A ← A − D(Â⁰, t) + D(Â⁰, t_next).

Training ablation: `configs/CDiffLane/culane/CDiffLane_culane_dla34_noimgdeg.py` sets the backbone's
`max_extra_scale=0`, so every step sees the sharp image in training and testing (paper Table 3, "Cold + None").

`launch.sh` detaches, so the three `K` runs below share the GPU at the same time:
```sh
CFG=configs/CDiffLane/culane/CDiffLane_culane_dla34.py
for K in 1 2 5; do
  GPU=0 TAG=K$K tools/launch.sh test $CFG pretrain/cd_lane.pth --cfg-options model.test_cfg.num_steps_test=$K
done
GPU=0 TAG=nodegrade tools/launch.sh test $CFG pretrain/cd_lane.pth --cfg-options model.test_cfg.image_degradation=False
```
FPS (run on an idle GPU; `--filename` is any CULane test image):
```sh
python tools/speed_test.py $CFG pretrain/cd_lane.pth --filename <image.jpg> --cfg-options model.test_cfg.num_steps_test=1
```
`run.log` prints the steps used, e.g. `test steps [9, 0], image degradation on`.

Results with the released `cd_lane.pth` on CULane test (threshold 0.44). FPS: `tools/speed_test.py`,
one image (`dataset/culane/driver_100_30frame/05251517_0433.MP4/00000.jpg`), batch 1, TITAN RTX, post-processing included, on a shared server (compare rows, not papers).

| Steps visited | Image degradation | mF1 | F1@50 | F1@75 | Cross↓ | FPS |
|---|---|---|---|---|---|---|
| K=10 [9 … 0] (default) | on | 58.07 | 81.26 | 65.30 | 893 | 5.4 |
| K=5 [9, 7, 5, 2, 0] | on | 58.08 | 81.27 | 65.31 | 890 | 10.5 |
| K=2 [9, 0] | on | 58.09 | 81.25 | 65.33 | 881 | 27.3 |
| K=2 [9, 0] | off | 58.09 | 81.24 | 65.34 | 892 | 31.9 |
| `test_steps` [9, 4] | on | 57.81 | 81.20 | 64.99 | 962 | – |
| K=1 [9] | on | 57.08 | 80.71 | 64.06 | 995 | 56.1 |
| K=1 [9] | off | 57.69 | 81.32 | 64.64 | 1001 | 55.1 |
| K=10 [9 … 0] | off | 58.07 | 81.26 | 65.31 | 896 | 6.9 |

Two steps match ten at about 5× the speed; one step (anchors only) loses 1.0 mF1. Turning the image
degradation off at test time changes nothing with 10 steps; most of the time per step is the head (~14 ms vs
~5 ms backbone). With one step it recovers ~0.6 of that 1.0 mF1 (the single step otherwise sees the 1.8×
degraded image); the remaining ~0.4 is what the refinement steps add, mostly localization (F1@75) and fewer
false positives (Cross). For reference, GSENet DLA-34 (paper Table 1): mF1 56.45, F1@50 81.13, F1@75 64.08.
Two steps without image degradation keep the accuracy and reach 31.9 FPS. The last step has to be step 0:
stopping at step 4 ([9, 4]) loses 0.28 mF1 and adds ~80 Cross false positives.

Anchor update rule (`sampling`), image degradation on:

| Steps visited | `direct` (default) mF1 / F1@50 / F1@75 / Cross | `eq4` (paper Eq. 4) mF1 / F1@50 / F1@75 / Cross |
|---|---|---|
| K=10 | 58.07 / 81.26 / 65.30 / 893 | 58.09 / 81.27 / 65.32 / 890 |
| K=2 | 58.09 / 81.25 / 65.33 / 881 | 58.09 / 81.25 / 65.33 / 881 |

The two rules are equivalent in practice. With K=2 they are identical by construction: the first step's input is
the anchors themselves (D(Â⁰, 9) = A), so `eq4` reduces to `direct`; they can differ only from the second step on.

The same step checks on our retrained checkpoints (seed 0; mF1 / F1@50 / F1@75 / Cross):

| Steps visited | Image degradation | Retrained (with degradation) | Retrained without degradation |
|---|---|---|---|
| K=10 (default) | on | 57.89 / 81.00 / 64.99 / 865 | 58.06 / 80.90 / 65.11 / 918 |
| K=2 | on | 57.95 / 81.03 / 65.08 / 845 | 58.09 / 80.92 / 65.12 / 904 |
| K=2 | off | 57.93 / 81.05 / 65.05 / 848 | – |
| K=1 | on | 57.02 / 80.48 / 64.10 / 847 | 57.67 / 81.24 / 64.72 / 993 |
| K=1 | off | 57.55 / 81.03 / 64.70 / 862 | – |

For the model trained without degradation, "on" and "off" are the same (its schedule is all 1.0).

TuSimple, seed 0, epoch 70 (F1 / Acc / FP / FN):

| Steps visited | Image degradation on | Image degradation off |
|---|---|---|
| K=10 (default) | 97.47 / 96.61 / 1.87 / 3.19 | 97.47 / 96.59 / 1.86 / 3.19 |
| K=2 | 97.48 / 96.66 / 1.85 / 3.18 | 97.49 / 96.66 / 1.84 / 3.17 |
| K=1 | 97.37 / 96.68 / 1.92 / 3.33 | 97.32 / 96.72 / 2.04 / 3.30 |

The `cd_lane.pth` findings hold on every checkpoint and on TuSimple: two steps match ten, and test-time
image degradation does not matter. The refinement steps add a consistent 0.34–0.39 mF1 on CULane
(K=1 without degradation vs K=10), about 0.1 F1 on TuSimple. The model trained without degradation loses
the least at K=1, because its single step never sees a degraded image.

Per category (`cd_lane.pth`), the K=1 drop is mostly shadow (−1.2 F1@50), night (−0.6) and crowd (−0.6);
turning degradation off at K=1 recovers these.

Learned step weights: softmax(`learned_alpha`) of `cd_lane.pth` falls steadily from 0.14 (first entry) to
0.055 (last). In all five of our CULane retrains it stays near uniform (0.08–0.12), with only the first entry
higher (0.13–0.145). On TuSimple it is near uniform (~0.11). The released schedule is not reproduced by
retraining, yet accuracy is within ~0.2 mF1.

All run folders, raw results of every run and their git commits: [EXPERIMENTS.md](EXPERIMENTS.md).

## Results (CULane test, threshold 0.44)
| | mF1 | F1@50 | F1@75 | Normal | Crowd | Dazzle | Shadow | No line | Arrow | Curve | Cross↓ | Night |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper | 58.06 | 81.26 | 65.31 | 93.93 | 80.26 | 72.64 | 84.04 | 55.20 | 90.85 | 74.86 | 893 | 76.60 |
| Released `cd_lane.pth` | 58.07 | 81.26 | 65.30 | 93.93 | 80.26 | 72.64 | 84.03 | 55.19 | 90.81 | 74.86 | 893 | 76.59 |
| Retrained (this repo, seed 0, epoch 15) | 57.89 | 81.00 | 64.99 | 93.93 | 79.84 | 73.85 | 83.31 | 53.97 | 90.24 | 74.20 | 865 | 76.46 |
| Retrained from `epoch_3_2.pth` (seed 0, epoch 15) | 57.97 | 80.89 | 65.12 | 93.96 | 79.70 | 73.36 | 82.98 | 54.01 | 90.17 | 74.91 | 910 | 76.09 |
| Retrained (this repo, seed 1, epoch 15) | 57.82 | 81.28 | 64.85 | 93.99 | 80.52 | 75.21 | 83.91 | 55.04 | 90.18 | 75.79 | 966 | 76.50 |
| Retrained without image degradation (seed 0, epoch 15) | 58.06 | 80.90 | 65.11 | 93.90 | 79.60 | 74.58 | 83.10 | 54.44 | 90.06 | 75.73 | 918 | 76.14 |
| Retrained without image degradation (seed 1, epoch 15) | 57.73 | 81.02 | 64.76 | 93.94 | 80.09 | 74.48 | 83.59 | 54.71 | 90.64 | 74.82 | 1051 | 76.27 |

The last row initializes from the released `pretrain/epoch_3_2.pth` (a stage-1 checkpoint; the
`epoch_3.pth` the original training code loads was never released) with `theta1` kept at the
1.0→1.8 schedule (`--init-exclude backbone.theta1`); it does not close the gap.

"Without image degradation" is paper Table 3 "Cold + None" (`CDiffLane_culane_dla34_noimgdeg.py`).
Mean of seeds 0 and 1:

| | mF1 | F1@50 | F1@75 | Cross↓ |
|---|---|---|---|---|
| With image degradation | 57.86 | 81.14 | 64.92 | 916 |
| Without image degradation | 57.90 | 80.96 | 64.94 | 985 |
| Difference (without − with) | +0.04 | −0.18 | +0.02 | +69 |

Seed-to-seed spread within one setting is up to 0.33 mF1 and 0.28 F1@50, so the two settings are
indistinguishable. The paper reports F1@50 / F1@75 80.88 / 64.56 without vs 81.26 / 65.31 with resolution
degradation; we do not reproduce that gain (at most a small F1@50 effect, and none on F1@75 or mF1).

Our CULane copy had one 682×345 test image (`driver_100_30frame/05250358_0283.MP4/00210.jpg`) that
crashes testing; it was resized to 1640×590.

## Results (TuSimple test, ResNet-34, threshold 0.40)
| | F1 | Acc | FP↓ | FN↓ |
|---|---|---|---|---|
| Paper (Table 2) | 97.71 | 96.67 | 1.62 | 3.01 |
| Retrained, seed 0, last (epoch 70) | 97.47 | 96.61 | 1.87 | 3.19 |
| Retrained, seed 1, last (epoch 70) | 97.62 | 96.55 | 1.60 | 3.15 |
| Retrained, seed 2, last (epoch 70) | 97.59 | 96.74 | 2.04 | 2.77 |
| **Retrained, mean of 3 seeds, last** | **97.56** | 96.63 | 1.84 | 3.04 |
| Retrained, seed 0, best (epoch 50) | 97.59 | 96.53 | 1.66 | 3.15 |
| Retrained, seed 1, best (epoch 70) | 97.62 | 96.55 | 1.60 | 3.15 |
| Retrained, seed 2, best (epoch 60) | 97.60 | 96.76 | 2.14 | 2.65 |
| **Retrained, mean of 3 seeds, best** | **97.60** | 96.61 | 1.80 | 2.98 |

No TuSimple weights were released. As in CLRNet, the test set is the evaluation split during training
(every 10 epochs), so "best" is selected on test, which is also how the released CULane run was
monitored (its config validates on `test.txt`). "Last" involves no selection.

Test threshold barely matters (seed 0, epoch 70): F1 97.46 / **97.47** / 97.43 / 97.40 / 97.34 at
0.36 / **0.40** / 0.44 / 0.48 / 0.52; higher thresholds trade FN for FP.
