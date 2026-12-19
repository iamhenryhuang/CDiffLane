# Experiment records

Where every number in RESULTS.md comes from, plus the raw results of every run, extracted from each `run.log`.
Folders are under `work_dirs/` (not in git: logs, configs and weights exist only on the training server).
`+ diff` in the commit column: the run had uncommitted changes, saved in that folder's `git.diff`.

## RESULTS.md row → folder

Each folder has `run.log` (full output, results at the end), `info.txt` (command), `git.diff`, `status`.
Queue scripts and their logs are in `queues/` (`queues/queue_ablation.log` lists every run with its time and exit code).

### CULane results table
| RESULTS.md row | Test folder | Weights |
|---|---|---|
| Released `cd_lane.pth` | test_CDiffLane_culane_dla34_cd_lane_thr0.44_mF1_20261205_221127 | pretrain/cd_lane.pth |
| Retrained seed 0 | test_CDiffLane_culane_dla34_epoch_15_thr0.44_mF1_20261206_003429 | train_CDiffLane_culane_dla34_20261201_232523 |
| Retrained seed 1 | test_CDiffLane_culane_dla34_epoch_15_thr0.44_seed1_20261211_041759 | train_CDiffLane_culane_dla34_seed1_20261210_134115 |
| From `epoch_3_2.pth` | test_CDiffLane_culane_dla34_epoch_15_thr0.44_init_epoch3_2_20261208_011309 | train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 |
| Without image degradation seed 0 | test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_20261210_040116 | train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 |
| Without image degradation seed 1 | test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_seed1_20261211_205141 | train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 |

Older tests without mF1 (superseded by the rows above): `..._cd_lane_thr0.41_20261201_182018` (threshold 0.41),
`..._cd_lane_thr0.44_20261201_204128`, `..._epoch_15_thr0.44_from_train20261201_20261202_153118`.

### Test-time ablations, `cd_lane.pth` (folders test_CDiffLane_culane_dla34_cd_lane_thr0.44_<tag>_*)
| Setting | Tag | FPS folder (speed_CDiffLane_culane_dla34_cd_lane_<tag>_*) |
|---|---|---|
| K=10 | mF1 (row above) | K10_20261208_230348 |
| K=5 | K5 | K5_20261208_231026 |
| K=2 | K2 | K2_20261208_231406 |
| K=2, no degradation | K2_nodegrade | K2_nodegrade_20261209_102340 |
| steps [9, 4] | steps9-4 | – |
| K=1 | K1 | K1_20261208_231539 |
| K=1, no degradation | K1_nodegrade | K1_nodegrade_20261209_093836 |
| K=10, no degradation | nodegrade | nodegrade_20261208_231633 |
| K=10 / K=2 `eq4` | K10_eq4 / K2_eq4 | – |

### Test-time checks on retrained CULane checkpoints
- Retrained seed 0: test_CDiffLane_culane_dla34_epoch_15_thr0.44_retrain_seed0_{K1,K1_nodegrade,K2,K2_nodegrade}_*
- Without degradation seed 0: test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_{K1,K2}_*

### TuSimple
- 3-seed results (every 10 epochs, test set): `run.log` of train_CDiffLane_tusimple_r34_20261203_000408 (seed 0),
  train_CDiffLane_tusimple_r34_seed1_20261205_115749, train_CDiffLane_tusimple_r34_seed2_20261205_170624.
- Test-time checks (seed 0, epoch 70): test_CDiffLane_tusimple_r34_epoch_70_seed0_{K1,K2,K1_nodegrade,K2_nodegrade,K10_nodegrade}_*
- Threshold sweep 0.36–0.52 (seed 0, epoch 70, not in RESULTS.md): test_CDiffLane_tusimple_r34_epoch_70_seed0_thr*_*

### Removed on 2026-12-14
- speed_*_20261208_2126xx (5 folders): failed with ImportError before speed_test.py was fixed; no numbers.
- train_CDiffLane_culane_dla34_init_epoch3_2_20261206_025401: killed by the 12-06 server crash in epoch 15,
  no checkpoint; rerun as train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132.

## All CULane test runs
| Folder | mF1 | F1@50 | F1@75 | Cross FP | commit |
|---|---|---|---|---|---|
| test_CDiffLane_culane_dla34_cd_lane_thr0.41_20261201_182018 | – | 81.28 | 64.85 | 1015 | 8ddcb5f + uncommitted (later 6a32eca), no git.diff |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_20261201_204128 | – | 81.26 | 65.30 | 893 | 8ddcb5f + uncommitted (later 6a32eca), no git.diff |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K10_eq4_20261209_112937 | 58.09 | 81.27 | 65.32 | 890 | bee224e |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K1_20261208_172829 | 57.08 | 80.71 | 64.06 | 995 | 2e946ba + diff |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K1_nodegrade_20261208_233923 | 57.69 | 81.32 | 64.64 | 1001 | a6a3a63 |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K2_20261208_175730 | 58.09 | 81.25 | 65.33 | 881 | 5e265be |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K2_eq4_20261209_105806 | 58.09 | 81.25 | 65.33 | 881 | bee224e |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K2_nodegrade_20261209_095239 | 58.09 | 81.24 | 65.34 | 892 | a6a3a63 + diff |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_K5_20261208_183202 | 58.08 | 81.27 | 65.31 | 890 | 5e265be |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_mF1_20261205_221127 | 58.07 | 81.26 | 65.30 | 893 | d12eb59 + diff |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_nodegrade_20261208_194203 | 58.07 | 81.26 | 65.31 | 896 | 5e265be |
| test_CDiffLane_culane_dla34_cd_lane_thr0.44_steps9-4_20261209_102504 | 57.81 | 81.20 | 64.99 | 962 | bee224e |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_from_train20261201_20261202_153118 | – | 81.00 | 64.99 | 865 | 3a1e34a |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_init_epoch3_2_20261208_011309 | 57.97 | 80.89 | 65.12 | 910 | 413a910 |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_mF1_20261206_003429 | 57.89 | 81.00 | 64.99 | 865 | d12eb59 + diff |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_retrain_seed0_K1_20261210_103429 | 57.02 | 80.48 | 64.10 | 847 | f1bc3a9 |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_retrain_seed0_K1_nodegrade_20261210_113332 | 57.55 | 81.03 | 64.70 | 862 | f1bc3a9 |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_retrain_seed0_K2_20261210_105930 | 57.95 | 81.03 | 65.08 | 845 | f1bc3a9 |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_retrain_seed0_K2_nodegrade_20261210_115703 | 57.93 | 81.05 | 65.05 | 848 | f1bc3a9 |
| test_CDiffLane_culane_dla34_epoch_15_thr0.44_seed1_20261211_041759 | 57.82 | 81.28 | 64.85 | 966 | f1bc3a9 |
| test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_20261210_040116 | 58.06 | 80.90 | 65.11 | 918 | 0a9ac63 |
| test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_K1_20261210_122805 | 57.67 | 81.24 | 64.72 | 993 | f1bc3a9 |
| test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_K2_20261210_124937 | 58.09 | 80.92 | 65.12 | 904 | f1bc3a9 |
| test_CDiffLane_culane_dla34_noimgdeg_epoch_15_thr0.44_seed1_20261211_205141 | 57.73 | 81.02 | 64.76 | 1051 | f1bc3a9 |

## All TuSimple test runs
| Folder | F1 | Acc | FP | FN | commit |
|---|---|---|---|---|---|
| test_CDiffLane_tusimple_r34_epoch_70_seed0_K10_nodegrade_20261210_133244 | 97.47 | 96.59 | 1.86 | 3.19 | f1bc3a9 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_K1_20261210_132309 | 97.37 | 96.68 | 1.92 | 3.33 | f1bc3a9 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_K1_nodegrade_20261210_132811 | 97.32 | 96.72 | 2.04 | 3.30 | f1bc3a9 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_K2_20261210_132510 | 97.48 | 96.66 | 1.85 | 3.18 | f1bc3a9 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_K2_nodegrade_20261210_133012 | 97.49 | 96.66 | 1.84 | 3.17 | f1bc3a9 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_thr0.36_20261205_110739 | 97.46 | 96.63 | 1.93 | 3.15 | d12eb59 |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_thr0.44_20261205_112111 | 97.43 | 96.58 | 1.87 | 3.27 | d12eb59 + diff |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_thr0.48_20261205_113417 | 97.40 | 96.53 | 1.81 | 3.37 | d12eb59 + diff |
| test_CDiffLane_tusimple_r34_epoch_70_seed0_thr0.52_20261205_114618 | 97.34 | 96.44 | 1.77 | 3.53 | d12eb59 + diff |

## TuSimple training runs, evaluated every 10 epochs on test
| Folder | Epoch | F1 | Acc | FP | FN |
|---|---|---|---|---|---|
| train_CDiffLane_tusimple_r34_20261203_000408 | 10 | 96.85 | 95.66 | 2.40 | 3.89 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 20 | 96.47 | 96.09 | 3.35 | 3.70 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 30 | 97.00 | 96.09 | 2.54 | 3.45 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 40 | 97.05 | 96.23 | 2.52 | 3.37 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 50 | 97.59 | 96.53 | 1.66 | 3.15 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 60 | 97.39 | 96.58 | 1.90 | 3.32 |
| train_CDiffLane_tusimple_r34_20261203_000408 | 70 | 97.47 | 96.61 | 1.87 | 3.19 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 10 | 96.67 | 95.14 | 2.54 | 4.09 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 20 | 96.80 | 96.06 | 2.57 | 3.81 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 30 | 97.46 | 96.36 | 2.01 | 3.05 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 40 | 97.37 | 96.14 | 1.89 | 3.36 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 50 | 97.55 | 96.39 | 1.88 | 3.01 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 60 | 97.58 | 96.48 | 1.67 | 3.15 |
| train_CDiffLane_tusimple_r34_seed1_20261205_115749 | 70 | 97.62 | 96.55 | 1.60 | 3.15 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 10 | 96.46 | 95.09 | 4.03 | 3.05 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 20 | 97.21 | 96.34 | 2.91 | 2.67 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 30 | 96.34 | 95.05 | 4.42 | 2.89 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 40 | 97.51 | 96.68 | 2.28 | 2.70 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 50 | 97.42 | 96.69 | 2.46 | 2.70 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 60 | 97.60 | 96.76 | 2.14 | 2.65 |
| train_CDiffLane_tusimple_r34_seed2_20261205_170624 | 70 | 97.59 | 96.74 | 2.04 | 2.77 |

## CULane training runs, validation on the test set during training
| Folder | Epoch | mF1 | F1@50 | F1@75 |
|---|---|---|---|---|
| train_CDiffLane_culane_dla34_20261201_232523 | 3 | – | 78.21 | 59.98 |
| train_CDiffLane_culane_dla34_20261201_232523 | 6 | – | 79.86 | 60.23 |
| train_CDiffLane_culane_dla34_20261201_232523 | 9 | – | 80.65 | 62.96 |
| train_CDiffLane_culane_dla34_20261201_232523 | 12 | – | 81.56 | 65.36 |
| train_CDiffLane_culane_dla34_20261201_232523 | 15 | – | 81.44 | 64.95 |
| train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 | 3 | 54.39 | 77.74 | 61.93 |
| train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 | 6 | 54.21 | 80.13 | 60.41 |
| train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 | 9 | 55.69 | 81.22 | 63.25 |
| train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 | 12 | 58.27 | 82.73 | 66.11 |
| train_CDiffLane_culane_dla34_init_epoch3_2_20261207_105132 | 15 | 57.75 | 82.25 | 65.38 |
| train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 | 3 | 53.12 | 78.20 | 60.42 |
| train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 | 6 | 55.36 | 81.23 | 61.26 |
| train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 | 9 | 55.66 | 80.12 | 63.60 |
| train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 | 12 | 57.82 | 81.84 | 65.35 |
| train_CDiffLane_culane_dla34_noimgdeg_seed0_20261209_133339 | 15 | 57.76 | 81.85 | 65.14 |
| train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 | 3 | 51.36 | 79.42 | 57.84 |
| train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 | 6 | 55.70 | 81.30 | 63.26 |
| train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 | 9 | 56.17 | 81.43 | 62.99 |
| train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 | 12 | 57.17 | 81.53 | 65.02 |
| train_CDiffLane_culane_dla34_noimgdeg_seed1_20261211_062402 | 15 | 57.60 | 81.65 | 65.37 |
| train_CDiffLane_culane_dla34_seed1_20261210_134115 | 3 | 51.70 | 79.22 | 58.21 |
| train_CDiffLane_culane_dla34_seed1_20261210_134115 | 6 | 53.69 | 79.60 | 61.07 |
| train_CDiffLane_culane_dla34_seed1_20261210_134115 | 9 | 56.88 | 81.47 | 63.62 |
| train_CDiffLane_culane_dla34_seed1_20261210_134115 | 12 | 57.03 | 80.91 | 64.73 |
| train_CDiffLane_culane_dla34_seed1_20261210_134115 | 15 | 57.11 | 81.59 | 64.61 |

These in-training numbers are not identical to testing `epoch_15.pth` afterwards (e.g. seed 1: 57.11 / 81.59 / 64.61 here
vs 57.82 / 81.28 / 64.85 in the test table). The cause was not investigated; the result tables use the test runs.
The first run (`..._20261201_232523`) predates mF1, so it has none.

## Other checks (no run folder)
- Learned α: softmax(`learned_alpha`) read from `pretrain/cd_lane.pth` and from each retrained `epoch_15.pth` (values in RESULTS.md).
- `image_degradation=False` runs the backbone once. On CPU the reused features were `torch.equal` to the per-step
  features for (K=10, on), (K=2, on) and (K=5, off), so the shortcut does not change the result.
- Test threshold 0.41 (`..._cd_lane_thr0.41_...`: F1@50 81.28, F1@75 64.85, Cross 1015) vs 0.44 (81.26, 65.30, 893):
  0.44 matches the paper on `cd_lane.pth`, and is the default in the config.

## FPS
| Folder | FPS | commit |
|---|---|---|
| speed_CDiffLane_culane_dla34_cd_lane_K10_20261208_230348 | 5.386 | – |
| speed_CDiffLane_culane_dla34_cd_lane_K1_20261208_231539 | 56.063 | – |
| speed_CDiffLane_culane_dla34_cd_lane_K1_nodegrade_20261209_093836 | 55.099 | – |
| speed_CDiffLane_culane_dla34_cd_lane_K2_20261208_231406 | 27.321 | – |
| speed_CDiffLane_culane_dla34_cd_lane_K2_nodegrade_20261209_102340 | 31.946 | – |
| speed_CDiffLane_culane_dla34_cd_lane_K5_20261208_231026 | 10.453 | – |
| speed_CDiffLane_culane_dla34_cd_lane_nodegrade_20261208_231633 | 6.937 | – |
