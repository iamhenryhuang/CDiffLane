# 環境、資料與指令

## 環境
```sh
conda env create -f CDiffLane.yml
conda activate CDiffLane
cd libs/models/layers/nms
rm -rf build dist src/nms.egg-info
TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9" python setup.py install
cd -
```
- `CDiffLane.yml` 內含 CUDA 11.8 的 nvcc 和 gcc 11（用來編譯 NMS）。軟體版本：mmdet 2.28、mmcv-full 1.7.2、torch 2.0 + cu118。
- NMS 只有 CUDA 版，**測試和訓練都需要 GPU**。
- `requirement.txt` 是原作者環境的 `conda list` 備份，僅供參考，沒有使用。

## 資料
- [CULane](https://xingangpan.github.io/projects/CULane.html) 放在 `dataset/culane/`（`driver_*`、`laneseg_label_w16/`、`list/`）。先算訓練用的相鄰幀差（用來略過幾乎相同的訓練幀）：

```sh
python tools/calculate_frame_diff.py dataset/culane
```
- [TuSimple](https://github.com/TuSimple/tusimple-benchmark/issues/3) 放在 `dataset/tusimple/`：`train_set/`（`clips/`、`label_data_*.json`、`seg_label/`）、`test_set/clips/`、`test_label.json`。
- 我們的 CULane 有一張 682×345 的測試圖（`driver_100_30frame/05250358_0283.MP4/00210.jpg`）會讓測試當掉，已 resize 成 1640×590。

## 權重
從[原作者的 Google Drive](https://drive.google.com/drive/folders/155T4sdOf3PbzrS9q2F7ru7eC75l8uDPu?usp=drive_link) 下載到 `pretrain/`：

| 檔案 | 用途 |
|---|---|
| `cd_lane.pth` | 官方 CULane 完整權重 |
| `epoch_3_2.pth` | 第一階段權重（原訓練程式要載入的 `epoch_3.pth` 沒有釋出） |

TuSimple 沒有釋出權重，要自己訓練。

## 訓練與測試
`tools/launch.sh` 在背景執行（關掉終端機也不會停），每次執行有自己的資料夾 `work_dirs/<train|test>_<config>[_<ckpt>][_<TAG>]_<時間>/`，裡面有 `run.log`、`info.txt`（GPU、git commit、指令）、`git.diff`（當時未 commit 的改動）、`status`，以及權重或評測結果。`GPU` 是 `nvidia-smi` 的編號。`launch.sh` 預設用 `/home/Henry/miniconda3/envs/CDiffLane/bin/python`，換機器時加 `PY=$(which python)`。

```sh
GPU=0 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34.py --seed 0
GPU=0 TAG=thr0.44 tools/launch.sh test configs/CDiffLane/culane/CDiffLane_culane_dla34.py pretrain/cd_lane.pth
GPU=0 tools/launch.sh train configs/CDiffLane/tusimple/CDiffLane_tusimple_r34.py --seed 0
GPU=0 tools/launch.sh test configs/CDiffLane/tusimple/CDiffLane_tusimple_r34.py <work_dir>/epoch_70.pth
```

| 設定 | CULane | TuSimple |
|---|---|---|
| 骨幹 | DLA-34 | ResNet-34 |
| 訓練 | 15 epoch、batch 16、AdamW lr 6e-4、cosine | 70 epoch、batch 24、AdamW lr 5e-4、cosine |
| 備註 | `learned_alpha` 前 3 個 epoch 凍結；存 `epoch_15.pth` | 訓練用 train+val，每 10 個 epoch 在 test 上評測 |
| 測試門檻 | 0.44（與論文一致） | 0.40（與 CLRNet 相同，論文沒寫） |

指標：CULane 報 F1@IoU0.5、F1@0.75，以及 mF1（IoU 0.50:0.05:0.95 的平均 F1）。TuSimple 用官方 Accuracy / FP / FN，F1 = 2(1-FP)(1-FN)/((1-FP)+(1-FN))。改門檻：`--cfg-options model.test_cfg.conf_threshold=0.41`。

結果表裡其他的訓練：
```sh
GPU=0 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34.py --seed 1
GPU=0 TAG=init_epoch3_2 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34.py --seed 0 --init-from pretrain/epoch_3_2.pth --init-exclude backbone.theta1
GPU=0 tools/launch.sh train configs/CDiffLane/culane/CDiffLane_culane_dla34_noimgdeg.py --seed 0
```
TuSimple 的另外兩個 seed 用 `--seed 1`、`--seed 2`。

## 測試時的選項
只改推論，不用重新訓練，用 `--cfg-options` 傳入：

| 選項 | 說明 |
|---|---|
| `model.test_cfg.num_steps_test=K` | 10 個步驟中只走 K 步（預設 10），從最模糊的那步開始平均取：K=1 → [9]，K=2 → [9, 0]，K=5 → [9, 7, 5, 2, 0]。被跳過的步驟直接用封閉式算出車道線（不跑骨幹），所以 K 越小越快。 |
| `model.test_cfg.image_degradation=False` | 每一步都吃清晰的圖（第 0 步的縮放），骨幹只跑一次。和論文 Table 3 的 "Cold + None" 不同：模型沒有重新訓練。 |
| `model.test_cfg.test_steps=[9,4]` | 明確指定步驟，必須從 9 開始且嚴格遞減；會蓋過 `num_steps_test`。 |
| `model.test_cfg.sampling='eq4'` | 步驟之間的 anchor 更新規則。預設 `'direct'`：A ← D(Â⁰, t_next)；`'eq4'`（論文 Eq. 4）：A ← A − D(Â⁰, t) + D(Â⁰, t_next)。 |

訓練時關掉影像退化：`CDiffLane_culane_dla34_noimgdeg.py`，把骨幹的 `max_extra_scale` 設成 0（論文 Table 3 的 "Cold + None"）。

```sh
CFG=configs/CDiffLane/culane/CDiffLane_culane_dla34.py
GPU=0 TAG=K2 tools/launch.sh test $CFG pretrain/cd_lane.pth --cfg-options model.test_cfg.num_steps_test=2
GPU=0 TAG=nodegrade tools/launch.sh test $CFG pretrain/cd_lane.pth --cfg-options model.test_cfg.image_degradation=False
python tools/speed_test.py $CFG pretrain/cd_lane.pth --filename dataset/culane/driver_100_30frame/05251517_0433.MP4/00000.jpg --cfg-options model.test_cfg.num_steps_test=1
```
`run.log` 會印出實際走的步驟，例如 `test steps [9, 0], image degradation on`。FPS 要在閒置的 GPU 上量。

## 單元測試
```sh
python -m pytest tests
```
`tests/test_models/test_forward.py` 需要 GPU。
