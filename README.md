# CDiffLane 重現與消融：Anchor + Cold Diffusion 車道線偵測

**課程：深度學習：基礎及應用 期末專題。**

我們重現 When Anchors Meet Cold Diffusion: A Multi-Stage Approach to Lane Detection (ICCV 2025)：先用 anchor 預測車道線，再用 cold diffusion 一步步修正，每一步把輸入圖縮得更模糊（解析度退化）。我們在 CULane 和 TuSimple 上重現論文數字，並做了一系列消融：測試時少走幾步、關掉影像退化、換 anchor 更新規則，以及重新訓練不做影像退化的版本。

> ### 這份專案在講什麼
>
> 1. **重現**：官方權重在 CULane 上和論文幾乎一樣（mF1 58.07 對 58.06）；自己重練略低一點（57.73–58.06）；TuSimple 沒有釋出權重，自己練 3 個 seed 平均 F1 97.56（論文 97.71）。
> 2. **步數**：測試時只走 2 步和走 10 步一樣準，速度快約 5 倍（5.4 → 27.3 FPS）；只走 1 步掉 1.0 mF1。
> 3. **影像退化**：論文說它有幫助，我們重練兩個 seed 看不出差別，增益沒有重現。
> 4. **結論**：多步修正有用但不需要 10 步，2 步就夠；影像退化的好處在我們的設定下測不出來。
>
> 完整表格和限制：**[docs/RESULTS.md](docs/RESULTS.md)**

## 主要結果

| 問題 | 結果 | 測了多少 |
|---|---|---|
| 官方權重能重現論文嗎？ | 能。CULane mF1 / F1@50 / F1@75 = 58.07 / 81.26 / 65.30（論文 58.06 / 81.26 / 65.31） | 1 個權重 |
| 自己重練到得了論文的數字嗎？ | 差一點。CULane mF1 57.73–58.06、F1@50 80.89–81.28；同一設定不同 seed 最多差 0.33 mF1 | 5 次重練 |
| TuSimple（沒有釋出權重） | F1 97.56（最後一個 epoch，3 個 seed 平均），論文 97.71 | 3 個 seed |
| 測試時只走 2 步呢？ | 和 10 步一樣準（mF1 58.09 對 58.07），FPS 27.3 對 5.4。在重練的權重和 TuSimple 上也成立 | 4 組權重 |
| 只走 1 步（只用 anchor）？ | mF1 掉 1.0（57.08）。關掉測試時退化補回約 0.6，剩下約 0.4 是後面幾步修正的貢獻 | 4 組權重 |
| 影像退化有幫助嗎？（論文 Table 3 "Cold + None"） | 看不出差別：mF1 57.86（有）對 57.90（沒有），F1@50 81.14 對 80.96。論文的增益沒有重現 | 各 2 個 seed |
| anchor 更新規則 `direct` 還是論文的 Eq. 4？ | 一樣（mF1 58.07 對 58.09） | 1 個權重 |
| 學到的步驟權重 α 重練後還一樣嗎？ | 不一樣。官方是遞減（0.14 → 0.055），重練接近平均，準確率只差約 0.2 mF1 | 5 次 CULane 重練 |

**結論：** 結果支持「官方權重可重現、測試時 2 步就夠」。影像退化的好處沒有被我們的實驗支持，但每個設定只有 1–2 個 seed，而 seed 之間的波動（約 0.3）和這個差距一樣大，所以只能說「沒有測到」，不能說「沒有用」。限制見 [docs/RESULTS.md](docs/RESULTS.md#限制)。

## 從哪裡開始看

| 想做什麼 | 去哪裡 |
|---|---|
| 看所有表格和結論 | [docs/RESULTS.md](docs/RESULTS.md) |
| 把環境、資料準備好，重現每個數字的指令 | [docs/REPRODUCE.md](docs/REPRODUCE.md) |
| 找某個數字出自哪個資料夾、每次執行的 commit | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |

## 快速開始

先照 [docs/REPRODUCE.md](docs/REPRODUCE.md) 準備環境、CULane 和官方權重。準備好之後，在 repo 最外層：

```sh
GPU=0 TAG=thr0.44 tools/launch.sh test configs/CDiffLane/culane/CDiffLane_culane_dla34.py pretrain/cd_lane.pth
```

結果在 `work_dirs/test_..._<時間>/run.log` 最後面。

## 資料夾

```
configs/    模型和資料集設定（culane、tusimple；*_noimgdeg.py 是不做影像退化的版本）
libs/       模型（骨幹、cold-diffusion 檢測頭 dense_heads/clrernet_head.py、偵測器）、資料集與指標、訓練 hook、NMS
tools/      train.py、test.py、speed_test.py、calculate_frame_diff.py，以及 launch.sh（背景執行，一次一個資料夾）
tests/      單元測試
docs/       RESULTS.md、REPRODUCE.md、EXPERIMENTS.md
```

`pretrain/`（權重）、`dataset/`、`work_dirs/`（每次訓練與測試的 log、設定、權重）、`paper/` 不在 git 裡，只在訓練用的 server 上。`requirement.txt` 是原作者環境的 `conda list`，僅供參考，環境用 `CDiffLane.yml`。

## 使用前請注意

- **資料集和權重不附。** CULane、TuSimple 請從各自官方網站下載；權重從原作者的 Google Drive 下載（見 [docs/REPRODUCE.md](docs/REPRODUCE.md)）。文件裡的數字是從 `work_dirs/` 的紀錄整理出來的。
- **需要 GPU。** NMS 只有 CUDA 版，測試和訓練都要 GPU。
- **我們跟論文的差別。** 論文沒有 TuSimple 的測試門檻和 NMS 設定，我們沿用 CLRNet 的（0.40）。TuSimple 的「最好」結果是在測試集上挑 epoch，「最後」才是沒有挑選的數字。

## 原論文與致謝

**這個專題不是原創的方法。** CDiffLane 是下面這篇論文的成果，這個 repo 也是從原作者公開的程式碼延伸出來的：

- 論文：Bo-Lun Huang, Zi-Xiang Ni, Feng-Kai Huang, Hong-Han Shuai, Wen-Huang Cheng，*When Anchors Meet Cold Diffusion: A Multi-Stage Approach to Lane Detection*，ICCV 2025。
- 程式碼：git 歷史最前面署名 `ntudr` 的 4 個 commit（2025-07 的 first commit 起）是原作者的。
- 我們做的：讓程式和設定與官方權重一致、CULane 的 mF1 評測、TuSimple 的設定和官方指標（Accuracy / FP / FN）、`tools/launch.sh`、測試時的步數與影像退化選項（`num_steps_test`、`image_degradation`、`test_steps`、`sampling`）、不做影像退化的 config、`--init-exclude`，以及全部實驗和文件。

```bibtex
@inproceedings{huang2025anchors,
  title={When Anchors Meet Cold Diffusion: A Multi-Stage Approach to Lane Detection},
  author={Huang, Bo-Lun and Ni, Zi-Xiang and Huang, Feng-Kai and Shuai, Hong-Han and Cheng, Wen-Huang},
  booktitle={Proc. ICCV},
  year={2025}
}
```

## 授權

repo 沒有附授權檔，使用前請參考原作者的釋出條件。論文本身不在 git 裡（`paper/`）。
