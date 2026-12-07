# 環境建置紀錄

> 建置日期：2026-12-05 ・ 硬體：RTX 4070 12GB（驅動 610.88）/ 32GB RAM / Windows 11

## 目錄
```text
.venv/                 Python 3.11 虛擬環境（uv 建立）
third_party/ShowUI/    官方程式碼，固定在 commit 21ed7cb（2026-04-24）
models/ShowUI-2B/      官方權重（showlab/ShowUI-2B，pytorch_model.bin 約 4.2GB）
data/ScreenSpot/       評估資料（KevinQHLin/ScreenSpot：611 張圖、1,272 筆）
src/showui_game/       我們自己的程式（目前：patches.py）
scripts/smoke_test.py  推論冒煙測試
tests/                 單元測試
```

## 重建步驟（Windows 推論 / 評估）
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements-win.txt
git clone https://github.com/showlab/ShowUI.git third_party\ShowUI
git -C third_party\ShowUI checkout 21ed7cb24be0cc877bb8352ee34d58a9aea2c876
.venv\Scripts\hf.exe download showlab/ShowUI-2B --local-dir models\ShowUI-2B
.venv\Scripts\hf.exe download KevinQHLin/ScreenSpot --repo-type dataset --local-dir data\ScreenSpot
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\smoke_test.py
```

版本：torch 2.5.1+cu124、transformers 4.47.1（ShowUI 的 `model/showui/*.py` 是從這一版 Qwen2-VL 程式碼分支出來的，不要升級）、peft 0.14.0、bitsandbytes 0.45.0、accelerate 0.30.1、qwen-vl-utils 0.0.8。

## 已知問題與修正

### 1. 高解析度截圖讓 12GB 顯存爆掉（已修正）
- 現象：2360×1640 的 mobile 截圖（1,290 個 visual token）單張推論需 87 秒，峰值 9.58GiB，Windows 把顯存溢出到系統記憶體。
- 原因：transformers 4.47 的 `VisionSdpaAttention` 為了區分多張圖片，建立 N×N 的 block-diagonal 遮罩（N = 4 × visual token ≈ 5,000）。有明確遮罩時 PyTorch SDPA 無法使用省記憶體的 kernel，記憶體隨 N² 成長。
- 修正：`src/showui_game/patches.py` 改為每個區塊各自做一次無遮罩的 SDPA。數學上完全相同（block-diagonal attention = 各區塊獨立 attention），由 `tests/test_patches.py` 在 CPU / GPU、單一與多個區塊下驗證數值一致。
- 結果：同樣三筆樣本預測完全相同，延遲 87s → **約 1s**，峰值顯存 9.58 → **4.59GiB**。
- ShowUI 自己的 `model/showui/modeling_showui.py` 與 `model/qwen2_vl/modeling_qwen2_vl.py`（訓練用）有同樣的寫法（sdpa 與 eager 兩種都建 N×N 遮罩），由 `patch_showui_vision_attention()` 一併修正，`tests/test_patches.py` 驗證（共 12 個測試）。

### 2. 訓練需要 WSL2（已建好，見下方「WSL2 訓練環境」）
`train.py` 使用 `deepspeed.init_distributed(dist_backend="nccl")`，Windows 沒有 NCCL。

### 3. 共用 GPU
Unity、ML-Agents、遊戲、動態桌布也在使用 GPU。正式評估與訓練時請盡量關閉，否則延遲數據會受影響。

## 冒煙測試結果（2026-12-05）
| split | 指令 | 預測 | 在 GT 框內 | 延遲 |
|---|---|---|---|---|
| desktop | close | [0.98, 0.16] | ✅ | 0.94s |
| mobile | check the weather | [0.21, 0.21] | ✅ | 0.98s |
| web | create a new project | [0.95, 0.11] | ✅ | 0.96s |

## WSL2 訓練環境（2026-12-06）

```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_setup.sh
```
- venv 在 WSL 內 `~/showui-train/.venv`（Python 3.11，速度考量放 Linux 檔案系統）；程式、權重、資料留在 D:，經 `/mnt/d` 讀取。
- 版本：torch 2.5.1+cu124、transformers 4.47.1、peft 0.14.0、**deepspeed 0.15.4**（官方釘 0.13.1；本環境以 0.15.4 驗證可用，0.13.1 未再測）、jax[cpu]、ipython（`train.py` 的 import 需要）。
- 沒有 sudo → 沒有 CUDA toolkit。DeepSpeed 安裝與 import 時都會執行 `nvcc -V`，因此 `~/showui-train/cuda-stub/bin/nvcc` 是一個**只回報版本**的 stub（12.4，與 torch 相同）；任何編譯都會直接失敗。訓練改用 torch 的 AdamW（`torch_adam: true`），所以不需要編譯 FusedAdam。
- 訓練資料：`data/ShowUI-desktop`（`showlab/ShowUI-desktop`，101 張截圖、7,496 個元素，已是 ShowUI 格式）。ShowUI-web 有 44GB，暫不下載。
- 初始權重：`models/Qwen2-VL-2B-Instruct`（依作者在 issue #49 的建議，從 Qwen2-VL 而非 ShowUI-2B 開始）。

### 訓練啟動器 `src/showui_game/train_launcher.py`
官方 `train.py` 不修改，在執行期套用：
1. 視覺注意力區塊化修正（同上）。
2. `--model_id showlab/ShowUI-2B`（使用 ShowUI 的 token selection 模型程式碼）但權重導向本機 Qwen2-VL-2B-Instruct；processor 寫死的 hub id 也導向同一資料夾。
3. DeepSpeed AdamW → torch AdamW（同樣的更新公式）。
4. wandb 離線；單 GPU 時 `dist.barrier()` 改為只清快取（原本第一次呼叫會建立 NCCL communicator，在滿載的 12GB 上 OOM）。
5. `--enable_efficient_sdp`（`train_rq2.sh` 預設開）：`train.py` 為了 eager/sdpa 關掉 PyTorch 的 mem-efficient/flash SDPA kernel，改用 math kernel；開回來只換 kernel、數學相同。實測每步 30–90 秒 → 2–13 秒。
6. `--random_select`：RQ2 對照組，見 `src/showui_game/selection.py`（官方 `--uigraph_rand` 無作用）。

### 指令
```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_smoke_train.sh ui 4
```
```powershell
wsl -e bash -lc "cd /mnt/d/VisionGameAgent && EPOCHS=1 STEPS=300 ACCUM=4 bash scripts/train_rq2.sh ui"
```
```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_py.sh scripts/merge_lora.py <run_dir> checkpoints/<name>
```
```powershell
.venv\Scripts\python.exe scripts\eval_screenspot.py --model-dir checkpoints\<name> --out results\<name>.jsonl
```

### 管線驗證（小規模，2026-12-06）
| 檢查 | 結果 |
|---|---|
| off / ui / rand 三組各跑 3–4 步 | 全部完成並存檔（`results/train_smoke_*.log`） |
| LoRA 有被更新 | 197/197 個 lora_B 非零（`scripts/check_lora_ckpt.py`）；視覺編碼器未掛 LoRA（與官方設定一致） |
| 顯存 | 全卡用量峰值約 11.9GB／12.3GB（含其他程式約 2.3GB） |
| 速度（ui 組、efficient SDPA） | 每個 micro-step 約 2–13 秒，平均約 8 秒（長度隨截圖與 `num_turn` 變動） |
| 合併 LoRA | `scripts/merge_lora.py`，與 PEFT forward 數值一致（`tests/test_merge_lora.py`） |
| 合併後評估 | 4 步模型在 60 筆 ScreenSpot 上 15.0%、無解析失敗（只證明管線可用，不是實驗結果） |
