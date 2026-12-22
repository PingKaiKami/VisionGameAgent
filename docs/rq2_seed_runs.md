# RQ2 重複種子：訓練規格與在第二台機器上執行

> 2026-12-15。目的：RQ2 小規模消融（[results_rq2_token_selection.md](results_rq2_token_selection.md)）只跑過一次，ui 與 rand 差 0.1 點無法判斷。每組重複訓練，報平均與標準差，並用 `torch.cuda.max_memory_allocated()` 重新量訓練顯存。

## 1. 種子分配
| 執行 | GPU | 狀態 |
|---|---|---|
| 未設種子（原始那次） | RTX 5070 Ti 16GB | 完成（2026-12-08） |
| 種子 1、2 | RTX 5070 Ti 16GB | 完成（2026-12-19；rand_s2 的評估 2026-12-22 補完） |
| **種子 3** | **RTX 4070 SUPER 12GB** | 完成（本文件第 3 節） |
| 種子 4 | RTX 5070 Ti 16GB | 完成（2026-12-22；加了 `patch_showui_labelled_loss`，時間與顯存不可與其他種子比） |

結果彙整見 [SESSION_MEMORY.md](SESSION_MEMORY.md)。

準確率可以跨機器合併。**訓練時間與顯存只能在同一張卡內比較**（ui 相對 off 的加速倍數，各機器各自算）。

## 2. 固定規格（所有種子、所有組別都一樣，不要改）
起點 `Qwen/Qwen2-VL-2B-Instruct`，模型程式用 ShowUI（`--model_id showlab/ShowUI-2B`），官方 `train.py`（commit `21ed7cb`）經 `src/showui_game/train_launcher.py` 執行。

| 項目 | 值 |
|---|---|
| 資料 | ShowUI-desktop（`hf_train`），`--random_sample`、`--num_turn=100`、裁切 0.5–1.5 |
| 規模 | `EPOCHS=1`、`STEPS=300`、`ACCUM=4`（每組 1,200 筆樣本），batch 1 |
| LoRA | r=8、alpha=16、lr 1e-4、warmup 5 |
| 精度／平行 | bf16、DeepSpeed ZeRO-2、gradient checkpointing、SDPA（啟動器開啟 efficient SDPA） |
| 視覺 token | 256–1344 |
| off | `--lm_skip_layer='[1,28,0]' --lm_skip_ratio=0` |
| ui | `--lm_skip_layer='[1,28,1]' --lm_skip_ratio=0.5 --uimask_ratio=0.5` |
| rand | 同 ui，加啟動器 `--random_select`（同數量隨機；官方 `--uigraph_rand` 無作用，見 HANDOFF §4） |
| 種子 | 啟動器 `--seed N`（`transformers.set_seed`：python、numpy、torch）；`train.py` 本身不設種子 |
| 評估 | ScreenSpot 全部 1,272 筆，`scripts/eval_screenspot.py` |

完整參數清單見 `scripts/train_rq2.sh`；每次執行實際用的參數也寫在 `results/rq2_stats_<arm>_s<N>.json` 的 `train_args`。

## 3. 在 RTX 4070 SUPER 上跑種子 3
需要 Windows 11 + WSL2（Ubuntu），NVIDIA 驅動要支援 CUDA 12.8。以下假設專案放在 `D:\VisionGameAgent`（WSL 內 `/mnt/d/VisionGameAgent`）；路徑不同就一併替換。

### 3.1 取得程式與建環境（一次）
在 WSL 裡：
```bash
cd /mnt/d && git clone https://github.com/PingKaiKami/VisionGameAgent.git && cd VisionGameAgent
git clone https://github.com/showlab/ShowUI.git third_party/ShowUI
git -C third_party/ShowUI checkout 21ed7cb24be0cc877bb8352ee34d58a9aea2c876
bash scripts/wsl_setup.sh          # venv 在 ~/showui-train/.venv；torch 2.7.1+cu128，Ada（40 系列）也適用
```
`wsl_setup.sh` 需要 gcc：WSL 是 root 時會自動 `apt-get install build-essential`，否則先自行安裝。

### 3.2 下載權重與資料（一次，約 5GB）
```bash
HF=~/showui-train/.venv/bin/huggingface-cli
$HF download Qwen/Qwen2-VL-2B-Instruct --local-dir models/Qwen2-VL-2B-Instruct
$HF download showlab/ShowUI-desktop --repo-type dataset --local-dir data/ShowUI-desktop
$HF download KevinQHLin/ScreenSpot --repo-type dataset --local-dir data/ScreenSpot
```
`data/ShowUI-desktop` 要有 `images/` 與 `metadata/hf_train.json`；`data/ScreenSpot` 要有 `images/` 與 `metadata/`。

### 3.3 冒煙測試（約 3 分鐘）
```bash
SEED=99 EPOCHS=1 STEPS=3 ACCUM=1 RUN_DIR=$HOME/showui-train/smoke bash scripts/train_rq2.sh ui
cat results/rq2_stats_ui_s99.json && rm results/rq2_stats_ui_s99.json
```
`status` 要是 `ok`。

### 3.4 正式執行
```bash
SEEDS=3 nohup bash scripts/run_rq2_seeds.sh > results/run_rq2_seeds_s3.log 2>&1 &
tail -f results/run_rq2_seeds_s3.log
```
依序：訓練 off → ui → rand，合併 LoRA，ScreenSpot 評估。5070 Ti 上三組訓練約 2.5 小時；4070 SUPER 預估約慢 1.5 倍（未實測），訓練約 3.5–4 小時，加合併與評估約 5 小時。

**斷電**：`train.py` 只在 300 步結束時存檔，中途斷電那一組要重跑：`SEEDS=3 ARMS="ui rand" bash scripts/run_rq2_seeds.sh`（列出還沒完成的組別）。要在斷電前完成，最晚約斷電前 5 小時開始。

**12GB 顯存**：原始 4070 12GB 跑同設定峰值約 11.9GB，可行。若 OOM，不要改規格，先關掉其他使用 GPU 的程式再重跑。

## 4. 產出與上傳
| 檔案 | 內容 | 上傳方式 |
|---|---|---|
| `results/train_rq2_<arm>_s3.log` | 訓練 log | git commit |
| `results/rq2_stats_<arm>_s3.json` | 峰值 allocated／reserved、牆鐘時間、參數 | git commit |
| `results/rq2_<arm>_s3.jsonl`、`.summary.json` | ScreenSpot 逐筆預測與分數 | git commit |
| `results/eval_rq2_<arm>_s3.log` | 評估 log | git commit |
| LoRA adapter | 只含 LoRA 權重 | GitHub Release 附檔 |
| `checkpoints/rq2_<arm>_s3/` | 合併後完整模型（約 4.2GB／組） | 不上傳（可由 adapter 重建） |

匯出 adapter：
```bash
for ARM in off ui rand; do
  RUN=$(ls -d ~/showui-train/runs/rq2_${ARM}_s3/*/ | sort | tail -1)
  bash scripts/wsl_py.sh scripts/export_lora_adapter.py "$RUN" "exports/rq2_${ARM}_s3.safetensors"
done
```
推送（WSL 內先 `gh auth login` 並 `gh auth setup-git`）：
```bash
git add results/*_s3* && git commit -m "RQ2 seed 3 (RTX 4070 SUPER): training, VRAM stats, ScreenSpot eval" && git pull --rebase && git push
gh release create rq2-seed3 exports/rq2_*_s3.safetensors --title "RQ2 seed 3 LoRA adapters (RTX 4070 SUPER)" --notes "See docs/rq2_seed_runs.md"
```
另一台也會推送種子 1、2 的結果，所以推送前先 `git pull --rebase`。
