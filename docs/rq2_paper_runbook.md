# RQ2 論文設定重跑：執行說明（給 RTX 5070 Ti 那台的工作階段）

> 目的：照 ShowUI 論文的設定重跑 token selection 消融（`off` / `ui` / `rand`），只縮短訓練長度。
> 分工：RTX 4070 跑種子 1；**這台 RTX 5070 Ti 跑種子 2**。兩台的 `EPOCHS`、`STEPS` 必須完全一樣。
> 可用時間：週四 12/10、週五 12/11 的 12:00–23:00。每天停、隔天接著跑。

## 固定參數（不要改）
```text
EPOCHS=50   STEPS=250   （每個 epoch STEPS 個優化步、每步 2 個 micro-step）
```

## 第一次（週四）準備
1. 取得程式：`git pull`（repo：PingKaiKami/VisionGameAgent）。
2. WSL 環境：照 [setup.md](setup.md)；RTX 50 系列用 `scripts/wsl_setup.sh` 預設的 torch 2.7.1+cu128。
3. 權重與資料（約 140GB 下載，40MB/s 約 1 小時）：
   ```powershell
   .venv\Scripts\hf.exe download Qwen/Qwen2-VL-2B-Instruct --local-dir models\Qwen2-VL-2B-Instruct
   ```
   ```powershell
   .venv\Scripts\hf.exe download showlab/ShowUI-desktop --repo-type dataset --local-dir data\ShowUI-desktop
   ```
   ```powershell
   wsl -e bash scripts/download_rq2_data.sh
   ```
   ```powershell
   .venv\Scripts\python.exe scripts\prepare_rq2_metadata.py web
   ```
   ```powershell
   .venv\Scripts\python.exe scripts\extract_split_zip.py data\AMEX-raw\screenshot.zip data\AMEX\images --flat
   ```
   ```powershell
   .venv\Scripts\python.exe scripts\prepare_rq2_metadata.py amex
   ```
   核對數字（與 4070 那台相同才算資料一致）：web 21,988 張 / 599,186 元素；AMEX 見 `results/extract_amex.log`（97,417 張 / 885,218 元素名稱 + 177,600 功能描述 = 1,062,818 筆）。
   解壓完成後可刪掉 `data/AMEX-raw` 的分割檔（約 94GB）。

## 每天執行（週四、週五各一次）
```powershell
wsl -e bash -lc "cd /mnt/d/VisionGameAgent && SEED=2 EPOCHS=50 STEPS=250 STOP_AT=22:50 bash scripts/run_rq2_paper.sh"
```
- 22:50 之後不會再開始新的 epoch，跑完當前 epoch 並存檔後自動結束（每個 epoch 500 個 micro-step，5070 Ti 上預估約 5–10 分鐘）。

### 5070 Ti 實際使用的指令（2026-12-15 起）
```powershell
wsl -e bash -c 'cd /mnt/d/VisionGameAgent && SEED=2 EPOCHS=50 STEPS=250 STOP_AT=22:30 RUN_DIR=/mnt/d/VisionGameAgent/runs bash scripts/run_rq2_paper_autorestart.sh'
```
- `STOP_AT=22:30`：23:00 斷電，22:30 後不開新 epoch（實測每個 epoch 約 12 分鐘），留時間推送。
- `RUN_DIR`：checkpoint 存在專案資料夾 `runs/`（已在 `.gitignore`），不放 WSL 的虛擬磁碟。
- `run_rq2_paper_autorestart.sh`：訓練程序當掉時自動從最後一個 epoch 接續，並每分鐘記錄訓練程序的系統記憶體到 `results/rq2p_s2_mem.csv`。
- 遇到的問題與處理：
  | 問題 | 處理 |
  |---|---|
  | web 圖片串流下載中途斷線（`gzip: unexpected end of file`），`download_rq2_data.sh` 無法續傳 | `scripts/download_web_resumable.sh`：先存壓縮檔（可續傳）再解壓 |
  | 第 8 個 epoch 時訓練程序系統記憶體約 30GB，WSL 預設上限 31GB，被 OOM killer 砍掉；接續載入 8.5GB checkpoint 時 WSL 整個重啟 | `C:\Users\<user>\.wslconfig` 設 `memory=48GB`、`swap=32GB`（本機 64GB），`wsl --shutdown` 後生效；另設 `MALLOC_ARENA_MAX=2` |
  | torch 2.7 的 `torch.load` 預設 `weights_only=True`，DeepSpeed 接續時 `UnpicklingError` | 包裝腳本設 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`（只載入本訓練自己寫的 checkpoint） |
- 資料核對（與 4070 相同）：web 21,988 張 / 599,186 元素；AMEX 97,417 張 / 1,062,818 筆。
- 隔天同一行指令再跑一次：已完成的組別跳過，未完成的從最後 checkpoint 接續（模型、優化器、學習率排程都會恢復；資料抽樣每個 epoch 依種子重設，所以接續與不中斷看到的資料相同）。
- 不要在訓練中重開機。若被強制中斷，最多損失一個 epoch，照常再跑同一行即可。

## 三組都跑完後
```powershell
wsl -e bash -lc "cd /mnt/d/VisionGameAgent && SEED=2 bash scripts/merge_rq2_paper.sh"
```
```powershell
.venv\Scripts\python.exe scripts\eval_screenspot.py --model-dir checkpoints\rq2p_s2_off --out results\rq2p_s2_off.jsonl
```
（`ui`、`rand` 同理。）評估時一律不開推論時篩選，與論文 Tab. g 的 Screenspot 欄一致。

## 要推上 GitHub 的檔案
`results/rq2p_s2_*.log`、`results/rq2p_s2_*_steps.csv`、`results/rq2p_s2_*.jsonl`、`results/rq2p_s2_*.summary.json`。
不要推 checkpoints、data、models。

## 出問題時
| 現象 | 處理 |
|---|---|
| `CUDA out of memory` | 關掉其他吃 GPU 的程式後再跑同一行 |
| `MissingCUDAException CUDA_HOME` | 用 `scripts/*.sh` 執行（會設好 stub），不要直接跑 python |
| 某組 exit 非 0 且步數沒增加 | 看 `results/rq2p_s2_<arm>.log` 最後 50 行 |
