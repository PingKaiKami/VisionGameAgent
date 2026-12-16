# RQ2 v2 種子 3：RTX 4070 SUPER 執行說明（可隨時中斷的版本）

> 2026-12-16。對象：RTX 4070 SUPER 12GB 那台的工作階段。
> 目的：照論文設定（只縮短訓練長度）再跑一個種子的 token selection 消融（`off` / `ui` / `rand`），和 5070 Ti 的種子 2 一起，讓 RQ2 v2 有兩個種子可比。設定與結果見 [results_rq2_paper.md](results_rq2_paper.md)；5070 Ti 的執行紀錄見 [rq2_paper_runbook.md](rq2_paper_runbook.md)。
> 範圍說明：原負責人 12/15 停掉的是「照論文 GPU 時間」的完整規模訓練；這種縮短長度的中小規模訓練繼續進行。

## 0. 先完成 v1 種子 3
在 `rq2-v1-seeds` 分支把種子 3 的結果 commit 並 push，再開始以下步驟。

## 1. 為什麼用種子 3，不是 1
main 上已經有原本 4070 跑一半就停掉的種子 1 檔案（`results/rq2p_s1_off.log`、`rq2p_s1_off_steps.csv`）。腳本對 log 和 csv 是「附加寫入」，重用種子 1 會把兩次不同的訓練混在同一個檔案。種子 3 在任何分支都沒有用過。

## 2. 固定參數（與 5070 Ti 完全相同，不要改）
```text
SEED=3   EPOCHS=50   STEPS=250   （每個 epoch 250 個優化步、每步 2 個 micro-step；每組 25,000 個 micro-step）
```

## 3. 取得程式（一次）
v2 的訓練腳本、自動重啟與停止腳本目前在 `rq2p-s2-day1` 分支（還沒併進 main）。在 WSL 裡：
```bash
cd /mnt/d/VisionGameAgent
git fetch origin
git switch -c rq2p-s3 origin/rq2p-s2-day1
```
結果之後推到這個 `rq2p-s3` 分支。WSL 環境（`~/showui-train/.venv`、cuda stub）沿用跑 v1 時建好的，不用重建。

## 4. 資料（一次；約 175GB 下載）
這台跑 v1 時已經有 `models/Qwen2-VL-2B-Instruct`、`data/ShowUI-desktop`、`data/ScreenSpot`。v2 另外需要 ShowUI-web 與 AMEX。

**磁碟**：下載和解壓期間最多約 290GB（AMEX 壓縮檔 88GB + 解開 100GB、web 壓縮檔 41GB + 解開 46GB），刪掉壓縮檔後約 150GB；訓練的 checkpoint 每個約 10GB（見 §7）。

在 WSL 裡，專案根目錄：
```bash
mkdir -p data/ShowUI-web/metadata data/AMEX-raw
curl -sfL -o data/ShowUI-web/metadata/hf_train.json https://huggingface.co/datasets/showlab/ShowUI-web/resolve/main/metadata/hf_train.json
bash scripts/download_web_resumable.sh          # 可續傳；最後印出 WEB_DONE
for f in element_anno.zip instruction_anno.zip screenshot.z01 screenshot.z02 screenshot.z03 screenshot.z04 \
         screenshot.z05 screenshot.z06 screenshot.z07 screenshot.z08 screenshot.zip; do
  curl -sfL -C - --retry 5 -o data/AMEX-raw/$f https://huggingface.co/datasets/Yuxiang007/AMEX/resolve/main/AMEX/$f || echo "FAIL $f"
done
```
不要用 `scripts/download_rq2_data.sh` 的 web 部分：它邊下載邊解壓，斷線就要從頭來（5070 Ti 上遇過）。上面的指令中斷後重跑同一行即可續傳。

解壓與產生 metadata（用 WSL 的 venv，不需要 Windows 的 `.venv`）：
```bash
bash scripts/wsl_py.sh scripts/prepare_rq2_metadata.py web
bash scripts/wsl_py.sh scripts/extract_split_zip.py data/AMEX-raw/screenshot.zip data/AMEX/images --flat
bash scripts/wsl_py.sh scripts/prepare_rq2_metadata.py amex
```
**核對數字**（與另外兩台相同才算資料一致）：web 21,988 張 / 599,186 元素；AMEX 97,417 張 / 885,218 元素名稱 + 177,600 功能描述 = 1,062,818 筆。
數字對了以後可以刪掉 `data/AMEX-raw` 和 `data/ShowUI-web-raw`。

## 5. WSL 記憶體（一次，很重要）
訓練程序的系統記憶體會隨 epoch 增加：5070 Ti 上每個 epoch 約 +4GB，最高到過 42GB（`results/rq2p_s2_mem.csv`）。WSL 預設上限是本機記憶體的一半，超過就被 OOM killer 砍掉；自動重啟腳本會從上一個 epoch 接續，但在 5070 Ti 上曾經有一次接續時整個 WSL 重啟。

在 Windows 的 `%USERPROFILE%\.wslconfig` 寫入（數字依本機記憶體調整：`memory` 約本機的 3/4）：
```ini
[wsl2]
memory=48GB
swap=32GB
```
然後在 PowerShell 執行 `wsl --shutdown`（會關掉所有 WSL 程式），再開 WSL 確認：`free -g` 的 total 應該接近設定值。

## 6. 開始／接續訓練
開始前關掉其他吃 GPU 的程式：訓練顯存峰值約 11.2GB（原本 4070 上量到的 `max_memory_allocated`），12GB 的卡幾乎沒有餘裕。

PowerShell：
```powershell
wsl -e bash -c 'cd /mnt/d/VisionGameAgent && SEED=3 EPOCHS=50 STEPS=250 STOP_AT="2026-12-31 23:59" RUN_DIR=/mnt/d/VisionGameAgent/runs bash scripts/run_rq2_paper_autorestart.sh'
```
- 這台幾乎整天可用，所以 `STOP_AT` 設得很遠；要停就用 §7 的停止指令。
- **中斷後再跑同一行就會接續**：已完成的組別跳過，未完成的從最後一個 epoch 的 checkpoint 接續（模型、優化器、學習率排程都會恢復；資料抽樣每個 epoch 依種子重設，接續和不中斷看到的資料相同）。
- 自動重啟：訓練程序當掉（例如 OOM）會自動接續，最多 20 次。
- 三組依序跑：`off` → `ui` → `rand`。

預估時間：原本 4070 上每個 micro-step 中位數約 1.3 秒，4070 SUPER 應該差不多或稍快。每組 25,000 個 micro-step 加上每個 epoch 約 1 分鐘的存檔，`off` 約 9–12 小時；`ui`、`rand` 如果真的有論文說的加速會短一些。三組合計不中斷約 1.5 天。

## 7. 使用者要用電腦時：立即停止
PowerShell：
```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/stop_rq2_paper.sh
```
印出 `stopped` 後 GPU 就釋放了（可用 `nvidia-smi` 確認）。最多損失正在跑的那個 epoch（約 10–15 分鐘）。用完電腦後，跑 §6 的同一行指令接續。

- 盡量不要在 log 出現 `Saving ... ckpt_model` 的那一兩分鐘內停止：存檔寫到一半時，接續可能會失敗（處理方式見 §9）。
- 不要直接關掉 WSL 視窗代替停止腳本：不保證背景的訓練程序會一起結束。
- **磁碟**：每次接續會建立一個新的 run 資料夾，每個資料夾保留自己最新的 checkpoint（約 10GB）。舊資料夾不會自動刪除。確認新的資料夾已經存好比較大的 `global_step` 之後，同一組的舊資料夾就可以刪：
  ```bash
  for d in runs/rq2p_s3_*/*/ckpt_model; do echo "$(cat $d/latest) $d"; done
  ```

## 8. 三組都跑完後
```bash
SEED=3 RUN_DIR=/mnt/d/VisionGameAgent/runs bash scripts/merge_rq2_paper.sh
for ARM in off ui rand; do
  bash scripts/wsl_py.sh scripts/eval_screenspot.py --model-dir checkpoints/rq2p_s3_$ARM --out results/rq2p_s3_$ARM.jsonl
done
```
評估一律不開推論時篩選（不加 `--select`），與論文 Tab. g 的 ScreenSpot 欄一致。

## 9. 要推上 GitHub 的檔案（推到 `rq2p-s3` 分支）
每天或每次長時間中斷前推一次：
`results/rq2p_s3_*.log`、`results/rq2p_s3_*_steps.csv`、`results/rq2p_s3_mem.csv`，跑完評估後再加 `results/rq2p_s3_*.jsonl`、`results/rq2p_s3_*.summary.json`。
不要推 `runs/`、`checkpoints/`、`data/`、`models/`。

## 10. 出問題時
| 現象 | 處理 |
|---|---|
| `CUDA out of memory` | 有其他程式在用 GPU；關掉後再跑 §6 同一行 |
| `MissingCUDAException CUDA_HOME` | 用 `scripts/*.sh` 執行（會設好 stub），不要直接跑 python |
| 接續時 `UnpicklingError` | 自動重啟腳本已設 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`；確認是用 `run_rq2_paper_autorestart.sh` 啟動 |
| 停止後接續失敗、log 顯示讀不到 checkpoint | 最新的存檔可能寫到一半：把該 run 資料夾 `ckpt_model/global_step<N>` 刪掉，`ckpt_model/latest` 改成上一個存在的 `global_step<M>`（若沒有就刪掉整個 run 資料夾，會從上一個資料夾接續） |
| 某組 exit 非 0 且步數沒增加 | 看 `results/rq2p_s3_<arm>.log` 最後 50 行 |
| WSL 整個重啟、訓練消失 | 多半是系統記憶體不足；確認 §5 的 `.wslconfig` 有生效，再跑 §6 同一行 |
| `skip ... (different EPOCHS/STEPS)` | 指令的 `EPOCHS`/`STEPS` 打錯了，必須是 50 / 250 |
