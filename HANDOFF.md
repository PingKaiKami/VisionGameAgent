# 交接文件：ShowUI 重現與遊戲操作代理

> 交接日期：2026-12-07。目標、研究問題與實驗設計見 [docs/final_project_plan.md](docs/final_project_plan.md)；環境細節見 [docs/setup.md](docs/setup.md)。

## 1. 專案一句話
重現 ShowUI（arXiv 2411.17465，CVPR 2025；Qwen2-VL-2B 的 GUI 定位模型）的結果，再延伸成「只看螢幕、用滑鼠玩遊戲」的代理（架構沿用 VisionChessAgent）。

## 2. 已定案的範圍（原負責人的決定，請沿用）
| 項目 | 決定 |
|---|---|
| 交付物 | 只要程式碼＋結果（報告由原負責人自己寫，不需做報告或投影片） |
| GPU | 先小規模訓練確認流程沒問題；全卡長時間訓練要先取得原負責人同意 |
| RQ3 測試遊戲 | 自製踩地雷 |
| RQ4 螢幕控制 | 只能在自己的遊戲視窗內點擊，要有安全框與移到角落即中止 |
| 其他 | 不要關掉機器上其他使用 GPU 的程式（Unity、ML-Agents、遊戲、Wallpaper Engine） |

## 3. 進度總覽
| 研究問題 | 狀態 |
|---|---|
| RQ1 ScreenSpot 零樣本重現 | ✅ 完成：Avg 74.6（論文 75.1） |
| RQ2 Token selection 消融 | 🟡 **v2 照論文設定重跑中**（[docs/results_rq2_paper.md](docs/results_rq2_paper.md)，執行說明 [docs/rq2_paper_runbook.md](docs/rq2_paper_runbook.md)）：論文的資料組合與 LoRA 設定、每組 14,000 micro-step、種子 1 在 4070、種子 2 在 5070 Ti。推論時篩選已完成：不篩 74.6 / UI 67.3 / 隨機 65.8。v1（300 步、只有桌面資料）見 [docs/results_rq2_token_selection.md](docs/results_rq2_token_selection.md)，設定與論文差太多，僅供參考 |
| RQ3 踩地雷：零樣本 vs LoRA vs 規則 | ⬜ 未開始 |
| RQ4 真實螢幕部署＋安全層 | ⬜ 未開始 |

### RQ1 結果（[docs/results_rq1_screenspot.md](docs/results_rq1_screenspot.md)）
| | Mobile Text | Mobile Icon | Desktop Text | Desktop Icon | Web Text | Web Icon | Avg |
|---|---|---|---|---|---|---|---|
| 論文（Table 2, ShowUI 2B） | 92.3 | 75.5 | 76.3 | 61.1 | 81.7 | 63.6 | 75.1 |
| 我們 | 92.7 | 74.7 | 77.3 | 57.9 | 82.6 | 62.6 | 74.6 |

1,272 筆、0 解析失敗、每筆 0.74s、峰值 4.61GiB。逐筆預測在 `results/screenspot_showui2b.jsonl`。

### RQ2 管線驗證（小規模，不是實驗結果）
- off / ui / rand 三組各跑 3–4 步都能存檔；197/197 個 LoRA B 矩陣有更新。
- 合併 LoRA 後的 4 步模型在 60 筆 ScreenSpot 上 15.0%（只證明流程可用）。
- 速度：每個 micro-step 平均約 8 秒（開啟 efficient SDPA 後）。

## 4. 重要發現（接手者一定要知道）
1. **官方 `--uigraph_rand` 沒有作用**（commit 21ed7cb）：參數有被解析，但 `_build_uigraph` 從未讀取。照原計畫跑的話隨機對照組會和 UI 引導組完全一樣。已改用自己寫的「同數量、完全隨機」對照：`src/showui_game/selection.py`，啟動器參數 `--random_select`。
2. **視覺注意力在 12GB 上會爆顯存**：transformers 4.47 為多張圖建 N×N 遮罩。`src/showui_game/patches.py` 改成逐區塊 SDPA，數學相同，延遲 87s → 約 1s。推論與訓練都要套用（評估腳本和啟動器已自動套用）。
3. **`train.py` 關掉了省記憶體的 SDPA kernel**，每步 30–90 秒。啟動器的 `--enable_efficient_sdp`（`train_rq2.sh` 預設開）把它打開，每步降到 2–13 秒。
4. **單 GPU 時 `dist.barrier()` 會 OOM**（第一次建立 NCCL communicator）。啟動器把它換成清快取。
5. **ScreenSpot 的 id 在不同 split 之間會重複**，鍵值必須用 (split, id)。
6. RQ2 要從 **Qwen2-VL-2B-Instruct** 開始訓練，不要從 ShowUI-2B 繼續（作者在 issue #49 說會過擬合）。
7. 訓練只能在 **WSL2**（`train.py` 用 NCCL）。WSL 沒有 sudo，DeepSpeed 安裝靠一個只回報版本的假 `nvcc`；優化器改用 torch AdamW，不需要編譯任何 op。

## 5. 環境重建
Repo 不含權重、資料、checkpoint 與官方程式碼（見 `.gitignore`），需要重新下載。

### Windows（推論／評估）
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements-win.txt
git clone https://github.com/showlab/ShowUI.git third_party\ShowUI
git -C third_party\ShowUI checkout 21ed7cb24be0cc877bb8352ee34d58a9aea2c876
.venv\Scripts\hf.exe download showlab/ShowUI-2B --local-dir models\ShowUI-2B
.venv\Scripts\hf.exe download Qwen/Qwen2-VL-2B-Instruct --local-dir models\Qwen2-VL-2B-Instruct
.venv\Scripts\hf.exe download KevinQHLin/ScreenSpot --repo-type dataset --local-dir data\ScreenSpot
.venv\Scripts\hf.exe download showlab/ShowUI-desktop --repo-type dataset --local-dir data\ShowUI-desktop
.venv\Scripts\python.exe -m pytest -q
```
`data/ShowUI-desktop` 需要有 `images/` 與 `metadata/hf_train.json`（ShowUI 格式；101 張截圖、7,496 個元素）。transformers 必須固定 4.47.1（ShowUI 的模型檔是從這一版分支出來的）。

### WSL2（訓練）
```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_setup.sh
```
本文件的指令假設專案在 `D:\VisionGameAgent`（WSL 內為 `/mnt/d/VisionGameAgent`），請依實際路徑替換；venv 建在 WSL 的 `~/showui-train/.venv`。

## 6. 程式碼地圖
| 路徑 | 用途 |
|---|---|
| `src/showui_game/patches.py` | 視覺注意力顯存修正（transformers 與 ShowUI 兩份模型檔） |
| `src/showui_game/selection.py` | RQ2 隨機對照組（同數量隨機 token） |
| `src/showui_game/train_launcher.py` | 不改官方 `train.py`，執行期套上 6 個修正後呼叫它 |
| `scripts/eval_screenspot.py` | RQ1/RQ2 評估；可續跑、`--limit`、`--model-dir`、`--summary-only` |
| `scripts/train_rq2.sh` | RQ2 v1 訓練（舊設定） |
| `scripts/train_rq2_paper.sh` / `run_rq2_paper.sh` / `merge_rq2_paper.sh` | RQ2 v2：論文設定訓練；可定時停止、自動接續（`SEED`、`STOP_AT`） |
| `scripts/download_rq2_data.sh` / `extract_split_zip.py` / `prepare_rq2_metadata.py` | 下載 ShowUI-web 與 AMEX、解開 AMEX 分割壓縮檔、轉成 ShowUI metadata |
| `scripts/merge_lora.py` | 把 DeepSpeed checkpoint 的 LoRA 合併成可推論的 HF 模型 |
| `scripts/check_lora_ckpt.py` | 檢查 LoRA 是否真的被更新 |
| `scripts/wsl_setup.sh` / `wsl_py.sh` / `wsl_smoke_train.sh` | WSL 環境建置、在 WSL 跑 Python、冒煙訓練 |
| `scripts/smoke_test.py` | Windows 推論冒煙測試 |
| `tests/` | 18 個單元測試（顯存修正數值一致、UI 圖分組、篩選數量、LoRA 合併一致） |
| `results/` | RQ1 完整結果與 RQ2 冒煙訓練 log |
| `docs/literature_review.md` | 選題時的文獻回顧 |

## 7. 下一步（依順序）
### 7.1 RQ2 正式小規模訓練（約 9 小時 GPU，先取得同意）
```powershell
wsl -e bash -lc "cd /mnt/d/VisionGameAgent && EPOCHS=1 STEPS=300 ACCUM=4 bash scripts/train_rq2.sh off"
```
對 `ui`、`rand` 各跑一次（每組約 2.5–3 小時），然後：
```powershell
wsl -e bash /mnt/d/VisionGameAgent/scripts/wsl_py.sh scripts/merge_lora.py <run_dir> checkpoints/rq2_off
```
```powershell
.venv\Scripts\python.exe scripts\eval_screenspot.py --model-dir checkpoints\rq2_off --out results\rq2_off.jsonl
```
- run 存在 WSL 的 `~/showui-train/runs/rq2_<arm>/<時間戳>/`。
- 也要評估 step 0 基準：`models/Qwen2-VL-2B-Instruct` 零樣本。
- 要記錄：準確率、每步時間、顯存峰值、平均 visual token 數；論文宣稱約 33% token 減少、約 1.4 倍加速。
- 訓練時 GPU 會接近滿載（峰值約 11.9/12.3GB），請先請原負責人關掉其他 GPU 程式。

### 7.2 RQ3 踩地雷
1. 自製踩地雷視窗遊戲，能輸出盤面真值與每格座標。
2. 資料產生器：截圖＋指令 → 正確點擊座標，轉成 ShowUI metadata 格式（格式參考 `third_party/ShowUI/TRAIN.md` 與 `data/ShowUI-desktop/metadata/hf_train.json`）。
3. 比較：零樣本 ShowUI-2B、LoRA 微調（200 / 1,000 / 5,000 筆）、規則式解答器。
4. 指標：點擊命中率、單步動作正確率、勝率、每步延遲。

### 7.3 RQ4 螢幕部署
- 沿用 `D:\VisionChessAgent` 的 capture / window / safety / input_controller。
- 只在遊戲視窗內點擊、預設 dry-run、滑鼠移到角落即中止、點擊後重新截圖驗證。
- 比較有／無動作後驗證的失誤次數與完成率。

## 8. 已知小問題
- DeepSpeed 用 0.15.4；官方指定的 0.13.1 未測。
- `results/*.log` 是原機器的輸出，路徑是原負責人的本機路徑。
