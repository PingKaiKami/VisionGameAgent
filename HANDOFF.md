# 交接文件：ShowUI 重現與遊戲操作代理

> 交接日期：2026-12-07。目標、研究問題與實驗設計見 [docs/final_project_plan.md](docs/final_project_plan.md)；環境細節見 [docs/setup.md](docs/setup.md)。

## 1. 專案一句話
重現 ShowUI（arXiv 2411.17465，CVPR 2025；Qwen2-VL-2B 的 GUI 定位模型）的結果，再延伸成「只看螢幕、用滑鼠玩遊戲」的代理（架構沿用 VisionChessAgent）。

## 2. 已定案的範圍（原負責人的決定，請沿用）
| 項目 | 決定 |
|---|---|
| 交付物 | 只要程式碼＋結果（報告由原負責人自己寫，不需做報告或投影片） |
| GPU | 先小規模訓練確認流程沒問題；全卡長時間訓練要先取得原負責人同意 |
| RQ3 測試遊戲 | 自製「找東西」（2026-12-15 由踩地雷改換；踩地雷保留作推理型遊戲對照） |
| RQ4 螢幕控制 | 只能在自己的遊戲視窗內點擊，要有安全框與移到角落即中止 |
| 其他 | 不要關掉機器上其他使用 GPU 的程式（Unity、ML-Agents、遊戲、Wallpaper Engine） |

## 3. 進度總覽
| 研究問題 | 狀態 |
|---|---|
| RQ1 ScreenSpot 零樣本重現 | ✅ 完成：Avg 74.6（論文 75.1） |
| RQ2 Token selection 消融 | 🟨 **進行中（2026-12-22 更新）：v1 小規模訓練（300 步）的重複種子快跑完**，在 `temp` 分支。種子 1–3 已訓練，種子 4 在 RTX 5070 Ti 上訓練中；目前看不出 UI 引導比不篩選或隨機好（[docs/results_rq2_token_selection.md](docs/results_rq2_token_selection.md)）。推論時篩選已完成：不篩 74.6 / UI 67.3 / 隨機 65.8（[docs/results_rq2_paper.md](docs/results_rq2_paper.md)）。v2 論文設定的訓練已依原負責人決定停止（2026-12-15），沒有結果 |
| RQ3 找東西：零樣本 vs LoRA vs 規則 | ✅ 完成（[docs/results_rq3_findit.md](docs/results_rq3_findit.md)）：單步命中 零樣本 57.2% → LoRA 200 88.8% → 5,000 96.3%；沒訓練過的換皮畫風 LoRA 5,000 仍 94.3%，規則式從 99.7% 掉到 62.8%。勝率（中等）零樣本 4%、LoRA 5,000 98% |
| RQ3 對照：踩地雷 | ✅ 完成（[docs/results_rq3_minesweeper.md](docs/results_rq3_minesweeper.md)）：需要推理，LoRA 5,000 單步正確只有 28.0%，勝率全部 0%；規則式 96% / 81% |
| RQ4 真實螢幕部署＋安全層 | ✅ 完成（[docs/results_rq4_deploy.md](docs/results_rq4_deploy.md)）：真實視窗＋真實滑鼠，座標誤差 0 px；LoRA 5,000 勝率 93%（離線一致）；有命中動畫時沒驗證 0% → 有驗證 93%（規則式 17% → 100%）；安全演練 14/14 符合預期，0 次點到視窗外 |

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
| `src/showui_game/findit/` | RQ3 找東西：形狀與畫風（`shapes.py`）、規則與畫面（`game.py`）、規則式感知（`perception.py`） |
| `scripts/gen_findit_data.py` / `eval_findit.py` / `run_rq3_findit.sh` | RQ3 找東西：資料（`data/FindIt`，約數分鐘可重建）、評估（`--agent showui/rule/random`、`--task step/play`、`--states test_alt_states.json` 測換皮）、訓練＋合併＋評估一條龍 |
| `src/showui_game/minesweeper/` | RQ3 踩地雷：規則（`game.py`）、畫面（`render.py`，訓練／評估／RQ4 視窗共用）、解答器（`solver.py`）、樣板感知（`perception.py`） |
| `src/showui_game/agent.py` | ShowUI-2B 點擊預測器（截圖＋指令 → [x, y]），RQ3/RQ4 共用 |
| `scripts/gen_minesweeper_data.py` | RQ3 資料（`data/Minesweeper`，依局切分；約 10 分鐘可重建） |
| `scripts/eval_minesweeper.py` | RQ3 評估：`--agent showui/rule/random`、`--task step/ground/play` |
| `scripts/train_rq3.sh` / `run_rq3.sh` | RQ3 LoRA 訓練（WSL，`GAME=FindIt TAG_PREFIX=rq3f` 切換遊戲）；`run_rq3.sh` 是踩地雷的一條龍 |
| `src/showui_game/deploy/` | RQ4 部署層（改寫自 VisionChessAgent）：視窗與 DPI（`win.py`）、擷取（`capture.py`）、安全檢查（`safety.py`：前景、安全框、角落中止、使用者介入、點擊上限）、滑鼠（`input_controller.py`：預設 dry-run、分步移動） |
| `src/showui_game/findit/window_app.py` / `hud.py` | RQ4 遊戲視窗（獨立程序，記錄收到的點擊）／從截圖讀狀態列 |
| `scripts/rq4_findit_live.py` / `rq4_safety_drills.py` / `run_rq4.sh` | RQ4：校準、dry-run、live 對局（verify on/off × 命中動畫）、安全演練 |
| `tests/` | 43 個單元測試（顯存修正、UI 圖、篩選數量、LoRA 合併、踩地雷規則／解答器對暴力列舉／感知、找東西場景／對局／規則式感知、RQ4 安全層與狀態列讀取） |
| `results/` | RQ1 完整結果、RQ2 log、RQ3 逐筆結果（找東西 `rq3f_*`、踩地雷 `rq3_*`、踩地雷診斷 `rq3_diag/`）、RQ4 逐局結果與演練（`rq4/`） |
| `docs/literature_review.md` | 選題時的文獻回顧 |

## 7. 下一步（依順序）
### 7.1 RQ2（進行中，2026-12-22）
RQ2 分成兩種訓練，在不同分支：

| | v1 小規模（300 步） | v2 論文設定（12,500 步） |
|---|---|---|
| 分支 | [`temp`](https://github.com/PingKaiKami/VisionGameAgent/tree/temp)（種子 3 來自 `rq2-v1-seeds`） | `main`（種子 1）、[`rq2p-s2-day1`](https://github.com/PingKaiKami/VisionGameAgent/tree/rq2p-s2-day1)（種子 2） |
| 狀態 | 種子 1–3 已訓練；種子 4 訓練中 | 2026-12-15 停止，沒有結果，checkpoint 已不在 |

剩下的工作：
1. 跑完種子 4（off / ui / rand），更新 [docs/results_rq2_token_selection.md](docs/results_rq2_token_selection.md) 的統計。
2. 用種子 4 重算加速倍數與訓練顯存（種子 4 有顯存修正，沒有溢出）。
3. 把 `temp` 合併進 `main`；`src/showui_game/train_launcher.py` 會有衝突，兩邊的修改都要保留（`main` 的 loss 修正、步數紀錄與接續；`temp` 的 `--stats_json`）。
4. 上傳種子 4 的 LoRA adapter 到 GitHub Release。

重跑方式（在 `temp` 分支；已有評估結果的組別會自動跳過）：
```powershell
wsl -e bash -c 'cd /mnt/d/VisionGameAgent && NO_SYNC=1 SEEDS=4 DEADLINE=22:30 bash scripts/run_rq2_session.sh'
```
- `NO_SYNC=1` 只存在本機；不加的話，每組跑完會自動 commit 並推到 `temp`。這個開關與種子 4 用的顯存修正目前還沒推上 `temp`。
- `train.py` 只在 300 步跑完時存檔，中斷的那一組要重跑。
- **5070 Ti 請先設定 WSL 記憶體**：預設上限只有 31GB，v2 訓練曾因此被系統中止。在 `C:\Users\<user>\.wslconfig` 寫入以下內容，再執行 `wsl --shutdown`：
  ```ini
  [wsl2]
  memory=48GB
  swap=32GB
  ```
- 已訓練的 LoRA adapter 在 [Release rq2-seeds-1-2](https://github.com/PingKaiKami/VisionGameAgent/releases/tag/rq2-seeds-1-2) 與 [rq2-seed3](https://github.com/PingKaiKami/VisionGameAgent/releases/tag/rq2-seed3)，不必重新訓練。

### 7.2 RQ3（已完成，重跑方式）
找東西：
```powershell
.venv\Scripts\python.exe scripts\gen_findit_data.py
```
```powershell
bash scripts/run_rq3_findit.sh
```
LoRA checkpoint 在 `checkpoints/rq3f_n{200,1000,5000}`（不進 git）。

踩地雷：
```powershell
python scripts\gen_minesweeper_data.py
```
```powershell
bash scripts/run_rq3.sh
```
規則式與隨機對照：`python scripts\eval_minesweeper.py --agent rule --task play --out results\rq3_rule_play.jsonl`（`--task step` 同理）。LoRA checkpoint 在 `checkpoints/rq3_n{200,1000,5000}`（不進 git）。

### 7.3 RQ4 螢幕部署（已完成，重跑方式）
需要 `checkpoints/rq3f_n5000`（RQ3 產生）。執行時滑鼠由代理控制，移到螢幕任一角落即中止；只在單螢幕、100% 縮放下測過。
```powershell
.venv\Scripts\python.exe scripts\rq4_findit_live.py --mode calibrate --live --games 3 --out results\rq4\calibrate
```
```powershell
bash scripts/run_rq4.sh
```

## 8. 已知小問題
- DeepSpeed 用 0.15.4；官方指定的 0.13.1 未測。
- `results/*.log` 是原機器的輸出，路徑是原負責人的本機路徑。
