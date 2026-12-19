# 工作階段記憶（RTX 5070 Ti 這台）

> 這台電腦的檔案與 Claude 的本機記憶可能在重開機或斷電後消失，所以記憶放在 GitHub。
> **新的工作階段請先 `git fetch --all`，看所有分支，再讀這份檔案與 `results/session_status.txt`。**

## 這台要做的事
- 小規模訓練 ShowUI 論文的內容，驗證正確性（RQ2：token selection 消融 off / ui / rand）。
- 每小時把進度推到 `temp` 分支；每天 23:00 前全部上傳完（23:00 後不能使用）。

## 已知狀態
| 項目 | 分支 | 狀態 |
|---|---|---|
| v1 未設種子那次（300 步） | `main` | 完成：off 9.1 / ui 14.0 / rand 14.1 |
| v1 種子 3（另一台 RTX 4070 SUPER） | `rq2-v1-seeds` | 完成：off 17.3 / ui 18.9 / rand 18.6 |
| v1 種子 1（這台） | `temp` | 完成：off 10.2 / ui 9.4 / rand 10.7 |
| v1 種子 2（這台） | `temp` | off 16.9 / ui 15.6 完成；rand 訓練完成，有無評估看 `results/rq2_rand_s2.summary.json` |
| v1 種子 4（這台） | – | 沒有開始 |
| v2 論文設定，種子 2（這台） | `rq2p-s2-day1` | off 跑到 5250/12500 步，checkpoint 已不在；`main` 的 HANDOFF 記錄 v2 於 12/15 停止 |

## 2026-12-19
- 範圍：使用者估 60 GPU 小時，但到 23:00 只有約 11 小時。v2 每組約 10 小時，跑不完，所以選 v1 種子 1、2，有時間再跑 4。
- 分支 `temp` 從 `rq2-v1-seeds` 開出，訓練程式與種子 3 相同，才能合併比較。
- 指令（WSL 內）：
  ```bash
  SEEDS="1 2 4" DEADLINE=22:30 bash scripts/run_rq2_session.sh
  bash scripts/sync_temp.sh --loop 3600
  ```
- 中斷後重跑同一行即可，已評估的組別會跳過。

### 結果（22:13 彙整，ScreenSpot 各組平均；訓練前 11.36）
| 種子 | off | ui | rand |
|---|---|---|---|
| 未設種子 | 9.12 | 14.01 | 14.11 |
| 1 | 10.23 | 9.44 | 10.68 |
| 2 | 16.89 | 15.63 | 未完成 |
| 3（RTX 4070 SUPER） | 17.33 | 18.91 | 18.55 |
| 平均 ± SD | 13.39 ± 4.32（n=4） | 14.50 ± 3.94（n=4） | 14.45 ± 3.95（n=3） |

- 同種子相減：ui − off 1.11 ± 2.81（n=4，兩正兩負）；rand − off 2.22 ± 2.43（n=3）；ui − rand -0.33 ± 0.82（n=3）。
- 種子之間的差異大於各組之間的差異，目前看不出 ui 優於 off 或 rand，未重現論文的準確度優勢。300 步的小規模訓練也不足以否定論文。
- 訓練時間（分）：種子 1 off 50.0 / ui 40.6 / rand 43.1；種子 2 off 132.2 / ui 141.7。**種子 2 的時間不可用來算加速倍數**：同樣設定慢了約 3 倍。
- 變慢的原因未確認。22:13 看到訓練程式用了 15.6GB 專用顯示記憶體，另有 15.2GB 溢到共用記憶體，GPU 只耗 65W/300W，疑似顯存溢出。種子 1 的 allocated 峰值（17.2GB）也超過 16GB，所以它的加速倍數也只能參考。
- `.wslconfig`（memory=48GB、swap=32GB）已於 12-19 寫好，WSL 重啟後才生效；重開機後請確認檔案還在。
- 種子 1 的三組與種子 2 的 off、ui 的 LoRA adapter 已上傳到 [Release rq2-seeds-1-2](https://github.com/PingKaiKami/VisionGameAgent/releases/tag/rq2-seeds-1-2)，SHA-256 與本機一致。起點是 Qwen2-VL-2B-Instruct（檔案 metadata 的 `model_id` 寫 ShowUI-2B，那只是模型程式的名稱）。rand_s2 也在內。

- 2026-12-19 22:51 rand_s2 訓練完成（300/300），adapter 已上傳到同一個 Release。22:57 使用者關機前評估還沒跑完；若沒有 `results/rq2_rand_s2.summary.json`，**不用重新訓練**，下載 adapter 合併回 Qwen2-VL-2B-Instruct 後跑 `scripts/eval_screenspot.py` 即可（約 14 分鐘）。`results/rq2_rand_s2.jsonl` 可能只有部分結果，請勿拿來算分。

## 環境備忘
- Windows 沒有裝 git，git 與訓練都在 WSL（root）裡跑。規格見 [rq2_seed_runs.md](rq2_seed_runs.md)。
