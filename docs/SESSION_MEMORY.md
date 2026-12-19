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
| v1 種子 1、2（這台） | `temp` | 12/15 開始過，但結果沒有上傳；2026-12-19 重跑 |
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

## 環境備忘
- Windows 沒有裝 git，git 與訓練都在 WSL（root）裡跑。規格見 [rq2_seed_runs.md](rq2_seed_runs.md)。
