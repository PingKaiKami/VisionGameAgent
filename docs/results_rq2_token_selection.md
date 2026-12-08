# RQ2 結果：Token selection 消融（小規模，300 步）

> 2026-12-08，RTX 5070 Ti 16GB（WSL2）。從 Qwen2-VL-2B-Instruct 開始，LoRA，EPOCHS=1、STEPS=300、ACCUM=4，資料 ShowUI-desktop。
> 評估：ScreenSpot 1,272 筆，`scripts/eval_screenspot.py`，逐筆預測在 `results/rq2_*.jsonl`。

## ScreenSpot 準確率（%）
| 模型 | Mobile Text | Mobile Icon | Desktop Text | Desktop Icon | Web Text | Web Icon | Avg | micro |
|---|---|---|---|---|---|---|---|---|
| step 0（Qwen2-VL-2B-Instruct 零樣本） | 19.4 | 11.4 | 16.0 | 4.3 | 11.3 | 5.8 | 11.36 | 12.11 |
| off（不篩選） | 22.7 | 8.3 | 8.2 | 2.1 | 10.9 | 2.4 | 9.12 | 10.22 |
| ui（UI 圖引導篩選） | 28.6 | 10.9 | 12.9 | 4.3 | 19.1 | 8.3 | 14.01 | 15.33 |
| rand（同數量隨機篩選） | 33.0 | 11.4 | 12.4 | 2.9 | 17.8 | 7.3 | 14.11 | 15.72 |

所有模型 0 解析失敗；推論峰值 4.61GiB；平均延遲 0.62–0.63s（step 0：0.80s）。

## 訓練時間（300 步，牆鐘時間，含載入與存檔）
| 組別 | 開始 | 結束 | 時間 | 相對 off |
|---|---|---|---|---|
| off | 17:57 | 19:04 | 66.5 min | 1.00× |
| ui | 19:04 | 19:51 | 46.9 min | 1.42× 快 |
| rand | 19:51 | 20:24 | 33.4 min | 1.99× 快 |

## 初步觀察
- ui 相較 off 約 1.4 倍加速，與論文宣稱的約 1.4 倍一致。
- 有篩選的兩組（ui、rand）準確率都高於 off 與 step 0；但 ui 與 rand 幾乎相同（14.0 vs 14.1），在這個規模下看不出 UI 引導勝過隨機。
- off 低於 step 0：300 步、只用 desktop 資料，可能還在早期或對 desktop 過擬合。整體分數遠低於 ShowUI-2B（74.6），因為只是小規模訓練。
- 單次執行、無重複種子，差距 < 1 點不應解讀為顯著。

## 環境差異（相對 HANDOFF.md）
- torch 2.7.1+cu128（RTX 50 系列 sm_120 需要），原為 2.5.1+cu124。
- WSL：bitsandbytes 0.46.1（0.45.0 與 triton 3.3 不相容），需要 gcc（`wsl_setup.sh` 已處理）。
- 合併：`scripts/merge_rq2_all.sh`；訓練：`scripts/train_rq2_all.sh`。
