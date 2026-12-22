# RQ2 結果：Token selection 消融（小規模，300 步）

## 目前情況（2026-12-22）
每組改用多個種子重複訓練，因為單次結果差 0.1 點無法判斷。規格與下方第一次執行相同（300 步、ACCUM=4、ShowUI-desktop、LoRA r=8）。

ScreenSpot 各組平均（%），訓練前是 11.36：

| 種子 | GPU | off | ui | rand |
|---|---|---|---|---|
| 未設種子（下方第一次執行） | 5070 Ti | 9.12 | 14.01 | 14.11 |
| 1 | 5070 Ti | 10.23 | 9.44 | 10.68 |
| 2 | 5070 Ti | 16.89 | 15.63 | 17.63 |
| 3 | 4070 SUPER | 17.33 | 18.91 | 18.55 |
| 4 | 5070 Ti | 訓練中 | 未開始 | 未開始 |
| **平均 ± SD** | | **13.39 ± 4.32** | **14.50 ± 3.94** | **15.24 ± 3.60** |

平均與標準差取自已完成的 4 次（不含種子 4）。同種子相減：ui − off 1.10 ± 2.81（兩正兩負）；rand − off 1.85 ± 2.12；ui − rand −0.75 ± 1.07。

- **目前看不出 ui 比 off 或 rand 好**：種子之間的差異大於各組之間的差異。300 步的規模太小，不能用來否定論文。
- **訓練時間不能直接用來算加速倍數**：種子 1–3 的顯存峰值都約 17.2–17.5GB，超過顯卡容量（16GB／12GB）。種子 2 每組花 132–142 分鐘，種子 1 只要 41–50 分鐘，很可能就是溢到共用記憶體造成的。下方的 1.42 倍也可能受影響。
- **種子 4 加上 `patch_showui_labelled_loss`**（只在有標註的位置計算 loss，數學相同）。用種子 2 的 off 組試跑 4 步，loss 與原始紀錄相同，顯存峰值 9.0GB。種子 4 的準確率可以和其他種子合併，訓練時間與顯存只能在種子 4 的三組之間比較。
- 逐筆結果、log 與規格在 [`temp` 分支](https://github.com/PingKaiKami/VisionGameAgent/tree/temp)（`results/rq2_*_s*`、[`docs/rq2_seed_runs.md`](https://github.com/PingKaiKami/VisionGameAgent/blob/temp/docs/rq2_seed_runs.md)），還沒合併進 `main`。種子 2 的 rand 完整評估（2026-12-22 補完）與種子 4 目前只在 5070 Ti 本機，還沒推上 `temp`。

---

以下是第一次執行（未設種子）的紀錄。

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

## Visual token 減少（`scripts/measure_token_selection.py` → `results/rq2_token_counts.json`）
ShowUI-desktop 全部 112 張截圖，處理器設定與訓練相同（uigraph_diff=1、uimask_ratio=0.5、256–1344 tokens），未套用裁切增強。
| | 平均 visual tokens | 平均保留 | 減少 |
|---|---|---|---|
| off | 1290.9 | 1290.9 | 0% |
| ui / rand（rand 與 ui 同數量） | 1290.9 | 896.5 | **30.5%** |

平均每張 540 個 UI 元件。論文宣稱約 33%，我們 30.5%。

## 訓練顯存（`scripts/measure_train_vram.ps1` → `results/rq2_train_vram.csv`）
各組 20 步、ACCUM=1，每秒取樣 nvidia-smi：
| 組別 | 峰值（MiB） |
|---|---|
| off | 15,854 |
| ui | 15,853 |
| rand | 15,888 |

**此量法無法區分各組**：nvidia-smi 顯示的是 PyTorch 快取配置器保留的記憶體，三組都會把 16GB 卡佔滿。要比較實際用量需在訓練迴圈內記錄 `torch.cuda.max_memory_allocated()`（尚未做）。

## 初步觀察（只根據第一次執行；最新判斷見最上方「目前情況」）
- ui 相較 off 約 1.4 倍加速，與論文宣稱的約 1.4 倍一致。
- 有篩選的兩組（ui、rand）準確率都高於 off 與 step 0；但 ui 與 rand 幾乎相同（14.0 vs 14.1），在這個規模下看不出 UI 引導勝過隨機。
- off 低於 step 0：300 步、只用 desktop 資料，可能還在早期或對 desktop 過擬合。整體分數遠低於 ShowUI-2B（74.6），因為只是小規模訓練。
- 單次執行、無重複種子，差距 < 1 點不應解讀為顯著。

## 環境差異（相對 HANDOFF.md）
- torch 2.7.1+cu128（RTX 50 系列 sm_120 需要），原為 2.5.1+cu124。
- WSL：bitsandbytes 0.46.1（0.45.0 與 triton 3.3 不相容），需要 gcc（`wsl_setup.sh` 已處理）。
- 合併：`scripts/merge_rq2_all.sh`；訓練：`scripts/train_rq2_all.sh`。
