# RQ1：官方 ShowUI-2B 在 ScreenSpot 的重現結果

> 日期：2026-12-06 ・ RTX 4070 12GB（與 Unity / ML-Agents 共用 GPU）・ `scripts/eval_screenspot.py`
> 原始逐筆結果：`results/screenspot_showui2b.jsonl`（1,272 筆）・摘要：`results/screenspot_showui2b.summary.json`

## 設定（與官方 `main/eval_screenspot.py` 一致）
- 權重：`showlab/ShowUI-2B`，bf16，SDPA（加上 `src/showui_game/patches.py` 的區塊化視覺注意力，數學上等價）
- 提示詞：`data/template/screenspot.py` 的 `_SCREENSPOT_SYSTEM + _SYSTEM_point`，順序為 文字 → 圖片 → 指令
- 視覺 token：min 256 / max 1344（`TRAIN.md`、`run.sh`）
- 解碼：greedy，`max_new_tokens=128`
- 判定：預測點 `[x, y]` 落在 `[x, y, x+w, y+h] / img_size` 內才算對；無法解析算錯
- Token selection：關閉（官方評估同樣不開，見 `final_project_plan.md` 第 8 節）

## 結果
| | Mobile Text | Mobile Icon | Desktop Text | Desktop Icon | Web Text | Web Icon | **Avg** |
|---|---|---|---|---|---|---|---|
| 論文（ShowUI-2B） | 92.3 | 75.5 | 76.3 | 61.1 | 81.7 | 63.6 | **75.1** |
| 本次重現 | 92.7 | 74.7 | 77.3 | 57.9 | 82.6 | 62.6 | **74.6** |
| 差異 | +0.4 | −0.8 | +1.0 | −3.2 | +0.9 | −1.0 | **−0.5** |

- 論文數字來源：arXiv 2411.17465v1 Table 2 的 ShowUI (2B) 列（256K 訓練樣本）；不是 ShowUI-G 列（119K，Avg 74.9）。
- Avg 為六組成功率的平均（論文的算法）；以全部 1,272 筆直接計算的 micro 正確率為 76.6%。
- 無法解析的輸出：0 筆。平均延遲 0.74 s／筆，峰值顯存 4.61 GiB，總時間 17.8 分鐘。
- 差距最大的是 Desktop Icon（140 筆，−3.2 分 ≈ 4–5 筆）。單組 140 筆的 95% 信賴區間約 ±8 分，因此這個差異在抽樣誤差範圍內。
- 結論：官方權重在本機推論設定下重現論文數字（−0.5 分），可作為後續 RQ2–RQ4 的基準。

## 評估過程中修正的 bug
ScreenSpot 的 `id` 只在各 split 內唯一（`screenspot_0` 在 mobile / desktop / web 各出現一次，1,272 筆只有 502 個不同 id）。
第一版腳本以 `id` 當 key，導致摘要只算到 502 筆、desktop 被覆蓋掉（顯示 75.8%）。改用 `(split, id)` 當 key 後由同一份 JSONL 重新計算，模型輸出不需重跑。
