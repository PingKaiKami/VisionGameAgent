# RQ2 v2：照論文設定的 token selection 消融

> 開始：2026-12-09。v1（300 步、只有桌面資料、LoRA r8）見 [results_rq2_token_selection.md](results_rq2_token_selection.md)。v2 的訓練已停止、沒有結果，所以訓練後的準確率比較看 v1；本檔可用的是第 2 節的推論時篩選結果。
> 執行說明：[rq2_paper_runbook.md](rq2_paper_runbook.md)。

## 1. 設定（對照論文 arXiv 2411.17465v1）
| 項目 | 論文 | 本實驗 | 來源 |
|---|---|---|---|
| 初始權重 | Qwen2-VL-2B | Qwen2-VL-2B-Instruct | 論文 §2；作者 issue #49 |
| Grounding 資料 | Web 22K、AMEX 97K、Desktop 100（Tab. 1） | 同：web 21,988 張 / 599,186 元素；AMEX 97,417 張 / 1,062,818 筆（元素名稱 885,218 + 功能描述 177,600，同 Tab. 6 的 1.06M）；desktop 101 張 / 7,496 筆 | Tab. 1、6、App. A.1 |
| 抽樣 | 平衡 1:1:1 | `--train_ratio=1,1,1` | §2.3、App. B.1 |
| LoRA | r64、α128，語言模型＋視覺編碼器（約 4% 參數） | 同（實際 5.4% 可訓練參數；差異應來自 target 層的計算方式） | App. B.1 |
| 優化 | lr 1e-4、每卡 batch 1、梯度累積 2、ZeRO-2、SDPA | 同 | App. B.1 |
| 精度 | fp16（V100 不支援 bf16） | bf16（官方 TRAIN.md 設定） | App. B.1、TRAIN.md |
| 篩選比例 | 0.5 | 0.5 | Tab. i |
| 篩選層 | 交錯插入，14 層 | 每隔一層，第 1,3,…,27 層 | Tab. h |
| 隨機對照 | 「隨機選一部分 visual token」，細節未說明 | 與 UI 引導同數量、完全隨機（`src/showui_game/selection.py`） | Tab. g |
| 其他 | 未說明 | 官方 TRAIN.md / train.py 預設：最多 1344 visual tokens、num_turn 100、裁切 0.5–1.5、warmup 100、WarmupDecayLR | — |
| **訓練長度** | 32×V100 約 2 天（含 navigation 資料） | **12,500 個優化步（25,000 個 micro-step）／組**，單卡 | 算力限制，唯一刻意的縮減 |
| 重複 | 未說明 | 種子 1（RTX 4070）、種子 2（RTX 5070 Ti） | — |

## 2. 推論時套用篩選（官方 ShowUI-2B 權重，不訓練）
論文 Tab. g 的「Test-time」欄（70.4 / 65.3 / 42.3）對應這個設定；論文正文沒有說明該欄的意義，這裡的解讀是「推論時也套用篩選」。
ScreenSpot 1,272 筆，比例 0.5，交錯 14 層，`scripts/eval_screenspot.py --select ui|rand`。

| 推論時篩選 | Mobile Text | Mobile Icon | Desktop Text | Desktop Icon | Web Text | Web Icon | Avg | 保留 visual token | 延遲 |
|---|---|---|---|---|---|---|---|---|---|
| 不篩選（= RQ1） | 92.7 | 74.7 | 77.3 | 57.9 | 82.6 | 62.6 | **74.6** | 100% | 0.74s |
| UI 引導 | 84.2 | 66.8 | 70.1 | 56.4 | 72.6 | 53.4 | **67.3** | 70.7% | 1.18s |
| 隨機（同數量） | 83.5 | 66.4 | 66.0 | 53.6 | 68.7 | 56.8 | **65.8** | 70.7% | 1.16s |

- 保留的 visual token：平均 1218.3 → 861.5（−29.3%）；論文 Tab. g：1344.0 → 947.4（−29.5%）。
- UI 引導比不篩選低 7.3 分；論文的對應差距是 0.4 分（70.8 → 70.4）。UI 引導比隨機高 1.5 分，論文是 5.1 分（65.3 → 70.4）。1.5 分在 1,272 筆的抽樣誤差附近，單次評估不能算顯著。
- 延遲反而變長：ShowUI 的實作在被選的層要複製整個 hidden state、再把結果寫回，生成時的 KV cache 也要配合；在這張卡、batch 1 的推論下，省下的計算抵不過這些額外的操作。論文只報告訓練加速，沒有報告推論延遲。
- 逐筆結果：`results/rq2_testtime_showui2b_{ui,rand}.jsonl`。

## 3. 訓練消融（已停止，沒有結果）
2026-12-15 依原負責人決定停止 RQ2 訓練。種子 1 的 `off` 組在 4070 上跑到約 12,460 / 25,000 個 micro-step（第 24 / 50 個 epoch，約一半）（`results/rq2p_s1_off_steps.csv`），沒有完成，也沒有評估；之後 checkpoint 與訓練資料已刪除。種子 2 的 `off` 組在 5070 Ti 上跑到 5,250 / 12,500 個優化步（2026-12-15，紀錄在 `rq2p-s2-day1` 分支），同樣沒有完成，checkpoint 已不在。兩個種子的 `ui`、`rand` 都沒有跑。

| 組別 | 種子 1（4070） | 種子 2（5070 Ti） |
|---|---|---|
| off | 未完成（停止於約一半） | 未完成（停在 5,250 / 12,500 步） |
| ui | 未跑 | 未跑 |
| rand | 未跑 | 未跑 |

速度與顯存只在同一台機器內比較（`results/rq2p_s<seed>_<arm>_steps.csv`，每個 micro-step 一列：時間、`torch.cuda.max_memory_allocated`、序列長度、visual token 數、保留數）。

## 4. 實作上的必要修改（不影響數學）
- **Loss 只在有標註的位置計算**（`patch_showui_labelled_loss`）：官方程式對每個 token 算 lm_head、轉 float32 再複製一份；多輪 grounding 樣本最長約 6K token、詞表 152K，單一樣本就要約 10GB，在 12GB 卡上直接 OOM。CrossEntropyLoss 對 ignore_index 的位置 loss 與梯度都是 0，所以只在 `labels != -100` 的位置計算，loss 與梯度完全相同（`tests/test_patches.py::test_labelled_loss_matches_full_loss`）。效果：峰值配置 23GB → 11GB，每個 micro-step 約 4.5s → 1.4s。
  - **影響速度比較**：論文的程式包含整個詞表的 logits 計算，這部分成本與 token 篩選無關、三組都一樣；拿掉後，篩選省下的比例在總時間中佔比變大，所以本實驗的加速比與論文不完全可比。
- 視覺注意力逐區塊計算、DeepSpeed 改用 torch AdamW、單卡 barrier 改為清快取：見 [setup.md](setup.md)。

## 5. 已知限制
- 訓練長度只有論文的一小部分；每組 2 個種子。
- 4070 與 5070 Ti 的 PyTorch 版本不同（2.5.1 / 2.7.1），速度與顯存只在同一台機器內比較。
