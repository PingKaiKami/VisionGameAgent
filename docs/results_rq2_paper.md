# RQ2 v2：照論文設定的 token selection 消融

> 開始：2026-12-09。v1（300 步、只有桌面資料、LoRA r8）見 [results_rq2_token_selection.md](results_rq2_token_selection.md)；v1 設定與論文差太多，結論以本檔為準。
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
| **訓練長度** | 32×V100 約 2 天（含 navigation 資料） | **7,000 個優化步（14,000 個 micro-step）／組**，單卡 | 算力限制，唯一刻意的縮減 |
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

## 3. 訓練消融（進行中）
| 組別 | 種子 1（4070） | 種子 2（5070 Ti） | 平均 |
|---|---|---|---|
| off | 訓練中 | 待跑 | |
| ui | 待跑 | 待跑 | |
| rand | 待跑 | 待跑 | |

速度與顯存只在同一台機器內比較（`results/rq2p_s<seed>_<arm>_steps.csv`，每個 micro-step 一列：時間、`torch.cuda.max_memory_allocated`、序列長度、visual token 數、保留數）。

## 4. 已知限制
- **4070 顯存不足**：論文設定在 12GB 卡上峰值配置約 13–19GB，超出部分由驅動放到系統記憶體（Windows 共用 GPU 記憶體），會拖慢長序列的步數。`off` 組 token 最多、溢出最多，所以 4070 上 `ui`／`rand` 相對 `off` 的加速比可能被高估；以 5070 Ti（16GB）的數字交叉對照。
- 訓練長度只有論文的一小部分；每組 2 個種子。
