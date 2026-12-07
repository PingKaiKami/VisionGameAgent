# 期末專案計畫：ShowUI 重現與延伸到遊戲操作代理

> 日期：2026-12-05
> 論文：**ShowUI: One Vision-Language-Action Model for GUI Visual Agent**（Lin et al., Show Lab, CVPR 2025；arXiv 2024-11-26）
> 引用次數：**336**（Semantic Scholar，2026-12-05 查詢）
> arXiv：<https://arxiv.org/abs/2411.17465> ・ Code：<https://github.com/showlab/ShowUI>（Apache-2.0）・ 權重：`showlab/ShowUI-2B`（Hugging Face）
> 硬體：RTX 4070 12GB / 32GB RAM / Windows 11
> 選題經過：NitroGen 引用不足 100；DIAMOND 單次訓練需數天，算力風險太高，因此改選 ShowUI。

---

## 1. 論文摘要

| 項目 | 內容 |
|---|---|
| 任務 | GUI 視覺代理：輸入**螢幕截圖 + 指令**，輸出**動作**（點擊座標、輸入文字等） |
| 基底模型 | Qwen2-VL-2B（約 20 億參數） |
| 貢獻 1：UI-Guided Visual Token Selection | 把截圖的 patch 視為圖上的節點，同色相鄰 patch 以 connected components 歸為一組，判定冗餘，並在 self-attention 中只選部分 token。訓練時減少 33% 冗餘 visual token，速度提升 1.4 倍 |
| 貢獻 2：Interleaved Vision-Language-Action Streaming | 統一不同 GUI 任務的動作格式；把多輪「查詢 → 動作」與歷史截圖交錯編碼，提升訓練效率 |
| 貢獻 3：小而精的資料 | 精選約 256K 筆 GUI 指令資料 |
| 主要結果 | 零樣本 ScreenSpot 截圖定位準確率 75.1%；並在 Web、手機、線上環境的導航任務上評估 |

## 2. 為什麼適合本專案
- 符合課程條件：2024 年發表、CVPR 2025、336 次引用、訓練與評估程式碼完整開源。
- **就是「看螢幕 → 操作電腦」的模型**，和 VisionGameAgent 的目標一致。
- 算力輕：官方訓練設定為單 GPU、`batch_size=1`、LoRA（r=32）、bf16、gradient checkpointing、DeepSpeed ZeRO-2，預期可在 12GB 上執行（第 1 週實測確認）。
- 有可以獨立驗證的方法貢獻（token selection），容易設計消融實驗。

## 3. 研究問題
1. **RQ1（重現）**：在 4070 上，ShowUI-2B 的零樣本 ScreenSpot 定位準確率能否重現論文數字（75.1%）？
2. **RQ2（重現：消融）**：UI-guided token selection 開／關時，準確率、訓練速度、推論延遲、顯存的變化是否符合論文（約 33% token 減少、約 1.4 倍加速）？
3. **RQ3（延伸：遊戲）**：GUI 模型能否玩遊戲？零樣本 vs. 用少量自製遊戲資料 LoRA 微調後，動作正確率與遊戲勝率差多少？
4. **RQ4（延伸：安全部署）**：把模型接上 VisionChessAgent 的螢幕擷取、滑鼠輸入與安全層後，在真實遊戲視窗中的成功率、失誤率與延遲為何？

## 4. 實驗設計

### 4.1 重現：ScreenSpot 定位
- 使用官方 `showlab/ShowUI-2B` 權重與 `main/eval_screenspot.py`，評估 ScreenSpot（mobile / desktop / web × text / icon）。
- 與論文表格逐項對照，記錄推論延遲與顯存。

### 4.2 重現：Token selection 消融
- 在小規模 grounding 訓練（例如 ShowUI-desktop 子集、固定步數）上比較：
  - (a) 不使用 token selection：`lm_skip_layer='[1,28,0]'`（**注意：這是官方 TRAIN.md 所有指令的預設，等於沒開**）
  - (b) 使用 UI-guided token selection：`lm_skip_ratio=0.5`, `lm_skip_layer='[1,28,1]'`（全部層）或交錯層
  - (c) 隨機對照：保留與 (b) **相同數量**的視覺 token，但完全隨機挑選、不看 UI 元件（`src/showui_game/selection.py`，launcher `--random_select`），驗證「依 UI 結構選」比隨機選好
    - 更正（2026-12-06）：原本寫的 `--uigraph_rand` 在固定版本 21ed7cb 中只被解析、傳進 image processor，`_build_uigraph` 從未讀取，等於無作用；若照原計畫，(c) 會和 (b) 完全相同。
- 從 `Qwen/Qwen2-VL-2B-Instruct` 開始訓練，**不要**從 `showlab/ShowUI-2B` 繼續訓練（作者在 issue #49 指出會過擬合、分數崩掉）。
- 指標：ScreenSpot 準確率、每步訓練時間、顯存、平均 visual token 數。
- 附上 UI connected graph 的視覺化（哪些 patch 被歸為同一組）。

### 4.3 延伸：自製回合制遊戲
- 選**回合制、以點擊操作**的遊戲，因為 VLM 推論較慢，不適合即時遊戲：
  - 主要：自製**踩地雷**或 **2048 類**網頁遊戲（自己寫，可輸出 ground truth）
  - 選用：你的 **ChessLite**（直接沿用 VisionChessAgent 的經驗）
- 資料收集：自動化腳本（或規則解答器）產生「截圖 + 指令 → 正確點擊座標」配對，轉成 ShowUI 的 grounding / navigation metadata 格式（官方 `TRAIN.md` 有格式說明）。
- 比較：
  - 零樣本 ShowUI-2B
  - LoRA 微調後的 ShowUI-2B（不同資料量：例如 200 / 1,000 / 5,000 筆）
  - 規則式 baseline（VisionChessAgent 式：模板感知 + 規則解答器）
- 指標：點擊命中率、單步動作正確率、完整遊戲勝率／分數、每步延遲。

### 4.4 延伸：螢幕部署與安全層
- 遊戲以視窗執行；代理只透過**螢幕擷取**取得畫面、**滑鼠**操作。
- 重用 VisionChessAgent 的 `capture`、`window`、`safety`、`input_controller`：預設 dry-run、鎖定前景視窗、點擊座標必須在允許區域內、例外時釋放輸入。
- 加上**動作後驗證**：點擊後重新擷取，確認畫面如預期改變，否則重試或暫停。
- 比較有／無驗證層時的失誤次數與完成率。

## 5. 需要自己實作的部分
1. 環境：Windows 上跑推論；訓練用 DeepSpeed，Windows 支援差，預計在 **WSL2** 中訓練。
2. 自製遊戲與資料產生器 → ShowUI metadata 格式；`main/eval_<game>.py` 自訂評估。
3. 消融實驗腳本與隨機丟 token 對照組。
4. 螢幕部署橋接：擷取 → ShowUI 推論 → 相對座標轉螢幕座標（處理 DPI 縮放）→ 安全點擊 → 驗證。
5. 圖表與報告。

## 6. 時程（假設約 5 週，請依實際截止日調整）
| 週 | 工作 |
|---|---|
| 1 | 建環境（Windows 推論 + WSL2 訓練）；跑通 ShowUI-2B 推論；ScreenSpot 零樣本評估（RQ1）；實測 LoRA 訓練的顯存與每步時間 |
| 2 | Token selection 消融（RQ2）；開始做自製遊戲與資料產生器 |
| 3 | 遊戲資料集；零樣本評估；LoRA 微調（RQ3） |
| 4 | 螢幕部署 + 安全層 + 動作驗證（RQ4）；規則式 baseline |
| 5 | 分析、圖表、報告與簡報 |

## 7. 風險與備案
| 風險 | 備案 |
|---|---|
| DeepSpeed 在 Windows 無法安裝 | 用 WSL2；或改用 HF Trainer + PEFT 寫一個單卡 LoRA 訓練迴圈 |
| 12GB 顯存不足 | 降低 `max_visual_tokens`、縮小截圖解析度、使用 QLoRA（4-bit） |
| ScreenSpot 數字與論文有落差 | 檢查前處理與 prompt 是否與官方一致；落差本身也可在報告中分析 |
| 模型在遊戲上零樣本很差 | 這正是 RQ3 要量的東西；微調資料量曲線就是結果 |
| 截圖座標與實際螢幕座標不一致（DPI、多螢幕） | 重用 VisionChessAgent 的 DPI awareness 與 `Region` 換算，部署前先用 dry-run 檢查點擊位置 |

## 8. 可行性與正確性檢查（2026-12-05，讀過官方程式碼與 GitHub issues）

### 8.1 從原始碼確認的事實
| 項目 | 結果 | 出處 |
|---|---|---|
| UI graph 建法 | 相鄰 patch 像素差 < `uigraph_diff`（預設 1）就用 union-find 合併 | `model/showui/image_processing_showui.py` `_build_uigraph` |
| Token selection | 每個 UI 元件保留 `max(1, n − round(n·ratio))` 個 token（等距取樣，或 `skip_rand` 時隨機）；被跳過的 token 不進該層 attention，hidden state 直接保留 | `model/showui/utils.py` `get_select_mask`、`modeling_showui.py` `ui_guide_forward` |
| 官方訓練指令 | 全部寫 `--lm_skip_layer='[1,28,0]'` → **token selection 沒開**；要開需改成 `[1,28,1]`（作者在 issue #75 確認） | `TRAIN.md`、issue #75 |
| 參數陷阱 | `--uigraph_train` 是 `store_false`、預設 True：**加上這個參數反而是關閉** | `train.py:119` |
| 推論時 | `--uigraph_test` 預設關閉；論文的 1.4 倍加速是**訓練**加速。開在推論只省 prefill，KV cache 仍是完整的，加速有限（issue #71） | `train.py:120`、issue #71 |
| 不訓練直接套用 | 作者表示 grounding 會掉準確率，需要訓練 | issue #47 |
| 對照組 | `--uigraph_rand` 參數存在但**無作用**（`_build_uigraph` 不讀它）；`--uimask_rand` 只在每個元件內隨機挑，不是全域隨機。因此改用自寫的同預算隨機對照 | `train.py`、`image_processing_showui.py:228`、`processing_showui.py:206` |
| 單卡 / 小顯存 | 支援 `--use_qlora`（4-bit）、`--load_in_4bit/8bit`、LoRA、gradient checkpointing | `train.py:84–85, 170` |
| Windows | `deepspeed.init_distributed(dist_backend="nccl")`，Windows 沒有 NCCL → **訓練必須在 WSL2（或 Linux）** | `train.py:223` |
| 評估指標 | 預測點落在 GT bbox 內算正確 | `main/eval_screenspot.py` `pointinbbox` |

### 8.2 別人的重現結果（外部參考點）
- issue #79：依官方設定用 **32 張 GPU** 完整重新訓練，ScreenSpot 得到 **70.6%**，論文為 75.1%，差 4.5 分，作者沒有給出明確原因。
- issue #49：單張 4090 繼續訓練 ShowUI-2B，2 個 epoch 後 ScreenSpot 掉到接近 0；作者建議單卡用 LoRA r=8 / alpha=16、lr 1e-5～5e-5、grad accumulation 16、ZeRO-2，並從 Qwen2-VL-2B 開始訓練。
- issue #36：推論時模型本身約 4–5GB，每張高解析度截圖再多約 4–5GB → 12GB 推論可行，但需一次一張、控制 `max_visual_tokens`。
- issue #61：llama.cpp GGUF 量化後定位能力幾乎全失；bitsandbytes 量化正常 → 如需量化只用 bitsandbytes。

### 8.3 可行性判斷
| 部分 | 可行性 | 理由 |
|---|---|---|
| RQ1 用官方權重評估 ScreenSpot | **高** | 只需推論；約 1,272 筆、貪婪解碼、結果可重複 |
| 驗證「減少 33% token」 | **高** | 只需在 ScreenSpot / 訓練圖片上跑 image processor 計算元件數，**不需要 GPU 訓練** |
| RQ2 小規模訓練消融（a/b/c） | **中** | 12GB 能否跑 LoRA 訓練尚未實測（備案 QLoRA、降 `max_visual_tokens`）；只能做短訓練，**無法**重現完整 75.1% 訓練結果（連 32 卡重現都只有 70.6%） |
| RQ3 遊戲零樣本 + 小量 LoRA | **中高** | 推論可行；遊戲資料自己產生，數量小 |
| RQ4 螢幕部署 + 安全層 | **高** | 重用 VisionChessAgent 既有模組 |

**報告中必須誠實寫明**：本專案重現的是「官方權重的評估結果」與「token selection 機制在小預算下的相對效果」，**不是**完整重新訓練出 75.1%。

### 8.4 確保我們自己實作正確的檢查
1. **UI graph 單元測試**：用另一個簡單的 BFS 連通元件實作比對 `_build_uigraph` 結果；用人工合成的純色方塊圖，元件數必須等於方塊數。
2. **Select mask 測試**：每個元件至少保留 1 個 token；保留比例符合 `ratio`；`ratio=0` 時全部保留。
3. **等價性測試**：`lm_skip_ratio=0` 時，`ui_guide_forward` 與 `navie_forward` 輸出在數值誤差內相同。
4. **評估基準線**：先用官方權重跑出 ScreenSpot 分數，確認與論文接近後，才開始任何修改；之後每個實驗都和這個基準比。
5. **訓練流程健全性**：先用極小資料過擬合（loss 應接近 0），確認資料格式與 label 正確。
6. **座標換算測試**：用已知按鈕位置的合成截圖，檢查「模型輸出的 [0,1] 座標 → 螢幕座標（含 DPI 縮放、多螢幕偏移）」是否正確；部署前一律先 dry-run。
7. **實驗紀錄**：固定 seed，記錄套件版本、指令、commit；能跑多個 seed 的實驗報告平均 ± 標準差。
8. **遊戲資料切分**：依「局」切 train / test，避免同一局的畫面同時出現在訓練和測試中。

## 9. 與長期目標的關係
ShowUI 代表「通用視覺-語言-動作模型」路線，VisionChessAgent 代表「專用感知 + 規則」路線。這份期末專案在同一款遊戲上比較兩者，並把 VisionChessAgent 的安全與驗證機制加到 ShowUI 外面。結果可以決定 VisionGameAgent 之後要採用哪一種架構，或像文獻建議的那樣混合兩者（見 [literature_review.md](literature_review.md) 第 2.4 節）。相關文獻的引用次數見第 5 節。

## 10. 主要參考文獻
- Lin, K. Q. et al. *ShowUI: One Vision-Language-Action Model for GUI Visual Agent.* CVPR 2025. arXiv:2411.17465.
- Wang, P. et al. *Qwen2-VL.* 2024（基底模型）。
- Cheng, K. et al. *SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents.* ACL 2024（ScreenSpot 基準）。
- Tan, W. et al. *Cradle: Empowering Foundation Agents towards General Computer Control.* ICML 2025.
- Lu, Y. et al. *OmniParser for Pure Vision Based GUI Agent.* 2024.
