# VisionGameAgent — 文獻探討與下一個測試遊戲提案

> 日期：2026-12-05
> 目標：讓電腦**只根據螢幕畫面**（screenshot）判斷狀態，並以**滑鼠／鍵盤**操作遊戲；延續 VisionChessAgent 的研究問題，從單一棋類推廣到多種遊戲。

---

## 1. VisionChessAgent 架構回顧（本專案的起點）

```text
擷取 (MSS) → 棋盤偵測/校正 (OpenCV) → 棋子辨識 (CNN / template)
   → 狀態追蹤與合法性檢查 (python-chess) → 規劃 (Stockfish)
   → 滑鼠輸入 (PyAutoGUI) → 視覺驗證 → 安全復原 → 下一輪觀察
```

| 模組 | 檔案 | 與遊戲無關？ | 說明 |
|---|---|---|---|
| 螢幕擷取 | `capture.py` | ✅ 通用 | `ScreenCapture` / `ScreenFrame`，MSS + DPI awareness |
| 幾何 | `geometry.py` | ✅ 通用 | `Region` |
| 視窗 | `window.py` | ✅ 通用 | 前景視窗 handle / title / rect（Win32） |
| 安全 | `safety.py` | ✅ 通用 | `SafetyGuard`：視窗標題、handle、允許區域檢查 |
| 輸入 | `input_controller.py` | ✅ 通用 | dry-run 預設、`release_all`、游標干擾偵測、FAILSAFE |
| 偵測 / 辨識 | `board_detection.py`, `chess_perception.py`, `chess_cnn.py` | ❌ 棋類專用 | 8×8 格子 + 13 類分類器 |
| 資料 / 訓練 | `chess_dataset.py`, `chess_assets.py`, `chess_training.py` | 半通用 | 合成資料 + 真實截圖匯入 + fine-tune 的「流程」可重用 |
| 狀態 / 規劃 | `chess_agent.py`（`BoardTracker`, `StockfishEngine`） | ❌ 專用 | 規則引擎 + 外部求解器 |
| 控制迴圈 | `chess_agent.py`（`AutonomousChessAgent`, `AgentState`） | 半通用 | RUNNING / PAUSED_* / RECOVERING / FINISHED 狀態機、穩定觀測 (`stable_observations`)、動作後驗證 |

**可以直接帶走的設計資產**

1. **閉環 Observe → Plan → Act → Verify → Recover**，且驗證是用「預期狀態 vs. 實際觀測」比對。
2. **安全層**：預設 dry-run、前景視窗鎖定、動作座標必須落在允許區域、例外時釋放所有按鍵。
3. **多次穩定觀測**才承認狀態改變（抗動畫、抗半幀）。
4. **不讀記憶體、不攔封包、不用 DOM** 的純視覺約束。

**棋類迴避掉、但下一步一定會碰到的問題**

| 面向 | 西洋棋 | 一般遊戲 |
|---|---|---|
| 時間 | 回合制，可以慢慢想 | 常是即時，延遲直接影響成敗 |
| 狀態 | 完全可觀測、離散、8×8 | 部分可觀測、連續、要記憶 |
| 規則 / 求解器 | python-chess + Stockfish 現成 | 多半沒有，需要自己寫或用學習 |
| 動作 | 一次拖曳 | 按住 / 連按 / 組合鍵 / 連續滑鼠移動 |
| 驗證 | 盤面 diff 明確 | 畫面隨時在動，「動作是否生效」難判斷 |

---

## 2. 文獻地圖

我把相關研究分成四條路線，對應「感知要多通用」與「決策由誰做」兩個軸。

### 2.1 路線 A：模組化 pipeline（專用感知 + 規則/搜尋規劃）
VisionChessAgent 本身屬於這類。優點是可解釋、可測試、延遲低、不需要大模型；缺點是每換一款遊戲就得重寫感知與規劃。

- **即時螢幕擷取 + 物件偵測**：社群實務中常見 DXcam（Windows Desktop Duplication API，threaded ring buffer）取代 MSS / PyAutoGUI 截圖以降低延遲；YOLO + TensorRT 可把推論壓到數毫秒級。注意：這類開源專案很多是線上射擊遊戲外掛，**只取技術，不取用途**。
- **OmniParser**（Microsoft, 2024）：用微調的偵測模型找出可互動 UI 元素並加上語意說明，把截圖轉成結構化元素，讓 VLM 能操作。對「遊戲選單／UI 偵測」可直接借鏡。

### 2.2 路線 B：大模型（LLM/VLM）+ Harness（感知、記憶、反思模組）
用通用 VLM 看截圖決策，再搭配 harness 補足弱點。

- **Cradle**（BAAI, ICML 2025）：提出 *General Computer Control*——只用截圖輸入、只用鍵鼠輸出。六個模組（資訊收集、自我反思、任務推論、技能管理、行動規劃、記憶）。在 RDR2 完成 40 分鐘主線任務，也玩了 Stardew Valley、Cities: Skylines 等。**與本專案的設定幾乎相同**，是最重要的對照文獻；其已知弱點是 VLM 視覺辨識不穩、延遲高。
- **LMGame-Bench / GamingAgent**（ICLR 2026）：Sokoban、Tetris、2048、Candy Crush、Super Mario Bros 等，harness 的 perception / memory / reasoning 模組可開關做消融。結論：**純看圖時 LLM 讀不懂盤面**、推理模型延遲高；加 perception 模組（把畫面轉成結構化狀態）效果最大。後續 *General Modular Harness*（arXiv 2507.11633）指出：長程解謎靠記憶，雜訊多的街機遊戲靠感知。
- **VideoGameBench**（Princeton, 2025）：只給原始畫面 + 目標說明，玩 Game Boy / MS-DOS 遊戲。最強模型完成度 < 2%；VideoGameBench Lite（等待模型時暫停遊戲）才稍好。指出「knowing–doing gap」：知道該按什麼，但位置對不準。
- **BALROG**（ICLR 2025）：BabyAI → Crafter → NetHack 的長程推理基準；**多數模型給圖反而比給文字表現差**。
- **Claude / Gemini Plays Pokémon**（2025）：長時間運行代理；成果高度取決於 harness（小地圖、尋路子代理、記憶），不同 harness 之間不可直接比較。
- **GameVerse**（ICML 2026）：15 款遊戲、同時支援語意動作與 GUI 鍵鼠動作，並用「失敗軌跡 + 教學影片」做反思學習。
- **ViCoR — Acting by Intent, Reacting by Sight**（arXiv 2611.18723）：慢速 VLM 負責意圖，快速「視覺條件反射」迴圈負責即時反應，並跨回合保存學到的反射。**這正是解決「VLM 太慢、無法玩即時遊戲」的方向**，值得精讀。

### 2.3 路線 C：端到端 Vision→Action 基礎模型（模仿學習）
直接從像素輸出鍵鼠／手把動作，靠大量遊戲影片訓練。

- **VPT**（OpenAI, NeurIPS 2022）：少量有標註資料訓練 *Inverse Dynamics Model*（看前後幀推回動作），再用它幫 7 萬小時網路影片打偽標籤做行為複製；原生 20Hz 鍵鼠介面，能做出鑽石鎬。
- **SIMA → SIMA 2**（DeepMind, 2024 / 2025-11）：多款商業 3D 遊戲上的語言指令代理；SIMA 2 以 Gemini 為核心，能推理、泛化到沒看過的遊戲並自我改進。官方仍列「精準低階鍵鼠操作」與「3D 場景視覺理解」為未解問題。
- **UI-TARS-2 / Game-TARS**（ByteDance, 2025）：原生 GUI 代理，以統一鍵鼠動作空間預訓練；UI-TARS-2 在 15 款遊戲達約人類 60% 正規化分數。
- **NitroGen**（NVIDIA, CVPR 2026 Oral）：從 1,000+ 款遊戲、4 萬小時影片學習，動作標籤取自實況主畫面上的「輸入顯示 overlay」；開源權重與通用 Gymnasium wrapper（僅支援 Windows 遊戲）。對未見遊戲有最高 52% 相對提升。

### 2.4 路線 D：混合（本專案建議走的方向）
文獻的共同結論：
1. **通用 VLM 的「看」不夠準、「想」不夠快**（VideoGameBench、LMGame-Bench、BALROG、SIMA 2 自述）。
2. **結構化感知模組**是最有效的補強（LMGame-Bench、OmniParser）。
3. **即時遊戲需要快慢雙系統**（ViCoR；SIMA 2 / Game-TARS 也把低階控制當主要瓶頸）。

這恰好是 VisionChessAgent 的強項：**專用、可驗證的感知 + 確定性的驗證／復原迴圈**。因此建議架構：

```text
              ┌─────────── 慢迴圈（選用，0.2–5 Hz）───────────┐
              │  規劃器：規則/搜尋 (Stockfish-like) 或 VLM      │
              └──────────────▲──────────────────┬──────────────┘
                             │ 結構化 GameState  │ 意圖 / 目標
┌──────────┐   ┌─────────────┴──────┐   ┌───────▼─────────┐   ┌──────────┐
│ Capture  │→ │ Perception (遊戲    │ → │ 快迴圈 Policy    │ → │ Input +  │
│ MSS/DXcam│   │ 專用 adapter：CNN / │   │ (反射、即時控制)  │   │ Safety   │
└──────────┘   │ YOLO / 模板 / OCR)  │   └──────────────────┘   └────┬─────┘
       ▲       └────────────────────┘                                │
       └──────────── Verify（預期 vs. 觀測）/ Recover ◄────────────────┘
```

- **核心（通用）**：`capture`, `geometry`, `window`, `safety`, `input_controller`, 狀態機 / 驗證 / 復原框架、資料集與訓練工具、log 與 debug 截圖。
- **每款遊戲一個 adapter**：`Perception`（畫面→`GameState`）、`Planner`、`ActionSpace`、`Verifier`（預期狀態判定）。

---

## 3. 研究缺口（可以做出貢獻的地方）

1. **把「動作後視覺驗證 + 安全復原」從回合制推廣到即時遊戲**——現有 VLM 代理幾乎都沒有嚴格的驗證層（VideoGameBench 的 knowing–doing gap 正是驗證缺失的表現）。
2. **感知不確定度**：辨識信心不足時暫停 / 重觀測，而不是直接行動（chess 版已有 `PerceptionUncertainError` 雛形）。
3. **adapter 的移植成本**：量化「換一款遊戲需要寫多少程式、標多少資料」，是跨遊戲研究的實際指標。
4. **快慢雙系統**：在本機小模型 / 規則做快迴圈，大模型只在需要時介入，並量測延遲 vs. 成功率。

---

## 4. 下一個測試遊戲

### 4.1 選擇原則
- **合法、安全**：離線、單機，或自己做的遊戲；**不碰有反作弊或公平性問題的線上遊戲**。
- **一次只增加一個新難度**，讓結果可歸因。
- **可取得 ground truth**（開源或自製遊戲最好），方便自動評估感知準確度。
- **可重複、可快速重開局**，才能跑大量實驗。

### 4.2 已安裝遊戲的檢查
D 槽中的 Apex Legends、CS:GO、Overwatch、Marvel Rivals、Delta Force、PAYDAY 3、The First Descendant、Dark and Darker、Riot（Valorant/LoL）等**都有反作弊且為線上對戰，不建議作為測試對象**（違反 ToS、可能封號）。鳴潮、二重螺旋等線上手遊同樣不建議。Sekiro 為單機但屬高難度 3D 即時動作，跨度太大。
你自己的專案 **ChessLite**（離線網頁西洋棋）與 **Run Out / 耗盡**（Three.js / Unity 3D 畫線飛行解謎）是理想的自有測試環境。

### 4.3 候選比較

| 候選 | 新增的難度 | 與 chess 的重用度 | 實作成本 | 研究價值 |
|---|---|---|---|---|
| **ChessLite**（自製） | 換 UI 外觀（domain shift） | 極高 | 很低 | 驗證感知泛化；小 |
| **踩地雷（自製或開源網頁版）** | 隱藏資訊、機率推理、一次點擊造成大量連鎖變化 | 高（格子 + tile 分類） | 低 | 中：驗證「通用核心 + adapter」重構 |
| **2048（開源）** | 鍵盤動作、隨機生成 tile（隨機驗證） | 高 | 低 | 中 |
| **⭐ 俄羅斯方塊（開源或自製）** | **即時**、時間壓力、連續動作序列、下落中驗證 | 中（格子感知可重用） | 中 | **高**：直接打到「即時化驗證/復原」這個缺口 |
| Chrome Dino / Flappy 類 | 純反應、極低延遲 | 低 | 低 | 中：只測延遲，規劃很淺 |
| **Run Out / 耗盡**（自製 3D） | 3D 感知、連續畫線動作、拖曳精度 | 低 | 高 | 高：可做為最終 capstone |

### 4.4 建議路線

1. **第 0 步（1 週內）**：把 VisionChessAgent 的通用部分抽成 `VisionGameAgent` 核心 + `GameAdapter` 介面，chess 作為第一個 adapter 重新接上，測試全數通過。
2. **第 1 個新遊戲：俄羅斯方塊（推薦）**
   - 為何：格子盤面讓感知可以沿用 chess 的經驗；但它是**即時**的——這是 chess 完全沒碰到、也是文獻公認的主要瓶頸。
   - 感知：10×20 格子佔用 + 當前/下一個方塊類型（7 類），幾乎可用顏色/模板完成，CNN 為備案。
   - 規劃：經典啟發式放置評估（高度、洞數、凹凸度、消行），不需要大模型；之後可加 VLM 慢迴圈做比較。
   - 動作：鍵盤序列（旋轉、左右、硬降）。
   - 驗證：預期落點 vs. 觀測盤面；錯位時進入修正而非盲目繼續。
   - 指標：每秒決策數、端到端延遲（擷取→按鍵）、感知錯誤率、消行數 / 存活時間、需要人工介入次數。
   - 遊戲來源：使用 MIT 等授權的開源網頁版，或自己寫一個（像 ChessLite 一樣）以取得 ground truth，並可調整下落速度做難度曲線。**不使用 Tetris 官方商標素材。**
3. **第 2 個**：踩地雷或 2048，驗證 adapter 介面在「兩種新遊戲」上的移植成本。
4. **Capstone**：**Run Out / 耗盡**（自己的 3D 遊戲）——3D 感知 + 畫線動作 + 規劃，而且你能從遊戲內輸出 ground truth 做評估。

> 如果想先求最快的成功案例，可以把順序改成「踩地雷 → 俄羅斯方塊」：踩地雷幾乎全部重用 chess 感知，適合先驗證框架重構。

---

## 5. 引用次數（期末專案選題用：2024–2026、引用 > 100）

資料來源：Semantic Scholar API，查詢日 2026-12-05（Google Scholar 數字通常較高）。

| 引用 | 論文 | 年份 / 會議 | 開源 | 12GB GPU 可實作？ | 與本專案關聯 |
|---:|---|---|---|---|---|
| 1205 | Genie: Generative Interactive Environments | ICML 2024 | ❌ 官方無 | 困難（僅社群重現） | 從無標註影片學潛在動作 + 世界模型 |
| 780 | SeeClick: GUI Grounding | ACL 2024 | ✅ | 需 LoRA，偏重 | 螢幕元素定位 |
| 741 | UI-TARS | 2025 | ✅ 7B 權重 | 推論可（4-bit），微調難 | 純截圖 → 鍵鼠，可玩遊戲 |
| **483** | **DIAMOND: Diffusion for World Modeling** | **NeurIPS 2024** | ✅ 完整訓練碼 | ✅ 論文每次約 12GB VRAM | 從像素學世界模型，在模型內做 RL 訓練代理 |
| 460 | GameNGen: Diffusion Models Are Real-Time Game Engines | ICLR 2025 | ❌ | ❌ 需 TPU 等級 | 遊戲世界模型 |
| 249 | OmniParser | 2024 | ✅ | ✅ 容易 | 螢幕解析 / 感知模組 |
| 239 | UI-TARS-2 | 2025 | 部分 | ❌ | 遊戲 + GUI 代理 |
| 194 | BALROG | ICLR 2025 | ✅ | ✅（呼叫模型） | 基準，不是 DL 方法 |
| 165 | Cradle | ICML 2025 | ✅ | ✅（呼叫 API） | 與本專案設定最接近，但主要是 prompt 框架 |
| 109 | SIMA | 2024 | ❌ | ❌ | — |
| 109 | AutoGLM | 2024 | 部分 | — | GUI 代理 |

未達 100（可作為相關文獻引用，但不適合當主論文）：LMGame-Bench 76、VideoGameBench 55、**NitroGen 44**、SIMA 2 44、Game-TARS 33。

---

## 6. 參考文獻

- Cradle / Towards General Computer Control — Tan et al., ICML 2025. <https://arxiv.org/abs/2403.03186> ・ <https://proceedings.mlr.press/v267/tan25h.html>
- SIMA — *Scaling Instructable Agents Across Many Simulated Worlds*, DeepMind 2024. <https://arxiv.org/abs/2404.10179>
- SIMA 2 — DeepMind 2025. <https://deepmind.google/blog/sima-2-an-agent-that-plays-reasons-and-learns-with-you-in-virtual-3d-worlds/> ・ <https://arxiv.org/abs/2512.04797>
- VideoGameBench — Zhang et al., 2025. <https://arxiv.org/abs/2505.18134>
- LMGame-Bench — Hu et al., ICLR 2026. <https://arxiv.org/abs/2505.15146> ・ <https://github.com/lmgame-org/GamingAgent>
- General Modular Harness for LLM Agents in Multi-Turn Gaming Environments — 2025. <https://arxiv.org/abs/2507.11633>
- BALROG — Paglieri et al., ICLR 2025. <https://arxiv.org/abs/2411.13543>
- GameVerse — ICML 2026. <https://arxiv.org/abs/2603.06656>
- ViCoR: Acting by Intent, Reacting by Sight. <https://arxiv.org/abs/2611.18723>
- VPT: Video PreTraining — Baker et al., NeurIPS 2022. <https://arxiv.org/abs/2206.11795>
- UI-TARS — ByteDance 2025. <https://arxiv.org/abs/2501.12326> ・ UI-TARS-2 <https://arxiv.org/abs/2509.02544>
- Game-TARS — ByteDance Seed 2025. <https://arxiv.org/abs/2510.23691>
- NitroGen — Magne et al., CVPR 2026. <https://arxiv.org/abs/2601.02427> ・ <https://nitrogen.minedojo.org/>
- OmniParser — Microsoft 2024. <https://arxiv.org/abs/2408.00203>
- Gemini / Claude Plays Pokémon 討論 — <https://www.lesswrong.com/posts/7mqp8uRnnPdbBzJZE/is-gemini-now-better-than-claude-at-pokemon>
- DXcam（Windows 高速擷取）— <https://github.com/ra1nty/DXcam>
- DIAMOND — Alonso et al., NeurIPS 2024. <https://arxiv.org/abs/2405.12399> ・ <https://github.com/eloialonso/diamond>
- GameNGen — Valevski et al., ICLR 2025. <https://arxiv.org/abs/2408.14837>
- Genie — Bruce et al., ICML 2024. <https://arxiv.org/abs/2402.15391>
- SeeClick — Cheng et al., ACL 2024. <https://arxiv.org/abs/2401.10935>
- AutoGLM — 2024. <https://arxiv.org/abs/2411.00820>
