# Neural Operator Zoo｜神經算子文獻圖譜與互動視覺化實驗室

> **DeepONet 演化脈絡・架構差異引擎・可重現 CPU PDE 數值基準**  
> 線上預覽（GitHub Pages）：`https://albertwang1104.github.io/neural-operator-zoo/`

**Neural Operator Zoo** 是一套專為科學計算機器學習（SciML）研究者設計的純靜態互動式學術圖鑑與實驗平台。以 **DeepONet（Lu et al., 2021）** 為主軸，橫向對照 **FNO / GNO / CNO / Operator Transformer / Multi-PDE Foundation Models**，將文獻脈絡、網路結構差異與真實 PDE 數值行為整合於三層級視覺化介面中。

---

## 三層級視覺化架構（Three-Level Architecture）

| 層級 | 頁面路由 | 核心能力 |
| --- | --- | --- |
| **Macro（宏觀譜系）** | `#/` Overview & `#/paper/:id` | **57 篇已查證論文**（涵蓋 1995–2026 前沿基礎模型、KAN／共形 UQ／RK4 時間積分變體與 **Elliptic → Stokes 介面問題專題**）、**89 條演化有向邊**、**7 大主題軌道（Tracks）**。支援 Dagre 有向無環圖（DAG）演化圖譜、時間軸（Timeline）與卡片目錄（Directory）切換；提供 **4 條導覽閱讀路徑（Guided Reading Paths，含介面與 Stokes 算子專題）**、單實例介面求解器 `前驅` 徽章標示與篩選集合一鍵 **批次匯出 `.bib`**；點擊節點可開啟側欄快速預覽（Slide-Over Drawer）或進入完整論文精讀頁（含 KaTeX 公式推導、上下游脈絡、一鍵 BibTeX 複製與內嵌 PDE 預覽）。支援 `Cmd/Ctrl + K` 全域檢索。 |
| **Meso（中觀架構）** | `#/studio` Studio A | **6 區塊 Vanilla DeepONet 差異引擎（Diff Engine）**：針對 `input`、`branch`、`trunk`、`fusion`、`loss`、`geometry` 六大模組以視覺化高亮與公式對照呈現每篇變體論文的具體改動；支援 **雙論文並排比較（Compare Mode，含 `IONet vs XI-DeepONet` 快速對比）**。非 DeepONet 論文自動切換至 **6 套專屬互動架構藍圖**（`fno`、`gno`、`cno`、`transformer`、`foundation`、`interface_solver`，合計 **7 大架構藍圖家族**）並提供對照 DeepONet 的結構權衡表。內建 **Branch–Trunk 基底合成互動實驗室**（即時調整基底秩 $p$ 與係數 $b_k(u)$ 觀察 $\sum_{k=1}^{p} b_k(u)\tau_k(y)$ 的函數重建）。 |
| **Micro（微觀數值）** | `#/studio` Studio B & `#/matrix` Matrix | **5 組可重現 CPU PDE 基準實驗**：涵蓋 1D 反導數（正交基底與兩階段 QR）、1D 線性遷移波（Kolmogorov $n$-width 瓶頸與 Shift-DeepONet）、1D 黏性 Burgers 方程（少資料下 `torch.autograd` 物理殘差 vs. 1D FNO 時空切片）、2D Darcy 流（4 面板熱圖、同步十字準線與 **2D Rank-$p$ 空間模態即時截斷重建**）與 **2D 橢圓介面方程（可變半徑強跳躍、$\phi=0$ 零水平集輪廓疊圖，對照 Vanilla DeepONet / Fixed-IONet / XI-DeepONet / 閉式 ELM-IONet）**；並提供 **相對 $L^2$ 誤差衰減曲線** 與 **參數量–精度 Pareto 前緣散點圖**。**Matrix 比較矩陣**內建 **4 題選型決策精靈（Decision Wizard，含介面跳躍／高對比不連續場維度）**（輸出 Top 3 推薦與一鍵雙論文 Diff Studio 對比）、多維度篩選排序、釘選最多 4 篇並排比較，以及一鍵 **CSV / Markdown / 批次 `.bib`（含釘選 `.bib`）** 匯出。 |

### 專題深度調研（Deep Research Surveys）

- [**介面問題神經算子學習深度調研：從橢圓介面算子邁向 Stokes 介面算子**](docs/research/interface-operator-learning-survey.md)：完整推導參數化橢圓介面與兩相不可壓縮 Stokes 介面方程之跳躍／應力平衡結構，剖析標準 DeepONet／FNO 的五重失效機制，系統對照 Track 7 全部 10 篇論文（四大設計範式），精讀深析 **IONet vs. XI-DeepONet vs. ELM-IONet**，提出具體的 **Stokes 介面神經算子設計藍圖**（雙擴增 Trunk、三條無散度約束路線權衡、高黏度比條件數平衡與 `Stokes-ELM-IONet` 加速構想），並完整彙整第 5 組基準 `elliptic_interface_2d`（`seed=42`）之實測精度、耗時與跨半徑分層診斷。

---

## 本地開發快速啟動（Local Development）

系統需求：**Node.js 22+**（前端建置與測試）、**Python 3.10+**（選用：BibTeX 匯入與重現 PDE 實驗）。

```bash
# 1. 安裝前端相依套件
npm ci

# 2. 編譯並驗證 57 篇論文與 89 條譜系邊（輸出 src/generated/corpus.json）
npm run build:corpus

# 3. 啟動本地開發伺服器（Vite）
npm run dev

# 4. 執行 TypeScript 型別檢查與 Vitest 單元／元件測試
npx tsc --noEmit
npm test

# 5. 建置 GitHub Pages 正式靜態產物（輸出至 dist/）並於本地預覽
VITE_BASE_PATH=/neural-operator-zoo/ npm run build
VITE_BASE_PATH=/neural-operator-zoo/ npm run preview   # dist/ 預設以 /neural-operator-zoo/ 作為 base path
```

---

## 5 分鐘新增一篇新讀論文（Add a Newly Read Paper）

所有文獻資料皆以純文字 YAML 維護於 `data/`（一論文一檔），經由 `scripts/build-corpus.ts` 以 Zod Schema、KaTeX 嚴格語法檢查與 DAG 環路檢測編譯進前端。

### Step 1：從 Zotero 匯入 BibTeX 並自動補全外部元資料

先建立 Python 虛擬環境（若尚未建立，詳見下方 CPU PDE 基準章節），再執行匯入工具：

```bash
.venv/bin/python scripts/import_bibtex.py path/to/zotero_export.bib \
  --track basis-nwidth \
  --enrich
```

- `--track` 可選標準軌道：`foundation-theory`、`physics-weak`、`basis-nwidth`、`multi-uq`、`geometry-hybrid`、`operator-baselines`、`interface-problems`。
- `--enrich` 會自動查詢 **arXiv Atom API** 與 **OpenAlex Works API**，填補標題、作者、年份、DOI、arXiv URL 與摘要骨架；已存在的論文檔預設會安全跳過（加 `--force` 覆寫）。

### Step 2：補齊深度閱讀筆記與架構 Diff 標註

開啟生成的 `data/papers/<paper_id>.yaml`，完成下列欄位：
- `summary`、`problemBackground`、`theoryGuarantees`、`benchmarks`、`limitations`、`extensions`、`matrixAttributes`（以及選填 `pdeDemoIds`）
- `mathFormulation`：
  - `mathFormulation.equation`：填寫**原始顯示層級 LaTeX**（**不可**加上 `$` 或 `$$` 分隔符，加上 `$...$` 會導致 `npm run build:corpus` 的 KaTeX 嚴格驗證失敗）。
  - `mathFormulation.explanation`（及其他敘述文字欄位）：支援以行內 `$...$` 嵌入數學符號與公式。
- `architectureDiff`：
  - 若為 DeepONet 變體（`baseDiagram: deeponet`）：標記 `modifiedBlocks`（從 `input` / `branch` / `trunk` / `fusion` / `loss` / `geometry` 挑選），並填寫對應的 `blockAnnotations`、`vanillaFormula` 與 `variantFormula`（同樣為原始 LaTeX，不加 `$` / `$$`）。
  - 若為非 DeepONet 算子或單實例介面求解器前驅（`fno` / `gno` / `cno` / `transformer` / `foundation` / `interface_solver`）：設定 `family` 與 `baseDiagram`，並補齊 `deeponetContrast`。

### Step 3：於譜系邊表新增演化關聯

在 `data/edges.yaml` 的頂層 `edges:` 清單中新增上游／下游演化關係（支援 `extends`、`replaces_trunk`、`adds_physics`、`overcomes_nwidth`、`generalizes`、`hybrids_with`、`contrasts_with`、`foundation_evolution`）：

```yaml
edges:
  - source: lu2021deeponet
    target: your2026newpaper
    relation: overcomes_nwidth
    label: "簡短說明此論文如何推進上游方法"
```

### Step 4：驗證編譯與測試

```bash
npm run build:corpus && npm test
```

若 YAML 欄位缺失、LaTeX 無法被 KaTeX 解析、或 `edges.yaml` 出現不存在的節點 ID／循環依賴，`build-corpus.ts` 會立即回報對應的論文 ID、欄位路徑與錯誤訊息（YAML 語法錯誤亦會附帶行號）。

---

## 雙軌自訂 PDE 視覺化工作流（Custom PDE Datasets）

所有 PDE 資料集皆遵循 JSON Schema 規範 [`public/schemas/pde-dataset.schema.json`](public/schemas/pde-dataset.schema.json)，支援 `1d`、`1d_spacetime` 與 `2d` 三種維度格式。提供兩種使用方式：

### 軌一：靜態內嵌發布（Static Drop-In）
適合將團隊長期維護的基準實驗納入網站與 GitHub Pages：
1. 將符合 `pde-dataset.schema.json` 的結果檔案放入 `public/data/pde/<your_problem>.json`。
2. 在 `public/data/pde/manifest.json` 的 `problems` 陣列中註冊該題目的 metadata（`id`、`file`、`dimension`、`title`、`titleZh`、`equation`、`description`、`relatedPaperIds`、`modelCount`、`sampleCount`）。
3. 執行 `npm test` 驗證 schema 相容性，推送後即成為內建基準題目。

### 軌二：免建置瀏覽器即時拖放預覽（Instant Drag-and-Drop in Studio B）
適合實驗開發過程中快速檢視本機模型預測結果、無須修改程式碼或重新建置：
1. 前往 `#/studio` → 切換至 **Studio B（PDE 數值基準實驗室）**。
2. 於「載入本地 PDE JSON 實測結果」拖放區直接拖入本機 `.json` 檔案（區內亦提供一鍵下載 `pde-dataset.schema.json` 參考）。
3. 前端透過 Zod（`PdeDatasetSchema`）於瀏覽器端即時校驗；通過後立即渲染 1D 曲線與基底截斷、1D 時空切片滑桿，或 2D 真值／預測／絕對誤差 4 面板熱圖與同步十字準線。資料僅留存於瀏覽器記憶體中，不會上傳任何外部伺服器。

---

## 重現 5 組 CPU PDE 數值基準（Reproducible CPU PDE Benchmarks）

`experiments/` 目錄提供完全確定性（固定隨機種子 `seed=42`）、無需 GPU 即可於一般 CPU 幾分鐘內完整重跑的 PyTorch / SciPy 數值基準管線。

### 環境建置與執行

```bash
# 建立虛擬環境並安裝 CPU-only PyTorch 與數值計算套件
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3"
.venv/bin/pip install -r experiments/requirements.txt

# 依序重跑全部 5 組基準並覆寫 public/data/pde/*.json 與 manifest.json
.venv/bin/python experiments/run_all.py

# 執行 Python 基準完整性與匯入器測試（pytest）
.venv/bin/pytest -v
```

### 實測數值結果（`seed=42`，CPU Reproducible Run）

| PDE 基準題目 | 維度 / 網格 | 模型 | 參數量 | 測試集平均相對 $L^2$ 誤差 | 核心觀察 |
| --- | --- | --- | ---: | ---: | --- |
| **1D Antiderivative** (`antiderivative_1d`) | `1d` (`64` 點，$P=16$) | Vanilla DeepONet | 14,689 | **17.25%** (`0.1725`) | 聯合訓練 MLP Trunk 易出現基底共線性與收斂緩慢 |
| | | POD-DeepONet | 9,360 | **2.08%** (`0.0208`) | 正交 POD 基底大幅降維並消除基底冗餘 |
| | | Two-Step QR-DeepONet | 14,689 | **2.00%** (`0.0200`) | 兩階段 QR 正交化達到與 POD 相當的極低誤差 |
| **1D Linear Advection** (`advection_1d`) | `1d` (`64` 點，$P=16$) | Vanilla DeepONet | 14,689 | **54.66%** (`0.5466`) | 固定線性基底受限於緩慢衰減的 Kolmogorov $n$-width（出現 Gibbs 振盪） |
| | | Shift-DeepONet | 21,577 | **6.35%** (`0.0635`) | 輸入相依座標平移變換突破固定基底瓶頸（誤差下降 8.6 倍） |
| **1D Viscous Burgers** (`burgers_1d`) | `1d_spacetime` (`64×33`, 僅 14 筆標註軌跡) | Vanilla DeepONet (Low-Data) | 21,441 | **54.54%** (`0.5454`) | 少資料純監督嚴重過擬合 |
| | | PI-DeepONet (`torch.autograd` PDE) | 21,441 | **22.55%** (`0.2255`) | 於 140 筆無標註初始場加入精確 PDE 殘差，誤差減半以上 |
| | | 1D FNO (Spectral Rollout) | 57,817 | **1.27%** (`0.0127`) | 平移等變頻域譜卷積展現強大歸納偏置 |
| **2D Darcy Flow** (`darcy_2d`) | `2d` (`32×32`, 5 點有限體積稀疏求解器) | Vanilla DeepONet | 54,353 | **14.51%** (`0.1451`) | 逐點座標 MLP 難以在有限預算下捕獲高頻非均質係數場 |
| | | POD-DeepONet | 48,440 | **3.03%** (`0.0303`) | 2D POD 主空間模態顯著提升橢圓場重建精度 |
| | | 2D FNO | 481,781 | **2.31%** (`0.0231`) | 2D FFT 譜卷積在規則網格上達成最低測試誤差 |
| **2D Elliptic Interface** (`elliptic_interface_2d`) | `2d` (`32×32`, 可變圓半徑 $r_0 \in [0.35, 0.65]$, $\alpha^+ \in [10, 50]$) | Vanilla DeepONet | 54,353 | **15.62%** (`0.15617`) | 平滑 `Tanh` Trunk 跨介面強跳躍過度平滑並於 $\phi=0$ 產生環狀過衝 |
| | | IONet (Fixed $r_0=0.5$) | 108,706 | **10.92%** (`0.10921`) | 僅於 $r_0 \approx 0.5$ 精確（`0.0315`），半徑偏離時雙倍參數仍嚴重退化 |
| | | XI-DeepONet | 54,625 | **1.49%** (`0.014892`) | 水平集 $[\alpha,\phi]$ 與擴增 Trunk $(x,y,|\phi|,I_\phi)$ 跨全半徑誤差降 10.5 倍 |
| | | ELM-IONet | 6,400 | **0.41%** (`0.004134`) | 延拓投影＋雙側 QR 預條件閉式解僅耗 `1.53 s` CPU 達成最低誤差 |

---

## GitHub Pages 自動化部署（CI/CD）

本儲存庫透過 [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) 實作完整的驗證與靜態部署管線：

1. 在 GitHub 儲存庫 `albertwang1104/neural-operator-zoo` 前往 **Settings → Pages**。
2. 將 **Build and deployment → Source** 設為 **GitHub Actions**。
3. 每次推送至 `main` 分支（或於 Actions 頁面手動觸發 **workflow_dispatch**）時，工作流會於 Node 22 環境自動執行：
   - `npm ci`
   - `npm run build:corpus`（Zod + KaTeX + DAG 完整性驗證）
   - `npx tsc --noEmit`（TypeScript 嚴格型別檢查）
   - `npm test`（Vitest 全套測試）
   - `VITE_BASE_PATH=/neural-operator-zoo/ npm run build`
   - 透過 `actions/upload-pages-artifact@v3` 與 `actions/deploy-pages@v4` 自動發布至 GitHub Pages。

---

## 目錄結構（Repository Layout）

```text
neural-operator-zoo/
├── .github/workflows/deploy.yml   # GitHub Actions CI 驗證與 Pages 自動部署
├── data/
│   ├── tracks.yaml                # 7 大研究軌道定義與色票（含 interface-problems）
│   ├── edges.yaml                 # 89 條文獻演化有向邊
│   └── papers/*.yaml              # 57 篇已查證論文深度分析檔
├── docs/
│   └── research/
│       └── interface-operator-learning-survey.md  # Elliptic → Stokes 介面算子學習深度調研
├── scripts/
│   ├── build-corpus.ts            # YAML -> src/generated/corpus.json 編譯與驗證器
│   └── import_bibtex.py           # Zotero BibTeX 匯入與 arXiv/OpenAlex 補全 CLI
├── experiments/
│   ├── run_all.py                 # 5 組 CPU PDE 基準主執行器（seed=42）
│   ├── pde_*.py                   # Antiderivative / Advection / Burgers / Darcy2D / EllipticInterface2D 實作
│   └── requirements.txt           # Python 實驗與匯入環境相依表
├── public/
│   ├── data/pde/*.json            # 預計算 PDE 基準輸出與 manifest.json
│   └── schemas/pde-dataset.schema.json  # 自訂 PDE 資料集 JSON Schema
├── src/                           # React 19 + TypeScript + Tailwind v4 + React Flow 前端應用
└── tests/                         # Vitest 前端測試與 pytest Python 測試
```
