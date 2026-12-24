# Neural Operator Zoo — Design Specification

**Date:** 2026-12-24  
**Repository:** `albertwang1104/neural-operator-zoo`  
**Status:** Ready for User Approval (Builder Check Completed & Resolved)

---

## 1. Intent & Why

**Neural Operator Zoo** is a data-driven interactive knowledge base and visualization website cataloging the methods, mathematical mechanisms, and evolution of **Operator Learning**, centered on **DeepONet and its extensions**, positioned alongside major non-DeepONet neural operators (FNO, GNO, CNO, Transformer operators, and 2024–2026 Foundation Operator Models).

Researchers studying neural operators face three fragmented barriers:
1. **Macro fragmentation**: Hundreds of DeepONet extensions exist across disparate venues without a clear lineage showing *which mathematical or engineering bottleneck* each paper solves relative to Vanilla DeepONet.
2. **Meso opacity**: Papers describe architectural modifications in prose and dense notation, making it slow to see *which exact component* (Branch, Trunk, Fusion/Inner Product, Loss, Geometry encoding) changed and how basis rank $p$ or orthogonality actually impacts function approximation.
3. **Micro disconnect**: Surveys rarely connect formulas to interactive, verifiable PDE solution fields, error heatmaps, and learned basis functions.

This project unifies all three levels in a static, academic-editorial web application whose entire literature content is driven by clean, human-editable YAML files — enabling the author to add newly read papers in under 5 minutes (assisted by a Zotero BibTeX importer) while maintaining 100% verified primary citations.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Verified Literature Corpus (32–36 Papers, 1995–2026)**: Cover all 6 thematic tracks (including 2024–2026 frontiers: Foundation Operator Models, Transformer/Attention hybrids, Kolmogorov $n$-width & convergence theory, and physics/geometry extensions). Every paper's title, authors, year, venue, arXiv ID, DOI, official GitHub repo (if public), and BibTeX must be verified against primary literature APIs (arXiv / OpenAlex / publisher pages).
- **Strict Data/Code Separation**: One YAML file per paper (`data/papers/<id>.yaml`), one lineage graph file (`data/edges.yaml`), and precomputed PDE datasets (`public/data/pde/*.json`). Build-time schema, referential integrity, DAG acyclicity, and KaTeX syntax validation prevent broken content from shipping.
- **Four Cohesive Interactive Pages**:
  1. **Overview & Genealogy (`#/`)**: Interactive DAG lineage graph + Timeline mode + multi-facet filters + slide-over detail preview.
  2. **Paper Detail View (`#/paper/:id`)**: Standardized 5-section academic breakdown with sticky citation header (arXiv, DOI, official GitHub, one-click BibTeX copy), upstream/downstream lineage cards, and embedded PDE demos where linked.
  3. **Architecture Diff Studio & Interactive Math Lab (`#/studio`)**: Single-paper diff highlight against Vanilla DeepONet, side-by-side 2-paper comparison, dedicated reference architecture SVGs for non-DeepONet baselines, an interactive **Branch–Trunk Inner Product Synthesis Lab**, and the **4-PDE Benchmark Explorer**.
  4. **Comparison Matrix (`#/matrix`)**: Sortable, multi-filterable comparison table with pin-to-compare and CSV/Markdown export.
- **Authentic Precomputed Micro PDE Visualizations (4 Benchmarks)**: Reproducible, CPU-runnable Python pipeline (`experiments/`) solving and training lightweight real models on:
  1. **1D Antiderivative Operator** (Vanilla DeepONet vs POD-DeepONet vs Two-Step QR-DeepONet)
  2. **1D Linear Advection** (Vanilla DeepONet vs Shift-DeepONet / Nonlinear Decoder — illustrating the Kolmogorov $n$-width barrier)
  3. **1D Viscous Burgers' Equation** (Vanilla DeepONet vs PI-DeepONet vs FNO — illustrating physics-informed residual regularization vs spectral convolution)
  4. **2D Darcy Flow** (Vanilla DeepONet vs POD-DeepONet vs FNO — 2D permeability input, ground truth, prediction, absolute error heatmap, and top-$k$ 2D Trunk/POD spatial basis modes)
  All exported into a documented JSON Schema so the user can later drop in their own research lab's experiment outputs without modifying frontend code.
- **Low-Maintenance 5-Minute Authoring Workflow**: Python CLI (`scripts/import_bibtex.py`) parses Zotero-exported `.bib`, queries arXiv/OpenAlex to enrich verified metadata, and writes a ready-to-edit `data/papers/<id>.yaml` skeleton.
- **Distill.pub / Nature Academic Editorial Aesthetic**: Warm paper light mode (`#FAF8F4`) with crisp serif headings, readable Traditional Chinese + English technical typography, low-saturation 6-track academic palette, plus a full dark mode toggle (`#111317`).
- **Zero-Friction Static Deployment**: GitHub Actions workflow builds, validates, tests, and deploys automatically to GitHub Pages (`albertwang1104/neural-operator-zoo`).

### Non-Goals
- No backend API server, database, authentication, or user-generated submissions.
- No live in-browser neural network training or WebGPU/ONNX inference (all PDE predictions and basis decompositions are precomputed offline in Python and loaded as static JSON).
- No multi-language i18n toggle in v1: UI and commentary are in Traditional Chinese (`zh-TW`), while proper technical terms, mathematical notation, original paper titles, author names, and BibTeX remain in English.
- No hosting of copyrighted paper PDFs (always link directly to arXiv / DOI / official repositories).

### Anti-Goals (Failure Modes to Strictly Avoid)
- **Hallucinated citations**: Even a single fabricated arXiv ID, DOI, wrong publication year, or dead invented GitHub link destroys academic credibility.
- **Fake "decorative" PDE plots**: Error heatmaps and basis modes must come from real numerical solvers and trained/fitted models in `experiments/`, never arbitrary synthetic sine waves pretending to be trained model errors.
- **Heavy, off-brand dashboard UI**: Avoid bloated 3MB+ chart libraries with generic dark-neon defaults that clash with academic reading comfort or cause sluggish slider updates.
- **Hardcoded paper arrays in React**: Adding a 37th paper must only require adding a YAML file (and optional edge entries), never editing `.tsx` source code.

---

## 3. Technical Constraints

- **Hosting & Routing**: Static deployment to GitHub Pages at subpath `/neural-operator-zoo/`. Vite `base` must be configured via environment variable (`VITE_BASE_PATH`, defaulting to `/neural-operator-zoo/` in production builds and `/` in local dev). Use **`HashRouter`** (`react-router-dom`) so every deep link (`/#/paper/lu2021deeponet`, `/#/studio?paper=wang2021pideeponet&compare=lu2022pod`) works reliably on GitHub Pages, local `vite preview`, and static mirrors without 404 refresh issues.
- **Execution Environment**: Linux CPU-only environment (Node 22, Python 3.12, no GPU). The Python PDE experiment suite must use CPU PyTorch + NumPy + SciPy with pinned seeds and compact architectures so a full end-to-end regeneration finishes in under ~5 minutes on CPU while faithfully reproducing the qualitative and quantitative physical behaviors of each operator family.
- **Bundle & Performance**: Keep initial JS payload lean by lazy-loading PDE JSON datasets on demand (`fetch(`${import.meta.env.BASE_URL}data/pde/${id}.json`)`) and rendering 2D heatmaps / 1D interactive curves with a lightweight dedicated Canvas/SVG scientific plotting module (60fps slider response).

---

## 4. Approaches Considered & Selected

| Approach | Summary | Pros | Trade-offs |
|---|---|---|---|
| **Approach A (Selected)** | **Vite + React 19 + TypeScript (Static SPA)** + `@xyflow/react` + `dagre` + KaTeX + Custom SVG Architecture Diagrams + Custom Lightweight Canvas/SVG Scientific Plotter + Build-Time YAML/Zod Compiler | Seamless cross-page shared state (DAG → Detail → 2-Paper Diff → Matrix); minimal bundle size; 60fps $p$-slider interaction; 100% cohesive Distill.pub light/dark visual polish; frictionless GitHub Pages deploy | Client-rendered SPA (less out-of-the-box static HTML SEO per paper page than SSG) |
| **Approach B** | **Astro 5 (SSG)** + React Islands | Pre-rendered static HTML per paper page; strong SEO; minimal JS on pure reading pages | 3 of 4 primary pages plus embedded PDE panels are heavy React interactive islands; sharing filter/compare/search/theme state across islands adds boilerplate and subpath integration complexity |
| **Approach C** | **Vite + React + TypeScript** + **Plotly.js / ECharts** | Out-of-the-box scientific toolbar (box zoom, hover, PNG save) | Plotly adds 1–3.5MB bundle overhead; default styling clashes with academic editorial typography and light/dark theming |

**Decision:** User selected **Approach A**.

---

## 5. System Architecture & Repository Layout

```text
neural-operator-zoo/
├── .github/workflows/
│   └── deploy.yml                  # Build-time validation, tests, Vite build, GitHub Pages deploy
├── data/
│   ├── tracks.yaml                 # 6 thematic track definitions (id, titleZh, titleEn, color, description)
│   ├── edges.yaml                  # Directed lineage edges (source, target, relation, label)
│   └── papers/
│       └── <paper-id>.yaml         # 1 YAML file per paper (32–36 files)
├── experiments/                    # Reproducible CPU Python PDE benchmark & export pipeline
│   ├── requirements.txt            # numpy, scipy, torch (cpu), pyyaml, bibtexparser
│   ├── common.py                   # Seed control, grid helpers, MLP/POD/QR/FNO/Shift models, JSON exporter
│   ├── pde_antiderivative.py       # 1D Antiderivative: Vanilla vs POD vs Two-Step QR (+ basis export)
│   ├── pde_advection.py            # 1D Linear Advection: Vanilla vs Shift-DeepONet (+ n-width / basis export)
│   ├── pde_burgers.py              # 1D Viscous Burgers: Vanilla vs PI-DeepONet vs FNO (1D space-time)
│   ├── pde_darcy2d.py              # 2D Darcy Flow: Vanilla vs POD-DeepONet vs FNO (+ 2D basis modes)
│   └── run_all.py                  # Runs all 4 benchmarks -> public/data/pde/*.json + manifest.json
├── scripts/
│   ├── build-corpus.ts             # Validates tracks/papers/edges with Zod, DAG check, KaTeX check -> src/generated/corpus.json
│   └── import_bibtex.py            # Zotero .bib -> arXiv/OpenAlex lookup -> scaffolds data/papers/<id>.yaml
├── public/
│   └── data/pde/                   # Precomputed static JSON files (checked into repo for zero-GPU static hosting)
│       ├── manifest.json
│       ├── antiderivative_1d.json
│       ├── advection_1d.json
│       ├── burgers_1d.json
│       └── darcy_2d.json
├── src/
│   ├── generated/corpus.json       # Auto-generated at build time from data/ (gitignored or regenerated on build)
│   ├── types/                      # Shared TypeScript interfaces for Corpus, Paper, Edge, PdeDataset
│   ├── components/
│   │   ├── layout/                 # Academic Header, CommandSearchModal (⌘K), ThemeToggle, Footer
│   │   ├── math/                   # KaTeXBlock & KaTeXInline (cached render + error boundary)
│   │   ├── genealogy/              # React Flow DAG Canvas, Custom PaperNode, TimelineView, SlideOverDrawer
│   │   ├── studio/                 # VanillaDeepONetBlueprintSVG, NonDeepONetDiagrams (FNO/GNO/CNO/Transformer/Foundation), SideBySideDiff, BranchTrunkLab
│   │   ├── pde/                    # ScientificCanvas2D (Viridis/Inferno/RdBu_r, synchronized crosshair, colorbar, PNG export), ScientificPlot1D, PdeBenchmarkExplorer
│   │   └── matrix/                 # Sortable ComparisonTable, PinCompareBar, ExportCSVMarkdown
│   ├── pages/
│   │   ├── OverviewPage.tsx        # Page 1: Genealogy DAG + Timeline + Directory Grid
│   │   ├── PaperDetailPage.tsx     # Page 2: Paper Detail View
│   │   ├── StudioPage.tsx          # Page 3: Architecture Diff Studio + Branch-Trunk & PDE Lab
│   │   └── MatrixPage.tsx          # Page 4: Comparison Matrix
│   ├── styles/                     # Editorial CSS variables (light/dark paper tokens, typography, KaTeX tuning)
│   └── App.tsx
└── docs/superpowers/specs/
    └── 2026-12-24-neural-operator-zoo-design.md
```

---

## 6. Literature Taxonomy & Verified Corpus Roster (34 Papers)

The corpus is organized into **6 thematic tracks** around the canonical DeepONet equation:
$$\mathcal{G}(u)(y) = \sum_{k=1}^{p} b_k(u)\,\tau_k(y) + b_0$$

| Track ID | 中文名稱 | English Name | Academic Accent (Light / Dark) | Planned Count |
|---|---|---|---|---|
| `foundation-theory` | 理論與基礎架構 | Theory & Foundations | `#2B5B84` / `#7CB4E8` (Slate Blue) | 6 |
| `physics-weak` | 物理資訊與弱形式 | Physics-Informed & Weak Form | `#2E6F5E` / `#6AD0B4` (Deep Pine) | 5 |
| `basis-nwidth` | 基底表達與 n-width 突破 | Basis Expressivity & n-Width | `#9C4A2D` / `#F09673` (Terracotta) | 6 |
| `multi-uq` | 多輸入、多保真與 UQ | Multi-Input, Multi-Fidelity & UQ | `#6D4C91` / `#B99CE0` (Muted Plum) | 5 |
| `geometry-hybrid` | 幾何適應與混合架構 | Geometry-Aware & Hybrids | `#9E6B1E` / `#EAB866` (Ochre Amber) | 5 |
| `operator-baselines` | 算子學習對照與基礎模型 | Operator Baselines & Foundation Models | `#4A5568` / `#A0AEC0` (Graphite) | 7–9 |

### Target Paper Roster (34–36 Papers — Every Entry Verified via arXiv/OpenAlex Before Finalizing YAML)
1. **Theory & Foundations (6)**
   - Chen & Chen (1995) — *Universal Approximation to Nonlinear Operators by Neural Networks* (IEEE TNN)
   - Lu, Jin, Pang, Zhang & Karniadakis (2021, arXiv 2019) — *Learning nonlinear operators via DeepONet* (Nature Machine Intelligence)
   - Wang, Wang & Perdikaris (2022) — *Improved architectures and training algorithms for deep operator networks* (Modified DeepONet, JMLR/JCP)
   - Lanthaler, Mishra & Karniadakis (2022) — *Error estimates for DeepONets: a deep learning framework in infinite dimensions* (Transactions of Mathematics and Its Applications)
   - Kovachki, Li, Liu, Azizzadenesheli, Bhattacharya, Stuart & Anandkumar (2023) — *Neural Operator: Learning Maps Between Function Spaces with Applications to PDEs* (JMLR)
   - Deng, Shin, Lu, Zhang & Karniadakis (2022) — *Approximation rates of DeepONets for learning operators arising from advection-diffusion equations* (Neural Networks)
2. **Physics-Informed & Weak Form (5)**
   - Wang, Wang & Perdikaris (2021) — *Learning the solution operator of parametric partial differential equations with physics-informed DeepONets* (Science Advances, PI-DeepONet)
   - Goswami, Yin, Yu & Karniadakis (2022) — *A physics-informed variational DeepONet for predicting crack path in quasi-brittle materials* (CMAME, V-DeepONet)
   - Cai, Wang, Lu, Zaki & Karniadakis (2021) — *DeepM&Mnet: Inferring the electroconvection multiphysics fields based on operator approximation by neural networks* (JCP, coupled DeepONet building blocks)
   - Mandl, Öhman, et al. / Cho et al. (2024/2025) — *Separable DeepONet* (factorized physics-informed operator evaluation — exact verified paper to be confirmed via arXiv)
   - Heinlein / Moseley / Domain-Decomposition DeepONet (e.g., *Domain decomposition for DeepONets* / *FB-DeepONet* or *Variational/Weak-form DeepONet* — exact canonical verified paper to be confirmed via arXiv)
3. **Basis Expressivity & n-Width Breakthroughs (6)**
   - Lu, Meng, Cai, Mao, Goswami, Zhang & Karniadakis (2022) — *A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data* (CMAME — introduces **POD-DeepONet** & F-DeepONet comparison)
   - Lee & Shin (2024, arXiv 2023) — *Two-step training of DeepONets* (QR / SVD orthogonalization of Trunk basis)
   - Hadorn (2022) — *Shift-DeepONet: Extending Deep Operator Networks for Discontinuous Output Functions* (ETH Zürich / arXiv)
   - Seidman, Kissas, Perdikaris & Pappas (2022) — *NOMAD: Nonlinear Manifold Decoders for Operator Learning* (NeurIPS)
   - Kontolati, Goswami, Karniadakis & Shields (2024) — *Learning nonlinear operators in latent spaces for real-time predictions of complex dynamics in physical systems* (Nature Communications, Latent-DeepONet)
   - Zhang, Belbute-Peres et al. / Zhang, Meng, Karniadakis (2023) — *BelNet: Basis Enhanced Learning, a Mesh-Free Neural Operator* (Proc. R. Soc. A)
4. **Multi-Input, Multi-Fidelity & UQ (5)**
   - Jin, Meng & Lu (2022) — *MIONet: Learning multiple-input operators via tensor product* (SIAM J. Sci. Comput.)
   - Howard, Perego, Karniadakis & Stinis (2023) — *Multifidelity Deep Operator Networks for Data-Driven and Physics-Informed Problems* (JCP, MF-DeepONet)
   - Lin, Goswami, Li, Meng, Karniadakis (2023) — *B-DeepONet / Learning diverse multiscale operators with Bayesian DeepONet* (exact verified Bayesian DeepONet paper: Lin et al. 2023 or Garg et al. 2022 — verify canonical arXiv/DOI)
   - Pickering, Guth, Karniadakis & Sapsis (2022) — *Discovering and forecasting extreme events via active learning in neural operators* (Nature Computational Science, DeepONet ensemble UQ & active learning)
   - Goswami, Kontolati, Shields & Karniadakis (2022) — *Deep transfer operator learning for partial differential equations under conditional shift* (Nature Machine Intelligence)
5. **Geometry-Aware & Hybrid Architectures (5)**
   - He, Koric, Kushwaha, Park, Abueidda & Jasiuk (2024) — *Geom-DeepONet: A point-cloud-based deep operator network for field predictions on 3D parameterized geometries* (CMAME)
   - Zhu, Feng, Lin & Lu (2023) — *Fourier-DeepONet: Fourier-enhanced deep operator networks for full waveform inversion with improved accuracy, generalizability, and robustness* (CMAME)
   - Di Leoni, Lu, Meneveau, Karniadakis & Zaki (2023) — *Neural operator prediction of linear instability waves in high-speed boundary layers* / *U-DeepONet* (verify canonical U-DeepONet / Graph-DeepONet paper via arXiv)
   - Sun / Park / Graph-DeepONet (canonical verified Graph-DeepONet paper for unstructured meshes via arXiv/OpenAlex)
   - Transformer-DeepONet / Attention-enhanced DeepONet (e.g., *DeepONet with Attention / Cross-Attention* — canonical verified 2023–2025 paper such as *FedFormer / FED-DeepONet / Attention-DeepONet / G-DeepONet* via arXiv/OpenAlex)
6. **Operator Learning Baselines & Foundation Models (8–9)**
   - Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart & Anandkumar (2020) — *Neural Operator: Graph Kernel Network for Partial Differential Equations* (GNO)
   - Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart & Anandkumar (2021) — *Fourier Neural Operator for Parametric Partial Differential Equations* (ICLR, FNO)
   - Raonić, Molinaro, De Ryck, Rohner, Bartolucci, Alaifari, Mishra & de Bézenac (2023) — *Convolutional Neural Operators for robust and accurate learning of PDEs* (NeurIPS, CNO)
   - Li, Meidani & Barati Farimani (2023) — *Transformer for Partial Differential Equations' Operator Learning* (TMLR, OFormer)
   - Hao, Wang, Su, Ying, Dong, Liu, Cheng, Song & Zhu (2023) — *GNOT: A General Neural Operator Transformer for Operator Learning* (ICML)
   - Wu, Luo, Wang, Wang & Long (2024) — *Transolver: A Fast Transformer Solver for PDEs on General Geometries* (ICML)
   - Yang, Liu, Meng & Osher (2023) — *In-Context Operator Learning with Data Prompts for Differential Equation Problems* (PNAS, ICON)
   - Hao, Su, Liu, Berner, Ying, Su, Anandkumar, Song & Zhu (2024) — *DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE Pre-Training* (ICML)
   - Herde, Raonić, Rohner, Käppeli, Molinaro, de Bézenac & Mishra (2024) — *Poseidon: Efficient Foundation Models for PDEs* (NeurIPS)
   - Liu, Sun, He, Pinney, Zhang & Schaeffer (2024) — *PROSE: Predicting Multiple Operators and Symbolic Expressions using Multimodal Transformers* (Neural Networks / NeurIPS)

> **Verification & Full-Text Extraction Policy**: During Phase 1, every entry above will be queried via `literature-search-arxiv` / `literature-search-openalex` / web verification, AND for every open-access paper (arXiv PDF/HTML/LaTeX source or open-access journal), we will retrieve full text to extract **exact verified equations and quantitative benchmark numbers** (`benchmarks[].result`, recording exact table/section provenance in `benchmarks[].source`). Only for strictly paywalled papers with no open-access preprint or pure theoretical papers without empirical error tables will `benchmarks[].result` be marked `"N/A (Paywalled)"` or `"N/A (Theoretical)"` with qualitative notes. Zero guessed or unverified numbers or citations enter `data/papers/*.yaml`.

---

## 7. Data Schemas

### 7.1 Paper YAML Schema (`data/papers/<id>.yaml`)
```yaml
id: wang2021pideeponet                  # Unique slug (matches filename & BibTeX key convention)
shortName: PI-DeepONet                  # Short badge label for DAG nodes & matrix
title: "Learning the solution operator of parametric partial differential equations with physics-informed DeepONets"
authors:
  - Sifan Wang
  - Hanwen Wang
  - Paris Perdikaris
year: 2021
venue: "Science Advances"
track: physics-weak                     # Must match an id in data/tracks.yaml
tags:
  - physics-informed
  - autodiff
  - data-efficient
  - residual-loss
links:
  arxiv: "https://arxiv.org/abs/2103.10974"
  doi: "https://doi.org/10.1126/sciadv.abi8605"
  code: "https://github.com/PredictiveIntelligenceLab/Physics-informed-DeepONets"
  project: null
bibtex: |
  @article{wang2021learning,
    title={Learning the solution operator of parametric partial differential equations with physics-informed DeepONets},
    author={Wang, Sifan and Wang, Hanwen and Perdikaris, Paris},
    journal={Science Advances},
    volume={7},
    number={40},
    pages={eabi8605},
    year={2021}
  }
summary: "將 PINN 的自動微分物理殘差損失引入 DeepONet，使其無需大量成對數值模擬資料即可學習參數化 PDE 解算子。"
problemBackground: |
  Vanilla DeepONet 屬於純資料驅動監督學習，對每個輸入函數都需要高成本的數值求解器產生大量成對 (u, G(u)) 標註，且預測結果無法保證滿足底層物理控制方程。
mathFormulation:
  equation: "\\mathcal{L}(\\theta) = \\mathcal{L}_{\\text{operator}}(\\theta) + \\lambda \\mathcal{L}_{\\text{physics}}(\\theta), \\quad \\mathcal{L}_{\\text{physics}} = \\frac{1}{NQ}\\sum_{i,j} \\left|\\mathcal{N}[\\mathcal{G}_\\theta(u^{(i)})](y_j) - f(y_j)\\right|^2"
  explanation: "透過對 Trunk Net 座標輸入 y 進行自動微分計算高階導數，將 PDE 殘差與邊界/初始條件直接加入損失函數。"
architectureDiff:
  family: deeponet                      # deeponet | fno | gno | cno | transformer | foundation
  baseDiagram: deeponet                 # deeponet (6-block diff engine, incl. DeepONet hybrids) | fno | gno | cno | transformer | foundation (clickable reference schematics)
  # Required when baseDiagram == 'deeponet'; optional for non-DeepONet reference schematics:
  # Allowed block IDs for DeepONet blueprint: input | branch | trunk | fusion | loss | geometry
  modifiedBlocks:
    - trunk                             # Requires smooth activations (tanh/SiLU) for AD
    - loss                              # Adds PDE residual + BC/IC physics loss
  vanillaFormula: "\\mathcal{L}(\\theta) = \\frac{1}{NP}\\sum_{i,j} \\|\\mathcal{G}_\\theta(u^{(i)})(y_j) - \\mathcal{G}(u^{(i)})(y_j)\\|^2"
  variantFormula: "\\mathcal{L}(\\theta) = \\mathcal{L}_{\\text{IC/BC}}(\\theta) + \\lambda \\|\\mathcal{N}_y[\\sum_k b_k(u)\\tau_k(y)]\\|^2"
  blockAnnotations:
    trunk:
      changeType: modified              # added | modified | replaced
      title: "Trunk 座標自動微分支援"
      delta: "需採用光滑可微激活函數（如 tanh）以計算 ∂_y, ∂_yy 等 PDE 微分算子。"
    loss:
      changeType: added
      title: "物理殘差損失項 L_physics"
      delta: "引入配點（collocation points）上的控制方程殘差，大幅降低成對監督資料需求。"
  # Optional for non-DeepONet baselines: structured contrast against DeepONet's Branch-Trunk paradigm
  deeponetContrast: null
theoryGuarantees: "沿用 DeepONet 通用逼近性質；透過物理正則化改善低資料區間與外推區間的泛化誤差，但高頻/強非線性 PDE 仍受限於最佳化病態（stiff gradients）。"
benchmarks:
  - pde: "1D Burgers' Equation"
    metric: "Relative L2 Error"
    result: "1.38%"                     # Extracted from verified full text, or "N/A (Paywalled)" / "N/A (Theoretical)"
    source: "Table/Section ref in arXiv full text"
    notes: "僅用初始/邊界條件與 PDE 殘差訓練"
limitations:
  - "每個訓練步需對 Trunk 進行多次自動微分，計算與記憶體開銷高於純資料 DeepONet。"
  - "多項損失權重（IC/BC vs Residual）平衡不易，面對強對流或奇異點易收斂困難。"
extensions:
  - "Modified DeepONet（引入編碼器門控改善梯度流）"
  - "Variational DeepONet（改用能量/弱形式降低導數階數）"
  - "Separable DeepONet（加速配點殘差計算）"
matrixAttributes:
  inputRepresentation: "Fixed sensors"
  discretizationInvariant: "Query-only"   # Yes | Query-only | Mesh-dependent | Token-based
  complexGeometry: "Moderate"             # Native | Moderate | Limited
  physicsInformed: true
  multiInput: false
  uqSupport: false
  dataRequirement: "Low / Zero interior"  # High | Medium | Low / Zero interior | Pretrain + Few-shot
  complexity: "O(N_c · AD_cost)"
  primaryPdes:
    - "Burgers"
    - "Advection"
    - "Reaction-Diffusion"
    - "Eikonal"
pdeDemoIds:
  - burgers_1d
```

### 7.2 Lineage Edges Schema (`data/edges.yaml`)
```yaml
edges:
  - source: chen1995universal
    target: lu2021deeponet
    relation: extends                   # extends | replaces_trunk | adds_physics | overcomes_nwidth | generalizes | hybrids_with | contrasts_with | foundation_evolution
    label: "從淺層 UAT 推廣至深度 Branch–Trunk 架構"
  - source: lu2021deeponet
    target: wang2021pideeponet
    relation: adds_physics
    label: "加入自動微分 PDE 殘差損失"
```
Build-time validation rules (`scripts/build-corpus.ts`):
- Every `track` exists in `data/tracks.yaml`.
- Every `source` and `target` in `data/edges.yaml` exists in `data/papers/*.yaml`.
- Directed edges form a strict **DAG** (cycle detection via Kahn's algorithm — fails build on cycle).
- Every KaTeX expression in `mathFormulation.equation`, `vanillaFormula`, and `variantFormula` parses cleanly via `katex.renderToString(..., { throwOnError: true })`.
- Every `links.arxiv` / `links.doi` / `links.code` (when non-null) passes URL format validation.

### 7.3 Precomputed PDE Dataset Schema (`public/data/pde/<problem_id>.json`)
Designed to be completely model-agnostic and future-proof so the user can export their own research results in the same format:
```json
{
  "id": "darcy_2d",
  "dimension": "2d",
  "title": "2D Darcy Flow",
  "titleZh": "二維達西流（2D Darcy Flow）",
  "equation": "-\\nabla \\cdot (a(x,y)\\nabla u(x,y)) = f(x,y), \\quad (x,y)\\in (0,1)^2",
  "description": "比較 Vanilla DeepONet、POD-DeepONet 與 FNO 在 2D 滲透率場映射到壓力場上的表現與誤差分布。",
  "relatedPaperIds": ["lu2021deeponet", "lu2022comprehensive", "li2021fno"],
  "grid": {
    "x": [0.0, "..."],
    "y": [0.0, "..."],
    "xLabel": "x",
    "yLabel": "y"
  },
  "models": [
    {
      "id": "vanilla_deeponet",
      "name": "Vanilla DeepONet",
      "paperId": "lu2021deeponet",
      "meanRelL2": 0.0482,
      "params": 45200,
      "color": "#2B5B84"
    }
  ],
  "samples": [
    {
      "id": "sample_0",
      "label": "Smooth Multi-Mode Permeability #1",
      "inputLabel": "Permeability a(x,y)",
      "outputLabel": "Pressure u(x,y)",
      "input": [[1.2, "..."]],
      "groundTruth": [[0.0, "..."]],
      "predictions": {
        "vanilla_deeponet": {
          "pred": [[0.0, "..."]],
          "absError": [[0.0, "..."]],
          "relL2": 0.0451
        }
      },
      "basisDecomposition": {
        "vanilla_deeponet": {
          "bias": 0.0012,
          "branchCoeffs": [0.84, -0.32, "..."],
          "relL2ByRank": [0.31, 0.18, "..."]
        }
      }
    }
  ],
  "sharedBasisModes": {
    "pod_deeponet": {
      "label": "POD Spatial Modes τ_k(x,y)",
      "modes": [[[0.01, "..."]]]
    }
  }
}
```
*(For 1D problems like `antiderivative_1d` and `advection_1d`, `dimension: "1d"`, `input`/`groundTruth`/`pred` are 1D arrays `number[]`, and `basisDecomposition` includes full per-rank `branchCoeffs` and `trunkModes` so the frontend computes $\hat{G}_p(u)(y) = b_0 + \sum_{k=1}^p b_k(u)\tau_k(y)$ interactively at 60fps for any user-selected $p$! For 1D Burgers, `dimension: "1d_spacetime"` provides both full 2D $(x, t)$ spatiotemporal heatmaps and interactive time-slice 1D curves $u(x, t^*)$!)*

---

## 8. Page-by-Page UX & Visual Design

### Visual System (Distill.pub / Nature Editorial Aesthetic)
- **Light Mode (Default)**: Warm archival paper canvas (`#FAF8F4`), crisp elevated cards (`#FFFFFF`), warm hairline borders (`#E4DFD5`), primary ink (`#1A1D21`), secondary ink (`#57606A`).
- **Dark Mode (Toggleable, persisted in `localStorage`)**: Deep slate ink canvas (`#111317`), surface cards (`#181C22`), subtle borders (`#2A303B`), warm off-white text (`#E8E6E1`).
- **Typography**: Editorial serif (`Newsreader` / `Source Serif 4` / `Noto Serif TC` via Google Fonts with system fallback) for headings & paper titles; clean sans (`Inter` / `Noto Sans TC`) for body prose and UI; `JetBrains Mono` for BibTeX, equations metadata, and numeric error metrics.
- **Global Navigation**: Minimal top bar with wordmark, 4 route links (`全景演化` / `架構拆解與實驗室` / `比較矩陣` / `文獻目錄`), `⌘K` instant fuzzy search modal (searches title, shortName, authors, tags, PDEs), and theme toggle.

### Page 1: 全景演化頁 (`#/`)
- Compact editorial header introducing the operator learning landscape and the core DeepONet decomposition $\mathcal{G}(u)(y) = \sum_{k=1}^p b_k(u)\tau_k(y) + b_0$, plus corpus summary counters.
- **Filter Toolbar**: 6 track color pills (multi-toggle), quick filter switches (`Physics-Informed`, `複雜幾何`, `有官方 Repo`, `含 PDE 實證`), year range filter (`1995–2026`), and 3 view switchers:
  - **系譜圖（DAG）**: Interactive `@xyflow/react` canvas with `dagre` left-to-right chronological layout, zoom/pan/minimap/fit-view controls, hover-highlight of upstream/downstream ancestry path, and color-coded edge relation legends.
  - **時間軸（Timeline）**: Clean horizontal/vertical chronological eras (`1995 理論奠基` → `2019–2021 DeepONet 與 FNO 誕生` → `2022–2023 基底/幾何/物理全面擴展` → `2024–2026 基礎算子模型與跨 PDE 統一`).
  - **文獻目錄（Directory Grid）**: Filterable academic index cards for rapid browsing.
- **Slide-Over Preview Drawer**: Clicking any node/card opens a non-destructive right drawer with abstract summary, key KaTeX equation, modified architecture badges, upstream/downstream links, and direct actions (`閱讀深度解析` → `#/paper/:id`, `在 Diff Studio 中拆解` → `#/studio?paper=:id`).

### Page 2: 論文詳情頁 (`#/paper/:id`)
- **Sticky Citation Header**: Track badge, paper title, author list, venue & year, verified external links (`arXiv`, `DOI`, `GitHub Code`), **One-Click Copy BibTeX** button (with toggleable raw BibTeX preview), and `在 Diff Studio 開啟` button.
- **Structured 5-Section Editorial Layout** (optimal ~72ch reading measure):
  1. **問題背景與核心痛點**
  2. **數學公式與架構改動** (KaTeX display block + visual pill summary of modified components)
  3. **理論保證（收斂率 / n-width / 逼近界）**
  4. **Benchmark PDEs 與量化表現** (clean academic booktabs-style table + automatic embedded interactive PDE widget whenever `pdeDemoIds` is linked!)
  5. **限制與後續延伸**
- **Lineage Footer**: Clickable cards for all incoming (`上游奠基`) and outgoing (`下游延伸`) papers from `edges.yaml`.

### Page 3: 架構拆解頁 (`#/studio`)
Split into two deeply linked interactive studios (selectable via prominent top studio switcher, deep-linkable via URL query params):
- **Studio A: Architecture Diff & Side-by-Side Comparison**
  - Paper A selector (searchable dropdown grouped by track) + toggleable **雙篇並排對比（Compare Mode）** for Paper B.
  - **Interactive Vanilla DeepONet 6-Block Diff Engine SVG**: Covers all DeepONet variants AND DeepONet hybrids (`Fourier-DeepONet`, `Graph-DeepONet`, `Transformer-DeepONet`, `Geom-DeepONet`, etc.) on 6 semantic zones (`input` → `branch`, `Query y` → `trunk`, `fusion`, `loss`, `geometry`). Selecting any DeepONet variant highlights modified/replaced/added blocks with color-coded badges, animated signal lines, clickable block explanations, and a **Vanilla vs Variant KaTeX formula diff card**.
  - **5 Interactive Clickable Non-DeepONet Reference Schematics**: Selecting a paper from `operator-baselines` renders its dedicated canonical architecture SVG — **FNO** (Lift $P$ → FFT → Spectral Conv $R_\phi$ + Local Skip $W$ → IFFT → Project $Q$), **GNO** (Graph construction → Message-passing kernel integral), **CNO** (Up/Down bandlimited encoder-decoder), **Transformer Operators** (OFormer/GNOT/Transolver cross-attention / physics-attention slices), or **Foundation Operators** (Multi-PDE prompt/pretraining tokens). Each module block is clickable to inspect its mathematical role and displays a structured contrast panel comparing it against DeepONet's Branch–Trunk paradigm (`deeponetContrast`).
- **Studio B: Branch–Trunk 內積合成實驗室 & 4-PDE 實證展示**
  - **Interactive Branch–Trunk Synthesis Sandbox**:
    - Problem toggle: **1D Antiderivative** (`MLP Trunk` vs `POD Basis` vs `Two-Step QR Orthogonalized`) and **1D Advection** (`Vanilla Linear Inner Product` vs `Shift-DeepONet / Nonlinear Decoder` to visually prove the $n$-width limitation on moving shocks/fronts).
    - Live **Rank $p$ Slider** ($p = 1 \dots P$): Instantaneous 60fps plot of Ground Truth $G(u)(y)$ vs truncated reconstruction $\hat{G}_p(u)(y) = b_0 + \sum_{k=1}^p b_k(u)\tau_k(y)$, pointwise residual curve, interactive $b_k(u)$ weight bar chart (hover/click a bar $k$ to highlight basis function $\tau_k(y)$!), and rank-$p$ relative $L^2$ error convergence curve.
  - **4-PDE Benchmark Explorer & Dual-Track Custom Dataset Loader** (dynamically populated from `public/data/pde/manifest.json` — default tabs: `1D Antiderivative`, `1D Advection`, `1D Viscous Burgers`, `2D Darcy Flow`):
    - **Static Repo Drop-In**: Adding a new JSON to `public/data/pde/` and registering it in `manifest.json` automatically renders a new PDE tab with zero frontend code changes.
    - **Client-Side Drag-and-Drop Local JSON Loader**: An inline `"載入本地實驗 JSON"` dropzone/button lets the researcher load their own freshly exported PDE JSON directly in the browser on the live GitHub Pages site (without committing to Git first). Runs client-side Zod schema validation, surfaces actionable field-level error messages if malformed, and mounts the dataset as a temporary `"本地預覽"` tab alongside the built-in benchmarks (plus a downloadable JSON Schema template).
    - Test sample picker + model comparison toggle.
    - Custom Canvas/SVG scientific plots with **Viridis / Inferno / RdBu_r** colormaps, shared value-range colorbars for Ground Truth vs Prediction, **synchronized crosshair hover coordinates & exact numeric readouts** across all panels, 1D time-slice scrubber for 1D Burgers $(x, t)$, PNG export button, and a **2D Trunk / POD Spatial Basis Modes Gallery** for 2D Darcy Flow.

### Page 4: 橫向比較矩陣 (`#/matrix`)
- Full-width sortable, filterable academic matrix covering all 34+ papers across 10 structured attributes (`方法與年份`, `主線`, `輸入表示`, `解析度無關性`, `複雜幾何`, `物理約束`, `多輸入`, `UQ`, `資料需求`, `複雜度 / 主要 PDEs`).
- Search box, multi-track filter, boolean attribute filters, column show/hide toggle.
- **Pin-to-Compare Drawer**: Pin 2–4 papers to inspect them side-by-side or jump straight to Studio A Compare Mode (when 2 papers are pinned).
- **Export**: One-click export filtered table to **CSV** or **GitHub Markdown Table** for paper drafts / slides.

---

## 9. Python Experiment & Authoring Pipeline

### 9.1 Reproducible CPU PDE Pipeline (`experiments/`)
All 4 benchmarks run cleanly on CPU via `python experiments/run_all.py`, use fixed random seeds (`seed=42`), real numerical solvers, and compact PyTorch/NumPy models:
1. **1D Antiderivative** ($s'(x) = u(x), s(0)=0$ on $x \in [0,1]$, GRF inputs integrated via high-order Simpson/cumulative quadrature): Trains Vanilla DeepONet, POD-DeepONet (exact SVD trunk from training outputs), and Two-Step QR-DeepONet (QR orthogonalized trunk + closed-form/fine-tuned branch). Exports 5 test samples + full rank-$p$ ($p=1\dots 16$) basis decomposition.
2. **1D Linear Advection** ($u_t + c u_x = 0$ evaluated at $t=0.5$ with localized Gaussian/step-like pulses of varying shift/width, demonstrating slow Kolmogorov $n$-width decay): Trains Vanilla DeepONet (linear inner product) vs Shift-DeepONet (branch predicts trunk coordinate shift/scale parameters $\alpha(u), \beta(u)$ feeding $\tau_k(\alpha y + \beta)$). Exports 5 test samples + rank-$p$ curves clearly contrasting Vanilla linear superposition ringing vs Shift-DeepONet sharp tracking.
3. **1D Viscous Burgers' Equation** ($u_t + u u_x = \nu u_{xx}$ on $x \in [0,1], t \in [0,1], \nu=0.01/\pi$ or $0.05$, solved accurately via Crank-Nicolson / pseudo-spectral RK4): Trains data-limited Vanilla DeepONet, PI-DeepONet (with exact autograd PDE residual loss $\partial_t \hat{u} + \hat{u}\partial_x \hat{u} - \nu \partial_{xx}\hat{u}$), and 1D FNO. Exports 4 test samples with full $(x, t)$ grids (e.g. $64 \times 33$) for both spatiotemporal heatmaps and interactive time-slice curves.
4. **2D Darcy Flow** ($-\nabla \cdot (a(x,y)\nabla u(x,y)) = 1$ on $(0,1)^2$, Dirichlet BC $u|_{\partial\Omega}=0$, solved via 2D 5-point finite-volume/finite-difference sparse linear solver `scipy.sparse.linalg.spsolve` on $32\times 32$ grid): Trains Vanilla DeepONet, POD-DeepONet, and 2D FNO. Exports 4 test samples with $a(x,y)$, $u(x,y)$, $\hat{u}(x,y)$, $|u-\hat{u}|$, relative $L^2$ errors, plus top-8 2D POD spatial basis modes and top-8 learned Vanilla Trunk modes.

### 9.2 Zotero BibTeX Importer (`scripts/import_bibtex.py`)
```bash
python scripts/import_bibtex.py path/to/zotero_export.bib \
  --track basis-nwidth \
  --enrich \
  --out data/papers/
```
- Parses `.bib` via `bibtexparser`, derives clean slug (`<firstauthor><year><keyword>`), preserves raw BibTeX verbatim.
- With `--enrich`, queries arXiv API and OpenAlex API (gracefully degrading if offline) to auto-fill verified arXiv URL, DOI, venue, and abstract.
- Skips already-existing IDs unless `--force` is passed, and prints a concise checklist of TODO fields (`summary`, `mathFormulation`, `architectureDiff`, `edges.yaml`) so adding a new paper takes under 5 minutes.

---

## 10. Decisions Explicitly Left to the Builder

To keep planning and implementation streamlined, the following implementation-level details are left to the builder's engineering judgment:
- Exact Tailwind CSS v4 theme token names, spacing scale, and responsive breakpoints (as long as desktop + tablet + mobile remain readable and adhere to the Distill.pub light/dark palette).
- Internal React state management approach (React Context / hooks / URL search params).
- Exact Dagre layout spacing (`nodesep`, `ranksep`) and React Flow zoom thresholds.
- Exact PyTorch layer widths, learning rates, batch sizes, and epoch counts in `experiments/` — subject to the verification criterion that all 4 PDE models train cleanly on CPU and clearly exhibit the expected scientific contrasts (POD/QR > Vanilla on Antiderivative; Shift-DeepONet > Vanilla on Advection; PI-DeepONet & FNO > low-data Vanilla on Burgers; POD-DeepONet & FNO > Vanilla on 2D Darcy).
- Unit/integration test runner choice (Vitest for TS schema/DAG/math/component tests; pytest or assertion checks for Python scripts).
