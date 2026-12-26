# Design Document: Elliptic & Stokes Interface Operator Learning Expansion

- **Date**: 2026-12-25
- **Project**: `neural-operator-zoo` (`/home/antigravity/albertwang1104/neural-operator-zoo`)
- **Delivery Strategy**: Two-Wave Delivery (Approach B) — **Immediate implementation plan covers Wave 1 only**; §5 serves strictly as the deferred Wave 2 handoff contract.
- **Status**: Ready for User Approval (builder check completed)

---

## 1. Intent & Why

The user is conducting research on **operator learning for elliptic interface problems and Stokes interface problems**, starting from three core papers—IONet (Wu et al., 2024), XI-DeepONet (Bi et al., 2024), and ELM-IONet (Li, Ying et al., 2026).

While `neural-operator-zoo` already curates 47 verified papers across 6 tracks (`foundation-theory`, `physics-weak`, `basis-nwidth`, `multi-uq`, `geometry-hybrid`, `operator-baselines`), it currently contains **zero** papers addressing PDEs with internal interfaces, discontinuous coefficients, solution jumps $[u]_\Gamma$, flux/traction jumps, or velocity cusps. Meanwhile, in the literature, elliptic interface operator learning has rapidly diversified (2024–2026), whereas **pure operator learning for Stokes interface problems remains an open research frontier** where most existing neural methods are still single-instance PINN or hybrid finite-difference solvers (e.g., Stokes DCC-PINN, Hybrid NN-MAC).

This expansion organizes the elliptic-to-Stokes interface lineage directly inside `neural-operator-zoo` and accompanies it with a deep technical research survey that synthesizes the field and lays out a concrete architectural roadmap for Stokes interface operator learning.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals

#### Wave 1 (Immediate Deliverable — Literature, Lineage, Architecture Diff & Research Survey)
1. **7th Thematic Track (`interface-problems`)**: Add a dedicated track (`介面問題與不連續場算子` / `Interface & Discontinuous Operators`) with high-contrast light/dark palette (`#A22C58` / `#F08AB0`) across `data/tracks.yaml`, `src/styles/editorial.css`, `src/components/genealogy/layoutDagre.ts`, `scripts/import_bibtex.py`, and `tests/corpus-integrity.test.ts`.
2. **10 Verified Papers (47 → 57 Total)**: Author 10 complete, schema-validated YAML files under `data/papers/`—6 interface neural operators and 4 foundational interface/Stokes neural solver precursors—with verified arXiv/DOI links, valid BibTeX, exact KaTeX math, sourced benchmark entries, limitations, extensions, and `matrixAttributes`.
3. **Acyclic Chronological Lineage Edges (70 → 89 Edges)**: Add 19 directed edges in `data/edges.yaml` weaving all 10 papers into the existing DAG while preserving the exact two root nodes (`chen1995universal`, `li2020gno`) and strict chronological order (`source.year <= target.year`).
4. **7th Studio A Interactive Blueprint (`interface_solver`)**: Extend `BLUEPRINT_FAMILIES` in `src/types/corpus.ts`, add a dedicated interactive SVG schematic in `src/components/studio/NonDeepONetBlueprints.tsx`, and integrate it into `src/components/studio/ArchitectureDiffStudio.tsx` (including equation term strip and a new quick-compare preset `對比：IONet vs XI-DeepONet`) so the 4 single-instance interface/Stokes solvers are visualized faithfully alongside an explicit `deeponetContrast` bridge-to-operator table.
5. **Clear Precursor Signposting**: Visually distinguish single-instance `interface_solver` precursors from true neural operators using a compact `前驅` badge on `PaperNode.tsx` (and clear labeling in `PaperPreviewDrawer.tsx` and `PaperDetailPage.tsx`).
6. **4th Guided Reading Path & Updated Matrix Decision Wizard**:
   - Add a 4th guided path (`interface-stokes`, `介面與 Stokes 算子專題（7 篇）`) in `src/components/genealogy/guidedPaths.ts` tracing the progression from DCSNN → IONet → XI-DeepONet → PI-TFPONet / WHNO → ELM-IONet / $\phi$-DeepONet (and Stokes DCC-PINN).
   - Add `'interface'` (`含介面跳躍、不連續係數或尖點解`) to `ExtraNeedChoice` in `src/components/matrix/decisionWizard.ts` with transparent deterministic scoring that prioritizes true interface neural operators while ranking single-instance precursors transparently below trainable operators.
7. **Deep Research Survey**: Author `docs/research/interface-operator-learning-survey.md` covering:
   - Unified mathematical formulations of elliptic interface and Stokes interface PDEs (discontinuous diffusivity/viscosity, jump conditions $[u]_\Gamma$, $[\alpha \partial_n u]_\Gamma$, traction balance $[\boldsymbol{\sigma}\cdot\mathbf{n}]_\Gamma = -\mathbf{f}_\Gamma$, incompressibility $\nabla\cdot\mathbf{u}=0$).
   - Why vanilla DeepONet and FNO fail at interfaces (global smoothness bias, Gibbs ringing, fixed-sensor subdomain coupling).
   - Structured 4-paradigm taxonomy comparison (Domain Decomposition vs. Coordinate/Level-Set Augmentation vs. Tailored Local Analytic Basis vs. Non-Smooth Spectral Transform + ELM/Orthogonal acceleration).
   - Dedicated roadmap: **From Elliptic Interface Operators to Stokes Interface Operators** (dual-augmented Trunk for pressure jump $[p]_\Gamma$ + velocity cusp $[\nabla\mathbf{u}]_\Gamma$, soft vs. hard divergence-free enforcement, variable droplet/bubble geometry parameterization, open benchmarks).
8. **Documentation & Full Verification**: Update `README.md` statistics/guides and pass `npm run build:corpus`, `npx tsc --noEmit`, `npm test`, `pytest`, and `VITE_BASE_PATH=/neural-operator-zoo/ npm run build`.

#### Wave 2 (Follow-Up Deliverable — Reproducible CPU 2D Elliptic Interface Benchmark)
1. Implement deterministic CPU benchmark `experiments/pde_elliptic_interface2d.py` (`seed=42`) on $\Omega = [-1, 1]^2$ with **variable circular interface radius** $r_0 \in [0.35, 0.65]$, high-contrast diffusivity $\alpha^+/\alpha^- \in [10, 50]$, and exact analytical jump solution, comparing 4 models:
   - `Vanilla DeepONet`
   - `IONet` (fixed-subdomain split at $r_0 = 0.5$, demonstrating fixed-interface degradation on variable geometry)
   - `XI-DeepONet` (level-set $\phi(x)$ augmented in both Branch and Trunk, accurately capturing moving interfaces)
   - `ELM-IONet` (randomized features + extension-and-projection + Gram-Schmidt/QR closed-form solve)
2. Register `public/data/pde/elliptic_interface_2d.json` in `public/data/pde/manifest.json`, wire `pdeDemoIds: ['elliptic_interface_2d']` on relevant interface papers, and add optional backward-compatible zero-level-set contour overlay ($\phi(x,y)=0$) to `ScientificCanvas2D.tsx`.
3. Update `docs/research/interface-operator-learning-survey.md` with empirical results from `elliptic_interface_2d`.

### Non-Goals
- No backend server, runtime database, or in-browser model training (app remains 100% static Vite + GitHub Pages).
- Wave 1 does **not** run PyTorch training scripts or modify existing `public/data/pde/*.json` datasets.
- Neither wave builds a multi-component vector-field (velocity + pressure) 2D Studio B viewer for Stokes interface problems; Stokes is addressed through the 2 curated bridge papers, the `interface_solver` Studio A schematic, and the research survey's design blueprint.
- Existing 47 paper YAML files remain untouched.

### Anti-Goals
- **No fabricated citations or benchmark metrics**: Every paper YAML must link to verified arXiv/DOI sources and cite real reported metrics/tables; zero `TODO` placeholders.
- **No conflation of PINNs with neural operators**: Single-instance solvers (`DCSNN`, `Stokes DCC-PINN`, `I-PINNs`, `Hybrid NN-MAC`) must never be mislabeled as trained operators; they carry the `interface_solver` blueprint family, a visible `前驅` badge in the DAG, and an explicit operator-bridge contrast panel.
- **No KaTeX or schema regressions**: Display fields (`mathFormulation.equation`, `vanillaFormula`, `variantFormula`) must contain raw LaTeX without `$`/`$$`; prose fields must have balanced `$...$` with zero unwrapped TeX commands; `matrixAttributes` must contain zero raw `$` delimiters.
- **No DAG invariant violations**: Strictly acyclic, strictly chronological (`source.year <= target.year`), zero orphans, roots preserved as `['chen1995universal', 'li2020gno']`.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| --- | --- | --- | --- |
| **A. Full Native Single-Wave Integration** | Deliver Track 7, 10 papers, `interface_solver` blueprint, Guided Path 4, Decision Wizard update, Research Survey, AND `pde_elliptic_interface2d.py` + 2D contour overlay all at once. | Maximum immediate cohesion (papers launch with live PDE preview), but broad blast radius mixing corpus authoring, React UI, and PyTorch benchmark tuning in one wave. | Not chosen |
| **B. Two-Wave Delivery** | **Wave 1**: Full corpus (Track 7 + 10 papers + 19 edges), Studio A `interface_solver` blueprint, Guided Path 4, Decision Wizard `'interface'` option, precursor badges, and deep research survey. **Wave 2**: `pde_elliptic_interface2d.py` CPU benchmark + optional 2D interface contour overlay + back-linking `pdeDemoIds` and survey empirical section. | Clean separation of concerns: Wave 1 ships a complete, verified literature/architecture/survey milestone quickly with low risk; Wave 2 focuses cleanly on numerical experiments without blocking Wave 1. Trade-off: Wave 1 new papers start with `pdeDemoIds: []` until Wave 2 lands. | **Chosen by user** |
| **C. Minimal UI Footprint** | Add Track 7, 10 papers, survey, and standard 2D benchmark JSON without adding a 7th Studio A blueprint or contour overlay. | Lowest frontend maintenance, but compromises educational clarity for Stokes DCC-PINN / DCSNN (forces single-instance solvers into an ill-fitting blueprint) and loses visual interface overlay in 2D heatmaps. | Not chosen |

---

## 4. Detailed Design (Wave 1)

### 4.1 Track Definition & Visual Tokens
Add 7th track to `data/tracks.yaml`:
- `id`: `interface-problems`
- `titleZh`: `介面問題與不連續場算子`
- `titleEn`: `Interface & Discontinuous Operators`
- `color`: `#A22C58` (WCAG AA contrast ~7.6:1 on `#FFFFFF`)
- `darkColor`: `#F08AB0` (WCAG AA contrast ~8.0:1 on `#181C22`)
- `description`: `聚焦橢圓與 Stokes 介面偏微分方程之不連續係數、解值跳躍、導數尖點與奇異力挑戰，串聯 $(d+1)$ 維座標擴增與混合前驅求解器、子域分解算子（IONet）、Level-Set 可變介面算子（XI-DeepONet）、局部解析基底（PI-TFPONet）、Walsh-Hadamard 譜算子（WHNO）、正交 ELM 加速（ELM-IONet）與潛在介面嵌入（$\phi$-DeepONet）。`
  - *Builder note*: Keep `data/tracks.yaml` description plain text without `$` if rendered outside `MathText`—verify how `track.description` is rendered in UI and avoid raw LaTeX delimiters in `tracks.yaml`! (Decision: write plain Unicode `(d+1)` and `φ-DeepONet` in `tracks.yaml` `description` to match the existing 6 tracks which use plain text without `$`).

Update track registrations in:
- `src/styles/editorial.css`: `--track-interface-problems: #A22C58` (light) / `#F08AB0` (dark).
- `src/components/genealogy/layoutDagre.ts`: Add `'interface-problems': 6` to `DEFAULT_TRACK_ORDER`.
- `scripts/import_bibtex.py`: Add `"interface-problems"` to valid tracks and default block mapping (`"geometry"`).
- `tests/corpus-integrity.test.ts`: Update track count (`7`), `EXPECTED_TRACKS`, paper count (`57`), and generalize the `baseDiagram` consistency check (see §4.5).

### 4.2 Curated 10-Paper Corpus Roster

All 10 papers belong to `track: interface-problems`. Every paper has verified primary links (arXiv and/or DOI).

| # | `id` | `shortName` | Authors | Year | Venue | `family` / `baseDiagram` | Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hu2022dcsnn` | DCSNN | Wei-Fan Hu, Te-Sheng Lin, Ming-Chih Lai | 2022 | J. Comput. Phys., 469:111576 (`arXiv:2106.05587`) | `interface_solver` | Elliptic interface precursor: $(d+1)$-D piecewise-continuous augmentation |
| 2 | `tseng2023stokesdccpinn` | Stokes DCC-PINN | Yu-Hau Tseng, Ming-Chih Lai | 2023 | Annals of Applied Mathematics (`arXiv:2307.09236`) | `interface_solver` | Stokes interface precursor: indicator for pressure jump + cusp level-set for velocity |
| 3 | `sarma2024ipinns` | I-PINNs | Antareep Kumar Sarma, Sumanta Roy, Chandrasekhar Annavarapu, Pratanu Roy, S. Jagannathan | 2024 | CMAME, 429:117135 (`doi:10.1016/j.cma.2024.117135`, verify exact vol/pages during authoring) | `interface_solver` | Interface precursor: subdomain-specific activation functions across sharp interfaces |
| 4 | `chang2024stokesmac` | Hybrid NN-MAC (Stokes) | Che-Chia Chang, Chen-Yang Dai, Wei-Fan Hu, Te-Sheng Lin, Ming-Chih Lai | 2024 | East Asian J. Appl. Math., 14(3):490–511 (`arXiv:2306.06333`, `doi:10.4208/eajam.2024-006.060424`) | `interface_solver` | Stokes interface hybrid bridge: NN singular jump part + MAC/Uzawa regular solver |
| 5 | `wu2024ionet` | IONet | Sidi Wu, Aiqing Zhu, Yifa Tang, Benzhuo Lu | 2024 | J. Comput. Phys., 514:113217 (`arXiv:2308.14537`) | `deeponet` | Foundational parametric elliptic interface operator: multi-branch/multi-trunk domain decomposition + PI jump loss |
| 6 | `bi2024xideeponet` | XI-DeepONet | Ran Bi, Jingrun Chen, Weibing Deng | 2024 | arXiv preprint (`arXiv:2407.15043`) | `deeponet` | Level-set augmented Trunk + level-set Branch input → variable/evolving interface generalization without paired data |
| 7 | `du2024pitfponet` | PI-TFPONet | Ting Du, Xianliang Xu, Wang Kong, Ye Li, et al. (verify full author list from arXiv:2409.10284) | 2024 | arXiv preprint (`arXiv:2409.10284`) | `deeponet` | Tailored Finite Point local analytic basis replacing Trunk; eliminates PDE residual loss; uniform convergence for singular perturbation |
| 8 | `cavallazzi2025whno` | WHNO | Giorgio Maria Cavallazzi, Miguel Pérez-Cuadrado, Alfredo Pinelli | 2025 | arXiv preprint (`arXiv:2511.07347`) / J. Comput. Phys. (2026) | `fno` | Spectral contrast: replaces smooth FFT with piecewise-constant Walsh-Hadamard transform to eliminate Gibbs ringing at interfaces |
| 9 | `li2026elmionet` | ELM-IONet | Jiao Li, Tangchuan Deng, Kuiyu Liu, Jinyong Ying | 2026 | Int. J. Comput. Math. (`doi:10.1080/00207160.2026.2723794`) | `deeponet` | Extreme Learning Machine + extension-and-projection + Gram-Schmidt orthogonalization + PINN integration for fast accurate elliptic interface learning |
| 10 | `roy2026phideeponet` | φ-DeepONet | Sumanta Roy, Stephen T. Castonguay, Pratanu Roy, Michael D. Shields | 2026 | arXiv preprint (`arXiv:2604.08076`) | `deeponet` | Multi-branch for discontinuous inputs + one-hot / nonlinear latent interface embedding in a single Trunk (avoids multi-trunk parameter explosion) |

*Note on `pdeDemoIds` in Wave 1*: All 10 new papers set `pdeDemoIds: []` in Wave 1. Wave 2 will link `'elliptic_interface_2d'` to `wu2024ionet`, `bi2024xideeponet`, `li2026elmionet`, `roy2026phideeponet`, and `hu2022dcsnn`.

#### Source Provenance & Ingestion Policy (Builder Check Resolution)
- **8 Open-Access arXiv Papers** (`hu2022dcsnn`, `tseng2023stokesdccpinn`, `chang2024stokesmac`, `wu2024ionet`, `bi2024xideeponet`, `du2024pitfponet`, `cavallazzi2025whno`, `roy2026phideeponet`): Equations, author lists, and benchmark tables are verified directly against arXiv HTML/PDF full text during Wave 1 authoring.
- **`sarma2024ipinns` (CMAME 2024)**: Metadata, DOI (`10.1016/j.cma.2024.117135`), abstract accuracy/cost ratios, and architecture formulation are cross-verified with the same authors' open-access follow-up **AdaI-PINNs** (`arXiv:2406.04626`), which reproduces I-PINNs' exact Eq. (3) and 1D/2D/3D baseline metrics.
- **`li2026elmionet` (IJCM 2026, paywalled)**: The user owns the PDF/data and will upload or paste the key equations (DDELM-IONet / PIELM-IONet) and Section 4 benchmark tables as an explicit Wave 1 source-ingestion input before authoring `data/papers/li2026elmionet.yaml` and Section 4 of the research survey. Zero unverified numbers will be fabricated.

### 4.3 Lineage DAG Edge Topology (19 New Edges)

All 19 edges satisfy `source.year <= target.year`, create zero cycles, and keep `roots === ['chen1995universal', 'li2020gno']`:

1. `wang2021pideeponet` → `hu2022dcsnn` (`contrasts_with`): Single-instance physics-informed interface precursor using $(d+1)$-D coordinate augmentation.
2. `hu2022dcsnn` → `tseng2023stokesdccpinn` (`extends`): Extends coordinate augmentation to incompressible Stokes interface via dual indicator (pressure jump) + cusp level-set (velocity).
3. `hu2022dcsnn` → `chang2024stokesmac` (`hybrids_with`): Combines NN singular jump learning with classical MAC/Uzawa regular Stokes solver.
4. `tseng2023stokesdccpinn` → `chang2024stokesmac` (`contrasts_with`): Contrasts pure soft-constrained Stokes PINN against singular–regular decomposition with finite-difference MAC grid.
5. `wang2021pideeponet` → `sarma2024ipinns` (`extends`): Assigns subdomain-specific activation functions across sharp interfaces in PINNs (I-PINNs).
6. `lu2021deeponet` → `wu2024ionet` (`extends`): Partitions fixed-interface domain into subdomain-specific branch and trunk nets (IONet).
7. `jin2022mionet` → `wu2024ionet` (`extends`): Adopts multi-branch product fusion to encode discontinuous inputs across subdomains.
8. `wang2021pideeponet` → `wu2024ionet` (`adds_physics`): Incorporates subdomain PDE residuals and interface jump losses for data-free IONet training.
9. `wu2024ionet` → `bi2024xideeponet` (`generalizes`): Replaces fixed-interface domain decomposition with level-set augmented Trunk and level-set Branch input for variable interfaces.
10. `hu2022dcsnn` → `bi2024xideeponet` (`extends`): Elevates $(d+1)$-D interface feature augmentation from single-instance solver to operator learning.
11. `he2024geomdeeponet` → `bi2024xideeponet` (`contrasts_with`): Both augment Trunk with implicit distance/level-set for variable geometries; XI-DeepONet targets internal jump interfaces without paired interior data.
12. `wu2024ionet` → `du2024pitfponet` (`replaces_trunk`): Replaces neural Trunk with local analytic Tailored Finite Point basis functions, removing PDE residual loss.
13. `li2021fno` → `cavallazzi2025whno` (`contrasts_with`): Replaces smooth Fourier basis with piecewise-constant Walsh-Hadamard transform to suppress Gibbs oscillations across discontinuous coefficients.
14. `wu2024ionet` → `li2026elmionet` (`extends`): Accelerates IONet via Extreme Learning Machine, extension-and-projection, and Gram-Schmidt orthogonalization.
15. `lee2024twostep` → `li2026elmionet` (`extends`): Transfers QR/Gram-Schmidt output orthogonalization to stabilize ELM interface operator linear solves.
16. `hu2022dcsnn` → `li2026elmionet` (`extends`): Adopts extension-and-projection discontinuity lifting inside ELM-IONet.
17. `wu2024ionet` → `roy2026phideeponet` (`generalizes`): Replaces explicit multi-trunk decomposition with a single Trunk using one-hot nonlinear latent interface embedding $\phi$.
18. `sarma2024ipinns` → `roy2026phideeponet` (`extends`): Lifts I-PINNs interface representation into a multi-branch discontinuity-capturing neural operator.
19. `bi2024xideeponet` → `roy2026phideeponet` (`contrasts_with`): Contrasts continuous level-set input augmentation against learnable categorical/latent subdomain embedding for multi-interface problems.

### 4.4 Studio A: 7th Interactive Blueprint (`interface_solver`) & Precursor UI

1. **Schema (`src/types/corpus.ts`)**:
   - Add `'interface_solver'` to `BLUEPRINT_FAMILIES`.
2. **Interactive SVG Blueprint (`src/components/studio/NonDeepONetBlueprints.tsx`)**:
   - Add `interface_solver` entry to `NON_DEEPONET_SCHEMATICS` (6 clickable modules, viewBox `0 0 820 310` matching the other 5 blueprints):
     - `coord_interface`: Coordinates & Interface $\mathbf{x}, \Gamma$ (`空間座標與介面幾何`)
     - `augmentation`: Level-Set / Indicator Lift $z(\mathbf{x}) \in \{I_\Omega, |\phi|, \sigma_m\}$ (`不連續與尖點特徵擴增`)
     - `subnetworks`: Augmented / Dual Sub-Nets $\mathcal{N}_u, \mathcal{N}_p$ (`單域擴增或雙場子網路`)
     - `jump_coupling`: Interface Jump & Traction $[u], [\alpha\partial_n u], [\boldsymbol{\sigma}\cdot\mathbf{n}]$ (`介面跳躍與應力平衡`)
     - `pde_solver`: Subdomain PDE / Hybrid MAC $\mathcal{L}_{\text{PDE}} / \text{MAC}$ (`子域殘差或混合正則求解`)
     - `operator_bridge`: Bridge to Operator Learning $\mathcal{G}: (\phi, f) \mapsto (u, p)$ (`算子化延伸介面`)
   - Render custom SVG data-flow connectors for `interface_solver` in `NonDeepONetBlueprint` (matching the existing `fno`/`gno`/`cno`/`transformer`/`foundation` connector pattern).
   - Every `interface_solver` paper populates `deeponetContrast` explaining its single-instance paradigm, input handling, discretization, strengths vs. DeepONet, and exact architectural gap to become an operator learner.
3. **Studio Controls (`src/components/studio/ArchitectureDiffStudio.tsx`)**:
   - Add `interface_solver: { label: 'Interface Neural Solver (Precursor)', short: 'Interface Solver' }` to `FAMILY_LABELS`.
   - Add 6-item `EQUATION_TERM_STRIPS.interface_solver` aligned with the module IDs above.
   - Add quick compare presets: `'XI-DeepONet'`, `'Stokes DCC-PINN'`, and `'對比：IONet vs XI-DeepONet'`.
4. **DAG & Detail Precursor Badge (`PaperNode.tsx`, `PaperPreviewDrawer.tsx`, `PaperDetailPage.tsx`)**:
   - When `paper.architectureDiff.family === 'interface_solver'`, show a compact `前驅` badge with tooltip `"單實例介面求解器前驅（非參數化算子）"` on `PaperNode.tsx`, and a corresponding callout chip in `PaperPreviewDrawer.tsx` and `PaperDetailPage.tsx`.

### 4.5 Corpus Integrity Rules (`tests/corpus-integrity.test.ts`)
- Update expected tracks list to 7 tracks (including `interface-problems` with `#A22C58` / `#F08AB0`, minimum 5 papers per track).
- Update paper count assertion from `47` to `57`.
- Generalize the `baseDiagram` integrity test:
  - For `operator-baselines`: `baseDiagram !== 'deeponet'` and `deeponetContrast !== null`.
  - For `interface-problems`: `baseDiagram` may be `'deeponet'`, `'fno'`, or `'interface_solver'`; whenever `baseDiagram !== 'deeponet'`, `deeponetContrast` MUST be non-null.
  - For all other 5 DeepONet tracks: `baseDiagram === 'deeponet'`.
- Keep all existing KaTeX strict validation, zero-orphan, chronological-edge, root-set, and zero-TODO checks intact (and verify all 10 new paper IDs are present).

### 4.6 Guided Reading Path #4 & Matrix Decision Wizard
- **`src/components/genealogy/guidedPaths.ts`**: Add 4th path:
  - `id`: `'interface-stokes'`
  - `labelZh`: `'介面與 Stokes 算子專題（7 篇）'`
  - `ariaLabel`: `'介面與 Stokes 算子專題（7 篇）'`
  - `descriptionZh`: `'從 $(d+1)$ 維擴增前驅（DCSNN、Stokes DCC-PINN）出發，貫穿子域分解（IONet）、可變介面（XI-DeepONet）、正交 ELM（ELM-IONet）、非平滑譜基底（WHNO）與潛在介面嵌入（$\\phi$-DeepONet）。'`
  - `paperIds`: `['hu2022dcsnn', 'tseng2023stokesdccpinn', 'wu2024ionet', 'bi2024xideeponet', 'cavallazzi2025whno', 'li2026elmionet', 'roy2026phideeponet']`
- **`src/components/matrix/decisionWizard.ts`**:
  - Extend `ExtraNeedChoice` with `'interface'` (`label: '含介面跳躍、高對比係數或不連續解'`).
  - Scoring rules when `answers.extraNeed === 'interface'`:
    - Papers with `track === 'interface-problems'` AND `architectureDiff.family !== 'interface_solver'` (the 6 true interface operators) receive `+6.5` with reason `'專為介面跳躍、高對比係數與不連續解設計之算子架構'`.
    - Papers with `architectureDiff.family === 'interface_solver'` receive a penalty (`-2.0` overall, similar to theory/survey suppression of `-4.5` when recommending trainable operators, OR `+1.5` net when `extraNeed === 'interface'` so they never outrank the 6 true interface operators in Top 3 recommendations; builder decision: apply `-3.5` base penalty to `interface_solver` precursors just like `THEORY_OR_SURVEY_IDS` so Wizard always recommends trainable *operators* in Top 3!).
    - Non-interface papers with interface/discontinuous tags (if any) get `+2.0`, others `-1.5`.

### 4.7 Deep Research Survey (`docs/research/interface-operator-learning-survey.md`)
A self-contained, publication-grade Traditional Chinese technical survey (with crisp KaTeX math) structured into 6 sections:
1. **問題表述與數學結構（Mathematical Formulations）**:
   - Parametric Elliptic Interface Problem: $-\nabla\cdot(\alpha(\mathbf{x})\nabla u) = f$ in $\Omega^\pm$ with $[u]_\Gamma = w$, $[\alpha \partial_n u]_\Gamma = q$.
   - Parametric Stokes Interface Problem: $-\nabla\cdot(\mu^\pm(\nabla \mathbf{u} + \nabla\mathbf{u}^\top)) + \nabla p = \mathbf{g}$, $\nabla\cdot\mathbf{u} = 0$ in $\Omega^\pm$, with $[\mathbf{u}]_\Gamma = \mathbf{0}$ (continuous velocity, discontinuous gradient / **cusp**), $[p]_\Gamma \neq 0$ (**jump**), and traction balance $[(-p\mathbf{I} + \mu(\nabla\mathbf{u}+\nabla\mathbf{u}^\top))\mathbf{n}]_\Gamma = -\mathbf{f}_\Gamma$ (singular surface tension force).
2. **為何標準神經算子在介面問題失效（Failure Modes of Vanilla Operators）**:
   - Spectral bias & $C^\infty$ smoothness prior of DeepONet MLP Trunk; Gibbs phenomenon in FNO FFT truncation; Kolmogorov $n$-width deterioration when interface geometry $\Gamma$ moves.
3. **介面算子學習四大範式系統對照（Taxonomy & Comparison Matrix）**:
   - Paradigm I: Explicit Subdomain Decomposition (`IONet`, `I-PINNs` precursor)
   - Paradigm II: Implicit Coordinate / Level-Set / Latent Augmentation (`DCSNN` → `XI-DeepONet`, `$\phi$-DeepONet`, `Stokes DCC-PINN`)
   - Paradigm III: Tailored Local Analytic Basis & Fast Randomized/Orthogonal Solvers (`PI-TFPONet`, `ELM-IONet`, `Hybrid NN-MAC`)
   - Paradigm IV: Discontinuity-Friendly Spectral Bases (`WHNO`)
   - Comparative trade-off table (Fixed vs. Variable Interface, Strong vs. Weak Discontinuity, Paired Data vs. Data-Free PI Loss, Multi-Interface Scalability, Training Cost).
4. **三篇核心精讀深析（IONet vs. XI-DeepONet vs. ELM-IONet）**:
   - Exact side-by-side equations, architectural bottlenecks, and when each wins.
5. **從 Elliptic Interface Operator 邁向 Stokes Interface Operator 的設計藍圖（Research Roadmap & Open Problems）**:
   - **Challenge 1 (Mixed Regularity)**: Coupled scalar jump ($p$) + vector cusp ($\mathbf{u}$) → Dual-Augmented Trunk architecture (indicator $I_\phi(\mathbf{x})$ for pressure Trunk, cusp feature $|\phi(\mathbf{x})|$ for velocity Trunk, sharing or coupling level-set Branch embedding).
   - **Challenge 2 (Incompressibility $\nabla\cdot\mathbf{u}=0$)**: Soft residual penalty vs. streamfunction / curl-potential hard constraint in 2D ($\mathbf{u} = \nabla^\perp \psi$, noting regularity jumps on $\psi$ across $\Gamma$) vs. Leray/MAC hybrid projection (`Hybrid NN-MAC` → operatorized singular-part learner).
   - **Challenge 3 (Variable / Moving Interface & Surface Tension Coupling)**: Parameterizing droplet shape via signed distance / level-set $\phi(\mathbf{x})$ + curvature $\kappa = \nabla\cdot(\nabla\phi/|\nabla\phi|)$ as Branch inputs, and handling high viscosity contrast $\mu^+/\mu^- \gg 1$.
   - **Challenge 4 (Training Efficiency & Loss Balancing)**: Combining ELM/Gram-Schmidt or two-step orthogonalization (`ELM-IONet`) with physics-informed traction losses, and standardized open benchmarks needed for the community.
6. **Wave 2 實證基準預留章節（Placeholder Hook for Wave 2 `elliptic_interface_2d` Results）**: Clearly marked as populated upon Wave 2 execution (no `TODO` keyword so repo-wide checks stay clean).

---

## 5. Wave 2 Numerical Benchmark Specification (Settled — Sequential Execution After Wave 1)

Wave 2 runs sequentially right after Wave 1 is verified, delivering the 5th reproducible CPU PDE benchmark (`elliptic_interface_2d`) in Studio B:
- **Script**: `experiments/pde_elliptic_interface2d.py` registered in `experiments/run_all.py`.
- **PDE Setup & Single-Channel Input**: $\Omega = [-1, 1]^2$ on a $32 \times 32$ grid, circular interface $\Gamma = \{x^2 + y^2 = r_0^2\}$ with signed level-set $\phi(x,y) = \sqrt{x^2+y^2} - r_0$, variable radius $r_0 \in [0.35, 0.65]$, piecewise constant diffusivity $\alpha^- = 1$, $\alpha^+ \in [10, 50]$. `sample.input` stores piecewise $\alpha(x,y)$ (uniquely encoding both interface location $r_0$ and diffusivity contrast $\alpha^+$), paired with exact analytical jump solution:
  $$u^-(x,y) = \frac{r^2}{\alpha^-} + 0.35 xy, \qquad u^+(x,y) = \frac{r^2}{\alpha^+} + \left(\frac{1}{\alpha^-} - \frac{1}{\alpha^+}\right) r_0^2 + 0.85 + 0.25\sin(\pi x)\cos(\pi y),$$
  exhibiting both strong solution jump $[u]_\Gamma \neq 0$ and flux jump $[\alpha\partial_n u]_\Gamma \neq 0$.
- **Training Regime & 4 Models**: Supervised paired grid data ($N_{\text{train}} = 160$, $N_{\text{test}} = 40$, deterministic `seed=42`, CPU-reproducible):
  1. `vanilla_deeponet` (`lu2021deeponet`): `CNNBranch2d` on $\alpha(x,y)$ + smooth MLP Trunk on $(x,y)$.
  2. `ionet_fixed` (`wu2024ionet`): Fixed-interface domain-decomposed Branch/Trunk split along reference circle $r_{\text{ref}} = 0.5$ (demonstrating fixed-interface degradation on moving radii).
  3. `xi_deeponet` (`bi2024xideeponet`): Level-set augmented Branch $[\alpha, \phi]$ + augmented Trunk $(x, y, |\phi|, I_\phi)$ generalizing smoothly across variable radii.
  4. `elm_ionet` (`li2026elmionet`): Data-driven ELM-IONet (Algorithm 1, extension-and-projection + Gram-Schmidt/QR preconditioning $\tilde{\beta} = Q_t^\top U Q_b$, `params = p^2` reporting readout weights per PDF Table 2/6) handling variable interfaces via sample-augmented features and closed-form solve.
- **Scientific Contrasts (`tests/test_pde_experiments.py`)**: Assert `xi_deeponet.meanRelL2 < vanilla_deeponet.meanRelL2`, `xi_deeponet.meanRelL2 < ionet_fixed.meanRelL2`, and `elm_ionet.meanRelL2 < vanilla_deeponet.meanRelL2`.
- **Schema & Studio B Visualization**: Add optional `interfaceLevelSet?: number[][]` on `PdeDataset2DSchema` samples and `public/schemas/pde-dataset.schema.json`. Render a crisp zero-level-set contour overlay ($\phi(x,y)=0$) in `ScientificCanvas2D.tsx` across all 4 heatmap panels; intentionally omit dataset-global 2D Rank-$p$ modal truncation (`sharedBasisModes`) because variable-interface Trunk modes are sample-dependent.
- **Cross-linking & Survey Sync**: Add `'elliptic_interface_2d'` to `VALID_PDE_DEMO_IDS`, `PaperDetailPage.tsx` `PDE_DEMO_META`, `PdeBenchmarkExplorer.tsx` tab labels, populate `pdeDemoIds: ['elliptic_interface_2d']` on `hu2022dcsnn`, `wu2024ionet`, `bi2024xideeponet`, `li2026elmionet`, `roy2026phideeponet`, and fill Section 6 of `docs/research/interface-operator-learning-survey.md` + `README.md` with actual measured `seed=42` metrics.

---

## 6. Decisions Left to the Builder

- Exact SVG coordinates and arrow curves inside the new `interface_solver` blueprint in `NonDeepONetBlueprints.tsx` (must stay within `viewBox="0 0 820 310"` and maintain zero text overlap in light/dark themes).
- Exact copywriting of Traditional Chinese `summary`, `problemBackground`, `theoryGuarantees`, `limitations`, and `extensions` for each of the 10 papers, grounded strictly in each paper's verified source text/tables.
- Exact test assertions added to `tests/genealogy.test.tsx`, `tests/detail-and-matrix.test.tsx`, and `tests/studio-diff.test.tsx` to cover Track 7, `interface_solver` blueprint rendering, `前驅` badge rendering, Guided Path #4, and Decision Wizard `'interface'` scoring.
- Checking whether `PaperDetailPage.tsx`, `PaperPreviewDrawer.tsx`, or `DirectoryGrid.tsx` hardcode any track/family maps (e.g., `Record<BlueprintFamily, ...>`) and updating every exhaustive record cleanly so `npx tsc --noEmit` passes with zero errors.
