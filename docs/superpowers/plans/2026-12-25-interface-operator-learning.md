# Elliptic & Stokes Interface Operator Learning (Wave 1 + Wave 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver both Wave 1 (Track 7 `interface-problems`, 10 verified elliptic/Stokes interface papers, 19 chronological DAG edges, Studio A `interface_solver` blueprint, Guided Path #4, Matrix Decision Wizard `'interface'` scoring, and deep Elliptic→Stokes research survey) and Wave 2 (reproducible CPU 2D variable-radius Elliptic Interface benchmark `elliptic_interface_2d` comparing Vanilla DeepONet, fixed IONet, XI-DeepONet, and QR-preconditioned ELM-IONet, plus Studio B $\phi=0$ zero-level-set contour overlays and cross-linked empirical results).

**Architecture:** Execute Wave 1 first (Tasks 1–5) as a self-contained, fully verified corpus + React/TS UI + research survey milestone, then immediately execute Wave 2 (Tasks 6–8) to add the backward-compatible `interfaceLevelSet` 2D schema/contour overlay, train and verify the deterministic `seed=42` CPU benchmark in `experiments/pde_elliptic_interface2d.py`, back-link `pdeDemoIds` on interface papers, and populate the empirical benchmark section of the survey and README.

**Tech Stack:** TypeScript 5, React 19, Vite, Tailwind CSS v4, Zod, KaTeX, React Flow / Dagre, Vitest + React Testing Library, Python 3 + CPU PyTorch + NumPy/SciPy + pytest.

**Spec:** [`docs/superpowers/specs/2026-12-25-interface-operator-learning-design.md`](../specs/2026-12-25-interface-operator-learning-design.md)

**Ingested Primary Source (Paywalled Paper):** `/home/antigravity/upload/834a2ff8-92c1-4a46-8183-99ccfc318a6c/An_efficient_and_accurate_operator_learning_for_elliptic_interface_problems.pdf` (Li, Deng, Liu & Ying, *Int. J. Comput. Math.*, 01 Sep 2026, `doi:10.1080/00207160.2026.2723794` — full equations Eqs. 1–21, Algorithms 1–2, and Tables 1–13 verified).

---

## Global Constraints

- **Zero modification to existing 47 paper YAMLs and existing 4 PDE datasets** (`antiderivative_1d`, `advection_1d`, `burgers_1d`, `darcy_2d`).
- **Zero fabricated citations or metrics**: Every paper YAML must include verified primary links (`arxiv` and/or `doi`), valid BibTeX starting with `@`, and `benchmarks` entries sourced from real paper tables/sections. Zero `TODO` placeholders anywhere in `data/` or `docs/research/`.
- **Strict KaTeX hygiene**: `mathFormulation.equation`, `architectureDiff.vanillaFormula`, `architectureDiff.variantFormula`, and PDE dataset `equation` MUST be raw display LaTeX with NO `$` or `$$` delimiters. Prose fields MUST have balanced `$...$` with zero unwrapped TeX commands. `matrixAttributes.inputRepresentation`, `matrixAttributes.complexity`, and `data/tracks.yaml` `description` MUST contain zero raw `$` delimiters.
- **DAG invariants**: Strictly acyclic, strictly chronological (`source.year <= target.year`), zero orphan papers, zero duplicate edges, and root set preserved as exact `['chen1995universal', 'li2020gno']`.
- **Track 7 tokens**: `id: interface-problems`, `titleZh: 介面問題與不連續場算子`, `titleEn: Interface & Discontinuous Operators`, `color: "#A22C58"`, `darkColor: "#F08AB0"`, DAG order index `6`.
- **Precursor distinction**: Single-instance interface/Stokes solvers (`hu2022dcsnn`, `tseng2023stokesdccpinn`, `sarma2024ipinns`, `chang2024stokesmac`) MUST use `family: interface_solver`, `baseDiagram: interface_solver`, non-null `deeponetContrast`, display a `前驅` badge in the DAG/drawer/detail page, and never displace trainable operators in Decision Wizard Top 3 recommendations.
- **Wave 2 PDE schema & reproducibility**: `elliptic_interface_2d` MUST run deterministically on CPU with `seed=42`, export a `32×32` 2D grid with 4 test samples, include finite values everywhere, pass `PdeDatasetSchema` & KaTeX strict validation, omit `sharedBasisModes`, and preserve 100% backward compatibility for the 4 existing datasets (where `interfaceLevelSet` is absent).

## Review Focus

1. **Decision Wizard precursor leakage**: Selecting `{ extraNeed: 'interface', dataRegime: 'physics' }` could let physics-informed single-instance `interface_solver` papers outrank true neural operators unless explicitly penalized → pinned in Task 4.
2. **KaTeX & raw `$` delimiter regressions**: Raw `$` in `tracks.yaml`, `matrixAttributes`, or display equations, or unwrapped TeX commands in prose → pinned in Tasks 2 & 3.
3. **Exhaustive `BlueprintFamily` UI maps & SVG connectors**: Adding `'interface_solver'` touches 4 TypeScript maps (`NON_DEEPONET_SCHEMATICS`, `ArchitectureDiffStudio.FAMILY_LABELS`, `EQUATION_TERM_STRIPS`, `PaperPreviewDrawer.FAMILY_LABELS`) plus the SVG connector `switch` → pinned in Task 1.
4. **DAG root preservation & chronological ordering**: Linking 2022–2024 precursors from `wang2021pideeponet` without creating new roots or reversing years → pinned in Tasks 2 & 3.
5. **Backward-compatible 2D `interfaceLevelSet` contour overlay & ELM-IONet variable-interface stability**: `ScientificCanvas2D` must omit the contour overlay cleanly on `darcy_2d` (no `interfaceLevelSet`), render accurate $\phi=0$ segments on `elliptic_interface_2d`, and `elm_ionet` must avoid singular $R$ inversion / NaN during QR preconditioning across variable radii → pinned in Tasks 6 & 7.

---

## File Structure

| Wave | File | Responsibility | Task |
| --- | --- | --- | --- |
| W1 | `src/types/corpus.ts` | Add `'interface_solver'` to `BLUEPRINT_FAMILIES` | Task 1 |
| W1 | `src/components/studio/NonDeepONetBlueprints.tsx` | Add `interface_solver` 6-module schematic & SVG connectors | Task 1 |
| W1 | `src/components/studio/ArchitectureDiffStudio.tsx` | Add `interface_solver` labels/strip (Task 1) + interface presets (Task 4) | Tasks 1, 4 |
| W1 | `src/components/genealogy/{PaperPreviewDrawer,PaperNode}.tsx`, `src/pages/PaperDetailPage.tsx` | Add `interface_solver` label & `前驅` / precursor callout badges | Task 1 |
| W1 | `src/styles/editorial.css`, `src/components/genealogy/layoutDagre.ts`, `scripts/import_bibtex.py` | Track 7 color tokens, DAG order `6`, BibTeX CLI track support | Task 1 |
| W1 | `data/tracks.yaml`, `data/papers/{hu2022dcsnn,tseng2023stokesdccpinn,sarma2024ipinns,chang2024stokesmac}.yaml`, `data/edges.yaml` | Track 7 + 4 verified precursors + 5 chronological edges | Task 2 |
| W1 | `data/papers/{wu2024ionet,bi2024xideeponet,du2024pitfponet,cavallazzi2025whno,li2026elmionet,roy2026phideeponet}.yaml`, `data/edges.yaml` | 6 verified interface operators + 14 edges (57 papers, 89 edges total) | Task 3 |
| W1 | `src/components/genealogy/guidedPaths.ts`, `src/components/matrix/decisionWizard.ts` | Guided Path #4 (`interface-stokes`) + `'interface'` Wizard option | Task 4 |
| W1 | `docs/research/interface-operator-learning-survey.md`, `README.md` | Deep Elliptic→Stokes research survey & README sync | Tasks 5, 8 |
| W2 | `src/types/pde.ts`, `public/schemas/pde-dataset.schema.json` | Optional `interfaceLevelSet?: number[][]` on 2D samples | Task 6 |
| W2 | `src/components/pde/{ScientificCanvas2D,PdeBenchmarkExplorer}.tsx`, `src/pages/PaperDetailPage.tsx` | Marching-squares $\phi=0$ SVG contour overlay + `elliptic_interface_2d` tab & preview metadata | Task 6 |
| W2 | `experiments/pde_elliptic_interface2d.py`, `experiments/run_all.py`, `public/data/pde/{elliptic_interface_2d,manifest}.json` | Reproducible CPU 2D variable-radius Elliptic Interface benchmark (4 models) | Task 7 |
| W2 | `tests/{corpus-integrity,scientific-plotter}.test.*`, `tests/test_pde_experiments.py`, 5 interface paper YAMLs | Cross-link `pdeDemoIds`, verify 5-benchmark scientific contrasts & survey Section 6 | Tasks 6–8 |

---

## Wave 1: Literature Corpus, Track 7, Studio A Blueprint, Discovery UX & Research Survey

### Task 1: Schema, Track 7 Style Tokens, Studio A `interface_solver` Blueprint, and Precursor Badges

**Files:**
- Modify: `src/types/corpus.ts:15-26`
- Modify: `src/components/studio/NonDeepONetBlueprints.tsx`
- Modify: `src/components/studio/ArchitectureDiffStudio.tsx:48-150`
- Modify: `src/components/genealogy/PaperPreviewDrawer.tsx:56-160`
- Modify: `src/components/genealogy/PaperNode.tsx:70-125`
- Modify: `src/pages/PaperDetailPage.tsx` (header badges section)
- Modify: `src/styles/editorial.css:47-86`
- Modify: `src/components/genealogy/layoutDagre.ts:148-155`
- Modify: `scripts/import_bibtex.py:37-44,790-805`
- Test: `tests/corpus-compiler.test.ts`, `tests/studio-diff.test.tsx`, `tests/test_import_bibtex.py`

**Interfaces:**
- Consumes: existing `BlueprintFamily`, `NonDeepONetBlueprint`, `PaperNode`, `PaperPreviewDrawer`, `PaperDetailPage`, `import_bibtex.py`.
- Produces:
  - `BLUEPRINT_FAMILIES` includes `'interface_solver'`.
  - `NON_DEEPONET_SCHEMATICS.interface_solver` with 6 modules (`coord_interface`, `augmentation`, `subnetworks`, `jump_coupling`, `pde_solver`, `operator_bridge`) and SVG connectors inside `viewBox="0 0 820 310"`.
  - `EQUATION_TERM_STRIPS.interface_solver` (6 entries matching module IDs).
  - `PaperNode` `data-testid="precursor-badge"` (`前驅`) + `PaperPreviewDrawer` / `PaperDetailPage` precursor callout chip (`單實例介面求解器前驅`).
  - `KNOWN_TRACKS` in `scripts/import_bibtex.py` accepts `"interface-problems"`.

- [ ] **Step 1: Write failing tests for `'interface_solver'` schema, blueprint schematic, and BibTeX importer track**
  - `tests/corpus-compiler.test.ts`: assert `BlueprintFamilySchema.parse('interface_solver') === 'interface_solver'`.
  - `tests/studio-diff.test.tsx`: assert `NON_DEEPONET_SCHEMATICS.interface_solver` has the exact 6 module IDs, valid KaTeX equations, balanced explanations, and `<NonDeepONetBlueprint family="interface_solver" ... />` renders `svg[data-blueprint="interface_solver"]` with 6 interactive `role="button"` modules and `<path>` connectors.
  - `tests/test_import_bibtex.py`: assert `scaffold_paper_yaml(entry, track="interface-problems")` assigns `track == "interface-problems"` and default modified block `"geometry"`.

- [ ] **Step 2: Run the new tests to verify they fail**
  - Run: `npx vitest run tests/corpus-compiler.test.ts tests/studio-diff.test.tsx` and `.venv/bin/pytest tests/test_import_bibtex.py -v` (or `pytest`).
  - Expected: FAIL.

- [ ] **Step 3: Implement `'interface_solver'` schema, interactive blueprint, precursor badges, and Track 7 tokens**
  - Update `src/types/corpus.ts`, `NonDeepONetBlueprints.tsx`, `ArchitectureDiffStudio.tsx`, `PaperPreviewDrawer.tsx`, `PaperNode.tsx`, `PaperDetailPage.tsx`, `editorial.css`, `layoutDagre.ts`, and `scripts/import_bibtex.py` per Interfaces above.

- [ ] **Step 4: Run typecheck and full tests**
  - Run: `npx tsc --noEmit && npm test` and `.venv/bin/pytest tests/test_import_bibtex.py -v`.
  - Expected: PASS (0 TS errors, all existing 47-paper tests green).

- [ ] **Step 5: Commit**
  - `git add src/types/corpus.ts src/components/studio/NonDeepONetBlueprints.tsx src/components/studio/ArchitectureDiffStudio.tsx src/components/genealogy/PaperPreviewDrawer.tsx src/components/genealogy/PaperNode.tsx src/pages/PaperDetailPage.tsx src/styles/editorial.css src/components/genealogy/layoutDagre.ts scripts/import_bibtex.py tests/corpus-compiler.test.ts tests/studio-diff.test.tsx tests/test_import_bibtex.py`
  - `git commit -m "feat(studio): add interface_solver blueprint, precursor badges, and Track 7 tokens"`

---

### Task 2: Register Track 7 and Curate the 4 Verified Interface/Stokes Precursor Papers

**Files:**
- Modify: `data/tracks.yaml`, `data/edges.yaml` (+5 precursor edges)
- Create: `data/papers/{hu2022dcsnn,tseng2023stokesdccpinn,sarma2024ipinns,chang2024stokesmac}.yaml`
- Regenerate: `src/generated/corpus.json`
- Modify: `tests/corpus-integrity.test.ts`, `tests/genealogy.test.tsx`

**Interfaces:**
- Consumes: `'interface_solver'` from Task 1, `scripts/build-corpus.ts`.
- Produces: Track `interface-problems`, 4 verified precursor papers (`hu2022dcsnn`, `tseng2023stokesdccpinn`, `sarma2024ipinns`, `chang2024stokesmac`), 5 chronological edges keeping exact roots `['chen1995universal', 'li2020gno']`.

- [ ] **Step 1: Verify exact equations and benchmark metrics from primary open-access sources**
  - Verify `hu2022dcsnn` (`arXiv:2106.05587` / JCP 469:111576), `tseng2023stokesdccpinn` (`arXiv:2307.09236` / Annals of Applied Mathematics 2023), `chang2024stokesmac` (`arXiv:2306.06333` / EAJAM 14(3):490–511, `doi:10.4208/eajam.2024-006.060424`), and `sarma2024ipinns` (CMAME 429:117135, `doi:10.1016/j.cma.2024.117135` + same-author `arXiv:2406.04626`).

- [ ] **Step 2: Update `tests/corpus-integrity.test.ts` for 7 tracks, raw-`$` track check, and generalized `baseDiagram` rules**
  - Add `{ id: 'interface-problems', color: '#A22C58', darkColor: '#F08AB0' }` to `EXPECTED_TRACKS`, assert zero `$` in `track.description`, generalize `baseDiagram` / `deeponetContrast` rules for `interface-problems`, and assert the 4 precursor IDs exist (`51` papers temporarily until Task 3).
  - Run: `npx vitest run tests/corpus-integrity.test.ts` → Expected: FAIL.

- [ ] **Step 3: Add Track 7, author the 4 precursor YAMLs, append 5 edges, and compile corpus**
  - Append Track 7 to `data/tracks.yaml` (plain Unicode, zero `$`).
  - Write the 4 precursor YAMLs (`family: interface_solver`, `baseDiagram: interface_solver`, non-null `deeponetContrast`, `pdeDemoIds: []`).
  - Append the 5 precursor edges from Spec §4.3 (#1–#5) to `data/edges.yaml`.
  - Run `npm run build:corpus` and sync `tests/genealogy.test.tsx` count (`51`).

- [ ] **Step 4: Verify compilation, typecheck, and full tests**
  - Run: `npm run build:corpus && npx tsc --noEmit && npm test` → Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add data/tracks.yaml data/edges.yaml data/papers/hu2022dcsnn.yaml data/papers/tseng2023stokesdccpinn.yaml data/papers/sarma2024ipinns.yaml data/papers/chang2024stokesmac.yaml src/generated/corpus.json tests/corpus-integrity.test.ts tests/genealogy.test.tsx`
  - `git commit -m "feat(corpus): add interface-problems track and 4 interface/Stokes precursor papers"`

---

### Task 3: Curate the 6 Verified Interface Neural Operator Papers & Complete the 19-Edge Lineage

**Files:**
- Create: `data/papers/{wu2024ionet,bi2024xideeponet,du2024pitfponet,cavallazzi2025whno,li2026elmionet,roy2026phideeponet}.yaml`
- Modify: `data/edges.yaml` (+14 edges → 89 total)
- Regenerate: `src/generated/corpus.json` (57 papers)
- Modify: `tests/corpus-integrity.test.ts`, `tests/genealogy.test.tsx`

**Interfaces:**
- Consumes: Track 7 and 4 precursors from Task 2; ingested `ELM-IONet` PDF equations & Tables 1–13.
- Produces: Complete 57-paper, 7-track, 89-edge verified `src/generated/corpus.json`.

- [ ] **Step 1: Verify exact equations and benchmark tables from arXiv sources for the 5 open-access operators**
  - Verify `arXiv:2308.14537` (IONet, JCP 514:113217), `arXiv:2407.15043` (XI-DeepONet, JCP 538:114164 (2025)), `arXiv:2409.10284` (PI-TFPONet), `arXiv:2511.07347` (WHNO, JCP 2026), and `arXiv:2604.08076` ($\phi$-DeepONet); use the ingested uploaded PDF for `li2026elmionet` (Tables 3, 4, 6, 9, 10, 13; Eqs. 6, 9–12, 13–21).

- [ ] **Step 2: Tighten `tests/corpus-integrity.test.ts` to final Wave 1 assertions (57 papers, `>= 5` per track, all 10 interface IDs)**
  - Run: `npx vitest run tests/corpus-integrity.test.ts` → Expected: FAIL.

- [ ] **Step 3: Author the 6 interface operator YAMLs, append remaining 14 edges, and compile corpus**
  - Author all 6 YAMLs (`wu2024ionet`, `bi2024xideeponet`, `du2024pitfponet`, `li2026elmionet`, `roy2026phideeponet` as `deeponet`; `cavallazzi2025whno` as `fno` with `deeponetContrast`; all `pdeDemoIds: []` for Wave 1).
  - Append edges #6–#19 from Spec §4.3 to `data/edges.yaml`, update `tests/genealogy.test.tsx` count to `57`, and run `npm run build:corpus`.

- [ ] **Step 4: Run corpus compilation, typecheck, and full test suite**
  - Run: `npm run build:corpus && npx tsc --noEmit && npm test` → Expected: PASS (57 papers, 7 tracks, 89 edges, exact 2 roots).

- [ ] **Step 5: Commit**
  - `git add data/papers/wu2024ionet.yaml data/papers/bi2024xideeponet.yaml data/papers/du2024pitfponet.yaml data/papers/cavallazzi2025whno.yaml data/papers/li2026elmionet.yaml data/papers/roy2026phideeponet.yaml data/edges.yaml src/generated/corpus.json tests/corpus-integrity.test.ts tests/genealogy.test.tsx`
  - `git commit -m "feat(corpus): add 6 verified elliptic interface neural operators (57 papers total)"`

---

### Task 4: Discovery UX — Guided Reading Path #4, Studio A Interface Presets, and Matrix Decision Wizard `'interface'` Scoring

**Files:**
- Modify: `src/components/genealogy/guidedPaths.ts`
- Modify: `src/components/studio/ArchitectureDiffStudio.tsx:57-77`
- Modify: `src/components/matrix/decisionWizard.ts`
- Test: `tests/genealogy.test.tsx`, `tests/studio-diff.test.tsx`, `tests/detail-and-matrix.test.tsx`

**Interfaces:**
- Consumes: 57-paper `src/generated/corpus.json` (Task 3), `interface_solver` family (Task 1).
- Produces:
  - 4th path `interface-stokes` (`介面與 Stokes 算子專題（7 篇）`).
  - Studio A presets `'XI-DeepONet'`, `'Stokes DCC-PINN'`, `'對比：IONet vs XI-DeepONet'`.
  - `ExtraNeedChoice = 'uq' | 'multi' | 'nwidth' | 'interface' | 'standard'` with `-3.5` base penalty on `interface_solver` precursors and `+6.5` boost on true interface operators.

- [ ] **Step 1: Write failing tests covering Guided Path #4, precursor badges, Studio presets, detail page, and Decision Wizard `'interface'` scoring**
  - `tests/genealogy.test.tsx`: Guided Path #4 filters to 7 cards and restores 57 on clear; `PaperNode` renders `precursor-badge` on `tseng2023stokesdccpinn` and omits it on `bi2024xideeponet`.
  - `tests/studio-diff.test.tsx`: clicking `'對比：IONet vs XI-DeepONet'` opens Compare Mode (`wu2024ionet` vs `bi2024xideeponet`); clicking `'Stokes DCC-PINN'` renders `svg[data-blueprint="interface_solver"]` + `DeeponetContrastPanel`.
  - `tests/detail-and-matrix.test.tsx`: `/paper/tseng2023stokesdccpinn` shows precursor chip and hides empty `pde-demo-slot`; `recommendOperators(corpus.papers, { geometry: 'any', dataRegime: 'physics', extraNeed: 'interface', inferenceScale: 'any' })` returns Top 3 all from `interface-problems` with `family !== 'interface_solver'`; Matrix UI exposes the `'含介面跳躍、高對比係數或不連續解'` choice.

- [ ] **Step 2: Run the tests to verify they fail**
  - Run: `npx vitest run tests/genealogy.test.tsx tests/studio-diff.test.tsx tests/detail-and-matrix.test.tsx` → Expected: FAIL.

- [ ] **Step 3: Implement Guided Path #4, Studio A presets, and Decision Wizard `'interface'` scoring**
  - Update `guidedPaths.ts`, `ArchitectureDiffStudio.tsx`, and `decisionWizard.ts` per Spec §4.4 & §4.6.

- [ ] **Step 4: Run typecheck and full Vitest suite**
  - Run: `npx tsc --noEmit && npm test` → Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/components/genealogy/guidedPaths.ts src/components/studio/ArchitectureDiffStudio.tsx src/components/matrix/decisionWizard.ts tests/genealogy.test.tsx tests/studio-diff.test.tsx tests/detail-and-matrix.test.tsx`
  - `git commit -m "feat(discovery): add interface guided path, Studio compare presets, and Decision Wizard interface scoring"`

---

### Task 5: Wave 1 Deep Research Survey (`Elliptic → Stokes Interface Operator Learning`) & Wave 1 Verification Gate

**Files:**
- Create: `docs/research/interface-operator-learning-survey.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: Verified equations/metrics from all 10 Wave 1 papers and the uploaded `ELM-IONet` PDF.
- Produces: Publication-grade Traditional Chinese research survey at `docs/research/interface-operator-learning-survey.md` (with Section 6 framed cleanly for Wave 2 empirical results populated in Task 8) and updated `README.md`.

- [ ] **Step 1: Author `docs/research/interface-operator-learning-survey.md`**
  - Cover all 6 sections of Spec §4.7: (1) Unified Elliptic & Stokes Interface PDE formulations & jump/traction/incompressibility conditions, (2) Failure modes of vanilla DeepONet/FNO at interfaces, (3) 4-paradigm taxonomy & comparison table, (4) Deep side-by-side analysis of IONet vs. XI-DeepONet vs. ELM-IONet (with exact uploaded PDF Eqs. 6–21 & Tables 3/4/6/9/10/13), (5) Concrete design roadmap for Stokes Interface Operator Learning (dual pressure-jump / velocity-cusp Trunk, soft vs. streamfunction vs. Hybrid-MAC divergence-free enforcement, curvature/level-set Branch conditioning, open benchmarks), (6) Wave 2 `elliptic_interface_2d` empirical results section (populated in Task 8; zero `TODO` strings).

- [ ] **Step 2: Update `README.md` for Wave 1 milestone**
  - Update counts (57 papers, 89 edges, 7 tracks, 4 guided paths, 7 blueprint families), add `interface-problems` to `import_bibtex.py` docs, and link `docs/research/interface-operator-learning-survey.md`.

- [ ] **Step 3: Run Wave 1 verification gate**
  - Run: `npm run build:corpus && npx tsc --noEmit && npm test && VITE_BASE_PATH=/neural-operator-zoo/ npm run build`
  - Expected: Exit code 0, zero errors, zero `TODO` strings in `data/` or `docs/research/`.

- [ ] **Step 4: Commit Wave 1 milestone**
  - `git add docs/research/interface-operator-learning-survey.md README.md`
  - `git commit -m "docs(research): add Elliptic-to-Stokes interface operator learning survey (Wave 1 complete)"`

---

## Wave 2: Reproducible CPU 2D Elliptic Interface Benchmark & Studio B Contour Overlay

### Task 6: Backward-Compatible `interfaceLevelSet` Schema & Studio B $\phi=0$ Contour Overlay

**Files:**
- Modify: `src/types/pde.ts:129-149,394-428`
- Modify: `public/schemas/pde-dataset.schema.json`
- Modify: `src/components/pde/ScientificCanvas2D.tsx`
- Modify: `src/components/pde/PdeBenchmarkExplorer.tsx:760-820,1350-1370`
- Modify: `src/pages/PaperDetailPage.tsx:89-114`
- Test: `tests/scientific-plotter.test.tsx`

**Interfaces:**
- Consumes: Existing `PdeDataset2DSchema`, `ScientificCanvas2D`, `PdeBenchmarkExplorer`, `PaperDetailPage`.
- Produces:
  - Optional `interfaceLevelSet?: number[][]` on `PdeDataset2D` samples (validated to shape `(ny, nx)` when present; omitted safely on `darcy_2d`).
  - `ScientificCanvas2D` optional prop `contourField?: number[][]` rendering a crisp SVG zero-level-set contour overlay (`data-testid="interface-contour-overlay"`) via marching-squares interpolation aligned with bottom-up math coordinates (`iy = 0` at bottom).
  - `elliptic_interface_2d` labels registered in `PdeBenchmarkExplorer.tsx` (`'2D Elliptic Interface'` / `'Interface 2D'`) and `PaperDetailPage.tsx` (`PDE_DEMO_META`).

- [ ] **Step 1: Write failing tests for `interfaceLevelSet` schema validation and `ScientificCanvas2D` zero-contour overlay**
  - In `tests/scientific-plotter.test.tsx`:
    - Assert `PdeDatasetSchema.parse` accepts a 2D dataset with a valid `ny × nx` `interfaceLevelSet`, accepts a 2D dataset without `interfaceLevelSet`, and rejects a 2D dataset whose `interfaceLevelSet` has mismatched dimensions.
    - Assert `<ScientificCanvas2D ... contourField={circlePhi} />` renders `data-testid="interface-contour-overlay"` containing a non-empty SVG `<path d="M ... L ...">` (zero-level-set segments), while omitting `contourField` renders no `interface-contour-overlay` element.

- [ ] **Step 2: Run the tests to verify they fail**
  - Run: `npx vitest run tests/scientific-plotter.test.tsx` → Expected: FAIL.

- [ ] **Step 3: Implement optional `interfaceLevelSet` schema, marching-squares SVG overlay, and UI metadata**
  - In `src/types/pde.ts`: add `interfaceLevelSet: Array2D.optional()` to `PdeDataset2DSchema` sample object, and in `.superRefine` validate `sample.interfaceLevelSet` against `(ny, nx)` when defined.
  - In `public/schemas/pde-dataset.schema.json`: mirror optional `interfaceLevelSet` 2D array definition on 2D sample schema.
  - In `src/components/pde/ScientificCanvas2D.tsx`:
    - Add `contourField?: number[][]` to `ScientificCanvas2DProps`.
    - Implement pure helper `extractZeroContourPath(field: number[][]): string` computing linear-interpolated cell-edge zero crossings in `viewBox="0 0 nx ny"` (mapping `iy` to `ny - 1 - iy` to match bottom-up canvas rows).
    - When `contourPath` is non-empty, render a high-contrast dual-stroke (dark halo + crisp white dashed line) `<svg data-testid="interface-contour-overlay" className="pointer-events-none absolute inset-0 h-full w-full" ...>` over the `<canvas>`.
  - In `src/components/pde/PdeBenchmarkExplorer.tsx`: pass `contourField={sample.interfaceLevelSet}` to all 4 `ScientificCanvas2D` panels in `PdeView2D`, and add `elliptic_interface_2d` entries to the problem label maps.
  - In `src/pages/PaperDetailPage.tsx`: add `elliptic_interface_2d` entry to `PDE_DEMO_META`.

- [ ] **Step 4: Run typecheck and Vitest suite**
  - Run: `npx tsc --noEmit && npm test` → Expected: PASS (existing `darcy_2d` unaffected).

- [ ] **Step 5: Commit**
  - `git add src/types/pde.ts public/schemas/pde-dataset.schema.json src/components/pde/ScientificCanvas2D.tsx src/components/pde/PdeBenchmarkExplorer.tsx src/pages/PaperDetailPage.tsx tests/scientific-plotter.test.tsx`
  - `git commit -m "feat(pde-ui): add optional interfaceLevelSet schema and 2D zero-contour overlay"`

---

### Task 7: Reproducible CPU 2D Elliptic Interface Benchmark (`experiments/pde_elliptic_interface2d.py`)

**Files:**
- Create: `experiments/pde_elliptic_interface2d.py`
- Modify: `experiments/run_all.py`
- Generate: `public/data/pde/elliptic_interface_2d.json`
- Modify: `public/data/pde/manifest.json`
- Modify: `tests/test_pde_experiments.py`

**Interfaces:**
- Consumes: `experiments/common.py` (`CNNBranch2d`, `VanillaDeepONet`, `count_parameters`, `rel_l2`, `round_nested`, `round_sig`, `set_seed`, `write_json`), `PdeDataset2DSchema` from Task 6.
- Produces:
  - `run_elliptic_interface2d_benchmark(output_dir: Path = OUTPUT_DIR, seed: int = 42) -> dict[str, Any]` in `experiments/pde_elliptic_interface2d.py`.
  - Verified `public/data/pde/elliptic_interface_2d.json` (32×32 grid on $[-1,1]^2$, 4 representative test samples spanning variable radii $r_0 \in [0.35, 0.65]$ and $\alpha^+ \in [10, 50]$, 4 models: `vanilla_deeponet`, `ionet_fixed`, `xi_deeponet`, `elm_ionet`, plus `interfaceLevelSet` per sample, no `sharedBasisModes`).
  - Updated `public/data/pde/manifest.json` (5 problems total).

- [ ] **Step 1: Verify Python environment (`.venv` or system Python with `torch`, `numpy`, `scipy`, `pytest`)**
  - Run: `(.venv/bin/python -c "import torch, numpy, scipy, pytest; print('VENV_OK')" 2>/dev/null) || (python3 -c "import torch, numpy, scipy, pytest; print('SYS_OK')")`
  - If `.venv` is missing, bootstrap CPU PyTorch + `experiments/requirements.txt` following `README.md` §"環境建置與執行".

- [ ] **Step 2: Update `tests/test_pde_experiments.py` with failing assertions for Benchmark #5 (`elliptic_interface_2d`)**
  - Add `"elliptic_interface_2d"` to `EXPECTED_IDS`.
  - Update `"ZOD_AND_KATEX_OK:4"` → `"ZOD_AND_KATEX_OK:5"`.
  - In `test_all_pde_jsons_exist_and_are_finite`: when `"interfaceLevelSet"` is present on a 2D sample, assert shape `(ny, nx)` and both `< 0` and `> 0` values exist (valid interface crossing).
  - In `test_scientific_contrasts_hold`: load `elliptic_interface_2d.json` and assert:
    - `m["xi_deeponet"]["meanRelL2"] < m["vanilla_deeponet"]["meanRelL2"]`
    - `m["xi_deeponet"]["meanRelL2"] < m["ionet_fixed"]["meanRelL2"]`
    - `m["elm_ionet"]["meanRelL2"] < m["vanilla_deeponet"]["meanRelL2"]`
  - Run: `pytest tests/test_pde_experiments.py -v` → Expected: FAIL (`elliptic_interface_2d.json` missing).

- [ ] **Step 3: Implement `experiments/pde_elliptic_interface2d.py` and register in `experiments/run_all.py`**
  - Generate deterministic dataset (`seed=42`, `N_train=160`, `N_test=40`, `32×32` grid on `[-1, 1]^2`) using Spec §5's exact analytical jump solution:
    - Sample $r_0 \sim \mathcal{U}[0.35, 0.65]$, $\alpha^+ \sim \mathcal{U}[10, 50]$ ($\alpha^- = 1$), $\phi(x,y) = \sqrt{x^2+y^2} - r_0$, $\alpha(x,y) = \alpha^- \mathbf{1}_{\phi<0} + \alpha^+ \mathbf{1}_{\phi\ge 0}$.
    - Exact solution: $u^- = r^2/\alpha^- + 0.35 x y$, $u^+ = r^2/\alpha^+ + (1/\alpha^- - 1/\alpha^+) r_0^2 + 0.85 + 0.25\sin(\pi x)\cos(\pi y)$.
  - Implement and train the 4 models cleanly on CPU:
    1. `vanilla_deeponet` (`lu2021deeponet`): `CNNBranch2d` on normalized $\alpha(x,y)$ + MLP Trunk on $(x,y)$, AdamW + CosineAnnealingLR.
    2. `ionet_fixed` (`wu2024ionet`): Two separate subdomain Branch+Trunk pairs partitioned along fixed reference circle $r_{\text{ref}} = 0.5$ ($\Omega_1^{\text{ref}}: r < 0.5$, $\Omega_2^{\text{ref}}: r \ge 0.5$), each predicting its fixed subdomain mask.
    3. `xi_deeponet` (`bi2024xideeponet`): 2-channel CNN Branch on $[\alpha_{\text{norm}}(x,y), \phi(x,y)]$ + augmented MLP Trunk on $(x, y, |\phi(x,y)|, I_\phi(x,y))$ where $I_\phi = \text{sign}(\phi) \in \{-1, +1\}$.
    4. `elm_ionet` (`li2026elmionet`): Extension-and-projection randomized Tanh features on $(x, y, |\phi|, I_\phi)$ & input descriptors (encoding $\alpha(x,y)$ and $\phi(x,y)$ statistics/subsampled grid) solved via regularized QR / SVD preconditioning (guarding numerical conditioning with truncated/ridge QR so zero NaNs ever arise across variable radii; `params = p * p` readout weights matching ELM-IONet Table 2/6).
  - Export 4 representative test samples covering small ($r_0 \approx 0.37$), medium ($r_0 \approx 0.50$), large ($r_0 \approx 0.63$), and extreme-contrast ($\alpha^+ \approx 48$) interfaces, with `interfaceLevelSet: round_nested(phi, 5)` and `relatedPaperIds: ["hu2022dcsnn", "wu2024ionet", "bi2024xideeponet", "li2026elmionet", "roy2026phideeponet"]`.
  - Register `run_elliptic_interface2d_benchmark` in `experiments/run_all.py` (update log message to 5 benchmarks).
  - Run `experiments/pde_elliptic_interface2d.py` and append its `manifest_entry` into `public/data/pde/manifest.json` (preserving the 4 existing verified benchmark files bit-for-bit).

- [ ] **Step 4: Run pytest cross-validation (NumPy + TS Zod + KaTeX)**
  - Run: `.venv/bin/pytest tests/test_pde_experiments.py -v` (or `pytest`).
  - Expected: PASS (`ZOD_AND_KATEX_OK:5`, all 5 scientific contrasts hold, zero NaN/Inf).

- [ ] **Step 5: Commit**
  - `git add experiments/pde_elliptic_interface2d.py experiments/run_all.py public/data/pde/elliptic_interface_2d.json public/data/pde/manifest.json tests/test_pde_experiments.py`
  - `git commit -m "feat(experiments): add reproducible 2D variable-radius Elliptic Interface CPU benchmark"`

---

### Task 8: Cross-Link Benchmark to Corpus Papers, Populate Survey Empirical Section, README & Final Full-Stack Gate

**Files:**
- Modify: `data/papers/{hu2022dcsnn,wu2024ionet,bi2024xideeponet,li2026elmionet,roy2026phideeponet}.yaml` (`pdeDemoIds: [elliptic_interface_2d]`)
- Modify: `tests/corpus-integrity.test.ts` (add `'elliptic_interface_2d'` to `VALID_PDE_DEMO_IDS`)
- Regenerate: `src/generated/corpus.json`
- Modify: `docs/research/interface-operator-learning-survey.md` (populate Section 6 with actual measured `seed=42` results from `elliptic_interface_2d.json`)
- Modify: `README.md` (add Benchmark #5 row with exact measured `seed=42` numbers; update "4 組" → "5 組")

**Interfaces:**
- Consumes: Verified `public/data/pde/elliptic_interface_2d.json` (Task 7) and 57-paper corpus (Task 3).
- Produces: Fully cross-linked 57-paper corpus + 5-benchmark Studio B + empirically backed research survey, passing every TS, Vitest, pytest, and Vite production build gate.

- [ ] **Step 1: Update `tests/corpus-integrity.test.ts` to require `'elliptic_interface_2d'` demo coverage**
  - Add `'elliptic_interface_2d'` to `VALID_PDE_DEMO_IDS`.
  - Run: `npx vitest run tests/corpus-integrity.test.ts` → Expected: FAIL (`elliptic_interface_2d` linked by 0 papers).

- [ ] **Step 2: Link `pdeDemoIds: ['elliptic_interface_2d']` in the 5 interface paper YAMLs and recompile corpus**
  - Update `hu2022dcsnn`, `wu2024ionet`, `bi2024xideeponet`, `li2026elmionet`, `roy2026phideeponet` YAMLs.
  - Run `npm run build:corpus`.

- [ ] **Step 3: Populate Section 6 of `docs/research/interface-operator-learning-survey.md` and update `README.md`**
  - Fill Section 6 with the exact measured `seed=42` `meanRelL2`, parameter count, training wall-clock time, and per-radius error analysis (small vs. mid vs. large $r_0$ showing why `ionet_fixed` peaks at $r_0 \approx 0.5$ while `xi_deeponet` & `elm_ionet` stay accurate across all radii).
  - Add the 5th benchmark row to `README.md` and update "4 組" → "5 組".

- [ ] **Step 4: Run complete end-to-end Wave 1 + Wave 2 verification gate**
  - Run:
    1. `npm run build:corpus`
    2. `npx tsc --noEmit`
    3. `npm test`
    4. `.venv/bin/pytest -v` (or `pytest -v`)
    5. `VITE_BASE_PATH=/neural-operator-zoo/ npm run build`
  - Expected: All 5 commands exit 0 with zero errors and zero `TODO` strings.

- [ ] **Step 5: Commit**
  - `git add data/papers/hu2022dcsnn.yaml data/papers/wu2024ionet.yaml data/papers/bi2024xideeponet.yaml data/papers/li2026elmionet.yaml data/papers/roy2026phideeponet.yaml src/generated/corpus.json tests/corpus-integrity.test.ts docs/research/interface-operator-learning-survey.md README.md`
  - `git commit -m "feat(interface): cross-link 2D elliptic interface benchmark and complete empirical survey"`
