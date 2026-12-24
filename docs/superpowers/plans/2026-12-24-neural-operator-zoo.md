# Neural Operator Zoo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and deploy **Neural Operator Zoo** (`albertwang1104/neural-operator-zoo`), a static, YAML-driven interactive knowledge base and three-level visualization website (macro DAG genealogy, meso Architecture Diff Studio + Branch–Trunk math lab, and micro real CPU-trained 4-PDE explorer) covering 34+ full-text-verified Operator Learning & DeepONet papers.

**Architecture:** All literature lives as one YAML file per paper (`data/papers/*.yaml`) plus `data/tracks.yaml` and `data/edges.yaml`, validated and compiled at build time (Zod + Kahn's DAG check + strict KaTeX check) into `src/generated/corpus.json`. The frontend is a static Vite + React 19 + TypeScript SPA using `HashRouter`, `@xyflow/react` + `dagre`, KaTeX, custom interactive SVGs for Architecture Diffs, and a lightweight Canvas/SVG scientific plotting engine loading precomputed JSON from a reproducible CPU Python PDE suite (`experiments/`) or client-dropped local lab JSONs.

**Tech Stack:** Vite 6, React 19, TypeScript 5, Tailwind CSS v4, `react-router-dom` (`HashRouter`), `@xyflow/react`, `dagre`, `katex`, `zod`, `js-yaml`, `lucide-react`, Vitest + React Testing Library; Python 3.12, CPU PyTorch, NumPy, SciPy, PyYAML, `bibtexparser`, `pytest`; GitHub Actions → GitHub Pages.

**Spec:** [docs/superpowers/specs/2026-12-24-neural-operator-zoo-design.md](file:///home/antigravity/albertwang1104/neural-operator-zoo/docs/superpowers/specs/2026-12-24-neural-operator-zoo-design.md)

## Global Constraints

- **Language:** Traditional Chinese (`zh-TW`) UI and analysis prose; original English paper titles, author names, technical terms, math notation, and BibTeX verbatim.
- **Zero Hallucinated Citations or Numbers:** Every paper's bibliographic metadata (title, authors, year, venue, arXiv ID, DOI, official GitHub repo, BibTeX) is verified via arXiv/OpenAlex/web APIs. Every numeric metric in `benchmarks[].result` is extracted from verified open-access full text (arXiv PDF/HTML/LaTeX) with `benchmarks[].source` citing the table/section; strictly paywalled or pure theory papers use `"N/A (Paywalled)"` or `"N/A (Theoretical)"`.
- **Routing & Subpath Safety:** `HashRouter` only; Vite `base` defaults to `/neural-operator-zoo/` in production builds (`VITE_BASE_PATH`) and `/` in dev.
- **CPU-Only Reproducibility:** All 4 Python PDE benchmarks in `experiments/` run deterministically on CPU (`seed=42`) in under ~5 minutes total wall-clock and produce authentic numerical solutions + trained model predictions (no synthetic fake errors).
- **Editorial Visual System:** Distill.pub / Nature academic editorial feel — warm paper light mode (`#FAF8F4`), deep slate dark mode (`#111317`), serif headings + sans body + monospace code/metrics, 6 low-saturation academic track accents.
- **Static & Data-Driven:** Zero backend servers; adding a new paper requires only adding `data/papers/<id>.yaml` (+ optional `data/edges.yaml` entry); adding a new PDE benchmark requires only dropping a JSON into `public/data/pde/` + `manifest.json` OR dragging a local JSON into Studio B.

## Review Focus

1. **Cyclic or dangling references in `data/edges.yaml`** — `scripts/build-corpus.ts` must fail fast with the offending cycle or missing paper ID rather than looping Dagre or crashing React Flow at runtime (tested in Task 1).
2. **Malformed LaTeX strings in any YAML paper file** — `scripts/build-corpus.ts` must run `katex.renderToString(..., { throwOnError: true })` on every equation field and report the exact `paperId.field` on failure (tested in Task 1).
3. **Zotero `.bib` entries containing LaTeX diacritics (`\"{o}`, `\'e`), missing DOIs, duplicates, or offline network failures** — `scripts/import_bibtex.py` must sanitize text cleanly, skip existing files unless `--force`, and degrade gracefully when offline (tested in Task 3).
4. **Wide KaTeX display formulas on narrow viewports & invalid `#/paper/:id` URLs** — display math must scroll horizontally within its container without causing page overflow, and unknown slugs must show a clean recovery state (tested in Tasks 4 & 5).
5. **Malformed, NaN-containing, shape-mismatched, or constant-value (`min === max`) local PDE JSON files dropped into Studio B** — client-side Zod validation must reject bad shapes with actionable field-level messages, and the Canvas colormap mapper must guard `min === max` / non-finite values without NaN pixels (tested in Tasks 9 & 10).

---

## File Structure Overview

- **Build & Data Pipeline:** `package.json`, `vite.config.ts`, `tsconfig.json`, `vitest.config.ts`, `src/types/corpus.ts`, `src/types/pde.ts`, `scripts/build-corpus.ts`, `scripts/import_bibtex.py`
- **Literature Corpus:** `data/tracks.yaml`, `data/edges.yaml`, `data/papers/*.yaml` (34–36 verified files)
- **Editorial Shell & Core UI:** `src/styles/editorial.css`, `src/context/ThemeContext.tsx`, `src/context/CorpusContext.tsx`, `src/components/math/KaTeXMath.tsx`, `src/components/layout/Header.tsx`, `src/components/layout/CommandSearchModal.tsx`, `src/App.tsx`
- **Pages & Domain Components:**
  - Overview & Genealogy: `src/components/genealogy/{layoutDagre.ts,PaperNode.tsx,GenealogyDag.tsx,TimelineView.tsx,DirectoryGrid.tsx,PaperPreviewDrawer.tsx}`, `src/pages/OverviewPage.tsx`
  - Paper Detail & Matrix: `src/pages/PaperDetailPage.tsx`, `src/components/matrix/exportUtils.ts`, `src/pages/MatrixPage.tsx`
  - Architecture Diff Studio: `src/components/studio/{VanillaDeepONetBlueprint.tsx,NonDeepONetBlueprints.tsx,ArchitectureDiffStudio.tsx}`
  - Scientific Plotter & PDE Lab: `src/components/pde/{colormaps.ts,ScientificCanvas2D.tsx,ScientificPlot1D.tsx,PdeBenchmarkExplorer.tsx,LocalDatasetDropzone.tsx}`, `src/components/studio/BranchTrunkLab.tsx`, `src/pages/StudioPage.tsx`
- **Python PDE Experiments:** `experiments/{requirements.txt,common.py,pde_antiderivative.py,pde_advection.py,pde_burgers.py,pde_darcy2d.py,run_all.py}`, `public/data/pde/{manifest,antiderivative_1d,advection_1d,burgers_1d,darcy_2d}.json`
- **CI/CD & Docs:** `.github/workflows/deploy.yml`, `README.md`

---

### Task 1: Project Scaffold, Shared Zod Schemas & Corpus Build Compiler

**Files:**
- Create: `package.json`, `vite.config.ts`, `tsconfig.json`, `vitest.config.ts`, `index.html`, `.gitignore`
- Create: `src/types/corpus.ts`
- Create: `src/types/pde.ts`
- Create: `scripts/build-corpus.ts`
- Test: `tests/corpus-compiler.test.ts`

**Interfaces:**
- Consumes: `data/tracks.yaml`, `data/papers/*.yaml`, `data/edges.yaml`
- Produces:
  - `src/types/corpus.ts`: `TrackSchema`, `PaperSchema`, `EdgeSchema`, `CorpusSchema`, `DeepONetBlockId` (`'input' | 'branch' | 'trunk' | 'fusion' | 'loss' | 'geometry'`), `BlueprintFamily` (`'deeponet' | 'fno' | 'gno' | 'cno' | 'transformer' | 'foundation'`), and inferred TS types `Track`, `Paper`, `LineageEdge`, `Corpus`.
  - `src/types/pde.ts`: `PdeManifestSchema`, `PdeDatasetSchema` (discriminated union on `dimension: '1d' | '1d_spacetime' | '2d'`), `BasisDecompositionSchema`, and inferred TS types `PdeManifest`, `PdeDataset`, `PdeModelMeta`, `BasisDecomposition`.
  - `scripts/build-corpus.ts`: `compileCorpus(dataDir: string): Corpus` (pure, testable function) plus CLI entrypoint writing `src/generated/corpus.json` and `public/schemas/pde-dataset.schema.json`.

- [ ] **Step 1: Initialize Vite + React 19 + TypeScript + Tailwind v4 + Vitest project configuration**

Install dependencies: `react`, `react-dom`, `react-router-dom`, `@xyflow/react`, `dagre`, `katex`, `zod`, `js-yaml`, `lucide-react`; dev dependencies: `vite`, `@vitejs/plugin-react`, `tailwindcss`, `@tailwindcss/vite`, `typescript`, `tsx`, `vitest`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`, `@types/react`, `@types/react-dom`, `@types/katex`, `@types/js-yaml`, `@types/dagre`.
Configure `vite.config.ts` with `base: process.env.VITE_BASE_PATH ?? '/'` and npm scripts `build:corpus`, `dev`, `build`, `preview`, `test`.

- [ ] **Step 2: Write the failing compiler & schema tests in `tests/corpus-compiler.test.ts`**

```ts
import { describe, it, expect } from 'vitest';
import { compileCorpus } from '../scripts/build-corpus';
import { PdeDatasetSchema } from '../src/types/pde';

describe('compileCorpus', () => {
  it('compiles valid tracks, papers, and edges into a normalized Corpus', () => { /* temp fixture dir -> expects tracks, papers, edges, adjacency maps */ });
  it('throws descriptive error when edges.yaml contains a cycle', () => { /* A -> B -> A -> expects /cycle/i */ });
  it('throws descriptive error when an edge references a missing paper id', () => { /* expects missing id */ });
  it('throws descriptive error when a paper contains invalid KaTeX syntax', () => { /* "\\frac{1}{" -> expects paperId & KaTeX error */ });
  it('requires non-empty modifiedBlocks when architectureDiff.baseDiagram is "deeponet" (except vanilla baseline)', () => { /* expects validation error */ });
});

describe('PdeDatasetSchema', () => {
  it('accepts valid 1d, 1d_spacetime, and 2d datasets and rejects mismatched prediction array lengths', () => { /* asserts safeParse */ });
});
```

- [ ] **Step 3: Run tests to verify failure**

Run: `npx vitest run tests/corpus-compiler.test.ts`
Expected: FAIL because `src/types/corpus.ts`, `src/types/pde.ts`, and `scripts/build-corpus.ts` do not exist yet.

- [ ] **Step 4: Implement `src/types/corpus.ts`, `src/types/pde.ts`, and `scripts/build-corpus.ts`**

- Implement Zod schemas matching Section 7 of the spec exactly, including `benchmarks[].source` and `architectureDiff.deeponetContrast` (nullable for DeepONet family, populated for non-DeepONet reference schematics).
- In `scripts/build-corpus.ts`, implement `compileCorpus(dataDir: string): Corpus`:
  1. Load & validate `tracks.yaml`, all `papers/*.yaml`, and `edges.yaml`.
  2. Verify every paper's `id` matches its filename stem and its `track` exists in `tracks.yaml`.
  3. Verify every edge's `source` and `target` exist in `papers`.
  4. Run Kahn's topological sort to assert strict DAG acyclicity (throw naming cyclic nodes on failure).
  5. Run `katex.renderToString(expr, { throwOnError: true, displayMode: true })` on `mathFormulation.equation`, `vanillaFormula`, and `variantFormula`.
  6. Sort papers chronologically (`year`, then `id`) and emit `src/generated/corpus.json` + JSON Schema file `public/schemas/pde-dataset.schema.json` when invoked as CLI.

- [ ] **Step 5: Run tests to verify they pass**

Run: `npx vitest run tests/corpus-compiler.test.ts`
Expected: PASS (all 6 test cases green).

- [ ] **Step 6: Commit Task 1**

```bash
git add package.json package-lock.json vite.config.ts tsconfig.json vitest.config.ts index.html .gitignore src/types/ scripts/build-corpus.ts tests/corpus-compiler.test.ts
git commit -m "feat: scaffold Vite React TS project, Zod schemas, and build-time corpus compiler"
```

---

### Task 2: Verified 34-Paper Literature Corpus (`data/tracks.yaml`, `data/papers/*.yaml`, `data/edges.yaml`)

**Files:**
- Create: `data/tracks.yaml`
- Create: `data/papers/*.yaml` (34–36 verified paper YAML files covering all 6 tracks)
- Create: `data/edges.yaml`
- Test: `tests/corpus-integrity.test.ts`

**Interfaces:**
- Consumes: `compileCorpus` from `scripts/build-corpus.ts`, `PaperSchema` from `src/types/corpus.ts`
- Produces: Complete compiled `src/generated/corpus.json` containing 34–36 verified papers across 6 tracks and connected DAG lineage edges.

- [ ] **Step 1: Create `data/tracks.yaml` defining the 6 thematic tracks with exact light/dark editorial colors from Section 6 of the spec**

Tracks: `foundation-theory`, `physics-weak`, `basis-nwidth`, `multi-uq`, `geometry-hybrid`, `operator-baselines`.

- [ ] **Step 2: Research, verify primary sources, and extract full-text benchmark tables for all 6 tracks in parallel**

Use `literature-search-arxiv`, `literature-search-openalex`, `paper-finder`, and web verification (dispatching parallel research workers per track to stay thorough and fast):
- For every paper in the 34–36 roster:
  1. Confirm exact published title, complete author list, publication year, venue, verified `arxiv` URL, verified `doi` URL (if assigned), verified official `code` GitHub URL (if publicly released; `null` if none), and exact BibTeX.
  2. Fetch open-access full text (arXiv HTML/PDF/LaTeX) to extract exact equations and quantitative benchmark numbers (`benchmarks[].result` + `benchmarks[].source` citing exact Table/Section, e.g., `"Table 2, arXiv:2103.10974"`).
  3. If a paper is strictly behind a publisher paywall with no open-access preprint, record `"N/A (Paywalled)"`; if purely theoretical without empirical PDE error tables, record `"N/A (Theoretical)"`. Never estimate or fabricate numbers.
  4. Replace any tentative roster entry (e.g., exact Separable DeepONet, Domain-Decomposition DeepONet, Bayesian DeepONet, Graph-DeepONet, Transformer-DeepONet) with the verified canonical paper in that niche.

- [ ] **Step 3: Author all 34–36 `data/papers/<id>.yaml` files and `data/edges.yaml`**

Ensure:
- Every DeepONet family & hybrid paper defines `baseDiagram: deeponet` with accurate `modifiedBlocks`, `blockAnnotations`, `vanillaFormula`, and `variantFormula`.
- Every `operator-baselines` paper defines its matching `baseDiagram` (`fno | gno | cno | transformer | foundation`) and rich `deeponetContrast` comparing it against DeepONet's Branch–Trunk paradigm.
- Papers connected to our 4 built-in PDE experiments declare `pdeDemoIds` (`antiderivative_1d`, `advection_1d`, `burgers_1d`, `darcy_2d`).
- `data/edges.yaml` connects every single paper into a meaningful, strictly acyclic historical lineage DAG rooted at Chen & Chen (1995) / Li et al. (2020 GNO).

- [ ] **Step 4: Write corpus integrity verification test in `tests/corpus-integrity.test.ts`**

```ts
describe('Verified Neural Operator Zoo Corpus', () => {
  it('compiles cleanly with >= 32 papers spanning all 6 tracks', () => { /* compileCorpus('data') */ });
  it('has zero orphan papers outside edges.yaml and passes strict DAG acyclicity', () => { /* every paperId appears in >= 1 edge */ });
  it('contains verified primary links (arxiv or doi), non-empty BibTeX, benchmark source provenance, and zero TODO placeholders', () => { /* assert on every paper */ });
});
```

- [ ] **Step 5: Run corpus build & integrity tests**

Run: `npm run build:corpus && npx vitest run tests/corpus-integrity.test.ts`
Expected: PASS — `src/generated/corpus.json` generated with 0 schema errors, 0 KaTeX errors, 0 cycles, 0 orphans.

- [ ] **Step 6: Commit Task 2**

```bash
git add data/ tests/corpus-integrity.test.ts
git commit -m "feat: add 34+ full-text-verified neural operator & DeepONet papers and lineage DAG"
```

---

### Task 3: Python Environment & Zotero BibTeX Importer CLI (`scripts/import_bibtex.py`)

**Files:**
- Create: `experiments/requirements.txt`
- Create: `scripts/import_bibtex.py`
- Test: `tests/test_import_bibtex.py`

**Interfaces:**
- Consumes: Zotero-exported `.bib` files; optional arXiv & OpenAlex HTTP APIs when `--enrich` is enabled
- Produces:
  - `scripts/import_bibtex.py`: `parse_bibtex_file(path: Path) -> list[dict]`, `derive_paper_id(entry: dict) -> str`, `clean_latex_text(text: str) -> str`, `enrich_metadata(entry: dict, timeout: float = 5.0) -> dict`, `scaffold_paper_yaml(entry: dict, track: str) -> dict`, plus CLI entrypoint `main(argv)`.

- [ ] **Step 1: Set up local Python venv (`.venv/`) and install CPU dependencies**

Create `experiments/requirements.txt` (`numpy`, `scipy`, `pyyaml`, `bibtexparser`, `pytest`, plus CPU PyTorch installation note/index URL) and install into `.venv/` (gitignored).

- [ ] **Step 2: Write failing pytest tests in `tests/test_import_bibtex.py`**

```python
def test_clean_latex_diacritics_and_braces():
    assert clean_latex_text(r"Raoni{\'c}, Bogdan and {DeepONet}") == "Raonić, Bogdan and DeepONet"

def test_parse_and_scaffold_skips_existing_unless_force(tmp_path):
    # Creates sample .bib with 2 entries, runs CLI twice; asserts idempotent skip and overwrite with --force

def test_enrich_gracefully_handles_offline_failure(monkeypatch):
    # Simulates URLError / timeout -> returns original entry untouched with warning, never raises
```

- [ ] **Step 3: Run pytest to verify failure**

Run: `.venv/bin/pytest tests/test_import_bibtex.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.import_bibtex'`).

- [ ] **Step 4: Implement `scripts/import_bibtex.py`**

Implement clean LaTeX accent stripping, slug generation (`<firstauthor><year><keyword>`), verbatim BibTeX retention, optional `--enrich` querying arXiv Atom API & OpenAlex works API with 5s timeout & graceful offline fallback, idempotent file skipping (unless `--force`), and printed 5-minute TODO checklist for human notes.

- [ ] **Step 5: Run pytest to verify pass**

Run: `.venv/bin/pytest tests/test_import_bibtex.py -v`
Expected: PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add experiments/requirements.txt scripts/import_bibtex.py tests/test_import_bibtex.py
git commit -m "feat: add Zotero BibTeX importer CLI with arXiv/OpenAlex enrichment"
```

---

### Task 4: Academic Editorial Design System, KaTeX Engine, Global Shell & `⌘K` Search

**Files:**
- Create: `src/styles/editorial.css`
- Create: `src/context/ThemeContext.tsx`
- Create: `src/context/CorpusContext.tsx`
- Create: `src/components/math/KaTeXMath.tsx`
- Create: `src/components/layout/Header.tsx`
- Create: `src/components/layout/CommandSearchModal.tsx`
- Create: `src/components/layout/Layout.tsx`
- Create: `src/main.tsx`, `src/App.tsx`
- Test: `tests/shell-and-math.test.tsx`

**Interfaces:**
- Consumes: `src/generated/corpus.json`, `src/types/corpus.ts`
- Produces:
  - `useCorpus(): { corpus: Corpus; paperById: Map<string, Paper>; trackById: Map<string, Track>; incomingEdges: Map<string, LineageEdge[]>; outgoingEdges: Map<string, LineageEdge[]> }`
  - `useTheme(): { theme: 'light' | 'dark'; toggleTheme: () => void }`
  - `KaTeXBlock({ math: string; className?: string })` & `KaTeXInline({ math: string })` (memoized render, horizontal scroll wrapper for wide display equations, error fallback)
  - `searchPapers(papers: Paper[], query: string): Paper[]` (exported pure search helper used by `CommandSearchModal` and filters)

- [ ] **Step 1: Write failing tests in `tests/shell-and-math.test.tsx`**

```tsx
describe('KaTeXMath', () => {
  it('renders valid LaTeX display math inside an overflow-x-auto container', () => { /* asserts .katex & overflow-x-auto */ });
  it('falls back gracefully to raw code block on invalid LaTeX without crashing', () => { /* asserts fallback text */ });
});
describe('searchPapers & ThemeContext', () => {
  it('matches papers by Chinese summary, English title, author, shortName, or PDE tag', () => { /* asserts ranked matches */ });
  it('persists dark mode toggle to localStorage and documentElement.dataset.theme', () => { /* asserts toggle */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/shell-and-math.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement editorial CSS tokens, KaTeX renderer, Contexts, Header, `⌘K` Modal, and `HashRouter` shell**

- In `index.html`, load Google Fonts (`Newsreader`, `Noto Serif TC`, `Inter`, `Noto Sans TC`, `JetBrains Mono`) with clean system fallbacks and page title `Neural Operator Zoo — DeepONet 與算子學習互動知識庫`.
- In `src/styles/editorial.css`, define CSS custom properties for light (`#FAF8F4` canvas, `#FFFFFF` card, `#E4DFD5` hairline, `#1A1D21` ink) and dark (`#111317` canvas, `#181C22` card, `#2A303B` border, `#E8E6E1` ink) plus all 6 academic track color variables.
- Wire `HashRouter` routes in `src/App.tsx`: `/` (`OverviewPage`), `/paper/:id` (`PaperDetailPage`), `/studio` (`StudioPage`), `/matrix` (`MatrixPage`), plus fallback redirect.

- [ ] **Step 4: Run test to verify pass**

Run: `npx vitest run tests/shell-and-math.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add index.html src/styles/ src/context/ src/components/math/ src/components/layout/ src/main.tsx src/App.tsx tests/shell-and-math.test.tsx
git commit -m "feat: add Distill editorial design system, KaTeX math renderer, and global shell"
```

---

### Task 5: Paper Detail View (`#/paper/:id`) & Comparison Matrix (`#/matrix`)

**Files:**
- Create: `src/pages/PaperDetailPage.tsx`
- Create: `src/components/matrix/exportUtils.ts`
- Create: `src/pages/MatrixPage.tsx`
- Test: `tests/detail-and-matrix.test.tsx`

**Interfaces:**
- Consumes: `useCorpus`, `KaTeXBlock`, `KaTeXInline`; optional `PdeMiniPreviewSlot` prop/import wired in Task 10
- Produces:
  - `PaperDetailPage` (reads `:id` param, renders sticky citation header, 5 structured sections, verified benchmark table with `source` provenance, one-click BibTeX copy, upstream/downstream lineage footer, clean 404 recovery UI for unknown IDs)
  - `exportUtils.ts`: `exportPapersToCsv(papers: Paper[], tracks: Map<string, Track>): string`, `exportPapersToMarkdown(papers: Paper[], tracks: Map<string, Track>): string`
  - `MatrixPage` (sortable 10-column matrix, multi-track + boolean filters, column toggles, Pin-to-Compare bar up to 4 papers with direct 2-paper jump to `#/studio?paper=A&compare=B`, CSV/Markdown export buttons)

- [ ] **Step 1: Write failing tests in `tests/detail-and-matrix.test.tsx`**

```tsx
describe('PaperDetailPage', () => {
  it('renders sticky citation links, BibTeX copy button, 5 structured sections, and lineage links for a valid paper', () => { /* MemoryRouter /paper/lu2021deeponet */ });
  it('renders a helpful not-found recovery card with back-to-overview link for unknown paper id', () => { /* /paper/nonexistent */ });
});
describe('MatrixPage & exportUtils', () => {
  it('escapes commas, quotes, and pipes in CSV and Markdown exports', () => { /* asserts valid RFC4180 CSV & GFM table */ });
  it('filters by physicsInformed, sorts by year descending, and limits pinned comparison papers to 4', () => { /* interactive UI test */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/detail-and-matrix.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `PaperDetailPage.tsx`, `exportUtils.ts`, and `MatrixPage.tsx`**

Follow Distill.pub reading measure (`max-w-[74ch]` for editorial narrative, full-width booktabs table for benchmarks and matrix). Include clipboard copy feedback (`已複製 BibTeX`) and expandable raw BibTeX drawer.

- [ ] **Step 4: Run test to verify pass**

Run: `npx vitest run tests/detail-and-matrix.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit Task 5**

```bash
git add src/pages/PaperDetailPage.tsx src/pages/MatrixPage.tsx src/components/matrix/ tests/detail-and-matrix.test.tsx
git commit -m "feat: implement Paper Detail page and Comparison Matrix with pin-compare and CSV/MD export"
```

---

### Task 6: Overview & Genealogy Page (`#/`) — Interactive React Flow DAG, Timeline & Directory

**Files:**
- Create: `src/components/genealogy/layoutDagre.ts`
- Create: `src/components/genealogy/PaperNode.tsx`
- Create: `src/components/genealogy/GenealogyDag.tsx`
- Create: `src/components/genealogy/TimelineView.tsx`
- Create: `src/components/genealogy/DirectoryGrid.tsx`
- Create: `src/components/genealogy/PaperPreviewDrawer.tsx`
- Create: `src/pages/OverviewPage.tsx`
- Test: `tests/genealogy.test.tsx`

**Interfaces:**
- Consumes: `useCorpus`, `KaTeXBlock`, `@xyflow/react`, `dagre`
- Produces:
  - `layoutDagre.ts`: `buildDagreLayout(papers: Paper[], edges: LineageEdge[]): { nodes: Node[]; edges: Edge[] }` and `getLineageChain(paperId: string, edges: LineageEdge[]): { ancestors: Set<string>; descendants: Set<string>; edgeKeys: Set<string> }`
  - `OverviewPage` with 3 view modes (`dag | timeline | directory`), multi-facet filter bar (6 track pills, `Physics-Informed`, `複雜幾何`, `有官方 Repo`, `含 PDE 實證`, year range `1995–2026`), and non-destructive `PaperPreviewDrawer`.

- [ ] **Step 1: Write failing tests in `tests/genealogy.test.tsx`**

```tsx
describe('layoutDagre & lineage traversal', () => {
  it('assigns finite non-overlapping coordinates to all nodes and handles empty/single-node filters gracefully', () => { /* tests 0, 1, and full corpus */ });
  it('computes complete transitive ancestor and descendant sets for any selected paper', () => { /* asserts Lu 2021 ancestors include Chen 1995 and descendants include PI-DeepONet/POD-DeepONet */ });
});
describe('OverviewPage filters & drawer', () => {
  it('filters papers by track + physicsInformed toggle and switches between Timeline and Directory views', () => { /* asserts visible counts */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/genealogy.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement Dagre layout helper, custom `PaperNode`, `GenealogyDag`, `TimelineView`, `DirectoryGrid`, `PaperPreviewDrawer`, and `OverviewPage`**

- Style React Flow canvas to match warm editorial paper/slate dark theme (subtle dot grid, academic track border stripe on `PaperNode`, hover-highlight of full ancestry path, color-coded edge relation legend, zoom/fitView/minimap controls).
- Group `TimelineView` into 4 eras: `1995 理論奠基`, `2019–2021 算子網路誕生`, `2022–2023 基底／物理／幾何擴展`, `2024–2026 基礎算子模型與跨 PDE 統一`.

- [ ] **Step 4: Run test to verify pass**

Run: `npx vitest run tests/genealogy.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit Task 6**

```bash
git add src/components/genealogy/ src/pages/OverviewPage.tsx tests/genealogy.test.tsx
git commit -m "feat: implement interactive React Flow Genealogy DAG, Timeline, Directory, and preview drawer"
```

---

### Task 7: Architecture Diff Studio (`#/studio`, Studio A) — DeepONet 6-Block Diff Engine & 5 Non-DeepONet Blueprints

**Files:**
- Create: `src/components/studio/VanillaDeepONetBlueprint.tsx`
- Create: `src/components/studio/NonDeepONetBlueprints.tsx`
- Create: `src/components/studio/ArchitectureDiffStudio.tsx`
- Test: `tests/studio-diff.test.tsx`

**Interfaces:**
- Consumes: `useCorpus`, `KaTeXBlock`, `DeepONetBlockId`, `BlueprintFamily`
- Produces:
  - `VanillaDeepONetBlueprint({ paper, trackColor, selectedBlock, onSelectBlock, compact? })` — renders the 6 semantic interactive SVG blocks (`input`, `branch`, `trunk`, `fusion`, `loss`, `geometry`) with `added | modified | replaced` badges and animated signal highlight.
  - `NonDeepONetBlueprint({ family, paper, trackColor, selectedModule, onSelectModule })` — renders 5 clickable reference schematics (`fno`, `gno`, `cno`, `transformer`, `foundation`) with module math popups and `deeponetContrast` comparison panel.
  - `ArchitectureDiffStudio({ initialPaperId?, initialCompareId? })` — single-paper diff mode + side-by-side 2-paper compare mode, syncing selections with URL search params (`?paper=A&compare=B`).

- [ ] **Step 1: Write failing tests in `tests/studio-diff.test.tsx`**

```tsx
describe('ArchitectureDiffStudio', () => {
  it('highlights exact modifiedBlocks on the 6-block DeepONet SVG and reveals block delta on click', () => { /* selects PI-DeepONet -> trunk & loss have diff badges -> clicking loss displays delta */ });
  it('renders dedicated interactive FNO blueprint and DeepONet contrast panel for li2021fno', () => { /* asserts FFT / Spectral Conv clickable modules + deeponetContrast */ });
  it('supports side-by-side comparison of two papers simultaneously', () => { /* enables Compare Mode -> renders both blueprints and formulas */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/studio-diff.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `VanillaDeepONetBlueprint.tsx`, `NonDeepONetBlueprints.tsx`, and `ArchitectureDiffStudio.tsx`**

Ensure every SVG uses `viewBox`, clean accessible `<button>` / `role="button"` hit regions with keyboard focus, crisp academic typography, and light/dark CSS variable fills.

- [ ] **Step 4: Run test to verify pass**

Run: `npx vitest run tests/studio-diff.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit Task 7**

```bash
git add src/components/studio/VanillaDeepONetBlueprint.tsx src/components/studio/NonDeepONetBlueprints.tsx src/components/studio/ArchitectureDiffStudio.tsx tests/studio-diff.test.tsx
git commit -m "feat: add Architecture Diff Studio with 6-block DeepONet diff engine and 5 non-DeepONet blueprints"
```

---

### Task 8: Reproducible CPU Python PDE Experiment Suite (`experiments/`)

**Files:**
- Create: `experiments/common.py`
- Create: `experiments/pde_antiderivative.py`
- Create: `experiments/pde_advection.py`
- Create: `experiments/pde_burgers.py`
- Create: `experiments/pde_darcy2d.py`
- Create: `experiments/run_all.py`
- Create (generated outputs): `public/data/pde/{manifest,antiderivative_1d,advection_1d,burgers_1d,darcy_2d}.json`
- Test: `tests/test_pde_experiments.py`

**Interfaces:**
- Consumes: CPU PyTorch, NumPy, SciPy
- Produces: Validated static JSON files in `public/data/pde/` conforming strictly to `PdeManifestSchema` and `PdeDatasetSchema` (`src/types/pde.ts`).

- [ ] **Step 1: Write `experiments/common.py` with shared seeding, metrics, PyTorch operator modules, and JSON exporter**

Include compact, CPU-fast implementations:
- `set_seed(seed=42)`, `rel_l2(pred, target)`
- `VanillaDeepONet`, `PODDeepONet` (SVD trunk basis + MLP branch), `TwoStepQRDeepONet` (QR-orthogonalized trunk + least-squares/refined branch), `ShiftDeepONet` (branch predicts coordinate shift/scale parameters $\alpha(u), \beta(u)$ + linear coefficients for $n$-width breakthrough), `FNO1d` / `FNO2d` (spectral conv + local skip).
- `compute_basis_decomposition(branch_coeffs, trunk_modes, bias, ground_truth)` returning per-rank `relL2ByRank` and rounding floats to 5 significant digits to keep static JSONs lightweight (< 400KB each).

- [ ] **Step 2: Implement the 4 real numerical PDE scripts and `experiments/run_all.py`**

1. `pde_antiderivative.py`: 1D GRF inputs on 64 grid points, exact cumulative Simpson quadrature ground truth; trains Vanilla DeepONet, POD-DeepONet, Two-Step QR-DeepONet ($P=16$); exports 5 test samples + full rank-$p$ basis decomposition (`branchCoeffs` & `trunkModes`).
2. `pde_advection.py`: 1D linear advection $u_t + c u_x = 0$ at $t=0.5$ with localized pulses of varying shift/width on 64 grid points (exact shifted analytical solution); trains Vanilla DeepONet ($P=16$) vs Shift-DeepONet ($P=16$); exports 5 test samples + rank-$p$ curves illustrating the Kolmogorov $n$-width ringing barrier vs Shift-DeepONet sharp front capture.
3. `pde_burgers.py`: 1D viscous Burgers' equation $u_t + u u_x = \nu u_{xx}$ ($\nu=0.05$) on $x \in [0,1], t \in [0,1]$ ($64 \times 33$ grid) solved accurately via Crank-Nicolson / pseudo-spectral RK4; trains low-data Vanilla DeepONet vs PI-DeepONet (exact `torch.autograd` PDE residual loss $\partial_t \hat{u} + \hat{u}\partial_x \hat{u} - \nu\partial_{xx}\hat{u}$) vs 1D FNO; exports 4 test samples with `dimension: "1d_spacetime"`.
4. `pde_darcy2d.py`: 2D Darcy flow $-\nabla \cdot (a(x,y)\nabla u) = 1$ on $(0,1)^2$ ($32 \times 32$ grid) solved via 5-point finite-volume sparse linear solver `scipy.sparse.linalg.spsolve`; trains Vanilla DeepONet vs POD-DeepONet vs 2D FNO; exports 4 test samples + top-8 2D POD spatial modes and top-8 learned Vanilla Trunk spatial modes (`sharedBasisModes`).
5. `run_all.py`: Runs all 4 benchmarks sequentially, logs wall-clock time and mean test relative $L^2$ errors, and writes `public/data/pde/manifest.json`.

- [ ] **Step 3: Write validation & scientific sanity tests in `tests/test_pde_experiments.py`**

```python
def test_all_pde_jsons_exist_and_are_finite():
    # Loads manifest.json + all 4 JSONs; asserts zero NaN/Inf and exact grid shape alignment

def test_scientific_contrasts_hold():
    # Antiderivative: POD & QR meanRelL2 < Vanilla
    # Advection: Shift-DeepONet meanRelL2 < Vanilla (clearly demonstrating n-width overcome)
    # Burgers: PI-DeepONet & FNO meanRelL2 < low-data Vanilla
    # Darcy 2D: POD-DeepONet & FNO meanRelL2 < Vanilla, and 8 2D basis modes exported

def test_rank_p_basis_reconstruction_matches_prediction():
    # Checks b0 + sum_{k=1}^P b_k * tau_k matches pred within 1e-3 for Antiderivative & Advection
```

- [ ] **Step 4: Run `experiments/run_all.py` and verify via both `pytest` and TS Zod schema test**

Run: `.venv/bin/python experiments/run_all.py && .venv/bin/pytest tests/test_pde_experiments.py -v`
Expected: All 4 PDE datasets generated cleanly on CPU (< 5 min total) and every scientific contrast & schema assertion PASSES.

- [ ] **Step 5: Commit Task 8**

```bash
git add experiments/ public/data/pde/ tests/test_pde_experiments.py
git commit -m "feat: add reproducible CPU PDE benchmark suite and precomputed 4-PDE JSON datasets"
```

---

### Task 9: Lightweight Scientific Canvas/SVG Plotter (`src/components/pde/`)

**Files:**
- Create: `src/components/pde/colormaps.ts`
- Create: `src/components/pde/ScientificCanvas2D.tsx`
- Create: `src/components/pde/ScientificPlot1D.tsx`
- Test: `tests/scientific-plotter.test.tsx`

**Interfaces:**
- Consumes: `src/types/pde.ts`
- Produces:
  - `colormaps.ts`: `ColormapName` (`'viridis' | 'inferno' | 'rdbu_r'`), `sampleColormap(name: ColormapName, t: number): [number, number, number]`, `normalizeValue(val: number, min: number, max: number): number` (safe on `min === max` and non-finite inputs).
  - `ScientificCanvas2D({ data: number[][]; xAxis: number[]; yAxis: number[]; colormap: ColormapName; min?: number; max?: number; title: string; unitLabel?: string; crosshair?: { ix: number; iy: number } | null; onHover?: (pos: { ix: number; iy: number } | null) => void; showExport?: boolean })`
  - `ScientificPlot1D({ x: number[]; series: PlotSeries1D[]; xLabel: string; yLabel: string; title?: string; highlightXIndex?: number | null; onHoverIndex?: (idx: number | null) => void })`
  - `synthesizeBasisPartialSum(branchCoeffs: number[], trunkModes: number[][], bias: number, rankP: number): number[]` (pure helper for 60fps $p$-slider updates).

- [ ] **Step 1: Write failing unit tests in `tests/scientific-plotter.test.tsx`**

```tsx
describe('colormaps & normalization', () => {
  it('handles constant fields (min === max) and NaN values without producing NaN RGB channels', () => { /* asserts finite 0..255 */ });
  it('maps 0, 0.5, 1 accurately for viridis, inferno, and rdbu_r', () => { /* asserts endpoints */ });
});
describe('synthesizeBasisPartialSum', () => {
  it('computes b0 + sum_{k=1}^p b_k * tau_k(y) accurately for rank p = 1..P', () => { /* asserts exact numerical output */ });
});
describe('ScientificPlot1D', () => {
  it('renders SVG polyline paths for each series with accessible labels', () => { /* asserts paths */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/scientific-plotter.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `colormaps.ts`, `ScientificCanvas2D.tsx`, and `ScientificPlot1D.tsx`**

- Use crisp perceptual 256-entry RGB lookup tables for `viridis`, `inferno`, and `rdbu_r`.
- Support synchronized crosshair overlay (`crosshair` prop) and exact numeric readout pill (`(x, y) = value`) plus one-click PNG download via `canvas.toDataURL('image/png')`.

- [ ] **Step 4: Run test to verify pass**

Run: `npx vitest run tests/scientific-plotter.test.tsx`
Expected: PASS.

- [ ] **Step 5: Commit Task 9**

```bash
git add src/components/pde/colormaps.ts src/components/pde/ScientificCanvas2D.tsx src/components/pde/ScientificPlot1D.tsx tests/scientific-plotter.test.tsx
git commit -m "feat: add lightweight Canvas/SVG scientific plotting components with colormaps and synced crosshairs"
```

---

### Task 10: Studio B — Branch–Trunk Synthesis Lab, 4-PDE Explorer & Client-Side Local JSON Loader

**Files:**
- Create: `src/components/studio/BranchTrunkLab.tsx`
- Create: `src/components/pde/LocalDatasetDropzone.tsx`
- Create: `src/components/pde/PdeBenchmarkExplorer.tsx`
- Create: `src/pages/StudioPage.tsx`
- Modify: `src/pages/PaperDetailPage.tsx` (embed linked `PdeBenchmarkExplorer` mini-panel when `paper.pdeDemoIds?.length > 0`)
- Test: `tests/studio-lab-and-loader.test.tsx`

**Interfaces:**
- Consumes: `PdeDatasetSchema`, `PdeManifestSchema`, `ScientificCanvas2D`, `ScientificPlot1D`, `synthesizeBasisPartialSum`, `ArchitectureDiffStudio`
- Produces:
  - `BranchTrunkLab`: interactive problem toggle (`1D Antiderivative` / `1D Advection`), basis family switcher (`MLP Trunk` / `POD Basis` / `Two-Step QR` / `Shift-DeepONet`), live rank slider $p \in [1, P]$, interactive $b_k(u)$ weight bar chart clicking/hovering to highlight $\tau_k(y)$, and rank-$p$ relative $L^2$ error decay curve.
  - `LocalDatasetDropzone({ onLoadDataset: (ds: PdeDataset) => void })`: drag-and-drop + file button running client-side `PdeDatasetSchema.safeParse`, rendering clear field-level Zod errors on invalid JSON, and providing a link to download `public/schemas/pde-dataset.schema.json`.
  - `PdeBenchmarkExplorer({ initialProblemId?: string; compact?: boolean })`: fetches `manifest.json` + lazy-loads selected PDE dataset JSON; renders 1D curves, 1D space-time heatmaps + time-slice scrubber $t^*$ (Burgers), or synchronized 4-panel 2D heatmaps + Top-8 2D Trunk/POD spatial modes gallery (Darcy 2D), plus ephemeral `"本地預覽"` tabs from `LocalDatasetDropzone`.
  - `StudioPage`: unified page with prominent Studio A / Studio B switcher synced to URL query `?tab=diff|lab&paper=...&compare=...&pde=...`.

- [ ] **Step 1: Write failing tests in `tests/studio-lab-and-loader.test.tsx`**

```tsx
describe('BranchTrunkLab', () => {
  it('recomputes reconstruction and displayed relative L2 error when rank p slider changes', () => { /* changes slider from p=1 to p=8 -> error decreases */ });
});
describe('LocalDatasetDropzone', () => {
  it('displays actionable Zod field-level validation errors on malformed JSON without crashing', () => { /* uploads invalid JSON -> expects error banner */ });
  it('mounts a valid local PDE JSON dataset via onLoadDataset callback', () => { /* uploads valid 1D dataset -> callback invoked */ });
});
```

- [ ] **Step 2: Run test to verify failure**

Run: `npx vitest run tests/studio-lab-and-loader.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `BranchTrunkLab.tsx`, `LocalDatasetDropzone.tsx`, `PdeBenchmarkExplorer.tsx`, `StudioPage.tsx`, and wire embedded PDE preview in `PaperDetailPage.tsx`**

- [ ] **Step 4: Run full frontend + Python test suite**

Run: `npx vitest run && .venv/bin/pytest -v`
Expected: PASS (all TS + Python tests green).

- [ ] **Step 5: Commit Task 10**

```bash
git add src/components/studio/BranchTrunkLab.tsx src/components/pde/LocalDatasetDropzone.tsx src/components/pde/PdeBenchmarkExplorer.tsx src/pages/StudioPage.tsx src/pages/PaperDetailPage.tsx tests/studio-lab-and-loader.test.tsx
git commit -m "feat: add Branch-Trunk synthesis lab, 4-PDE explorer, and client-side local JSON previewer"
```

---

### Task 11: GitHub Actions Pages Deployment, Documentation & Full Visual/Build Verification

**Files:**
- Create: `.github/workflows/deploy.yml`
- Create: `README.md`

**Interfaces:**
- Consumes: npm scripts (`build:corpus`, `test`, `build`), GitHub Pages Actions (`actions/configure-pages@v5`, `actions/upload-pages-artifact@v3`, `actions/deploy-pages@v4`)
- Produces: Automated CI validation & GitHub Pages deployment pipeline, contributor documentation, and verified production `dist/` bundle.

- [ ] **Step 1: Create `.github/workflows/deploy.yml`**

Triggers on push to `main` and `workflow_dispatch`:
1. `actions/checkout@v4` + `actions/setup-node@v4` (Node 22)
2. `npm ci`
3. `npm run build:corpus`
4. `npm test`
5. `VITE_BASE_PATH=/neural-operator-zoo/ npm run build`
6. Upload & deploy `dist/` to GitHub Pages.

- [ ] **Step 2: Write concise `README.md`**

Document:
- Project overview & 3-level visualization architecture
- Local development (`npm install && npm run dev`)
- 5-minute workflow to add a new paper (`python scripts/import_bibtex.py ...`, fill YAML notes, add edge in `data/edges.yaml`, `npm run build:corpus`)
- Custom PDE JSON workflow (both `public/data/pde/` + `manifest.json` AND drag-and-drop local preview in Studio B)
- Regenerating the 4 CPU PDE benchmarks (`python experiments/run_all.py`).

- [ ] **Step 3: Run full production build & automated verification**

Run:
```bash
npm run build:corpus
npx tsc --noEmit
npx vitest run
.venv/bin/pytest -v
VITE_BASE_PATH=/neural-operator-zoo/ npm run build
```
Expected: All 5 commands exit 0 with zero TypeScript, Zod, KaTeX, test, or bundler errors.

- [ ] **Step 4: Visual end-to-end verification in browser**

Start `npm run preview` (as a daemon), inspect all 4 pages in the browser subagent across light & dark modes:
- `#/` Overview: DAG renders with 34+ verified nodes, filters work, Timeline & Directory switch cleanly, clicking a node opens Slide-Over Drawer.
- `#/paper/lu2021deeponet` & `#/paper/wang2021pideeponet`: KaTeX equations render crisply with zero overflow, BibTeX copies, embedded PDE preview renders, upstream/downstream links navigate cleanly.
- `#/studio`: Studio A highlights DeepONet Diff blocks + Compare Mode renders 2 papers side by side + FNO renders clickable FNO blueprint; Studio B $p$-slider updates 1D Antiderivative & Advection smoothly, 1D Burgers time-slice scrubber works, 2D Darcy 4-panel heatmaps & synced crosshairs + Top-8 basis modes render with zero console errors.
- `#/matrix`: Sorting, filtering, pinning 2 papers → Compare Mode jump, and Markdown/CSV export work cleanly.

- [ ] **Step 5: Commit Task 11 & create Walkthrough Artifact**

```bash
git add .github/workflows/deploy.yml README.md
git commit -m "chore: add GitHub Pages CI/CD deployment workflow and contributor documentation"
```
Produce `<Artifact Directory>/walkthrough.md` summarizing changes, verified test outputs, and screenshots.
