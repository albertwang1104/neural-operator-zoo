// @vitest-environment jsdom
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import corpusData from '../src/generated/corpus.json';
import type { Corpus, Paper } from '../src/types/corpus';
import { ThemeProvider } from '../src/context/ThemeContext';
import { CorpusProvider } from '../src/context/CorpusContext';
import katex from 'katex';
import { ReactFlowProvider } from '@xyflow/react';
import {
  ArchitectureDiffStudio,
  EQUATION_TERM_STRIPS,
} from '../src/components/studio/ArchitectureDiffStudio';
import { DEEPONET_BASELINE_BLOCKS } from '../src/components/studio/VanillaDeepONetBlueprint';
import {
  NON_DEEPONET_SCHEMATICS,
  NonDeepONetBlueprint,
} from '../src/components/studio/NonDeepONetBlueprints';
import { PaperNode } from '../src/components/genealogy/PaperNode';
import { PaperPreviewDrawer } from '../src/components/genealogy/PaperPreviewDrawer';
import { PaperDetailPage } from '../src/pages/PaperDetailPage';
import { parseMathText } from '../src/components/math/KaTeXMath';
import { StudioPage } from '../src/pages/StudioPage';

const corpus = corpusData as unknown as Corpus;

function LocationProbe() {
  const location = useLocation();
  return (
    <div data-testid="location-probe">
      {location.pathname}
      {location.search}
    </div>
  );
}

function renderDiffStudio(
  initialPath = '/studio?tab=diff',
  props?: { initialPaperId?: string; initialCompareId?: string },
) {
  return render(
    <StrictMode>
      <ThemeProvider>
        <CorpusProvider initialCorpus={corpus}>
          <MemoryRouter initialEntries={[initialPath]}>
            <Routes>
              <Route
                path="/studio"
                element={
                  <>
                    <ArchitectureDiffStudio {...props} />
                    <LocationProbe />
                  </>
                }
              />
              <Route
                path="/paper/:id"
                element={<div data-testid="paper-detail-stub">Paper Detail</div>}
              />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>
    </StrictMode>,
  );
}

function renderStudioPage(initialPath = '/studio?tab=diff') {
  return render(
    <StrictMode>
      <ThemeProvider>
        <CorpusProvider initialCorpus={corpus}>
          <MemoryRouter initialEntries={[initialPath]}>
            <Routes>
              <Route
                path="/studio"
                element={
                  <>
                    <StudioPage />
                    <LocationProbe />
                  </>
                }
              />
              <Route
                path="/paper/:id"
                element={<div data-testid="paper-detail-stub">Paper Detail</div>}
              />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>
    </StrictMode>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
});

afterEach(() => {
  cleanup();
});

describe('ArchitectureDiffStudio', () => {
  it('highlights exact modifiedBlocks on the 6-block DeepONet SVG and reveals block delta on click and keyboard activation', () => {
    const { container } = renderDiffStudio('/studio?tab=diff&paper=wang2021pideeponet');

    const panelA = screen.getByTestId('studio-panel-a');
    const svg = panelA.querySelector('svg[data-blueprint="deeponet"]');
    expect(svg).not.toBeNull();
    expect(svg?.getAttribute('viewBox')).toBeTruthy();
    expect(svg).toHaveAttribute('role', 'group');
    expect(svg?.getAttribute('aria-label')).toBeTruthy();

    // PI-DeepONet modifies branch (modified), trunk (modified), loss (added)
    const inputBlock = within(panelA).getByTestId('deeponet-block-input');
    const branchBlock = within(panelA).getByTestId('deeponet-block-branch');
    const trunkBlock = within(panelA).getByTestId('deeponet-block-trunk');
    const fusionBlock = within(panelA).getByTestId('deeponet-block-fusion');
    const lossBlock = within(panelA).getByTestId('deeponet-block-loss');
    const geometryBlock = within(panelA).getByTestId('deeponet-block-geometry');

    expect(branchBlock).toHaveAttribute('data-modified', 'true');
    expect(branchBlock).toHaveAttribute('data-change-type', 'modified');
    expect(trunkBlock).toHaveAttribute('data-modified', 'true');
    expect(trunkBlock).toHaveAttribute('data-change-type', 'modified');
    expect(lossBlock).toHaveAttribute('data-modified', 'true');
    expect(lossBlock).toHaveAttribute('data-change-type', 'added');

    expect(inputBlock).toHaveAttribute('data-modified', 'false');
    expect(fusionBlock).toHaveAttribute('data-modified', 'false');
    expect(geometryBlock).toHaveAttribute('data-modified', 'false');

    // Every block is keyboard accessible with visible focus-visible styling (never focus:outline-none)
    for (const block of [
      inputBlock,
      branchBlock,
      trunkBlock,
      fusionBlock,
      lossBlock,
      geometryBlock,
    ]) {
      expect(block).toHaveAttribute('role', 'button');
      expect(block).toHaveAttribute('tabindex', '0');
      const cls = block.getAttribute('class') ?? '';
      expect(cls).toContain('studio-svg-hit');
      expect(cls).not.toContain('focus:outline-none');
    }

    // Click loss block -> reveals loss title & delta
    fireEvent.click(lossBlock);
    const inspector = within(panelA).getByTestId('deeponet-block-inspector');
    expect(inspector).toHaveTextContent('自動微分強形式 PDE 殘差損失');
    expect(inspector).toHaveTextContent(/PDE 殘差項/);

    // Keyboard activation (Enter) on trunk block -> reveals trunk annotation
    fireEvent.keyDown(trunkBlock, { key: 'Enter' });
    expect(inspector).toHaveTextContent('可微分座標基底與 Fourier Feature 嵌入');

    // Clicking an unmodified block reveals its Vanilla baseline role
    fireEvent.click(geometryBlock);
    expect(inspector).toHaveTextContent(/基準保留|未改動/);

    // Vanilla vs Variant KaTeX formula diff card renders KaTeX HTML
    const formulaDiff = within(panelA).getByTestId('formula-diff-card');
    expect(formulaDiff.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(2);
    expect(container.querySelector('[data-katex-error="true"]')).toBeNull();
  });

  it('renders dedicated interactive FNO blueprint and DeepONet contrast panel for li2021fno', () => {
    renderDiffStudio('/studio?tab=diff&paper=li2021fno');

    const panelA = screen.getByTestId('studio-panel-a');
    const svg = panelA.querySelector('svg[data-blueprint="fno"]');
    expect(svg).not.toBeNull();
    expect(svg?.getAttribute('viewBox')).toBeTruthy();
    expect(svg).toHaveAttribute('role', 'group');
    expect(svg?.getAttribute('aria-label')).toBeTruthy();

    // Clickable FNO modules: Lifting, FFT, Spectral Conv, Local Skip, IFFT, Projection
    const fftModule = within(panelA).getByTestId('blueprint-module-fft');
    const spectralConvModule = within(panelA).getByTestId(
      'blueprint-module-spectral_conv',
    );
    const ifftModule = within(panelA).getByTestId('blueprint-module-ifft');
    for (const mod of [fftModule, spectralConvModule, ifftModule]) {
      expect(mod).toHaveAttribute('role', 'button');
      expect(mod).toHaveAttribute('tabindex', '0');
      const cls = mod.getAttribute('class') ?? '';
      expect(cls).toContain('studio-svg-hit');
      expect(cls).not.toContain('focus:outline-none');
    }

    // Click Spectral Conv module -> displays mathematical explanation and KaTeX equation
    fireEvent.click(spectralConvModule);
    const moduleInspector = within(panelA).getByTestId('non-deeponet-module-inspector');
    expect(moduleInspector).toHaveTextContent(/Spectral Conv|譜卷積/);
    expect(moduleInspector.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(1);

    // Structured DeepONet contrast panel rendered with KaTeX inline math (no raw $...$)
    const contrastPanel = within(panelA).getByTestId('deeponet-contrast-panel');
    expect(contrastPanel).toHaveTextContent(/頻域譜卷積積分算子/);
    expect(contrastPanel).toHaveTextContent(/零樣本超解析度/);
    expect(contrastPanel).toHaveTextContent(/均勻矩形/);
    expect(contrastPanel.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(1);
    expect(contrastPanel.textContent).not.toMatch(/\$[^$]+\$/);
  });

  it('renders all 5 non-DeepONet interactive reference blueprints (fno, gno, cno, transformer, foundation)', () => {
    const familyCases = [
      { paperId: 'li2021fno', family: 'fno', moduleId: 'spectral_conv' },
      { paperId: 'li2020gno', family: 'gno', moduleId: 'edge_kernel' },
      { paperId: 'raonic2023cno', family: 'cno', moduleId: 'cno_antialias' },
      { paperId: 'wu2024transolver', family: 'transformer', moduleId: 'physics_attention' },
      { paperId: 'yang2023icon', family: 'foundation', moduleId: 'unified_backbone' },
    ] as const;

    for (const tc of familyCases) {
      cleanup();
      renderDiffStudio(`/studio?tab=diff&paper=${tc.paperId}`);
      const panelA = screen.getByTestId('studio-panel-a');
      const svg = panelA.querySelector(`svg[data-blueprint="${tc.family}"]`);
      expect(svg, `Expected SVG blueprint for ${tc.family}`).not.toBeNull();
      expect(svg).toHaveAttribute('role', 'group');

      const mod = within(panelA).getByTestId(`blueprint-module-${tc.moduleId}`);
      expect(mod.getAttribute('class') ?? '').not.toContain('focus:outline-none');
      fireEvent.keyDown(mod, { key: ' ' });
      const inspector = within(panelA).getByTestId('non-deeponet-module-inspector');
      expect(inspector.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(1);

      expect(within(panelA).getByTestId('deeponet-contrast-panel')).toBeInTheDocument();
    }
  });

  it('supports side-by-side comparison of two papers simultaneously and syncs URL search params', () => {
    renderDiffStudio('/studio?tab=diff&paper=wang2021pideeponet');

    // Initially single-paper mode
    expect(screen.getByTestId('studio-panel-a')).toBeInTheDocument();
    expect(screen.queryByTestId('studio-panel-b')).toBeNull();

    // Enable Compare Mode
    const compareToggle = screen.getByRole('button', { name: /雙篇並排對比|Compare Mode/i });
    fireEvent.click(compareToggle);

    // Both Paper A (PI-DeepONet) and Paper B (POD-DeepONet default) are rendered simultaneously
    const panelA = screen.getByTestId('studio-panel-a');
    const panelB = screen.getByTestId('studio-panel-b');
    expect(panelA).toHaveTextContent('PI-DeepONet');
    expect(panelB).toHaveTextContent('POD-DeepONet');

    // Both blueprints and both formula diff cards are rendered
    expect(panelA.querySelector('svg[data-blueprint="deeponet"]')).not.toBeNull();
    expect(panelB.querySelector('svg[data-blueprint="deeponet"]')).not.toBeNull();
    expect(within(panelA).getByTestId('formula-diff-card')).toBeInTheDocument();
    expect(within(panelB).getByTestId('formula-diff-card')).toBeInTheDocument();

    // POD-DeepONet highlights trunk (replaced) and fusion (modified)
    expect(within(panelB).getByTestId('deeponet-block-trunk')).toHaveAttribute(
      'data-change-type',
      'replaced',
    );
    expect(within(panelB).getByTestId('deeponet-block-fusion')).toHaveAttribute(
      'data-change-type',
      'modified',
    );

    // Structured side-by-side diff summary is rendered
    const diffSummary = screen.getByTestId('compare-diff-summary');
    expect(diffSummary).toHaveTextContent('PI-DeepONet');
    expect(diffSummary).toHaveTextContent('POD-DeepONet');

    // URL search params preserve tab=diff and sync paper + compare
    const locationText = screen.getByTestId('location-probe').textContent ?? '';
    expect(locationText).toContain('tab=diff');
    expect(locationText).toContain('paper=wang2021pideeponet');
    expect(locationText).toContain('compare=lu2022comprehensive');

    // Switch Paper B to FNO via searchable dropdown for mixed DeepONet vs FNO compare
    const paperBTrigger = screen.getByTestId('paper-selector-b-trigger');
    fireEvent.click(paperBTrigger);
    const searchInput = screen.getByTestId('paper-selector-b-search');
    fireEvent.change(searchInput, { target: { value: 'li2021fno' } });
    fireEvent.click(screen.getByTestId('paper-selector-b-option-li2021fno'));

    expect(panelB.querySelector('svg[data-blueprint="fno"]')).not.toBeNull();
    expect(screen.getByTestId('location-probe').textContent).toContain(
      'compare=li2021fno',
    );
  });

  it('mounts ArchitectureDiffStudio cleanly via StudioPage with initial URL deep-link params', () => {
    renderStudioPage('/studio?tab=diff&paper=li2021fno&compare=lu2022comprehensive');

    expect(screen.getByTestId('studio-panel-a')).toHaveTextContent('FNO');
    expect(screen.getByTestId('studio-panel-b')).toHaveTextContent('POD-DeepONet');
    expect(
      screen.getByTestId('studio-panel-a').querySelector('svg[data-blueprint="fno"]'),
    ).not.toBeNull();
    expect(
      screen
        .getByTestId('studio-panel-b')
        .querySelector('svg[data-blueprint="deeponet"]'),
    ).not.toBeNull();
  });

  it('supports swapping A and B papers, turning Compare Mode off, and rendering baseline theory papers with contrast panels', () => {
    const { container } = renderDiffStudio(
      '/studio?tab=diff&paper=wang2021pideeponet&compare=lu2022comprehensive',
    );

    // Swap A <-> B
    const swapBtn = screen.getByRole('button', { name: /對調 Paper A 與 Paper B/i });
    fireEvent.click(swapBtn);

    expect(screen.getByTestId('studio-panel-a')).toHaveTextContent('POD-DeepONet');
    expect(screen.getByTestId('studio-panel-b')).toHaveTextContent('PI-DeepONet');
    const swappedLoc = screen.getByTestId('location-probe').textContent ?? '';
    expect(swappedLoc).toContain('paper=lu2022comprehensive');
    expect(swappedLoc).toContain('compare=wang2021pideeponet');

    // Toggle Compare Mode OFF -> panel B disappears and compare param is removed while tab=diff persists
    const compareToggle = screen.getByRole('button', {
      name: /雙篇並排對比|Compare Mode/i,
    });
    fireEvent.click(compareToggle);
    expect(screen.queryByTestId('studio-panel-b')).toBeNull();
    const singleLoc = screen.getByTestId('location-probe').textContent ?? '';
    expect(singleLoc).toContain('tab=diff');
    expect(singleLoc).toContain('paper=lu2022comprehensive');
    expect(singleLoc).not.toContain('compare=');

    // Select theory paper with deeponetContrast (kovachki2023neural)
    fireEvent.click(screen.getByTestId('paper-selector-a-trigger'));
    fireEvent.change(screen.getByTestId('paper-selector-a-search'), {
      target: { value: 'kovachki2023neural' },
    });
    fireEvent.click(screen.getByTestId('paper-selector-a-option-kovachki2023neural'));

    const panelA = screen.getByTestId('studio-panel-a');
    expect(panelA).toHaveTextContent('基準架構 / 理論框架');
    expect(within(panelA).getByTestId('deeponet-contrast-panel')).toBeInTheDocument();
    expect(container.querySelector('[data-katex-error="true"]')).toBeNull();
  });

  it('compiles every DeepONet baseline and non-DeepONet module equation and inline math cleanly with KaTeX', () => {
    const assertMathTextValid = (prose: string) => {
      for (const token of parseMathText(prose)) {
        if (token.type === 'math') {
          expect(() =>
            katex.renderToString(token.value, {
              displayMode: false,
              throwOnError: true,
              strict: 'ignore',
            }),
          ).not.toThrow();
        }
      }
    };

    for (const block of Object.values(DEEPONET_BASELINE_BLOCKS)) {
      expect(() =>
        katex.renderToString(block.baselineEquation, {
          displayMode: true,
          throwOnError: true,
          strict: 'ignore',
        }),
      ).not.toThrow();
      assertMathTextValid(block.baselineRole);
    }

    for (const schematic of Object.values(NON_DEEPONET_SCHEMATICS)) {
      for (const mod of schematic.modules) {
        expect(() =>
          katex.renderToString(mod.equation, {
            displayMode: true,
            throwOnError: true,
            strict: 'ignore',
          }),
        ).not.toThrow();
        assertMathTextValid(mod.explanation);
      }
    }
  });

  it('supports bidirectional Equation <-> Diagram hover and click highlighting on both DeepONet and FNO schematics', () => {
    renderDiffStudio('/studio?tab=diff&paper=wang2021pideeponet');

    const panelA = screen.getByTestId('studio-panel-a');
    const strip = within(panelA).getByTestId('equation-term-strip');
    const trunkTerm = within(strip).getByTestId('eq-term-trunk');
    const trunkBlock = within(panelA).getByTestId('deeponet-block-trunk');
    const fusionTerm = within(strip).getByTestId('eq-term-fusion');
    const fusionBlock = within(panelA).getByTestId('deeponet-block-fusion');

    // Hover equation term -> highlights SVG block
    fireEvent.mouseEnter(trunkTerm);
    expect(trunkBlock).toHaveAttribute('data-highlighted', 'true');
    expect(trunkTerm).toHaveAttribute('data-active', 'true');

    fireEvent.mouseLeave(trunkTerm);
    expect(trunkBlock).toHaveAttribute('data-highlighted', 'false');

    // Hover SVG block -> highlights corresponding equation term
    fireEvent.mouseEnter(fusionBlock);
    expect(fusionTerm).toHaveAttribute('data-active', 'true');
    fireEvent.mouseLeave(fusionBlock);
    expect(fusionTerm).toHaveAttribute('data-active', 'false');

    // Click equation term -> selects block and updates inspector
    fireEvent.click(trunkTerm);
    expect(trunkTerm).toHaveAttribute('aria-pressed', 'true');
    expect(trunkBlock).toHaveAttribute('data-highlighted', 'true');
    expect(
      within(panelA).getByTestId('deeponet-block-inspector'),
    ).toHaveTextContent('可微分座標基底與 Fourier Feature 嵌入');

    // Verify on non-DeepONet (FNO) blueprint as well
    cleanup();
    renderDiffStudio('/studio?tab=diff&paper=li2021fno');
    const fnoPanel = screen.getByTestId('studio-panel-a');
    const spectralTerm = within(fnoPanel).getByTestId('eq-term-spectral_conv');
    const spectralMod = within(fnoPanel).getByTestId(
      'blueprint-module-spectral_conv',
    );

    fireEvent.mouseEnter(spectralTerm);
    expect(spectralMod).toHaveAttribute('data-highlighted', 'true');
    fireEvent.mouseLeave(spectralTerm);
    expect(spectralMod).toHaveAttribute('data-highlighted', 'false');

    fireEvent.click(spectralTerm);
    expect(spectralTerm).toHaveAttribute('aria-pressed', 'true');
    expect(
      within(fnoPanel).getByTestId('non-deeponet-module-inspector'),
    ).toHaveTextContent(/Spectral Conv|譜卷積/);
  });

  it('defines NON_DEEPONET_SCHEMATICS.interface_solver and EQUATION_TERM_STRIPS.interface_solver with 6 valid modules and non-overlapping boxes inside 820x310', () => {
    const expectedIds = [
      'coord_interface',
      'augmentation',
      'subnetworks',
      'jump_coupling',
      'pde_solver',
      'operator_bridge',
    ];

    const spec = NON_DEEPONET_SCHEMATICS.interface_solver;
    expect(spec).toBeDefined();
    expect(spec.viewBox).toBe('0 0 820 310');
    expect(spec.modules.map((m) => m.id)).toEqual(expectedIds);

    // Every module has raw display LaTeX equation, balanced inline math explanation, and box inside 820x310
    for (const mod of spec.modules) {
      expect(mod.equation).not.toMatch(/\$/);
      expect(() =>
        katex.renderToString(mod.equation, {
          displayMode: true,
          throwOnError: true,
          strict: 'ignore',
        }),
      ).not.toThrow();

      // Balanced $ delimiters in explanation
      const unescapedDollars = mod.explanation.match(/(?<!\\)\$/g) ?? [];
      expect(unescapedDollars.length % 2).toBe(0);
      for (const token of parseMathText(mod.explanation)) {
        if (token.type === 'math') {
          expect(() =>
            katex.renderToString(token.value, {
              displayMode: false,
              throwOnError: true,
              strict: 'ignore',
            }),
          ).not.toThrow();
        }
      }

      const { x, y, w, h } = mod.box;
      expect(x).toBeGreaterThanOrEqual(8);
      expect(y).toBeGreaterThanOrEqual(8);
      expect(x + w).toBeLessThanOrEqual(812);
      expect(y + h).toBeLessThanOrEqual(302);
    }

    // Zero pairwise bounding-box overlap between the 6 modules
    for (let i = 0; i < spec.modules.length; i++) {
      for (let j = i + 1; j < spec.modules.length; j++) {
        const a = spec.modules[i].box;
        const b = spec.modules[j].box;
        const separated =
          a.x + a.w <= b.x ||
          b.x + b.w <= a.x ||
          a.y + a.h <= b.y ||
          b.y + b.h <= a.y;
        expect(
          separated,
          `Modules ${spec.modules[i].id} and ${spec.modules[j].id} overlap`,
        ).toBe(true);
      }
    }

    const strip = EQUATION_TERM_STRIPS.interface_solver;
    expect(strip).toBeDefined();
    expect(strip.map((t) => t.targetId)).toEqual(expectedIds);
    for (const item of strip) {
      for (const token of parseMathText(item.latex)) {
        if (token.type === 'math') {
          expect(() =>
            katex.renderToString(token.value, {
              displayMode: false,
              throwOnError: true,
              strict: 'ignore',
            }),
          ).not.toThrow();
        }
      }
    }
  });

  it('renders NonDeepONetBlueprint for interface_solver with 6 interactive modules and SVG path connectors', () => {
    const mockPaper: Paper = {
      ...corpus.papers[0],
      id: 'mock2022dcsnn',
      shortName: 'DCSNN (Mock)',
      architectureDiff: {
        ...corpus.papers[0].architectureDiff,
        family: 'interface_solver',
        baseDiagram: 'interface_solver',
        modifiedBlocks: [],
        blockAnnotations: {},
        deeponetContrast: {
          paradigm: '單實例座標擴增神經求解器 vs 參數化 Branch–Trunk 算子',
          inputHandling: '僅輸入空間座標 $(x, y)$ 與介面指示函數，無 Branch 函數輸入。',
          discretization: '無網格連續配點求解，但更換源項或介面需重新訓練。',
          strengthsVsDeepONet: ['無需配對訓練資料即可精準捕捉強跳躍 $[u]_\\Gamma$'],
          tradeoffsVsDeepONet: ['屬單實例求解器，無法單次前向推論跨參數家族泛化'],
        },
      },
    };

    let selected = 'coord_interface';
    const { container, rerender } = render(
      <NonDeepONetBlueprint
        family="interface_solver"
        paper={mockPaper}
        trackColor="#A22C58"
        selectedModule={selected}
        onSelectModule={(id) => {
          selected = id;
        }}
      />,
    );

    const svg = container.querySelector('svg[data-blueprint="interface_solver"]');
    expect(svg).not.toBeNull();
    expect(svg?.getAttribute('viewBox')).toBe('0 0 820 310');

    const moduleButtons = svg?.querySelectorAll('g[role="button"]') ?? [];
    expect(moduleButtons).toHaveLength(6);

    const connectorPaths = svg?.querySelectorAll(':scope > path') ?? [];
    expect(connectorPaths.length).toBeGreaterThanOrEqual(5);

    const jumpMod = screen.getByTestId('blueprint-module-jump_coupling');
    fireEvent.click(jumpMod);
    expect(selected).toBe('jump_coupling');

    rerender(
      <NonDeepONetBlueprint
        family="interface_solver"
        paper={mockPaper}
        trackColor="#A22C58"
        selectedModule={selected}
        onSelectModule={(id) => {
          selected = id;
        }}
      />,
    );
    expect(screen.getByTestId('non-deeponet-module-inspector')).toHaveTextContent(
      /跳躍|Jump/,
    );
    expect(container.querySelector('[data-katex-error="true"]')).toBeNull();
  });

  it('renders precursor badges for interface_solver papers on PaperNode, PaperPreviewDrawer, and PaperDetailPage', () => {
    const precursorPaper: Paper = {
      ...corpus.papers[0],
      id: 'mock2022dcsnn',
      shortName: 'DCSNN (Mock)',
      architectureDiff: {
        ...corpus.papers[0].architectureDiff,
        family: 'interface_solver',
        baseDiagram: 'interface_solver',
        modifiedBlocks: [],
        blockAnnotations: {},
        deeponetContrast: {
          paradigm: '單實例座標擴增神經求解器 vs Branch–Trunk 算子',
          inputHandling: '僅輸入空間座標 $(x, y)$。',
          discretization: '無網格連續配點求解。',
          strengthsVsDeepONet: ['精準捕捉強跳躍'],
          tradeoffsVsDeepONet: ['單實例求解需重新訓練'],
        },
      },
    };

    const extendedCorpus: Corpus = {
      ...corpus,
      papers: [...corpus.papers, precursorPaper],
    };

    // 1. PaperNode shows data-testid="precursor-badge" with 前驅
    render(
      <ThemeProvider>
        <ReactFlowProvider>
          <PaperNode
            id={precursorPaper.id}
            type="paper"
            data={{
              paper: precursorPaper,
              trackTitleZh: '介面問題與不連續場算子',
              trackColor: '#A22C58',
              trackDarkColor: '#F08AB0',
              incomingCount: 1,
              outgoingCount: 2,
              isSelected: false,
              isHovered: false,
              isInChain: false,
              isDimmed: false,
              chainRole: null,
            }}
            selected={false}
            dragging={false}
            zIndex={0}
            isConnectable={false}
            positionAbsoluteX={0}
            positionAbsoluteY={0}
            draggable={false}
            selectable={true}
            deletable={false}
          />
        </ReactFlowProvider>
      </ThemeProvider>,
    );
    const nodeBadge = screen.getByTestId('precursor-badge');
    expect(nodeBadge).toHaveTextContent('前驅');
    cleanup();

    // 2. PaperPreviewDrawer shows 單實例介面求解器前驅 chip
    render(
      <ThemeProvider>
        <CorpusProvider initialCorpus={extendedCorpus}>
          <MemoryRouter>
            <PaperPreviewDrawer
              paper={precursorPaper}
              onClose={() => {}}
              onSelectPaper={() => {}}
            />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );
    expect(screen.getByTestId('precursor-callout-chip')).toHaveTextContent(
      '單實例介面求解器前驅',
    );
    cleanup();

    // 3. PaperDetailPage shows 單實例介面求解器前驅 chip in header
    render(
      <ThemeProvider>
        <CorpusProvider initialCorpus={extendedCorpus}>
          <MemoryRouter initialEntries={[`/paper/${precursorPaper.id}`]}>
            <Routes>
              <Route path="/paper/:id" element={<PaperDetailPage />} />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );
    expect(screen.getByTestId('precursor-callout-chip')).toHaveTextContent(
      '單實例介面求解器前驅',
    );
    cleanup();

    // 4. Non-precursor paper does NOT render precursor callout chip
    const regularPaper = corpus.papers[0];
    render(
      <ThemeProvider>
        <CorpusProvider initialCorpus={extendedCorpus}>
          <MemoryRouter>
            <PaperPreviewDrawer
              paper={regularPaper}
              onClose={() => {}}
              onSelectPaper={() => {}}
            />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );
    expect(screen.queryByTestId('precursor-callout-chip')).toBeNull();
  });

  it('activates interface quick presets: 對比：IONet vs XI-DeepONet, XI-DeepONet, and Stokes DCC-PINN', () => {
    const { container } = renderDiffStudio('/studio?tab=diff');

    // 1. Click '對比：IONet vs XI-DeepONet' -> opens Compare Mode (wu2024ionet vs bi2024xideeponet)
    fireEvent.click(
      screen.getByRole('button', { name: '對比：IONet vs XI-DeepONet' }),
    );

    const panelA = screen.getByTestId('studio-panel-a');
    const panelB = screen.getByTestId('studio-panel-b');
    expect(panelA).toHaveTextContent('IONet');
    expect(panelB).toHaveTextContent('XI-DeepONet');
    expect(panelA.querySelector('svg[data-blueprint="deeponet"]')).not.toBeNull();
    expect(panelB.querySelector('svg[data-blueprint="deeponet"]')).not.toBeNull();

    const compareLoc = screen.getByTestId('location-probe').textContent ?? '';
    expect(compareLoc).toContain('paper=wu2024ionet');
    expect(compareLoc).toContain('compare=bi2024xideeponet');

    // 2. Click 'XI-DeepONet' -> switches to single-paper mode on bi2024xideeponet
    fireEvent.click(screen.getByRole('button', { name: 'XI-DeepONet' }));
    expect(screen.queryByTestId('studio-panel-b')).toBeNull();
    expect(screen.getByTestId('studio-panel-a')).toHaveTextContent('XI-DeepONet');
    expect(
      screen
        .getByTestId('studio-panel-a')
        .querySelector('svg[data-blueprint="deeponet"]'),
    ).not.toBeNull();
    const xiLoc = screen.getByTestId('location-probe').textContent ?? '';
    expect(xiLoc).toContain('paper=bi2024xideeponet');
    expect(xiLoc).not.toContain('compare=');

    // 3. Click 'Stokes DCC-PINN' -> renders interface_solver blueprint + DeeponetContrastPanel
    fireEvent.click(screen.getByRole('button', { name: 'Stokes DCC-PINN' }));
    expect(screen.queryByTestId('studio-panel-b')).toBeNull();
    const stokesPanel = screen.getByTestId('studio-panel-a');
    expect(stokesPanel).toHaveTextContent('Stokes DCC-PINN');
    expect(
      stokesPanel.querySelector('svg[data-blueprint="interface_solver"]'),
    ).not.toBeNull();
    expect(
      within(stokesPanel).getByTestId('deeponet-contrast-panel'),
    ).toBeInTheDocument();
    expect(screen.getByTestId('location-probe').textContent).toContain(
      'paper=tseng2023stokesdccpinn',
    );
    expect(container.querySelector('[data-katex-error="true"]')).toBeNull();
  });
});
