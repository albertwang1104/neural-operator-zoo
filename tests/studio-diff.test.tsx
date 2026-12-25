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
import type { Corpus } from '../src/types/corpus';
import { ThemeProvider } from '../src/context/ThemeContext';
import { CorpusProvider } from '../src/context/CorpusContext';
import katex from 'katex';
import { ArchitectureDiffStudio } from '../src/components/studio/ArchitectureDiffStudio';
import { DEEPONET_BASELINE_BLOCKS } from '../src/components/studio/VanillaDeepONetBlueprint';
import { NON_DEEPONET_SCHEMATICS } from '../src/components/studio/NonDeepONetBlueprints';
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
});
