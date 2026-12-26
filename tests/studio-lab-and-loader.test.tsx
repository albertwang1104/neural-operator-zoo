// @vitest-environment jsdom
import fs from 'node:fs';
import path from 'node:path';
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import corpusData from '../src/generated/corpus.json';
import type { Corpus } from '../src/types/corpus';
import type {
  PdeDataset,
  PdeDataset1D,
  PdeDataset1DSpacetime,
  PdeDataset2D,
  PdeManifest,
} from '../src/types/pde';
import { ThemeProvider } from '../src/context/ThemeContext';
import { CorpusProvider } from '../src/context/CorpusContext';
import { BranchTrunkLab } from '../src/components/studio/BranchTrunkLab';
import { LocalDatasetDropzone } from '../src/components/pde/LocalDatasetDropzone';
import { PdeBenchmarkExplorer } from '../src/components/pde/PdeBenchmarkExplorer';
import { StudioPage } from '../src/pages/StudioPage';
import { PaperDetailPage } from '../src/pages/PaperDetailPage';

const corpus = corpusData as unknown as Corpus;

const PDE_DIR = path.resolve(process.cwd(), 'public/data/pde');
const manifestFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'manifest.json'), 'utf-8'),
) as PdeManifest;
const antiderivFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'antiderivative_1d.json'), 'utf-8'),
) as PdeDataset1D;
const advectionFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'advection_1d.json'), 'utf-8'),
) as PdeDataset1D;
const burgersFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'burgers_1d.json'), 'utf-8'),
) as PdeDataset1DSpacetime;
const darcyFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'darcy_2d.json'), 'utf-8'),
) as PdeDataset2D;
const ellipticInterfaceFixture = JSON.parse(
  fs.readFileSync(path.join(PDE_DIR, 'elliptic_interface_2d.json'), 'utf-8'),
) as PdeDataset2D;

const allPreloadedDatasets: Record<string, PdeDataset> = {
  antiderivative_1d: antiderivFixture,
  advection_1d: advectionFixture,
  burgers_1d: burgersFixture,
  darcy_2d: darcyFixture,
};

function LocationProbe() {
  const location = useLocation();
  return (
    <div data-testid="location-probe">
      {location.pathname}
      {location.search}
    </div>
  );
}

function mockCanvas2D() {
  const fakeCtx = {
    createImageData: (w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4),
    }),
    putImageData: vi.fn(),
    clearRect: vi.fn(),
    drawImage: vi.fn(),
    imageSmoothingEnabled: true,
  };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    () => fakeCtx as unknown as CanvasRenderingContext2D,
  );
}

function mockPdeFetch() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('manifest.json')) {
        return new Response(JSON.stringify(manifestFixture), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      for (const [id, ds] of Object.entries(allPreloadedDatasets)) {
        if (url.endsWith(`${id}.json`)) {
          return new Response(JSON.stringify(ds), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          });
        }
      }
      return new Response('Not Found', { status: 404 });
    }),
  );
}

function parsePercentOrFloat(text: string): number {
  const pctMatch = text.match(/([0-9]+(?:\.[0-9]+)?)\s*%/);
  if (pctMatch) return Number.parseFloat(pctMatch[1]) / 100;
  const numMatch = text.match(/[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?/i);
  return numMatch ? Number.parseFloat(numMatch[0]) : Number.NaN;
}

beforeEach(() => {
  window.localStorage.clear();
  mockCanvas2D();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('BranchTrunkLab', () => {
  it('recomputes reconstruction and displayed relative L2 error when rank p slider changes', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <BranchTrunkLab
            initialProblemId="antiderivative_1d"
            initialDatasets={{
              antiderivative_1d: antiderivFixture,
              advection_1d: advectionFixture,
            }}
          />
        </ThemeProvider>
      </StrictMode>,
    );

    const slider = screen.getByTestId('rank-p-slider') as HTMLInputElement;
    expect(slider).toBeInTheDocument();

    // Switch to POD Basis for sharp, clean monotonic decay from p=1 to p=8
    fireEvent.click(screen.getByRole('button', { name: /POD Basis/i }));

    fireEvent.change(slider, { target: { value: '1' } });
    const errAt1Text = screen.getByTestId('live-rel-l2').textContent ?? '';
    const errAt1 = parsePercentOrFloat(errAt1Text);
    expect(Number.isFinite(errAt1)).toBe(true);

    fireEvent.change(slider, { target: { value: '8' } });
    const errAt8Text = screen.getByTestId('live-rel-l2').textContent ?? '';
    const errAt8 = parsePercentOrFloat(errAt8Text);
    expect(Number.isFinite(errAt8)).toBe(true);
    expect(errAt8).toBeLessThan(errAt1);
  });

  it('highlights basis function tau_k(y) when clicking a b_k(u) weight bar and switches to 1D Advection Shift-DeepONet', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <BranchTrunkLab
            initialProblemId="antiderivative_1d"
            initialDatasets={{
              antiderivative_1d: antiderivFixture,
              advection_1d: advectionFixture,
            }}
          />
        </ThemeProvider>
      </StrictMode>,
    );

    // Click weight bar k=3 (1-indexed)
    const bar3 = screen.getByTestId('weight-bar-3');
    fireEvent.click(bar3);
    expect(bar3).toHaveAttribute('aria-pressed', 'true');
    const basisInfo = screen.getByTestId('highlighted-basis-info');
    expect(basisInfo.textContent).toMatch(/k\s*=\s*3|模態\s*3|Mode\s*3/i);

    // Switch problem to 1D Advection -> Shift-DeepONet option appears
    fireEvent.click(screen.getByRole('button', { name: /1D Advection/i }));
    const shiftBtn = screen.getByRole('button', { name: /Shift-DeepONet/i });
    expect(shiftBtn).toBeInTheDocument();
    fireEvent.click(shiftBtn);
    expect(
      screen.getByRole('heading', { name: /Kolmogorov/i }),
    ).toBeInTheDocument();
  });
});

describe('LocalDatasetDropzone', () => {
  it('displays actionable syntax and Zod field-level validation errors on malformed JSON without crashing', async () => {
    const onLoad = vi.fn();
    render(
      <StrictMode>
        <ThemeProvider>
          <LocalDatasetDropzone onLoadDataset={onLoad} />
        </ThemeProvider>
      </StrictMode>,
    );

    const input = screen.getByTestId('local-json-input') as HTMLInputElement;

    // 1. Malformed JSON syntax
    const brokenFile = new File(['{ not valid json'], 'broken.json', {
      type: 'application/json',
    });
    fireEvent.change(input, { target: { files: [brokenFile] } });

    await waitFor(() => {
      const errorBanner = screen.getByTestId('local-dataset-errors');
      expect(errorBanner).toBeInTheDocument();
      expect(errorBanner.textContent).toMatch(/JSON/i);
    });
    expect(onLoad).not.toHaveBeenCalled();

    // 2. Valid JSON syntax but invalid Zod schema (wrong array length & unknown model id)
    const invalidSchemaPayload = {
      ...antiderivFixture,
      samples: [
        {
          ...antiderivFixture.samples[0],
          input: [0.1, 0.2], // mismatched against grid.x length 64
        },
      ],
    };
    const invalidSchemaFile = new File(
      [JSON.stringify(invalidSchemaPayload)],
      'bad-shape.json',
      { type: 'application/json' },
    );
    fireEvent.change(input, { target: { files: [invalidSchemaFile] } });

    await waitFor(() => {
      const errorBanner = screen.getByTestId('local-dataset-errors');
      expect(errorBanner.textContent).toContain('samples.0.input');
      expect(errorBanner.textContent).toContain('64');
    });
    expect(onLoad).not.toHaveBeenCalled();

    // Schema download link is present with base-path safe href
    const schemaLink = screen.getByRole('link', {
      name: /pde-dataset\.schema\.json|下載 JSON Schema/i,
    });
    expect(schemaLink).toHaveAttribute(
      'href',
      expect.stringContaining('schemas/pde-dataset.schema.json'),
    );
    expect(schemaLink).toHaveAttribute('download', 'pde-dataset.schema.json');
  });

  it('mounts a valid local PDE JSON dataset via onLoadDataset callback', async () => {
    const onLoad = vi.fn();
    render(
      <StrictMode>
        <ThemeProvider>
          <LocalDatasetDropzone onLoadDataset={onLoad} />
        </ThemeProvider>
      </StrictMode>,
    );

    const customDataset: PdeDataset1D = {
      ...antiderivFixture,
      id: 'custom_local_1d',
      title: 'Custom Local 1D Benchmark',
      titleZh: '自訂本地一維基準',
    };
    const validFile = new File(
      [JSON.stringify(customDataset)],
      'custom_local_1d.json',
      { type: 'application/json' },
    );

    const input = screen.getByTestId('local-json-input') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [validFile] } });

    await waitFor(() => {
      expect(onLoad).toHaveBeenCalledTimes(1);
    });
    expect(onLoad.mock.calls[0][0].id).toBe('custom_local_1d');
    expect(screen.getByTestId('local-dataset-success')).toHaveTextContent(
      /自訂本地一維基準|Custom Local 1D Benchmark/,
    );
  });
});

describe('PdeBenchmarkExplorer', () => {
  it('renders 1D curves, 1D spacetime heatmap with interactive time-slice scrubber t*, and 2D 4-panel synced crosshair + Top-8 modes gallery', async () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="antiderivative_1d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    // 1D view renders 3 scientific plots (input, GT vs pred, error)
    expect(screen.getByTestId('pde-view-1d')).toBeInTheDocument();
    expect(
      screen.getByTestId('pde-view-1d').querySelectorAll('svg[role="group"]')
        .length,
    ).toBeGreaterThanOrEqual(3);

    // Switch to Burgers 1D spacetime tab
    fireEvent.click(screen.getByRole('tab', { name: /Burgers/i }));
    const burgersView = screen.getByTestId('pde-view-1d-spacetime');
    expect(burgersView).toBeInTheDocument();
    expect(
      within(burgersView).getAllByTestId('canvas2d-plot-area').length,
    ).toBe(3);

    // Scrub time-slice slider t* from index 0 to index 16 (t = 0.5)
    const scrubber = within(burgersView).getByTestId(
      'time-slice-scrubber',
    ) as HTMLInputElement;
    const tBefore = within(burgersView).getByTestId('time-slice-value')
      .textContent;
    fireEvent.change(scrubber, { target: { value: '16' } });
    const tAfter = within(burgersView).getByTestId('time-slice-value')
      .textContent;
    expect(tAfter).not.toBe(tBefore);
    expect(tAfter).toContain('0.5');

    // Switch to Darcy 2D tab
    fireEvent.click(screen.getByRole('tab', { name: /Darcy/i }));
    const darcyView = screen.getByTestId('pde-view-2d');
    expect(darcyView).toBeInTheDocument();

    const darcyMainGrid = within(darcyView).getByTestId('darcy-main-grid');
    const plotAreas = within(darcyMainGrid).getAllByTestId('canvas2d-plot-area');
    expect(plotAreas).toHaveLength(4);

    // Mock bounding rect and hover panel 0 -> synchronized crosshairs appear on all 4 panels
    vi.spyOn(plotAreas[0], 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 160,
      height: 160,
      right: 160,
      bottom: 160,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    fireEvent.mouseMove(plotAreas[0], { clientX: 80, clientY: 80 });
    expect(
      within(darcyMainGrid).getAllByTestId('canvas2d-crosshair-v'),
    ).toHaveLength(4);

    // Expand Top-8 2D Spatial Basis Modes Gallery
    const toggleModesBtn = within(darcyView).getByTestId(
      'toggle-modes-gallery',
    );
    expect(toggleModesBtn).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggleModesBtn);
    expect(toggleModesBtn).toHaveAttribute('aria-expanded', 'true');
    const gallery = within(darcyView).getByTestId('darcy-modes-gallery');
    expect(within(gallery).getAllByTestId('canvas2d-plot-area')).toHaveLength(
      8,
    );
  });

  it('mounts an ephemeral local preview tab when a valid JSON dataset is uploaded via dropzone', async () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="antiderivative_1d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const customDs: PdeDataset1D = {
      ...antiderivFixture,
      id: 'user_custom_pde',
      title: 'User Custom Operator',
      titleZh: '使用者自訂算子',
    };
    const file = new File([JSON.stringify(customDs)], 'user_custom_pde.json', {
      type: 'application/json',
    });

    fireEvent.change(screen.getByTestId('local-json-input'), {
      target: { files: [file] },
    });

    await waitFor(() => {
      expect(
        screen.getByRole('tab', { name: /使用者自訂算子.*本地預覽|本地預覽.*使用者自訂算子/i }),
      ).toBeInTheDocument();
    });

    // Local preview dataset also displays the Relative L² Error horizontal comparison bar
    expect(screen.getByTestId('rel-l2-bar-comparison')).toBeInTheDocument();

    // Remove ephemeral local preview tab
    fireEvent.click(
      screen.getByRole('button', { name: /移除本地預覽 使用者自訂算子/i }),
    );
    expect(
      screen.queryByRole('tab', { name: /使用者自訂算子/i }),
    ).not.toBeInTheDocument();
  });

  it('automatically selects a model with an available prediction when a 2D dataset omits predictions for the default preferred model', async () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="antiderivative_1d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    // Construct a valid 2D dataset where pod_deeponet is declared in models[]
    // (normally preferred by default) but sample.predictions only includes fno_2d
    const partialDarcy: PdeDataset2D = {
      ...darcyFixture,
      id: 'partial_darcy_2d',
      title: 'Partial Prediction 2D Darcy',
      titleZh: '部分模型預測 2D Darcy',
      samples: darcyFixture.samples.map((s) => ({
        ...s,
        predictions: {
          fno_2d: s.predictions.fno_2d,
        },
      })),
    };
    const file = new File(
      [JSON.stringify(partialDarcy)],
      'partial_darcy_2d.json',
      { type: 'application/json' },
    );

    fireEvent.change(screen.getByTestId('local-json-input'), {
      target: { files: [file] },
    });

    await waitFor(() => {
      const darcyView = screen.getByTestId('pde-view-2d');
      expect(darcyView).toBeInTheDocument();
      const mainGrid = within(darcyView).getByTestId('darcy-main-grid');
      expect(
        within(mainGrid).getAllByTestId('canvas2d-plot-area'),
      ).toHaveLength(4);
      const modelSelector = within(darcyView).getByTestId('darcy-model-selector');
      const fnoBtn = within(modelSelector).getByRole('button', {
        name: /^2D FNO/i,
      });
      expect(fnoBtn).toHaveAttribute('aria-pressed', 'true');
      const podBtn = within(modelSelector).getByRole('button', {
        name: /POD-DeepONet/i,
      });
      expect(podBtn).toBeDisabled();
    });
  });
});

describe('StudioPage & PaperDetailPage integration', () => {
  it('syncs Studio A / Studio B tabs and pde param with URL query string', async () => {
    mockPdeFetch();
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=diff&paper=wang2021pideeponet']}>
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
                <Route path="/paper/:id" element={<div>Detail</div>} />
              </Routes>
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    // Initially on Studio A (Diff)
    expect(screen.getByTestId('studio-panel-a')).toBeInTheDocument();
    const labTab = screen.getByRole('tab', { name: /Studio B/i });
    fireEvent.click(labTab);

    await waitFor(() => {
      expect(screen.getByTestId('location-probe').textContent).toContain(
        'tab=lab',
      );
      expect(screen.getByTestId('branch-trunk-lab')).toBeInTheDocument();
      expect(screen.getByTestId('pde-benchmark-explorer')).toBeInTheDocument();
    });

    // Switch back to Studio A -> preserves paper param
    fireEvent.click(screen.getByRole('tab', { name: /Studio A/i }));
    await waitFor(() => {
      const loc = screen.getByTestId('location-probe').textContent ?? '';
      expect(loc).toContain('tab=diff');
      expect(loc).toContain('paper=wang2021pideeponet');
    });
  });

  it('does not reset BranchTrunkLab away from advection_1d when switching PdeBenchmarkExplorer to burgers_1d or darcy_2d', async () => {
    mockPdeFetch();
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab&pde=advection_1d']}>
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
                <Route path="/paper/:id" element={<div>Detail</div>} />
              </Routes>
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const labSection = screen.getByTestId('branch-trunk-lab');
    const explorerSection = screen.getByTestId('pde-benchmark-explorer');

    // Confirm BranchTrunkLab starts on 1D Advection
    await waitFor(() => {
      expect(
        within(labSection).getByRole('button', { name: /1D Advection/i }),
      ).toHaveAttribute('aria-pressed', 'true');
      expect(
        within(explorerSection).getByRole('tab', { name: /Burgers/i }),
      ).toBeInTheDocument();
    });

    // Switch PdeBenchmarkExplorer to Burgers 1D -> URL becomes pde=burgers_1d, BranchTrunkLab stays on 1D Advection
    fireEvent.click(
      within(explorerSection).getByRole('tab', { name: /Burgers/i }),
    );
    await waitFor(() => {
      expect(screen.getByTestId('location-probe').textContent).toContain(
        'pde=burgers_1d',
      );
      expect(
        within(explorerSection).getByTestId('pde-view-1d-spacetime'),
      ).toBeInTheDocument();
    });
    expect(
      within(labSection).getByRole('button', { name: /1D Advection/i }),
    ).toHaveAttribute('aria-pressed', 'true');

    // Switch PdeBenchmarkExplorer to Darcy 2D -> BranchTrunkLab still stays on 1D Advection
    fireEvent.click(
      within(explorerSection).getByRole('tab', { name: /Darcy/i }),
    );
    await waitFor(() => {
      expect(screen.getByTestId('location-probe').textContent).toContain(
        'pde=darcy_2d',
      );
      expect(
        within(explorerSection).getByTestId('pde-view-2d'),
      ).toBeInTheDocument();
    });
    expect(
      within(labSection).getByRole('button', { name: /1D Advection/i }),
    ).toHaveAttribute('aria-pressed', 'true');
  });

  it('embeds compact PdeBenchmarkExplorer in PaperDetailPage for papers with pdeDemoIds', async () => {
    mockPdeFetch();
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/paper/wang2021pideeponet']}>
              <Routes>
                <Route path="/paper/:id" element={<PaperDetailPage />} />
                <Route path="/studio" element={<div>Studio</div>} />
                <Route path="/matrix" element={<div>Matrix</div>} />
                <Route path="/" element={<div>Overview</div>} />
              </Routes>
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const pdeSlot = screen.getByTestId('pde-demo-slot');
    await waitFor(() => {
      expect(
        within(pdeSlot).getByTestId('pde-benchmark-explorer'),
      ).toBeInTheDocument();
      expect(
        within(pdeSlot).getByTestId('pde-view-1d-spacetime'),
      ).toBeInTheDocument();
    });
  });

  it('renders zero visible ASCII subscripts (u_t, u_xx, Ĝ_p, φ_1) or raw RdBu_r slug across BranchTrunkLab and PdeBenchmarkExplorer', async () => {
    const { container } = render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <BranchTrunkLab
                initialProblemId="antiderivative_1d"
                initialDatasets={{
                  antiderivative_1d: antiderivFixture,
                  advection_1d: advectionFixture,
                }}
              />
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="darcy_2d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    // Expand Top-8 2D modes gallery so mode titles are mounted
    fireEvent.click(screen.getByTestId('toggle-modes-gallery'));

    const text = container.textContent ?? '';
    expect(text).not.toMatch(/\bu_t\b|\bu_xx\b|\bRdBu_r\b|Ĝ_p|φ_1|τ_1|b_1/);
    expect(text).toContain('Mode φ₁(x, y)');
  });
});

describe('Wave 3 Subtractive Scientific Visuals & Relative L2 Showcase', () => {
  it('renders the Cross-PDE Relative L2 booktabs summary table with % + scientific notation + reduction multipliers and switches tabs on row click', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="antiderivative_1d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const table = screen.getByTestId('rel-l2-summary-table');
    expect(table).toBeInTheDocument();

    // Displays all 4 implemented PDE benchmarks
    expect(table).toHaveTextContent('1D Antiderivative');
    expect(table).toHaveTextContent('1D Linear Advection');
    expect(table).toHaveTextContent('1D Viscous Burgers');
    expect(table).toHaveTextContent('2D Darcy Flow');

    // Displays both percentage and scientific notation plus exact multipliers vs Vanilla
    const qrRow = within(table).getByTestId(
      'summary-row-antiderivative_1d-two_step_qr_deeponet',
    );
    expect(qrRow).toHaveTextContent('2.00%');
    expect(qrRow).toHaveTextContent('2.00e-2');
    expect(qrRow).toHaveTextContent('8.6×');

    const burgersFnoRow = within(table).getByTestId(
      'summary-row-burgers_1d-fno_1d',
    );
    expect(burgersFnoRow).toHaveTextContent('1.27%');
    expect(burgersFnoRow).toHaveTextContent('1.27e-2');
    expect(burgersFnoRow).toHaveTextContent('43.1×');

    const darcyFnoRow = within(table).getByTestId(
      'summary-row-darcy_2d-fno_2d',
    );
    expect(darcyFnoRow).toHaveTextContent('2.31%');
    expect(darcyFnoRow).toHaveTextContent('2.31e-2');
    expect(darcyFnoRow).toHaveTextContent('6.3×');

    // Clicking a Darcy row switches the active tab to 2D Darcy
    fireEvent.click(darcyFnoRow);
    expect(screen.getByTestId('pde-view-2d')).toBeInTheDocument();

    // Per-tab Relative L² horizontal bar comparison displays Sample vs Mean sorted lowest error first
    const barComp = screen.getByTestId('rel-l2-bar-comparison');
    const barRows = within(barComp).getAllByTestId(/^rel-l2-row-/);
    expect(barRows).toHaveLength(3);
    expect(barComp).toHaveTextContent(/Sample Rel L²|當前樣本/);
    expect(barComp).toHaveTextContent(/Mean Rel L²|測試集平均/);
  });

  it('renders Visual A (Log/Linear convergence toggle + cumulative energy spectrum) and Visual B (zero-centered bidirectional b_k + marginal Delta Rel L2) in BranchTrunkLab', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <BranchTrunkLab
            initialProblemId="antiderivative_1d"
            initialDatasets={{
              antiderivative_1d: antiderivFixture,
              advection_1d: advectionFixture,
            }}
          />
        </ThemeProvider>
      </StrictMode>,
    );

    // Visual A: defaults to Log scale and toggles cleanly to Linear
    const scaleToggle = screen.getByTestId('convergence-scale-toggle');
    const logBtn = within(scaleToggle).getByRole('button', { name: 'Log' });
    const linearBtn = within(scaleToggle).getByRole('button', {
      name: 'Linear',
    });
    expect(logBtn).toHaveAttribute('aria-pressed', 'true');
    expect(linearBtn).toHaveAttribute('aria-pressed', 'false');

    const convPanel = screen.getByTestId('convergence-plot-panel');
    expect(convPanel.textContent).toContain('[log]');
    expect(
      within(convPanel).getByTestId('plot1d-direct-labels'),
    ).toBeInTheDocument();

    fireEvent.click(linearBtn);
    expect(linearBtn).toHaveAttribute('aria-pressed', 'true');
    expect(convPanel.textContent).not.toContain('[log]');

    // Synchronized Cumulative Mode Energy small-multiple with direct labels
    const energyPanel = screen.getByTestId('cumulative-energy-plot');
    expect(energyPanel).toBeInTheDocument();
    expect(energyPanel).toHaveTextContent(/累積模態能量譜/);
    expect(
      within(energyPanel).getByTestId('plot1d-direct-labels'),
    ).toBeInTheDocument();

    // Redundant numeric aside table is removed
    expect(
      screen.queryByText(/當前樣本 Rank p = .* 跨模型對比/),
    ).not.toBeInTheDocument();

    // Visual B: Zero-centered bidirectional b_k(u) bars + marginal ΔRel L² badges
    const weightChart = screen.getByTestId('bidirectional-weight-chart');
    expect(
      within(weightChart).getByTestId('zero-axis-hairline'),
    ).toBeInTheDocument();
    // Vanilla MLP has both positive & negative coefficients AND both improving & worsening marginal deltas
    expect(
      weightChart.querySelectorAll('[data-coeff-sign="positive"]').length,
    ).toBeGreaterThan(0);
    expect(
      weightChart.querySelectorAll('[data-coeff-sign="negative"]').length,
    ).toBeGreaterThan(0);
    expect(
      weightChart.querySelectorAll('[data-delta-sign="improve"]').length,
    ).toBeGreaterThan(0);
    expect(
      weightChart.querySelectorAll('[data-delta-sign="worsen"]').length,
    ).toBeGreaterThan(0);
  });

  it('renders Visual C (2D Darcy Rank-p dynamic reconstruction slider + Log Rel L2 curve) and updates live Rel L2 smoothly', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="darcy_2d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const rankPanel = screen.getByTestId('darcy-rank-panel');
    expect(rankPanel).toBeInTheDocument();

    // POD-DeepONet selected by default
    const podToggle = within(rankPanel).getByTestId(
      'darcy-rank-model-pod_deeponet',
    );
    const vanillaToggle = within(rankPanel).getByTestId(
      'darcy-rank-model-vanilla_deeponet',
    );
    expect(podToggle).toHaveAttribute('aria-pressed', 'true');

    const slider = within(rankPanel).getByTestId(
      'darcy-rank-slider',
    ) as HTMLInputElement;
    fireEvent.change(slider, { target: { value: '1' } });
    const errAt1 = parsePercentOrFloat(
      within(rankPanel).getByTestId('darcy-rank-rel-l2').textContent ?? '',
    );

    fireEvent.change(slider, { target: { value: '8' } });
    const errAt8 = parsePercentOrFloat(
      within(rankPanel).getByTestId('darcy-rank-rel-l2').textContent ?? '',
    );
    expect(errAt8).toBeLessThan(errAt1);
    expect(errAt8).toBeLessThan(0.06);

    // Switch to Vanilla DeepONet -> error at rank 8 is substantially higher than POD
    fireEvent.click(vanillaToggle);
    expect(vanillaToggle).toHaveAttribute('aria-pressed', 'true');
    const vanillaErrAt8 = parsePercentOrFloat(
      within(rankPanel).getByTestId('darcy-rank-rel-l2').textContent ?? '',
    );
    expect(vanillaErrAt8).toBeGreaterThan(errAt8);

    // Log convergence curve with direct labels renders inside the 2D rank panel
    expect(
      within(rankPanel).getByTestId('plot1d-direct-labels'),
    ).toBeInTheDocument();
  });

  it('renders Visual D (ParetoScatterPlot) with direct haloed point labels, directional cue, and click-to-switch PDE tab', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={allPreloadedDatasets}
                initialProblemId="antiderivative_1d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const pareto = screen.getByTestId('pareto-scatter-plot');
    const svg = pareto.querySelector('svg[role="group"]');
    expect(svg).not.toBeNull();

    // Quiet directional cue in lower-left corner
    expect(within(pareto).getByTestId('pareto-direction-cue')).toHaveTextContent(
      '更精準且更輕量 ↙',
    );

    // Direct point labels with paint-order stroke halos (all 11 models across 4 PDEs)
    const directLabels = pareto.querySelectorAll('text[data-pareto-label]');
    expect(directLabels.length).toBe(11);
    for (const label of Array.from(directLabels)) {
      expect(label.getAttribute('paint-order')).toBe('stroke');
    }

    // Clicking the Burgers 1D FNO Pareto node switches to the Burgers spacetime tab
    const burgersFnoPoint = within(pareto).getByTestId(
      'pareto-point-burgers_1d-fno_1d',
    );
    fireEvent.click(burgersFnoPoint);
    expect(screen.getByTestId('pde-view-1d-spacetime')).toBeInTheDocument();
  });

  it('derives 2D input unitLabel and crosshair readout per dataset (elliptic_interface_2d vs darcy_2d)', () => {
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <PdeBenchmarkExplorer
                preloadedManifest={manifestFixture}
                preloadedDatasets={{
                  ...allPreloadedDatasets,
                  elliptic_interface_2d: ellipticInterfaceFixture,
                }}
                initialProblemId="elliptic_interface_2d"
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const interfaceView = screen.getByTestId('pde-view-2d');
    expect(interfaceView).toHaveTextContent('Discontinuous Coefficient Field');
    expect(interfaceView).not.toHaveTextContent('Permeability Field');

    const interfaceGrid = within(interfaceView).getByTestId('darcy-main-grid');
    const interfacePlotAreas =
      within(interfaceGrid).getAllByTestId('canvas2d-plot-area');
    vi.spyOn(interfacePlotAreas[0], 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 160,
      height: 160,
      right: 160,
      bottom: 160,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    fireEvent.mouseMove(interfacePlotAreas[0], { clientX: 80, clientY: 80 });

    const interfaceReadout =
      within(interfaceView).getByTestId('darcy-sync-readout');
    expect(interfaceReadout).toHaveTextContent('Input α:');
    expect(interfaceReadout).not.toHaveTextContent('Input a:');

    // Switch to Darcy 2D -> Permeability Field and Input a: remain intact
    fireEvent.click(screen.getByRole('tab', { name: /Darcy/i }));
    const darcyView = screen.getByTestId('pde-view-2d');
    expect(darcyView).toHaveTextContent('Permeability Field');
    expect(darcyView).not.toHaveTextContent('Discontinuous Coefficient Field');

    const darcyGrid = within(darcyView).getByTestId('darcy-main-grid');
    const darcyPlotAreas =
      within(darcyGrid).getAllByTestId('canvas2d-plot-area');
    vi.spyOn(darcyPlotAreas[0], 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 160,
      height: 160,
      right: 160,
      bottom: 160,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    fireEvent.mouseMove(darcyPlotAreas[0], { clientX: 80, clientY: 80 });

    const darcyReadout = within(darcyView).getByTestId('darcy-sync-readout');
    expect(darcyReadout).toHaveTextContent('Input a:');
    expect(darcyReadout).not.toHaveTextContent('Input α:');
  });

  it('renders updated StudioPage header counts for Studio B (5 benchmarks) and Studio A (interface solver precursors)', () => {
    mockPdeFetch();
    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/studio?tab=lab']}>
              <Routes>
                <Route path="/studio" element={<StudioPage />} />
              </Routes>
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    expect(
      screen.getByText(/5 大 PyTorch \/ SciPy 數值基準/),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole('tab', { name: /架構差異拆解 Studio A/ }),
    );
    expect(screen.getByText(/介面求解器前驅/)).toBeInTheDocument();
  });
});
