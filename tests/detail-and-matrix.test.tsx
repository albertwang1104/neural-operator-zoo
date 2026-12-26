// @vitest-environment jsdom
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
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import corpusData from '../src/generated/corpus.json';
import type { Corpus, Paper, Track } from '../src/types/corpus';
import { ThemeProvider } from '../src/context/ThemeContext';
import { CorpusProvider } from '../src/context/CorpusContext';
import { PaperDetailPage } from '../src/pages/PaperDetailPage';
import { MatrixPage } from '../src/pages/MatrixPage';
import {
  exportPapersToBibtex,
  exportPapersToCsv,
  exportPapersToMarkdown,
} from '../src/components/matrix/exportUtils';
import { recommendOperators } from '../src/components/matrix/decisionWizard';

const corpus = corpusData as unknown as Corpus;

function renderPaperDetail(initialPath: string) {
  return render(
    <StrictMode>
      <ThemeProvider>
        <CorpusProvider initialCorpus={corpus}>
          <MemoryRouter initialEntries={[initialPath]}>
            <Routes>
              <Route path="/paper/:id" element={<PaperDetailPage />} />
              <Route path="/" element={<div data-testid="overview-stub">Overview</div>} />
              <Route path="/matrix" element={<div data-testid="matrix-stub">Matrix</div>} />
              <Route path="/studio" element={<div data-testid="studio-stub">Studio</div>} />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>
    </StrictMode>,
  );
}

function renderMatrix() {
  return render(
    <StrictMode>
      <ThemeProvider>
        <CorpusProvider initialCorpus={corpus}>
          <MemoryRouter initialEntries={['/matrix']}>
            <Routes>
              <Route path="/matrix" element={<MatrixPage />} />
              <Route path="/paper/:id" element={<div data-testid="detail-stub">Detail</div>} />
              <Route path="/studio" element={<div data-testid="studio-stub">Studio</div>} />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>
    </StrictMode>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('PaperDetailPage', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it('renders sticky citation links, BibTeX copy button, 5 structured sections, PDE demo slot, and lineage links for a valid paper', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    const { container } = renderPaperDetail('/paper/lu2021deeponet');
    const paper = corpus.papers.find((p) => p.id === 'lu2021deeponet')!;

    // Sticky citation header & metadata
    const citationHeader = screen.getByTestId('sticky-citation-header');
    expect(within(citationHeader).getByText('lu2021deeponet')).toBeInTheDocument();
    expect(within(citationHeader).getByRole('heading', { level: 1 })).toHaveTextContent(
      paper.title,
    );
    expect(within(citationHeader).getByText(/Lu Lu/)).toBeInTheDocument();
    expect(
      within(citationHeader).getByText(/Nature Machine Intelligence/),
    ).toBeInTheDocument();
    expect(within(citationHeader).getByText('理論與基礎架構')).toBeInTheDocument();

    // External verified links (arXiv, DOI, GitHub Code present; null project omitted)
    const arxivLink = within(citationHeader).getByRole('link', { name: /arXiv/i });
    expect(arxivLink).toHaveAttribute('href', paper.links.arxiv);
    expect(arxivLink).toHaveAttribute('target', '_blank');
    expect(arxivLink).toHaveAttribute('rel', expect.stringContaining('noopener'));

    const doiLink = within(citationHeader).getByRole('link', { name: /DOI/i });
    expect(doiLink).toHaveAttribute('href', paper.links.doi);

    const codeLink = within(citationHeader).getByRole('link', { name: /GitHub Code/i });
    expect(codeLink).toHaveAttribute('href', paper.links.code);

    expect(
      within(citationHeader).queryByRole('link', { name: /^Project$/i }),
    ).not.toBeInTheDocument();

    // Open in Diff Studio link
    const studioLink = within(citationHeader).getByRole('link', {
      name: /在 Diff Studio 開啟/,
    });
    expect(studioLink).toHaveAttribute(
      'href',
      '/studio?tab=diff&paper=lu2021deeponet',
    );

    // One-click BibTeX copy + expandable raw BibTeX drawer
    const copyBibtexBtn = screen.getByRole('button', { name: /複製 BibTeX/ });
    fireEvent.click(copyBibtexBtn);

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(paper.bibtex);
      expect(screen.getByText(/已複製 BibTeX/)).toBeInTheDocument();
    });

    // BibTeX raw preview starts collapsed and toggles open
    expect(container.querySelector('pre')).toBeNull();
    const toggleBibtexBtn = screen.getByRole('button', { name: /檢視 BibTeX/ });
    fireEvent.click(toggleBibtexBtn);
    const pre = container.querySelector('pre');
    expect(pre).not.toBeNull();
    expect(pre?.textContent).toContain('@article');

    // 5 structured editorial sections
    expect(
      screen.getByRole('heading', { name: /問題背景與核心痛點/ }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /數學公式與架構改動/ }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /理論保證/ }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /Benchmark PDEs 與量化表現/ }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /限制與後續延伸/ }),
    ).toBeInTheDocument();

    // KaTeX math renders cleanly
    expect(container.querySelectorAll('.katex').length).toBeGreaterThan(0);

    // Benchmark table renders results & source provenance without forcing whitespace-nowrap on results
    const benchTable = screen.getByRole('table');
    expect(within(benchTable).getByText(/Problem 1\.A/)).toBeInTheDocument();
    expect(
      within(benchTable).getAllByText(/Nature Machine Intelligence 3:218–229/)
        .length,
    ).toBe(paper.benchmarks.length);
    const resultCells = benchTable.querySelectorAll('tbody td:nth-child(3)');
    expect(resultCells.length).toBe(paper.benchmarks.length);
    for (const cell of resultCells) {
      expect(cell.className).not.toContain('whitespace-nowrap');
    }

    // PDE Demo integration slot with links to Lab
    const pdeSlot = screen.getByTestId('pde-demo-slot');
    expect(within(pdeSlot).getByText(/關聯 PDE 數值實證/)).toBeInTheDocument();
    const antiderivLink = within(pdeSlot).getByRole('link', {
      name: /1D Antiderivative/i,
    });
    expect(antiderivLink).toHaveAttribute(
      'href',
      '/studio?tab=lab&pde=antiderivative_1d',
    );

    // Upstream & downstream lineage links
    expect(screen.getByText(/上游奠基/)).toBeInTheDocument();
    expect(screen.getByText(/下游延伸/)).toBeInTheDocument();
    const upstreamLink = screen.getByRole('link', {
      name: /Chen & Chen/i,
    });
    expect(upstreamLink).toHaveAttribute('href', '/paper/chen1995universal');

    const downstreamLink = screen.getByRole('link', {
      name: /DeepONet Error Theory/i,
    });
    expect(downstreamLink).toHaveAttribute('href', '/paper/lanthaler2022error');
  });

  it('renders modified block annotations for DeepONet variants, DeepONet contrast for baselines, and Project links when present', () => {
    renderPaperDetail('/paper/wang2021pideeponet');
    expect(screen.getByText(/Modified MLP 門控編碼骨幹/)).toBeInTheDocument();
    expect(screen.getByText(/自動微分強形式 PDE 殘差損失/)).toBeInTheDocument();

    cleanup();

    renderPaperDetail('/paper/li2021fno');
    expect(screen.getByText(/與 DeepONet 範式對照/)).toBeInTheDocument();
    expect(screen.getByText(/頻域譜卷積積分算子/)).toBeInTheDocument();

    cleanup();

    renderPaperDetail('/paper/li2023oformer');
    const header = screen.getByTestId('sticky-citation-header');
    const projectLink = within(header).getByRole('link', { name: /Project/i });
    expect(projectLink).toHaveAttribute(
      'href',
      'https://openreview.net/forum?id=EPPqt3uERT',
    );
    expect(projectLink).toHaveAttribute('target', '_blank');
  });

  it('renders inline LaTeX in blockAnnotations titles via KaTeX rather than literal $...$', () => {
    const { container } = renderPaperDetail('/paper/jin2022mionet');
    const headings = Array.from(container.querySelectorAll('h4'));
    const branchHeading = headings.find((h) =>
      h.textContent?.includes('路獨立平行 Branch Nets'),
    );
    expect(branchHeading).toBeDefined();
    expect(branchHeading!.querySelector('.katex')).not.toBeNull();
    expect(branchHeading!.textContent).not.toContain('$n$');
  });

  it('does not show BibTeX copied confirmation and opens raw BibTeX drawer when clipboard copy fails', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: vi.fn().mockRejectedValue(new Error('Permission denied')),
      },
    });
    const execCommandMock = vi.fn().mockReturnValue(false);
    Object.defineProperty(document, 'execCommand', {
      configurable: true,
      value: execCommandMock,
    });

    const { container } = renderPaperDetail('/paper/lu2021deeponet');
    expect(container.querySelector('pre')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /複製 BibTeX/ }));

    await waitFor(() => {
      expect(screen.getByText(/複製失敗，請手動複製/)).toBeInTheDocument();
    });
    expect(screen.queryByText(/已複製 BibTeX/)).not.toBeInTheDocument();
    // Raw BibTeX drawer auto-opens so user can manually select & copy
    expect(container.querySelector('pre')).not.toBeNull();
  });

  it('renders a helpful not-found recovery card with back-to-overview link for unknown paper id', () => {
    renderPaperDetail('/paper/nonexistent');

    expect(screen.getByText(/找不到文獻/)).toBeInTheDocument();
    expect(screen.getByText(/nonexistent/)).toBeInTheDocument();

    const backLink = screen.getByRole('link', { name: /返回全景演化/ });
    expect(backLink).toHaveAttribute('href', '/');

    const matrixLink = screen.getByRole('link', { name: /瀏覽比較矩陣/ });
    expect(matrixLink).toHaveAttribute('href', '/matrix');
  });

  it('keeps the full citation header static, reveals a compact single-line sticky mini-bar when scrolled past, and enforces 65ch prose and mobile overflow guards', async () => {
    let observerCallback: ((entries: IntersectionObserverEntry[]) => void) | null =
      null;
    const origIO = globalThis.IntersectionObserver;

    class MockIntersectionObserver implements IntersectionObserver {
      readonly root = null;
      readonly rootMargin = '';
      readonly thresholds = [0];
      constructor(cb: IntersectionObserverCallback) {
        observerCallback = (entries) => cb(entries, this);
      }
      observe() {}
      unobserve() {}
      disconnect() {}
      takeRecords(): IntersectionObserverEntry[] {
        return [];
      }
    }

    globalThis.IntersectionObserver = MockIntersectionObserver;

    try {
      const { container } = renderPaperDetail('/paper/lu2021deeponet');

      // Full citation header is static (normal flow), NOT sticky
      const fullHeader = screen.getByTestId('sticky-citation-header');
      expect(fullHeader.className).toContain('static');
      expect(fullHeader.className).not.toContain('md:sticky');

      // Compact mini-bar is hidden initially while full header is in view
      expect(screen.queryByTestId('compact-sticky-bar')).not.toBeInTheDocument();

      // Prose containers enforce 65ch reading width
      const proseBlocks = Array.from(container.querySelectorAll('.editorial-prose'));
      expect(proseBlocks.length).toBeGreaterThan(0);
      for (const prose of proseBlocks) {
        expect(prose.className).toContain('max-w-[65ch]');
      }

      // Equation blocks & benchmark table wrapper enforce min-w-0 max-w-full overflow-x-auto
      const katexWrappers = Array.from(
        container.querySelectorAll('.katex-block-wrapper'),
      );
      expect(katexWrappers.length).toBeGreaterThan(0);
      for (const kw of katexWrappers) {
        expect(kw.className).toContain('min-w-0');
        expect(kw.className).toContain('max-w-full');
        expect(kw.className).toContain('overflow-x-auto');
      }

      const tableParent = screen.getByRole('table').parentElement;
      expect(tableParent?.className).toContain('min-w-0');
      expect(tableParent?.className).toContain('max-w-full');
      expect(tableParent?.className).toContain('overflow-x-auto');

      // Simulate scrolling past full citation header -> compact sticky mini-bar appears
      expect(observerCallback).not.toBeNull();
      const { act } = await import('@testing-library/react');
      act(() => {
        observerCallback!([
          { isIntersecting: false } as IntersectionObserverEntry,
        ]);
      });

      const compactBar = screen.getByTestId('compact-sticky-bar');
      expect(compactBar.className).toContain('h-[46px]');
      expect(compactBar.className).toContain('md:sticky');
      expect(within(compactBar).getByText('Vanilla DeepONet')).toBeInTheDocument();
      expect(within(compactBar).getByText('(2021)')).toBeInTheDocument();
      expect(
        within(compactBar).getByRole('link', { name: /Diff Studio/i }),
      ).toHaveAttribute('href', '/studio?tab=diff&paper=lu2021deeponet');
      expect(
        within(compactBar).getByRole('button', { name: /複製 BibTeX/i }),
      ).toBeInTheDocument();

      // Simulate scrolling back to top -> compact mini-bar hides
      act(() => {
        observerCallback!([
          { isIntersecting: true } as IntersectionObserverEntry,
        ]);
      });
      expect(screen.queryByTestId('compact-sticky-bar')).not.toBeInTheDocument();
    } finally {
      globalThis.IntersectionObserver = origIO;
    }
  });
});

describe('MatrixPage & exportUtils', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it('escapes commas, quotes, newlines, and pipes in CSV and Markdown exports', () => {
    const mockTrack: Track = {
      id: 'test-track',
      titleZh: '測試主線, "A|B"',
      titleEn: 'Test Track',
      color: '#2B5B84',
      description: 'desc',
    };
    const trackMap = new Map<string, Track>([[mockTrack.id, mockTrack]]);

    const trickyPaper: Paper = {
      ...corpus.papers[0],
      id: 'tricky2025paper',
      shortName: 'Tricky, "Quoted" | Net',
      year: 2025,
      track: 'test-track',
      matrixAttributes: {
        inputRepresentation: 'Grid, "Sensor"\nPoint | Cloud',
        discretizationInvariant: 'Yes',
        complexGeometry: 'Native',
        physicsInformed: true,
        multiInput: false,
        uqSupport: true,
        dataRequirement: 'Low / Zero interior',
        complexity: 'O(N log N) | fast',
        primaryPdes: ['Darcy, 2D', 'Navier-Stokes | 3D'],
      },
    };

    const csv = exportPapersToCsv([trickyPaper], trackMap);
    const csvLines = csv.split('\r\n');
    expect(csvLines.length).toBeGreaterThanOrEqual(2);
    // Header row has 10 columns
    expect(csvLines[0].split(',').length).toBe(10);
    // Commas & quotes properly RFC4180 escaped
    expect(csv).toContain('"Tricky, ""Quoted"" | Net (2025)"');
    expect(csv).toContain('"測試主線, ""A|B"""');
    expect(csv).toContain('"Grid, ""Sensor""\nPoint | Cloud"');

    const md = exportPapersToMarkdown([trickyPaper], trackMap);
    const mdLines = md.trim().split('\n');
    // Header + separator + 1 data row (embedded newline must not split row)
    expect(mdLines).toHaveLength(3);
    expect(mdLines[0].startsWith('| ')).toBe(true);
    expect(mdLines[1]).toMatch(/^\|\s*---/);
    // Pipes inside content escaped as \|
    expect(mdLines[2]).toContain('Tricky, "Quoted" \\| Net (2025)');
    expect(mdLines[2]).toContain('測試主線, "A\\|B"');
    expect(mdLines[2]).toContain('Grid, "Sensor" Point \\| Cloud');
    expect(mdLines[2]).toContain('Navier-Stokes \\| 3D');
    // Exactly 10 unescaped column separators (11 unescaped pipes per row)
    const unescapedPipes = mdLines[2].replace(/\\\|/g, '').match(/\|/g);
    expect(unescapedPipes).toHaveLength(11);
  });

  it('filters by physicsInformed, sorts by year descending, toggles columns, and limits pinned comparison papers to 4', () => {
    renderMatrix();

    const table = screen.getByRole('table');
    // Initially renders all corpus papers
    expect(within(table).getAllByRole('row').length - 1).toBe(
      corpus.papers.length,
    );

    // Filter by physicsInformed
    const filterRegion = screen.getByRole('region', { name: /矩陣篩選工具列/ });
    const piFilterBtn = within(filterRegion).getByRole('button', {
      name: /物理約束/,
    });
    fireEvent.click(piFilterBtn);

    const expectedPiCount = corpus.papers.filter(
      (p) => p.matrixAttributes.physicsInformed,
    ).length;
    expect(expectedPiCount).toBeGreaterThan(0);
    expect(within(table).getAllByRole('row').length - 1).toBe(expectedPiCount);

    // Clear filter back to full list for sorting & pinning tests
    fireEvent.click(piFilterBtn);
    expect(within(table).getAllByRole('row').length - 1).toBe(
      corpus.papers.length,
    );

    // Sort by year descending then back to ascending under StrictMode
    const methodHeader = within(table).getByRole('columnheader', {
      name: /方法與年份/,
    });
    expect(methodHeader).toHaveAttribute('aria-sort', 'ascending');

    const yearSortBtn = within(methodHeader).getByRole('button', {
      name: /方法與年份/,
    });
    // 1st click: ascending -> descending
    fireEvent.click(yearSortBtn);
    expect(methodHeader).toHaveAttribute('aria-sort', 'descending');

    const rowsAfterDesc = within(table).getAllByRole('row').slice(1);
    const descYears = rowsAfterDesc.map((row) => {
      const match = row.textContent?.match(/\b(19\d{2}|20\d{2})\b/);
      return match ? Number(match[1]) : 0;
    });
    expect(descYears[0]).toBeGreaterThan(descYears[descYears.length - 1]);
    for (let i = 1; i < descYears.length; i += 1) {
      expect(descYears[i - 1]).toBeGreaterThanOrEqual(descYears[i]);
    }

    // 2nd click: descending -> ascending
    fireEvent.click(yearSortBtn);
    expect(methodHeader).toHaveAttribute('aria-sort', 'ascending');
    const rowsAfterAsc = within(table).getAllByRole('row').slice(1);
    const ascYears = rowsAfterAsc.map((row) => {
      const match = row.textContent?.match(/\b(19\d{2}|20\d{2})\b/);
      return match ? Number(match[1]) : 0;
    });
    expect(ascYears[0]).toBeLessThan(ascYears[ascYears.length - 1]);

    // Toggle column visibility: hide UQ column
    const colToggleBtn = screen.getByRole('button', { name: /顯示欄位/ });
    fireEvent.click(colToggleBtn);
    const uqCheckbox = screen.getByRole('checkbox', { name: 'UQ' });
    fireEvent.click(uqCheckbox);
    expect(
      within(table).queryByRole('columnheader', { name: /^UQ$/ }),
    ).not.toBeInTheDocument();
    // Restore UQ column
    fireEvent.click(uqCheckbox);
    expect(
      within(table).getByRole('columnheader', { name: /^UQ$/ }),
    ).toBeInTheDocument();

    // Pin papers: up to 4 max; when exactly 2 are pinned, direct Diff Studio CTA appears
    const pinButtons = within(table).getAllByRole('button', {
      name: /釘選對比/,
    });
    expect(pinButtons.length).toBe(corpus.papers.length);

    // Pin 1st and 2nd papers
    fireEvent.click(pinButtons[0]);
    fireEvent.click(pinButtons[1]);

    const pinBar = screen.getByTestId('pin-compare-bar');
    expect(within(pinBar).getByText(/已釘選 2 \/ 4 篇/)).toBeInTheDocument();
    const diffCta = within(pinBar).getByRole('link', {
      name: /在 Diff Studio 並排對比/,
    });
    expect(diffCta.getAttribute('href')).toMatch(
      /^\/studio\?tab=diff&paper=[^&]+&compare=[^&]+$/,
    );

    // Open side-by-side comparison drawer for pinned papers
    const compareDrawerBtn = within(pinBar).getByRole('button', {
      name: /展開並排對照/,
    });
    fireEvent.click(compareDrawerBtn);
    expect(screen.getByRole('dialog', { name: /並排對照/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /關閉並排對照/ }));
    expect(
      screen.queryByRole('dialog', { name: /並排對照/ }),
    ).not.toBeInTheDocument();

    // Pin 3rd and 4th papers -> Diff Studio 2-paper CTA hides, 5th button becomes disabled
    fireEvent.click(pinButtons[2]);
    fireEvent.click(pinButtons[3]);
    expect(within(pinBar).getByText(/已釘選 4 \/ 4 篇/)).toBeInTheDocument();
    expect(
      within(pinBar).queryByRole('link', { name: /在 Diff Studio 並排對比/ }),
    ).not.toBeInTheDocument();

    // 5th paper pin button must be disabled at cap 4
    expect(pinButtons[4]).toBeDisabled();
    fireEvent.click(pinButtons[4]);
    expect(within(pinBar).getByText(/已釘選 4 \/ 4 篇/)).toBeInTheDocument();

    // Copy Markdown export button (success)
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    fireEvent.click(screen.getByRole('button', { name: /複製 Markdown/ }));
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0][0]).toContain('| 方法與年份 |');
  });

  it('does not show Markdown copied confirmation when clipboard copy fails', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: vi.fn().mockRejectedValue(new Error('Clipboard unavailable')),
      },
    });
    Object.defineProperty(document, 'execCommand', {
      configurable: true,
      value: vi.fn().mockReturnValue(false),
    });

    renderMatrix();

    fireEvent.click(screen.getByRole('button', { name: /複製 Markdown/ }));

    await waitFor(() => {
      expect(screen.getByText(/複製失敗，請改用匯出/)).toBeInTheDocument();
    });
    expect(screen.queryByText(/已複製 Markdown/)).not.toBeInTheDocument();
  });

  it('keeps the paper name column sticky at left-0 with opaque bg-surface and renders mobile right-edge scroll fade', () => {
    renderMatrix();

    const table = screen.getByRole('table');
    const methodHeader = within(table).getByRole('columnheader', {
      name: /方法與年份/,
    });
    expect(methodHeader.className).toContain('sticky');
    expect(methodHeader.className).toContain('left-0');
    expect(methodHeader.className).toContain('bg-surface');

    const firstBodyRow = within(table).getAllByRole('row')[1];
    const firstCell = within(firstBodyRow).getAllByRole('cell')[0];
    expect(firstCell.className).toContain('sticky');
    expect(firstCell.className).toContain('left-0');
    expect(firstCell.className).toContain('z-10');
    expect(firstCell.className).toContain('bg-surface');

    expect(screen.getByTestId('matrix-scroll-fade')).toBeInTheDocument();
  });

  it('exports verbatim BibTeX entries with header comment via exportPapersToBibtex and exposes .bib actions on MatrixPage', () => {
    const emptyBib = exportPapersToBibtex([]);
    expect(emptyBib).toBe('% Exported from Neural Operator Zoo (0 papers)\n');

    const sample = [
      corpus.papers.find((p) => p.id === 'lu2021deeponet')!,
      corpus.papers.find((p) => p.id === 'mccabe2026walrus')!,
    ];
    const bib = exportPapersToBibtex(sample);
    expect(bib.startsWith('% Exported from Neural Operator Zoo (2 papers)\n\n')).toBe(
      true,
    );
    expect(bib).toContain(sample[0].bibtex.trim());
    expect(bib).toContain(sample[1].bibtex.trim());
    expect(bib).toContain(`${sample[0].bibtex.trim()}\n\n${sample[1].bibtex.trim()}`);

    // Mock URL object creation & anchor click to verify download wiring without jsdom navigation
    const createObjectURL = vi.fn(() => 'blob:mock-bib');
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      value: createObjectURL,
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      configurable: true,
      value: revokeObjectURL,
    });
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    renderMatrix();

    // Top toolbar batch .bib export
    const exportBibBtn = screen.getByRole('button', {
      name: /匯出 BibTeX \(\.bib\)/,
    });
    fireEvent.click(exportBibBtn);
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);

    // Pin 1 paper -> Pin-to-Compare bar appears with 匯出釘選 .bib
    const table = screen.getByRole('table');
    const pinButtons = within(table).getAllByRole('button', {
      name: /釘選對比/,
    });
    fireEvent.click(pinButtons[0]);

    const pinBar = screen.getByTestId('pin-compare-bar');
    const exportPinnedBibBtn = within(pinBar).getByRole('button', {
      name: /匯出釘選 \.bib/,
    });
    fireEvent.click(exportPinnedBibBtn);
    expect(createObjectURL).toHaveBeenCalledTimes(2);
    expect(clickSpy).toHaveBeenCalledTimes(2);
  });

  it('scores operators deterministically and renders interactive 4-question Decision Wizard with Top 3 recs and Top-2 Diff Studio link', () => {
    // Pure recommender sanity across key SciML profiles
    const uqRecs = recommendOperators(corpus.papers, {
      geometry: 'any',
      dataRegime: 'any',
      extraNeed: 'uq',
      inferenceScale: 'any',
    });
    expect(uqRecs).toHaveLength(3);
    expect(uqRecs.every((r) => r.paper.matrixAttributes.uqSupport)).toBe(true);
    expect(uqRecs.map((r) => r.paper.id)).toContain('moya2025conformalized');

    const pretrainRecs = recommendOperators(corpus.papers, {
      geometry: 'regular',
      dataRegime: 'pretrain',
      extraNeed: 'multi',
      inferenceScale: 'any',
    });
    expect(pretrainRecs).toHaveLength(3);
    expect(
      pretrainRecs.every(
        (r) => r.paper.matrixAttributes.dataRequirement === 'Pretrain + Few-shot',
      ),
    ).toBe(true);

    renderMatrix();

    const wizard = screen.getByTestId('decision-wizard-section');
    // Starts collapsed cleanly so the comparison matrix remains above the fold
    expect(
      within(wizard).queryByTestId('wizard-recommendations'),
    ).not.toBeInTheDocument();

    // Expand the 4-question Decision Wizard
    fireEvent.click(
      within(wizard).getByRole('button', { name: /選型決策精靈/ }),
    );
    expect(
      within(wizard).getByTestId('wizard-recommendations'),
    ).toBeInTheDocument();

    // Select UQ need + physics-informed regime -> Top 3 updates and exposes Top-2 Diff Studio link
    fireEvent.click(
      within(wizard).getByLabelText(/需要不確定度量化（UQ）/),
    );
    fireEvent.click(
      within(wizard).getByLabelText(/資料稀缺但已知 PDE（物理約束）/),
    );

    const rec1 = within(wizard).getByTestId('wizard-rec-1');
    const rec2 = within(wizard).getByTestId('wizard-rec-2');
    const rec3 = within(wizard).getByTestId('wizard-rec-3');
    expect(rec1).toBeInTheDocument();
    expect(rec2).toBeInTheDocument();
    expect(rec3).toBeInTheDocument();

    const compareTop2Link = within(wizard).getByRole('link', {
      name: /並排比較前 2 名/,
    });
    expect(compareTop2Link.getAttribute('href')).toMatch(
      /^\/studio\?tab=diff&paper=[a-z0-9]+&compare=[a-z0-9]+$/,
    );

    // Every recommendation links directly to its paper detail page
    const rec1DetailLink = within(rec1).getByRole('link', { name: /詳閱解析/ });
    expect(rec1DetailLink.getAttribute('href')).toMatch(/^\/paper\/[a-z0-9]+$/);
  });

  it('renders precursor chip and hides empty pde-demo-slot on /paper/tseng2023stokesdccpinn', () => {
    renderPaperDetail('/paper/tseng2023stokesdccpinn');

    const precursorChip = screen.getByTestId('precursor-callout-chip');
    expect(precursorChip).toHaveTextContent('單實例介面求解器前驅');
    expect(screen.queryByTestId('pde-demo-slot')).not.toBeInTheDocument();
  });

  it('ranks trainable interface neural operators in Top 3 for extraNeed=interface (never displaced by interface_solver precursors) and exposes the choice in Matrix UI', () => {
    // Pure recommender with physics + interface: Top 3 must all be trainable interface-problems operators
    const interfacePhysicsRecs = recommendOperators(corpus.papers, {
      geometry: 'any',
      dataRegime: 'physics',
      extraNeed: 'interface',
      inferenceScale: 'any',
    });
    expect(interfacePhysicsRecs).toHaveLength(3);
    for (const rec of interfacePhysicsRecs) {
      expect(rec.paper.track).toBe('interface-problems');
      expect(rec.paper.architectureDiff.family).not.toBe('interface_solver');
      expect(rec.matchReasons).toContain(
        '專為介面跳躍、高對比係數與不連續解設計之算子架構',
      );
    }

    // Also verify with dataRegime: 'any'
    const interfaceAnyRecs = recommendOperators(corpus.papers, {
      geometry: 'any',
      dataRegime: 'any',
      extraNeed: 'interface',
      inferenceScale: 'any',
    });
    expect(interfaceAnyRecs).toHaveLength(3);
    expect(
      interfaceAnyRecs.every(
        (r) =>
          r.paper.track === 'interface-problems' &&
          r.paper.architectureDiff.family !== 'interface_solver',
      ),
    ).toBe(true);

    // Matrix UI exposes the '含介面跳躍、高對比係數或不連續解' option and recommends trainable operators
    renderMatrix();
    const wizard = screen.getByTestId('decision-wizard-section');
    fireEvent.click(
      within(wizard).getByRole('button', { name: /選型決策精靈/ }),
    );

    const interfaceOption = within(wizard).getByLabelText(
      /含介面跳躍、高對比係數或不連續解/,
    );
    expect(interfaceOption).toBeInTheDocument();
    fireEvent.click(interfaceOption);
    fireEvent.click(
      within(wizard).getByLabelText(/資料稀缺但已知 PDE（物理約束）/),
    );

    const precursorIds = new Set(
      corpus.papers
        .filter((p) => p.architectureDiff.family === 'interface_solver')
        .map((p) => p.id),
    );
    for (const rank of [1, 2, 3]) {
      const recCard = within(wizard).getByTestId(`wizard-rec-${rank}`);
      const detailLink = within(recCard).getByRole('link', {
        name: /詳閱解析/,
      });
      const href = detailLink.getAttribute('href') ?? '';
      const paperId = href.replace('/paper/', '');
      const recPaper = corpus.papers.find((p) => p.id === paperId);
      expect(recPaper).toBeDefined();
      expect(recPaper!.track).toBe('interface-problems');
      expect(precursorIds.has(paperId)).toBe(false);
    }
  });
});

describe('Wave 2 UI copy hygiene & structural regression checks', () => {
  afterEach(() => {
    cleanup();
  });

  it('omits decorative 01-05 section prefixes and visible ASCII u_t/u_xx subscripts on PaperDetailPage', () => {
    const { container } = renderPaperDetail('/paper/wang2021pideeponet');

    // No decorative chapter numbers 01..05 next to section headings
    const sectionIds = [
      'section-background',
      'section-math',
      'section-theory',
      'section-benchmarks',
      'section-limitations',
    ];
    for (const [idx, secId] of sectionIds.entries()) {
      const section = container.querySelector(`#${secId}`);
      expect(section).not.toBeNull();
      const heading = section!.querySelector('h2');
      expect(heading).not.toBeNull();
      const prefix = `0${idx + 1}`;
      expect(heading!.textContent).not.toContain(prefix);
      expect(heading!.previousElementSibling?.textContent?.trim()).not.toBe(
        prefix,
      );
    }

    // Zero raw ASCII u_t / u_xx / RdBu_r leaked in visible text or titles
    const visibleText = container.textContent ?? '';
    expect(visibleText).not.toMatch(/\bu_t\b|\bu_xx\b|\bRdBu_r\b/);
    const linksWithTitle = Array.from(container.querySelectorAll('a[title]'));
    for (const link of linksWithTitle) {
      const title = link.getAttribute('title') ?? '';
      expect(title).not.toMatch(/\bu_t\b|\bu_xx\b|\bRdBu_r\b/);
    }
  });

  it('shows aligned −∇·(α∇u) = f strong-jump subtitle in pde-demo-slot for /paper/bi2024xideeponet', () => {
    renderPaperDetail('/paper/bi2024xideeponet');

    const pdeSlot = screen.getByTestId('pde-demo-slot');
    const demoLink = within(pdeSlot).getByRole('link', {
      name: /2D Elliptic Interface/,
    });
    expect(demoLink).toHaveAttribute(
      'title',
      '−∇·(α∇u) = f · 可變半徑跨介面強跳躍與 φ=0 誤差診斷',
    );
    expect(demoLink.getAttribute('title')).not.toContain('β∇u');
  });

  it('renders dynamic 7-track count in MatrixPage header copy', () => {
    renderMatrix();

    expect(screen.getByText(/跨 7 大研究主線/)).toBeInTheDocument();
  });
});
