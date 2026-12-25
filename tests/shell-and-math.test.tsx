// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import corpusData from '../src/generated/corpus.json';
import type { Corpus } from '../src/types/corpus';
import {
  KaTeXBlock,
  KaTeXInline,
  MathText,
} from '../src/components/math/KaTeXMath';
import {
  THEME_STORAGE_KEY,
  ThemeProvider,
  useTheme,
} from '../src/context/ThemeContext';
import { CorpusProvider, useCorpus } from '../src/context/CorpusContext';
import { searchPapers } from '../src/components/layout/CommandSearchModal';
import { AppRoutes } from '../src/App';

const corpus = corpusData as unknown as Corpus;

afterEach(() => {
  cleanup();
});

describe('KaTeXMath', () => {
  it('renders valid LaTeX display math inside an overflow-x-auto container', () => {
    const { container } = render(
      <KaTeXBlock math="\mathcal{G}(u)(y) = \sum_{k=1}^{p} b_k(u)\tau_k(y) + b_0" />,
    );

    const wrapper = container.firstElementChild;
    expect(wrapper).not.toBeNull();
    expect(wrapper).toHaveClass('overflow-x-auto');
    expect(container.querySelector('.katex')).not.toBeNull();
    expect(container.querySelector('.katex-display')).not.toBeNull();
  });

  it('falls back gracefully to raw code block on invalid LaTeX without crashing', () => {
    const brokenLatex = '\\frac{1}{\\unknowncmd{unclosed';
    const { container } = render(<KaTeXBlock math={brokenLatex} />);

    expect(container.querySelector('.katex')).toBeNull();
    const codeEl = container.querySelector('code');
    expect(codeEl).not.toBeNull();
    expect(codeEl?.textContent).toBe(brokenLatex);
    expect(container.firstElementChild).toHaveClass('overflow-x-auto');
  });

  it('renders valid inline math and falls back safely on invalid inline math', () => {
    const { container: validContainer } = render(
      <KaTeXInline math="L^2(\Omega)" />,
    );
    expect(validContainer.querySelector('.katex')).not.toBeNull();

    const invalidLatex = '\\left( unclosed';
    const { container: invalidContainer } = render(
      <KaTeXInline math={invalidLatex} />,
    );
    expect(invalidContainer.querySelector('.katex')).toBeNull();
    expect(invalidContainer.textContent).toContain(invalidLatex);
  });

  it('parses MathText prose with $...$, escaped \\$, and unbalanced $ safely', () => {
    const prose =
      '算子 $\\mathcal{G}(u)(y)$ 成本約 \\$100，誤差為 $O(p^{-1/2})$，尾端單獨 $ 不應崩潰。';
    const { container } = render(<MathText text={prose} />);

    const katexNodes = container.querySelectorAll('.katex');
    expect(katexNodes.length).toBe(2);
    expect(container.textContent).toContain('算子');
    expect(container.textContent).toContain('$100');
    expect(container.textContent).toContain('尾端單獨 $ 不應崩潰。');
  });

  it('renders real corpus prose fields containing inline math cleanly', () => {
    const paperWithInlineMath = corpus.papers.find((p) =>
      p.mathFormulation.explanation.includes('$'),
    );
    expect(paperWithInlineMath).toBeDefined();
    const { container } = render(
      <MathText text={paperWithInlineMath!.mathFormulation.explanation} />,
    );
    expect(container.querySelectorAll('[data-katex-error="true"]').length).toBe(
      0,
    );
    expect(container.querySelectorAll('.katex').length).toBeGreaterThan(0);
  });
});

describe('searchPapers & ThemeContext', () => {
  beforeEach(() => {
    window.localStorage.clear();
    delete document.documentElement.dataset.theme;
    document.documentElement.classList.remove('dark');
  });

  it('matches papers by Chinese summary, English title, author, shortName, or PDE tag', () => {
    // 1. shortName exact/top ranking
    const byShortName = searchPapers(corpus.papers, 'POD-DeepONet');
    expect(byShortName.length).toBeGreaterThan(0);
    expect(byShortName[0].id).toBe('lu2022comprehensive');

    // 2. English title
    const byTitle = searchPapers(corpus.papers, 'Fourier Neural Operator');
    expect(byTitle.some((p) => p.id === 'li2021fno')).toBe(true);

    // 3. Author
    const byAuthor = searchPapers(corpus.papers, 'Karniadakis');
    expect(byAuthor.length).toBeGreaterThan(5);
    expect(byAuthor.some((p) => p.id === 'lu2021deeponet')).toBe(true);

    // 4. Chinese summary
    const byChineseSummary = searchPapers(corpus.papers, '物理資訊');
    expect(byChineseSummary.length).toBeGreaterThan(0);
    expect(byChineseSummary.some((p) => p.id === 'wang2021pideeponet')).toBe(
      true,
    );

    // 5. PDE tag
    const byPde = searchPapers(corpus.papers, 'Darcy');
    expect(byPde.length).toBeGreaterThan(0);
    expect(
      byPde.some((p) =>
        p.matrixAttributes.primaryPdes.some((pde) =>
          pde.toLowerCase().includes('darcy'),
        ),
      ),
    ).toBe(true);

    // 6. Multi-term query
    const multiTerm = searchPapers(corpus.papers, 'Lu 2022 POD');
    expect(multiTerm[0]?.id).toBe('lu2022comprehensive');

    // 7. Empty query returns full list
    expect(searchPapers(corpus.papers, '   ')).toHaveLength(
      corpus.papers.length,
    );
  });

  it('persists dark mode toggle to localStorage and documentElement.dataset.theme', () => {
    function ThemeProbe() {
      const { theme, toggleTheme } = useTheme();
      return (
        <div>
          <span data-testid="theme-value">{theme}</span>
          <button type="button" onClick={toggleTheme}>
            Toggle Theme
          </button>
        </div>
      );
    }

    render(
      <ThemeProvider>
        <ThemeProbe />
      </ThemeProvider>,
    );

    expect(screen.getByTestId('theme-value')).toHaveTextContent('light');
    expect(document.documentElement.dataset.theme).toBe('light');
    expect(document.documentElement.classList.contains('dark')).toBe(false);

    fireEvent.click(screen.getByRole('button', { name: 'Toggle Theme' }));

    expect(screen.getByTestId('theme-value')).toHaveTextContent('dark');
    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(document.documentElement.classList.contains('dark')).toBe(true);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe('dark');

    // Toggle back to light
    fireEvent.click(screen.getByRole('button', { name: 'Toggle Theme' }));
    expect(screen.getByTestId('theme-value')).toHaveTextContent('light');
    expect(document.documentElement.dataset.theme).toBe('light');
    expect(document.documentElement.classList.contains('dark')).toBe(false);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe('light');
  });

  it('restores persisted dark theme from localStorage on initial mount', () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, 'dark');

    function ThemeReadout() {
      const { theme } = useTheme();
      return <span data-testid="restored-theme">{theme}</span>;
    }

    render(
      <ThemeProvider>
        <ThemeReadout />
      </ThemeProvider>,
    );

    expect(screen.getByTestId('restored-theme')).toHaveTextContent('dark');
    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(document.documentElement.classList.contains('dark')).toBe(true);
  });
});

describe('CorpusContext & Global Shell', () => {
  beforeEach(() => {
    window.localStorage.clear();
    delete document.documentElement.dataset.theme;
    document.documentElement.classList.remove('dark');
  });

  it('provides indexed corpus lookup maps via useCorpus', () => {
    function CorpusProbe() {
      const {
        corpus: loaded,
        paperById,
        trackById,
        incomingEdges,
        outgoingEdges,
      } = useCorpus();
      return (
        <div>
          <span data-testid="paper-count">{loaded.papers.length}</span>
          <span data-testid="deeponet-name">
            {paperById.get('lu2021deeponet')?.shortName}
          </span>
          <span data-testid="track-name">
            {trackById.get('foundation-theory')?.titleZh}
          </span>
          <span data-testid="incoming-count">
            {incomingEdges.get('lu2021deeponet')?.length ?? 0}
          </span>
          <span data-testid="outgoing-count">
            {outgoingEdges.get('lu2021deeponet')?.length ?? 0}
          </span>
        </div>
      );
    }

    render(
      <CorpusProvider>
        <CorpusProbe />
      </CorpusProvider>,
    );

    expect(Number(screen.getByTestId('paper-count').textContent)).toBe(
      corpus.papers.length,
    );
    expect(screen.getByTestId('deeponet-name')).toHaveTextContent(
      'Vanilla DeepONet',
    );
    expect(screen.getByTestId('track-name')).toHaveTextContent(
      '理論與基礎架構',
    );
    expect(
      Number(screen.getByTestId('incoming-count').textContent),
    ).toBeGreaterThan(0);
    expect(
      Number(screen.getByTestId('outgoing-count').textContent),
    ).toBeGreaterThan(0);
  });

  it('renders global header navigation and supports Cmd+K, /, Esc, and Enter navigation', () => {
    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    const header = screen.getByRole('banner');
    expect(within(header).getByText('Neural Operator Zoo')).toBeInTheDocument();
    expect(
      within(header).getByRole('link', { name: '全景演化' }),
    ).toBeInTheDocument();
    expect(
      within(header).getByRole('link', { name: '架構拆解與實驗室' }),
    ).toBeInTheDocument();
    expect(
      within(header).getByRole('link', { name: '比較矩陣' }),
    ).toBeInTheDocument();
    expect(
      within(header).getByRole('link', { name: '文獻目錄' }),
    ).toBeInTheDocument();

    const githubLink = within(header).getByRole('link', { name: /GitHub/i });
    expect(githubLink).toHaveAttribute(
      'href',
      'https://github.com/albertwang1104/neural-operator-zoo',
    );

    // Open search modal via "/" shortcut and dismiss with Escape
    fireEvent.keyDown(window, { key: '/' });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    // Open search modal via Cmd+K
    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    const dialog = screen.getByRole('dialog');
    expect(dialog).toBeInTheDocument();

    const searchInput = within(dialog).getByRole('searchbox');
    fireEvent.change(searchInput, { target: { value: 'POD-DeepONet' } });

    expect(within(dialog).getByText('POD-DeepONet')).toBeInTheDocument();

    // Navigate via Enter key to paper detail route
    fireEvent.keyDown(searchInput, { key: 'Enter' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByText(/lu2022comprehensive/i)).toBeInTheDocument();
  });

  it('supports ArrowDown/ArrowUp navigation and Ctrl+K without hijacking / inside inputs', () => {
    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    // Verify Vite env typing works at runtime and compile time
    expect(typeof import.meta.env.BASE_URL).toBe('string');

    // Open with Ctrl+K
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const dialog = screen.getByRole('dialog');
    const searchInput = within(dialog).getByRole('searchbox');

    // Typing "/" inside searchbox must stay in input without breaking state
    fireEvent.keyDown(searchInput, { key: '/' });
    expect(screen.getByRole('dialog')).toBeInTheDocument();

    const options = within(dialog).getAllByRole('option');
    expect(options.length).toBeGreaterThan(2);
    expect(options[0]).toHaveAttribute('aria-selected', 'true');

    fireEvent.keyDown(searchInput, { key: 'ArrowDown' });
    expect(options[1]).toHaveAttribute('aria-selected', 'true');

    fireEvent.keyDown(searchInput, { key: 'ArrowUp' });
    expect(options[0]).toHaveAttribute('aria-selected', 'true');
  });

  it('ignores Enter during IME composition and / during global IME composition', () => {
    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    // Global "/" during IME composition must not open the search modal
    fireEvent.keyDown(window, { key: '/', isComposing: true });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    // Open search modal normally
    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    const dialog = screen.getByRole('dialog');
    const searchInput = within(dialog).getByRole('searchbox');
    fireEvent.change(searchInput, { target: { value: 'POD-DeepONet' } });

    // Enter while composing (isComposing: true) must NOT close modal or navigate
    fireEvent.keyDown(searchInput, { key: 'Enter', isComposing: true });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.queryByText(/lu2022comprehensive/i)).not.toBeInTheDocument();

    // Enter with legacy IME keyCode 229 must also NOT close modal or navigate
    fireEvent.keyDown(searchInput, { key: 'Enter', keyCode: 229 });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.queryByText(/lu2022comprehensive/i)).not.toBeInTheDocument();

    // Confirming normally after composition completes navigates as expected
    fireEvent.keyDown(searchInput, { key: 'Enter', isComposing: false });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByText(/lu2022comprehensive/i)).toBeInTheDocument();
  });

  it('reports true total match count in CommandSearchModal footer when results are truncated past 20', () => {
    const broadMatches = searchPapers(corpus.papers, 'DeepONet');
    expect(broadMatches.length).toBeGreaterThan(20);

    const narrowMatches = searchPapers(corpus.papers, 'POD-DeepONet');
    expect(narrowMatches.length).toBeGreaterThan(0);
    expect(narrowMatches.length).toBeLessThanOrEqual(20);

    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    const dialog = screen.getByRole('dialog');
    const searchInput = within(dialog).getByRole('searchbox');

    // Broad query (>20 matches): footer must show displayed / true total
    fireEvent.change(searchInput, { target: { value: 'DeepONet' } });
    expect(within(dialog).getAllByRole('option')).toHaveLength(20);
    expect(
      within(dialog).getByText(`顯示 20 / ${broadMatches.length} 筆`),
    ).toBeInTheDocument();

    // Narrow query (<=20 matches): footer shows exact count
    fireEvent.change(searchInput, { target: { value: 'POD-DeepONet' } });
    expect(
      within(dialog).getByText(`${narrowMatches.length} 筆匹配`),
    ).toBeInTheDocument();
  });

  it('redirects unknown routes cleanly back to OverviewPage', () => {
    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/non-existent-route']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    expect(
      screen.getByRole('heading', { name: 'DeepONet 與算子學習演化系譜' }),
    ).toBeInTheDocument();
  });

  it('renders single-line whitespace-nowrap wordmark without uppercase subtitle, bottom-0 active indicator, and auto-closes mobile menu on route navigation', () => {
    render(
      <ThemeProvider>
        <CorpusProvider>
          <MemoryRouter initialEntries={['/']}>
            <AppRoutes />
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>,
    );

    const header = screen.getByRole('banner');
    const wordmark = within(header).getByText('Neural Operator Zoo');
    expect(wordmark.className).toContain('whitespace-nowrap');
    expect(wordmark.className).toContain('text-[1.15rem]');
    expect(
      within(header).queryByText(/DeepONet & Operator Learning Atlas/i),
    ).not.toBeInTheDocument();

    // Active nav indicator anchored cleanly at bottom-0
    const activeIndicator = within(header).getByTestId('nav-active-indicator');
    expect(activeIndicator.className).toContain('bottom-0');
    expect(activeIndicator.className).not.toContain('-bottom-[11px]');

    // Open mobile menu drawer
    const menuBtn = within(header).getByRole('button', { name: '開啟導覽選單' });
    fireEvent.click(menuBtn);
    expect(
      within(header).getByRole('navigation', { name: '行動版導覽列' }),
    ).toBeInTheDocument();

    // Navigate via Cmd+K + Enter (route change) -> mobile menu auto-closes
    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    const dialog = screen.getByRole('dialog');
    const searchInput = within(dialog).getByRole('searchbox');
    fireEvent.change(searchInput, { target: { value: 'POD-DeepONet' } });
    fireEvent.keyDown(searchInput, { key: 'Enter' });

    expect(
      within(header).queryByRole('navigation', { name: '行動版導覽列' }),
    ).not.toBeInTheDocument();
  });

  it('has zero transition-all occurrences across src/ and Cool Architectural Paper White tokens in editorial.css', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const srcRoot = path.resolve(process.cwd(), 'src');

    const walk = (dir: string): string[] => {
      const results: string[] = [];
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          results.push(...walk(full));
        } else if (/\.(ts|tsx|css)$/.test(entry.name)) {
          results.push(full);
        }
      }
      return results;
    };

    const offending: string[] = [];
    for (const file of walk(srcRoot)) {
      const content = fs.readFileSync(file, 'utf8');
      if (content.includes('transition-all')) {
        offending.push(path.relative(srcRoot, file));
      }
    }
    expect(offending).toEqual([]);

    const css = fs.readFileSync(
      path.join(srcRoot, 'styles/editorial.css'),
      'utf8',
    );
    expect(css).toContain('--bg-canvas: #FFFFFF;');
    expect(css).toContain('--bg-subtle: #F6F7F9;');
    expect(css).toContain('--ink-muted: #5E6670;');
    expect(css).toContain('--ink-muted: #8D98A7;');
    expect(css).toContain('max-width: 65ch;');
    expect(css).toContain('cubic-bezier(0.22, 1, 0.36, 1)');
    expect(css).toContain('.react-flow__edge-path');
  });
});
