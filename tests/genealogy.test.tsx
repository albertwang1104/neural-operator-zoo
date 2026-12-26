// @vitest-environment jsdom
import { StrictMode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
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
import { ReactFlowProvider } from '@xyflow/react';
import {
  NODE_HEIGHT,
  NODE_WIDTH,
  applyDagFocusEdges,
  buildDagreLayout,
  getLineageChain,
  getNeutralEdgeColor,
} from '../src/components/genealogy/layoutDagre';
import { DirectoryGrid } from '../src/components/genealogy/DirectoryGrid';
import { PaperNode } from '../src/components/genealogy/PaperNode';
import { OverviewPage } from '../src/pages/OverviewPage';

const corpus = corpusData as unknown as Corpus;

function LocationProbe() {
  const location = useLocation();
  return (
    <output data-testid="location-probe">
      {location.pathname}
      {location.search}
    </output>
  );
}

function renderOverview(initialPath = '/') {
  return render(
    <StrictMode>
      <ThemeProvider>
        <CorpusProvider initialCorpus={corpus}>
          <MemoryRouter initialEntries={[initialPath]}>
            <LocationProbe />
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route
                path="/paper/:id"
                element={<div data-testid="detail-route">Detail Route</div>}
              />
              <Route
                path="/studio"
                element={<div data-testid="studio-route">Studio Route</div>}
              />
            </Routes>
          </MemoryRouter>
        </CorpusProvider>
      </ThemeProvider>
    </StrictMode>,
  );
}

afterEach(() => {
  cleanup();
});

beforeEach(() => {
  window.localStorage.clear();
});

describe('layoutDagre & lineage traversal', () => {
  it('assigns finite non-overlapping coordinates to all nodes and handles empty/single-node filters gracefully', () => {
    // 0 nodes
    const emptyLayout = buildDagreLayout([], corpus.edges);
    expect(emptyLayout.nodes).toHaveLength(0);
    expect(emptyLayout.edges).toHaveLength(0);

    // 1 node
    const deeponet = corpus.papers.find((p) => p.id === 'lu2021deeponet')!;
    const singleLayout = buildDagreLayout([deeponet], corpus.edges);
    expect(singleLayout.nodes).toHaveLength(1);
    expect(singleLayout.edges).toHaveLength(0);
    expect(Number.isFinite(singleLayout.nodes[0].position.x)).toBe(true);
    expect(Number.isFinite(singleLayout.nodes[0].position.y)).toBe(true);

    // Filtered disconnected subset
    const physicsPapers = corpus.papers.filter(
      (p) => p.matrixAttributes.physicsInformed,
    );
    const subsetIds = new Set(physicsPapers.map((p) => p.id));
    const subsetLayout = buildDagreLayout(physicsPapers, corpus.edges);
    expect(subsetLayout.nodes).toHaveLength(physicsPapers.length);
    for (const edge of subsetLayout.edges) {
      expect(subsetIds.has(edge.source)).toBe(true);
      expect(subsetIds.has(edge.target)).toBe(true);
    }

    // Full corpus: every coordinate is finite and no two node bounding boxes overlap
    const fullLayout = buildDagreLayout(corpus.papers, corpus.edges);
    expect(fullLayout.nodes).toHaveLength(corpus.papers.length);
    expect(fullLayout.edges).toHaveLength(corpus.edges.length);

    for (const node of fullLayout.nodes) {
      expect(Number.isFinite(node.position.x)).toBe(true);
      expect(Number.isFinite(node.position.y)).toBe(true);
    }

    for (let i = 0; i < fullLayout.nodes.length; i += 1) {
      const a = fullLayout.nodes[i];
      for (let j = i + 1; j < fullLayout.nodes.length; j += 1) {
        const b = fullLayout.nodes[j];
        const overlapsX =
          a.position.x < b.position.x + NODE_WIDTH &&
          a.position.x + NODE_WIDTH > b.position.x;
        const overlapsY =
          a.position.y < b.position.y + NODE_HEIGHT &&
          a.position.y + NODE_HEIGHT > b.position.y;
        expect(overlapsX && overlapsY).toBe(false);
      }
    }
  });

  it('computes complete transitive ancestor and descendant sets for any selected paper', () => {
    const luChain = getLineageChain('lu2021deeponet', corpus.edges);
    expect(luChain.ancestors.has('chen1995universal')).toBe(true);
    expect(luChain.ancestors.has('lu2021deeponet')).toBe(false);
    expect(luChain.descendants.has('wang2021pideeponet')).toBe(true);
    expect(luChain.descendants.has('lu2022comprehensive')).toBe(true);
    expect(luChain.descendants.has('lu2021deeponet')).toBe(false);
    expect(luChain.edgeKeys.has('chen1995universal->lu2021deeponet')).toBe(true);
    expect(luChain.edgeKeys.has('lu2021deeponet->wang2021pideeponet')).toBe(
      true,
    );

    // Transitive ancestor traversal: PI-DeepONet -> DeepONet -> Chen & Chen 1995
    const piChain = getLineageChain('wang2021pideeponet', corpus.edges);
    expect(piChain.ancestors.has('lu2021deeponet')).toBe(true);
    expect(piChain.ancestors.has('chen1995universal')).toBe(true);
    expect(piChain.edgeKeys.has('chen1995universal->lu2021deeponet')).toBe(true);
    expect(piChain.edgeKeys.has('lu2021deeponet->wang2021pideeponet')).toBe(
      true,
    );

    // Unknown paper id returns empty sets
    const unknownChain = getLineageChain('does_not_exist', corpus.edges);
    expect(unknownChain.ancestors.size).toBe(0);
    expect(unknownChain.descendants.size).toBe(0);
    expect(unknownChain.edgeKeys.size).toBe(0);
  });
});

describe('OverviewPage filters, views, URL sync & drawer', () => {
  it('filters papers by track + physicsInformed toggle and switches between Timeline and Directory views', () => {
    renderOverview('/');

    const total = corpus.papers.length;
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${total} / ${total}`,
    );

    // Switch to Timeline view
    fireEvent.click(screen.getByRole('tab', { name: /時間軸/i }));
    expect(screen.getByTestId('location-probe')).toHaveTextContent(
      '/?view=timeline',
    );
    expect(screen.getByText('1995 理論奠基')).toBeInTheDocument();
    expect(screen.getByText('2019–2021 算子網路誕生')).toBeInTheDocument();
    expect(
      screen.getByText('2022–2023 基底／物理／幾何擴展'),
    ).toBeInTheDocument();
    expect(
      screen.getByText('2024–2026 基礎算子模型與跨 PDE 統一'),
    ).toBeInTheDocument();

    // Filter by Physics-Informed toggle
    const expectedPhysicsCount = corpus.papers.filter(
      (p) => p.matrixAttributes.physicsInformed,
    ).length;
    fireEvent.click(
      screen.getByRole('button', { name: /Physics-Informed/i }),
    );
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedPhysicsCount} / ${total}`,
    );

    // Combine with physics-weak track pill
    const expectedCombinedCount = corpus.papers.filter(
      (p) =>
        p.track === 'physics-weak' && p.matrixAttributes.physicsInformed,
    ).length;
    fireEvent.click(screen.getByRole('button', { name: /物理資訊與弱形式/ }));
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedCombinedCount} / ${total}`,
    );

    // Switch to Directory view while preserving filters
    fireEvent.click(screen.getByRole('tab', { name: /文獻目錄/i }));
    expect(screen.getByTestId('location-probe')).toHaveTextContent(
      '/?view=directory',
    );
    expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(
      expectedCombinedCount,
    );

    // Reset filters restores full corpus
    fireEvent.click(screen.getByRole('button', { name: /重設篩選/ }));
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${total} / ${total}`,
    );
    expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(total);

    // Quick filters: 複雜幾何, 有官方 Repo, 含 PDE 實證, and year range
    const expectedGeoCount = corpus.papers.filter(
      (p) => p.matrixAttributes.complexGeometry === 'Native',
    ).length;
    fireEvent.click(screen.getByRole('button', { name: /^複雜幾何$/ }));
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedGeoCount} / ${total}`,
    );
    fireEvent.click(screen.getByRole('button', { name: /^複雜幾何$/ }));

    const expectedRepoCount = corpus.papers.filter((p) =>
      Boolean(p.links.code),
    ).length;
    fireEvent.click(screen.getByRole('button', { name: /有官方 Repo/ }));
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedRepoCount} / ${total}`,
    );
    fireEvent.click(screen.getByRole('button', { name: /有官方 Repo/ }));

    const expectedPdeCount = corpus.papers.filter(
      (p) => p.pdeDemoIds.length > 0,
    ).length;
    fireEvent.click(screen.getByRole('button', { name: /含 PDE 實證/ }));
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedPdeCount} / ${total}`,
    );
    fireEvent.click(screen.getByRole('button', { name: /含 PDE 實證/ }));

    // Year range filter: 2024-2026
    const expectedRecentCount = corpus.papers.filter(
      (p) => p.year >= 2024 && p.year <= 2026,
    ).length;
    fireEvent.change(screen.getByLabelText('起始年份'), {
      target: { value: '2024' },
    });
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${expectedRecentCount} / ${total}`,
    );
  });

  it('syncs initial view from URL search params (?view=directory)', () => {
    renderOverview('/?view=directory');
    expect(
      screen.getByRole('tab', { name: /文獻目錄/i }),
    ).toHaveAttribute('aria-selected', 'true');
    expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(
      corpus.papers.length,
    );
  });

  it('opens PaperPreviewDrawer, switches papers via lineage chips, exposes CTAs, and closes on Escape or backdrop', () => {
    renderOverview('/?view=directory');

    // Click Vanilla DeepONet card
    const cards = screen.getAllByTestId('directory-paper-card');
    const deeponetCard = cards.find((el) =>
      el.textContent?.includes('Vanilla DeepONet'),
    )!;
    expect(deeponetCard).toBeDefined();
    fireEvent.click(deeponetCard);

    const drawer = screen.getByRole('dialog');
    expect(within(drawer).getByText('Vanilla DeepONet')).toBeInTheDocument();
    expect(within(drawer).getByText(/Lu Lu/)).toBeInTheDocument();
    expect(drawer.querySelector('.katex')).not.toBeNull();

    // Check CTAs (including dark-mode high-contrast text class on bg-accent)
    const detailLink = within(drawer).getByRole('link', {
      name: /閱讀深度解析/,
    });
    expect(detailLink).toHaveAttribute('href', '/paper/lu2021deeponet');
    expect(detailLink.className).toContain('dark:text-slate-950');
    const studioLink = within(drawer).getByRole('link', {
      name: /在 Diff Studio 中拆解/,
    });
    expect(studioLink).toHaveAttribute(
      'href',
      '/studio?tab=diff&paper=lu2021deeponet',
    );

    // Simulate user scrolling down the drawer body before clicking a lineage chip
    const scrollBody = within(drawer).getByTestId('drawer-scroll-body');
    scrollBody.scrollTop = 240;
    expect(scrollBody.scrollTop).toBe(240);

    // Click downstream lineage chip to switch preview to PI-DeepONet and verify scroll reset + modified block pills
    const piChip = within(drawer).getByRole('button', {
      name: /PI-DeepONet/i,
    });
    fireEvent.click(piChip);
    const updatedDrawer = screen.getByRole('dialog');
    expect(
      within(updatedDrawer).getByTestId('drawer-scroll-body').scrollTop,
    ).toBe(0);
    expect(
      within(updatedDrawer).getByRole('link', {
        name: /閱讀深度解析/,
      }),
    ).toHaveAttribute('href', '/paper/wang2021pideeponet');
    expect(within(updatedDrawer).getByText('損失 / 物理約束')).toBeInTheDocument();

    // Click upstream lineage chip to switch back to Vanilla DeepONet, then Chen & Chen 1995
    const backToDeeponetChip = within(updatedDrawer).getByRole('button', {
      name: /Vanilla DeepONet/i,
    });
    fireEvent.click(backToDeeponetChip);
    const chenChip = within(screen.getByRole('dialog')).getByRole('button', {
      name: /Chen & Chen/i,
    });
    fireEvent.click(chenChip);
    expect(
      within(screen.getByRole('dialog')).getByRole('link', {
        name: /閱讀深度解析/,
      }),
    ).toHaveAttribute('href', '/paper/chen1995universal');

    // Close via Escape
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    // Re-open and close via backdrop click
    fireEvent.click(deeponetCard);
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('drawer-backdrop'));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('renders GenealogyDag with 4 chronological era swimlanes, quiet neutral rest edges, focus edge labels, and handles empty filter results', () => {
    // Verify layoutDagre era swimlanes, neutral rest edges, and focus edge halo labels
    const fullLayout = buildDagreLayout(corpus.papers, corpus.edges, {
      isDark: false,
    });
    expect(fullLayout.eraSwimlanes.map((b) => b.label)).toEqual([
      '1995 理論奠基',
      '2019–2021 算子網路誕生',
      '2022–2023 基底／物理／幾何擴展',
      '2024–2026 基礎算子模型',
    ]);
    // Era bands are strictly left-to-right ordered without overlap
    for (let i = 1; i < fullLayout.eraSwimlanes.length; i += 1) {
      expect(fullLayout.eraSwimlanes[i].xStart).toBeGreaterThanOrEqual(
        fullLayout.eraSwimlanes[i - 1].xEnd,
      );
    }

    // All rest edges share a single quiet neutral hairline gray (zero 8-color rainbow noise)
    const neutral = getNeutralEdgeColor(false);
    for (const edge of fullLayout.edges) {
      expect(edge.style?.stroke).toBe(neutral);
      expect(edge.label).toBeUndefined();
    }

    // Focus edges highlight in focal accent color and render edge.label with solid canvas halo
    const piChain = getLineageChain('wang2021pideeponet', corpus.edges);
    const focusedEdges = applyDagFocusEdges(
      fullLayout.edges,
      piChain.edgeKeys,
      '#2E6F5E',
      false,
    );
    const activeFocused = focusedEdges.filter((e) =>
      piChain.edgeKeys.has(e.data!.edgeKey),
    );
    expect(activeFocused.length).toBeGreaterThanOrEqual(2);
    for (const edge of activeFocused) {
      expect(edge.style?.stroke).toBe('#2E6F5E');
      expect(edge.label).toBeTruthy();
      expect(edge.labelShowBg).toBe(true);
      expect(edge.labelBgStyle?.fill).toBe('var(--bg-canvas)');
      expect(edge.labelBgStyle?.stroke).toBe('var(--border-hairline)');
    }
    const dimmedEdges = focusedEdges.filter(
      (e) => !piChain.edgeKeys.has(e.data!.edgeKey),
    );
    expect(dimmedEdges.length).toBeGreaterThan(0);
    for (const edge of dimmedEdges) {
      expect(edge.label).toBeUndefined();
      expect(edge.style?.opacity).toBeLessThan(0.25);
    }

    renderOverview('/');

    // Bulky 8-color bottom edge legend is removed
    expect(screen.queryByTestId('edge-relation-legend')).not.toBeInTheDocument();

    // Era swimlanes are rendered in the DAG view
    const eraSwimlanes = screen.getByTestId('dag-era-swimlanes');
    expect(within(eraSwimlanes).getByText('1995 理論奠基')).toBeInTheDocument();
    expect(
      within(eraSwimlanes).getByText('2019–2021 算子網路誕生'),
    ).toBeInTheDocument();
    expect(
      within(eraSwimlanes).getByText('2022–2023 基底／物理／幾何擴展'),
    ).toBeInTheDocument();
    expect(
      within(eraSwimlanes).getByText('2024–2026 基礎算子模型'),
    ).toBeInTheDocument();

    // Trigger impossible filter combination (1995-1995 + Physics-Informed)
    fireEvent.change(screen.getByLabelText('結束年份'), {
      target: { value: '1995' },
    });
    fireEvent.click(
      screen.getByRole('button', { name: /Physics-Informed/i }),
    );
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `0 / ${corpus.papers.length}`,
    );
    expect(screen.getByText(/沒有符合目前篩選條件的文獻/)).toBeInTheDocument();
  });

  it('renders compact masthead with collapsible filter toggle showing active count and places DAG hint caption outside the floating canvas', () => {
    renderOverview('/');

    expect(
      screen.getByRole('heading', { name: 'DeepONet 與算子學習演化系譜' }),
    ).toBeInTheDocument();

    // DAG hint caption rendered outside floating top-left overlay
    const hintCaption = screen.getByTestId('dag-hint-caption');
    expect(hintCaption).toHaveTextContent(/懸停節點可高亮完整上下游系譜/);
    expect(hintCaption.className).not.toContain('absolute');

    // Filter toggle shows active filter count and collapses/expands secondary filter strip
    const filterToggle = screen.getByRole('button', { name: /篩選條件/ });
    expect(filterToggle).toHaveAttribute('aria-expanded', 'true');

    fireEvent.click(
      screen.getByRole('button', { name: /Physics-Informed/i }),
    );
    expect(
      screen.getByRole('button', { name: /篩選 \(1\)/ }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /篩選 \(1\)/ }));
    expect(screen.getByRole('button', { name: /篩選 \(1\)/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    );
  });

  it('activates each of the 3 Guided Reading Paths, opens PaperPreviewDrawer from trail chips, exports path .bib, and clears cleanly', () => {
    const createObjectURL = vi.fn(() => 'blob:mock-overview-bib');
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

    try {
      renderOverview('/?view=directory');
      const total = corpus.papers.length;
      expect(total).toBe(57);

      const pathGroup = screen.getByRole('group', { name: '導覽閱讀路徑' });

      // 1. Starter path (5 papers)
      fireEvent.click(
        within(pathGroup).getByRole('button', { name: /入門精選（5 篇）/ }),
      );
      expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
        `5 / ${total}`,
      );
      expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(5);

      const trail = screen.getByTestId('guided-reading-trail');
      expect(within(trail).getByRole('button', { name: /Chen & Chen/ })).toBeInTheDocument();
      expect(
        within(trail).getByRole('button', { name: /Neural Operators \(NRP\)/ }),
      ).toBeInTheDocument();

      // Clicking a trail step chip opens PaperPreviewDrawer for that paper
      fireEvent.click(
        within(trail).getByRole('button', { name: /Neural Operators \(NRP\)/ }),
      );
      const drawer = screen.getByRole('dialog');
      expect(
        within(drawer).getByRole('link', { name: /閱讀深度解析/ }),
      ).toHaveAttribute('href', '/paper/azizzadenesheli2024survey');
      fireEvent.keyDown(window, { key: 'Escape' });

      // Export active path .bib
      fireEvent.click(
        within(trail).getByRole('button', { name: /匯出本路徑 \.bib/ }),
      );
      expect(createObjectURL).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);

      // 2. Physics & n-width path (6 papers)
      fireEvent.click(
        within(pathGroup).getByRole('button', { name: /突破（6 篇）/ }),
      );
      expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
        `6 / ${total}`,
      );
      expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(6);

      // 3. 2024-2026 Frontier Foundation Models path (6 papers)
      fireEvent.click(
        within(pathGroup).getByRole('button', {
          name: /2024–2026 前沿基礎模型（6 篇）/,
        }),
      );
      expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
        `6 / ${total}`,
      );
      expect(
        within(screen.getByTestId('guided-reading-trail')).getByRole('button', {
          name: /Walrus/,
        }),
      ).toBeInTheDocument();

      // Clear path restores full 57-paper corpus
      fireEvent.click(
        within(screen.getByTestId('guided-reading-trail')).getByRole('button', {
          name: /清除路徑/,
        }),
      );
      expect(
        screen.queryByTestId('guided-reading-trail'),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
        `${total} / ${total}`,
      );
      expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(total);
    } finally {
      clickSpy.mockRestore();
    }
  });

  it('activates Guided Reading Path #4 (interface-stokes, 7 papers), keeps tooltip free of raw $, and restores 57 cards on clear', () => {
    renderOverview('/?view=directory');
    const total = corpus.papers.length;
    expect(total).toBe(57);

    const pathGroup = screen.getByRole('group', { name: '導覽閱讀路徑' });
    const interfacePathBtn = within(pathGroup).getByRole('button', {
      name: /介面與 Stokes 算子專題（7 篇）/,
    });
    expect(interfacePathBtn).toBeInTheDocument();
    // title attribute is plain text tooltip (not MathText) — must not contain raw $
    expect(interfacePathBtn.getAttribute('title') ?? '').not.toContain('$');

    fireEvent.click(interfacePathBtn);
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `7 / ${total}`,
    );
    expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(7);

    const trail = screen.getByTestId('guided-reading-trail');
    expect(within(trail).getByRole('button', { name: /DCSNN/ })).toBeInTheDocument();
    expect(
      within(trail).getByRole('button', { name: /Stokes DCC-PINN/ }),
    ).toBeInTheDocument();
    expect(
      within(trail).getByRole('button', { name: /XI-DeepONet/ }),
    ).toBeInTheDocument();
    expect(
      within(trail).getByRole('button', { name: /φ-DeepONet/ }),
    ).toBeInTheDocument();

    // Clear restores all 57 papers
    fireEvent.click(within(trail).getByRole('button', { name: /清除路徑/ }));
    expect(screen.queryByTestId('guided-reading-trail')).not.toBeInTheDocument();
    expect(screen.getByTestId('filtered-paper-count')).toHaveTextContent(
      `${total} / ${total}`,
    );
    expect(screen.getAllByTestId('directory-paper-card')).toHaveLength(57);
  });

  it('renders precursor-badge on PaperNode for tseng2023stokesdccpinn and omits it on bi2024xideeponet', () => {
    const stokesPaper = corpus.papers.find(
      (p) => p.id === 'tseng2023stokesdccpinn',
    )!;
    const xiPaper = corpus.papers.find((p) => p.id === 'bi2024xideeponet')!;
    expect(stokesPaper).toBeDefined();
    expect(xiPaper).toBeDefined();

    render(
      <ThemeProvider>
        <ReactFlowProvider>
          <PaperNode
            id={stokesPaper.id}
            type="paper"
            data={{
              paper: stokesPaper,
              trackTitleZh: '介面問題與不連續場算子',
              trackColor: '#A22C58',
              trackDarkColor: '#F08AB0',
              incomingCount: 1,
              outgoingCount: 1,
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
    const badge = screen.getByTestId('precursor-badge');
    expect(badge).toHaveTextContent('前驅');
    expect(badge).toHaveAttribute(
      'title',
      '單實例介面求解器前驅（非參數化算子）',
    );
    cleanup();

    render(
      <ThemeProvider>
        <ReactFlowProvider>
          <PaperNode
            id={xiPaper.id}
            type="paper"
            data={{
              paper: xiPaper,
              trackTitleZh: '介面問題與不連續場算子',
              trackColor: '#A22C58',
              trackDarkColor: '#F08AB0',
              incomingCount: 3,
              outgoingCount: 1,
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
    expect(screen.queryByTestId('precursor-badge')).not.toBeInTheDocument();
  });

  it('renders precursor badge in DirectoryGrid for tseng2023stokesdccpinn and omits it for bi2024xideeponet', () => {
    const stokesPaper = corpus.papers.find(
      (p) => p.id === 'tseng2023stokesdccpinn',
    )!;
    const xiPaper = corpus.papers.find((p) => p.id === 'bi2024xideeponet')!;
    expect(stokesPaper).toBeDefined();
    expect(xiPaper).toBeDefined();

    render(
      <StrictMode>
        <ThemeProvider>
          <CorpusProvider initialCorpus={corpus}>
            <MemoryRouter initialEntries={['/']}>
              <DirectoryGrid
                papers={[stokesPaper, xiPaper]}
                selectedPaperId={null}
                onSelectPaper={vi.fn()}
              />
            </MemoryRouter>
          </CorpusProvider>
        </ThemeProvider>
      </StrictMode>,
    );

    const cards = screen.getAllByTestId('directory-paper-card');
    expect(cards).toHaveLength(2);

    const stokesCard = cards.find(
      (c) => c.getAttribute('data-paper-id') === 'tseng2023stokesdccpinn',
    )!;
    const xiCard = cards.find(
      (c) => c.getAttribute('data-paper-id') === 'bi2024xideeponet',
    )!;
    expect(stokesCard).toBeDefined();
    expect(xiCard).toBeDefined();

    const badge = within(stokesCard).getByTestId('precursor-badge');
    expect(badge).toHaveTextContent('前驅');
    expect(badge).toHaveAttribute(
      'title',
      '單實例介面求解器前驅（非參數化算子）',
    );
    expect(
      within(xiCard).queryByTestId('precursor-badge'),
    ).not.toBeInTheDocument();
  });
});
