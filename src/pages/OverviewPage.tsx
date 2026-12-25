import { useCallback, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  CalendarRange,
  Clock,
  GitFork,
  LayoutGrid,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import { useCorpus } from '../context/CorpusContext';
import { useTheme } from '../context/ThemeContext';
import { KaTeXInline } from '../components/math/KaTeXMath';
import { GenealogyDag } from '../components/genealogy/GenealogyDag';
import { TimelineView } from '../components/genealogy/TimelineView';
import { DirectoryGrid } from '../components/genealogy/DirectoryGrid';
import { PaperPreviewDrawer } from '../components/genealogy/PaperPreviewDrawer';
import { getTrackAccentColor } from '../components/genealogy/layoutDagre';

export type OverviewViewMode = 'dag' | 'timeline' | 'directory';

const MIN_YEAR_BOUND = 1995;
const MAX_YEAR_BOUND = 2026;
const YEAR_OPTIONS = Array.from(
  { length: MAX_YEAR_BOUND - MIN_YEAR_BOUND + 1 },
  (_, idx) => MIN_YEAR_BOUND + idx,
);

function parseViewMode(raw: string | null): OverviewViewMode {
  if (raw === 'timeline' || raw === 'directory' || raw === 'dag') {
    return raw;
  }
  return 'dag';
}

const VIEW_TABS: Array<{
  id: OverviewViewMode;
  label: string;
  icon: typeof GitFork;
}> = [
  { id: 'dag', label: '系譜圖 DAG', icon: GitFork },
  { id: 'timeline', label: '年代時間軸', icon: Clock },
  { id: 'directory', label: '文獻目錄', icon: LayoutGrid },
];

export function OverviewPage() {
  const { corpus, paperById } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [searchParams, setSearchParams] = useSearchParams();
  const viewMode = parseViewMode(searchParams.get('view'));

  // Multi-facet filter state
  const [selectedTracks, setSelectedTracks] = useState<string[]>([]);
  const [physicsOnly, setPhysicsOnly] = useState(false);
  const [complexGeoOnly, setComplexGeoOnly] = useState(false);
  const [hasCodeOnly, setHasCodeOnly] = useState(false);
  const [hasPdeDemoOnly, setHasPdeDemoOnly] = useState(false);
  const [yearMin, setYearMin] = useState(MIN_YEAR_BOUND);
  const [yearMax, setYearMax] = useState(MAX_YEAR_BOUND);
  const [filtersExpanded, setFiltersExpanded] = useState(true);

  // Slide-over drawer state
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);

  const handleSetView = useCallback(
    (nextView: OverviewViewMode) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (nextView === 'dag') {
            next.delete('view');
          } else {
            next.set('view', nextView);
          }
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const toggleTrack = useCallback((trackId: string) => {
    setSelectedTracks((prev) =>
      prev.includes(trackId)
        ? prev.filter((id) => id !== trackId)
        : [...prev, trackId],
    );
  }, []);

  const handleYearMinChange = useCallback((rawValue: string) => {
    const parsed = Number(rawValue);
    if (Number.isNaN(parsed)) return;
    const clamped = Math.max(MIN_YEAR_BOUND, Math.min(MAX_YEAR_BOUND, parsed));
    setYearMin(clamped);
    setYearMax((prevMax) => (clamped > prevMax ? clamped : prevMax));
  }, []);

  const handleYearMaxChange = useCallback((rawValue: string) => {
    const parsed = Number(rawValue);
    if (Number.isNaN(parsed)) return;
    const clamped = Math.max(MIN_YEAR_BOUND, Math.min(MAX_YEAR_BOUND, parsed));
    setYearMax(clamped);
    setYearMin((prevMin) => (clamped < prevMin ? clamped : prevMin));
  }, []);

  const activeFilterCount =
    selectedTracks.length +
    (physicsOnly ? 1 : 0) +
    (complexGeoOnly ? 1 : 0) +
    (hasCodeOnly ? 1 : 0) +
    (hasPdeDemoOnly ? 1 : 0) +
    (yearMin !== MIN_YEAR_BOUND || yearMax !== MAX_YEAR_BOUND ? 1 : 0);

  const hasActiveFilters = activeFilterCount > 0;

  const resetFilters = useCallback(() => {
    setSelectedTracks([]);
    setPhysicsOnly(false);
    setComplexGeoOnly(false);
    setHasCodeOnly(false);
    setHasPdeDemoOnly(false);
    setYearMin(MIN_YEAR_BOUND);
    setYearMax(MAX_YEAR_BOUND);
  }, []);

  const trackCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const paper of corpus.papers) {
      counts.set(paper.track, (counts.get(paper.track) ?? 0) + 1);
    }
    return counts;
  }, [corpus.papers]);

  const filteredPapers = useMemo(() => {
    const selectedTrackSet = new Set(selectedTracks);
    return corpus.papers.filter((paper) => {
      if (selectedTrackSet.size > 0 && !selectedTrackSet.has(paper.track)) {
        return false;
      }
      if (physicsOnly && !paper.matrixAttributes.physicsInformed) {
        return false;
      }
      if (
        complexGeoOnly &&
        paper.matrixAttributes.complexGeometry !== 'Native'
      ) {
        return false;
      }
      if (hasCodeOnly && !paper.links.code) {
        return false;
      }
      if (hasPdeDemoOnly && paper.pdeDemoIds.length === 0) {
        return false;
      }
      if (paper.year < yearMin || paper.year > yearMax) {
        return false;
      }
      return true;
    });
  }, [
    corpus.papers,
    selectedTracks,
    physicsOnly,
    complexGeoOnly,
    hasCodeOnly,
    hasPdeDemoOnly,
    yearMin,
    yearMax,
  ]);

  const selectedPaper = selectedPaperId
    ? (paperById.get(selectedPaperId) ?? null)
    : null;

  const handleCloseDrawer = useCallback(() => {
    setSelectedPaperId(null);
  }, []);

  return (
    <section className="space-y-3">
      {/* Flat Editorial Masthead & Filter Toolbar */}
      <div className="space-y-2 border-b border-hairline pb-2.5">
        {/* Row 1: Title + Concise Inline Equation + Segmented View Switcher + Filter Toggle */}
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <div className="flex min-w-0 flex-wrap items-baseline gap-x-3.5 gap-y-1">
            <h1 className="font-editorial text-2xl font-semibold tracking-tight text-ink">
              DeepONet 與算子學習演化系譜
            </h1>
            <span
              className="hidden items-center text-sm text-ink-secondary xl:inline-flex"
              aria-label="核心 Branch-Trunk 算子分解公式"
            >
              <KaTeXInline math="\mathcal{G}(u)(y) = \sum b_k(u)\,\tau_k(y) + b_0" />
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Connected Segmented View Switcher */}
            <div
              role="tablist"
              aria-label="視圖切換"
              className="inline-flex items-center rounded-lg border border-hairline bg-subtle p-0.5"
            >
              {VIEW_TABS.map((tab) => {
                const Icon = tab.icon;
                const isActive = viewMode === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={isActive}
                    onClick={() => handleSetView(tab.id)}
                    className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-2.5 py-1 text-[13px] font-medium transition-colors sm:text-sm ${
                      isActive
                        ? 'bg-surface text-ink shadow-xs'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {/* Collapsible Filter Strip Toggle */}
            <button
              type="button"
              aria-expanded={filtersExpanded}
              onClick={() => setFiltersExpanded((prev) => !prev)}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[13px] font-medium transition-colors sm:text-sm ${
                hasActiveFilters
                  ? 'border-accent bg-accent/10 text-accent'
                  : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="tabular-nums">
                {hasActiveFilters ? `篩選 (${activeFilterCount})` : '篩選條件'}
              </span>
            </button>
          </div>
        </div>

        {/* Row 2: Compact Single-Line Track Strip */}
        <div className="flex flex-wrap items-center gap-1.5">
          {corpus.tracks.map((track) => {
            const active = selectedTracks.includes(track.id);
            const accent = getTrackAccentColor(track, isDark);
            const count = trackCounts.get(track.id) ?? 0;

            return (
              <button
                key={track.id}
                type="button"
                aria-pressed={active}
                onClick={() => toggleTrack(track.id)}
                style={{
                  borderColor: active ? accent : 'var(--border-hairline)',
                  backgroundColor: active
                    ? `${accent}1A`
                    : 'var(--bg-surface)',
                  color: active ? accent : 'var(--ink-secondary)',
                }}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[13px] font-medium transition-colors hover:border-border-strong"
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: accent }}
                  aria-hidden="true"
                />
                <span>{track.titleZh}</span>
                <span className="text-[13px] opacity-75 tabular-nums">
                  {count}
                </span>
              </button>
            );
          })}
        </div>

        {/* Expandable Quick Filters, Year Range & Filtered Count */}
        {filtersExpanded && (
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pt-0.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <QuickFilterPill
                label="Physics-Informed"
                active={physicsOnly}
                onToggle={() => setPhysicsOnly((prev) => !prev)}
              />
              <QuickFilterPill
                label="複雜幾何"
                active={complexGeoOnly}
                onToggle={() => setComplexGeoOnly((prev) => !prev)}
              />
              <QuickFilterPill
                label="有官方 Repo"
                active={hasCodeOnly}
                onToggle={() => setHasCodeOnly((prev) => !prev)}
              />
              <QuickFilterPill
                label="含 PDE 實證"
                active={hasPdeDemoOnly}
                onToggle={() => setHasPdeDemoOnly((prev) => !prev)}
              />

              {/* Compact Year Range (1995-2026) */}
              <div className="ml-1 inline-flex items-center gap-1.5 text-[13px] text-ink-secondary">
                <CalendarRange
                  className="h-3.5 w-3.5 text-ink-muted"
                  aria-hidden="true"
                />
                <select
                  aria-label="起始年份"
                  value={yearMin}
                  onChange={(e) => handleYearMinChange(e.target.value)}
                  className="rounded-md border border-hairline bg-surface px-1.5 py-0.5 text-[13px] text-ink tabular-nums focus:border-accent focus:outline-none"
                >
                  {YEAR_OPTIONS.map((yr) => (
                    <option key={`min-${yr}`} value={yr}>
                      {yr}
                    </option>
                  ))}
                </select>
                <span className="text-ink-muted">–</span>
                <select
                  aria-label="結束年份"
                  value={yearMax}
                  onChange={(e) => handleYearMaxChange(e.target.value)}
                  className="rounded-md border border-hairline bg-surface px-1.5 py-0.5 text-[13px] text-ink tabular-nums focus:border-accent focus:outline-none"
                >
                  {YEAR_OPTIONS.map((yr) => (
                    <option key={`max-${yr}`} value={yr}>
                      {yr}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="flex items-center gap-2.5 text-[13px]">
              <span
                data-testid="filtered-paper-count"
                className="text-ink-secondary tabular-nums"
              >
                顯示{' '}
                <strong className="font-semibold text-ink">
                  {filteredPapers.length}
                </strong>{' '}
                / {corpus.papers.length} 篇
              </span>
              {hasActiveFilters && (
                <button
                  type="button"
                  onClick={resetFilters}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border-strong bg-surface px-2 py-0.5 text-[13px] font-medium text-ink-secondary transition-colors hover:bg-subtle hover:text-ink"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  重設篩選
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Main View Canvas */}
      {viewMode === 'dag' && (
        <GenealogyDag
          papers={filteredPapers}
          allEdges={corpus.edges}
          selectedPaperId={selectedPaperId}
          onSelectPaper={setSelectedPaperId}
          onResetFilters={hasActiveFilters ? resetFilters : undefined}
        />
      )}

      {viewMode === 'timeline' && (
        <TimelineView
          papers={filteredPapers}
          selectedPaperId={selectedPaperId}
          onSelectPaper={setSelectedPaperId}
          onResetFilters={hasActiveFilters ? resetFilters : undefined}
        />
      )}

      {viewMode === 'directory' && (
        <DirectoryGrid
          papers={filteredPapers}
          selectedPaperId={selectedPaperId}
          onSelectPaper={setSelectedPaperId}
          onResetFilters={hasActiveFilters ? resetFilters : undefined}
        />
      )}

      {/* Non-Destructive Slide-Over Preview Drawer */}
      <PaperPreviewDrawer
        paper={selectedPaper}
        onClose={handleCloseDrawer}
        onSelectPaper={setSelectedPaperId}
      />
    </section>
  );
}

function QuickFilterPill({
  label,
  active,
  onToggle,
}: {
  label: string;
  active: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onToggle}
      className={`cursor-pointer rounded-md border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
        active
          ? 'border-accent bg-accent/12 text-accent'
          : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
      }`}
    >
      {label}
    </button>
  );
}

export default OverviewPage;
