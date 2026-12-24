import { useCallback, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  CalendarRange,
  Clock,
  GitFork,
  LayoutGrid,
  RotateCcw,
} from 'lucide-react';
import { useCorpus } from '../context/CorpusContext';
import { useTheme } from '../context/ThemeContext';
import { KaTeXBlock } from '../components/math/KaTeXMath';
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
  { id: 'dag', label: '系譜圖（DAG）', icon: GitFork },
  { id: 'timeline', label: '時間軸（Timeline）', icon: Clock },
  { id: 'directory', label: '文獻目錄（Directory）', icon: LayoutGrid },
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

  const hasActiveFilters =
    selectedTracks.length > 0 ||
    physicsOnly ||
    complexGeoOnly ||
    hasCodeOnly ||
    hasPdeDemoOnly ||
    yearMin !== MIN_YEAR_BOUND ||
    yearMax !== MAX_YEAR_BOUND;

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
    <section className="space-y-6">
      {/* Compact Editorial Header */}
      <div className="editorial-card rounded-xl p-5 sm:p-7">
        <div className="grid grid-cols-1 items-center gap-5 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <p className="font-mono text-[11px] font-medium tracking-wider text-ink-muted uppercase">
              Neural Operator Lineage Atlas · 1995–2026
            </p>
            <h1 className="font-editorial mt-1.5 text-3xl font-semibold text-ink sm:text-4xl">
              全景演化與文獻圖譜
            </h1>
            <p className="editorial-prose mt-2.5 text-sm text-ink-secondary sm:text-[15px]">
              從 Chen &amp; Chen (1995) 泛函通用逼近定理到 DeepONet、物理約束、
              基底與幾何擴展、乃至於 2024–2026 基礎算子模型，完整梳理算子學習的
              演進脈絡與分支關聯。
            </p>

            {/* Summary counters */}
            <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 font-mono text-xs text-ink-secondary">
              <span>
                <strong className="text-ink">{corpus.papers.length}</strong>{' '}
                篇核實文獻
              </span>
              <span>
                <strong className="text-ink">{corpus.tracks.length}</strong>{' '}
                條演化主線
              </span>
              <span>
                <strong className="text-ink">{corpus.edges.length}</strong>{' '}
                條系譜關聯
              </span>
            </div>
          </div>

          {/* Core DeepONet Decomposition Box */}
          <div className="rounded-xl border border-hairline bg-subtle/60 px-4 py-3 lg:col-span-5">
            <p className="font-mono text-[10px] font-semibold tracking-wider text-ink-muted uppercase">
              核心 Branch–Trunk 算子分解
            </p>
            <KaTeXBlock
              math="\mathcal{G}(u)(y) = \sum_{k=1}^{p} b_k(u)\,\tau_k(y) + b_0"
              className="mt-1"
            />
            <p className="mt-1 text-center text-[11px] text-ink-muted">
              Branch 編碼輸入函數 <span className="font-mono">u</span> · Trunk
              建構目標空間基底 <span className="font-mono">τₖ(y)</span>
            </p>
          </div>
        </div>
      </div>

      {/* Multi-Facet Filter Toolbar & View Switcher */}
      <div className="editorial-card space-y-4 rounded-xl p-4 sm:p-5">
        {/* Top Row: View Mode Switcher + Filtered Count + Reset */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
          <div
            role="tablist"
            aria-label="視圖切換"
            className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-hairline bg-subtle/70 p-1"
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
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors sm:text-sm ${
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

          <div className="flex items-center gap-3">
            <span
              data-testid="filtered-paper-count"
              className="font-mono text-xs text-ink-secondary"
            >
              顯示{' '}
              <strong className="text-ink">{filteredPapers.length}</strong> /{' '}
              {corpus.papers.length} 篇
            </span>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border-strong bg-surface px-2.5 py-1 text-xs font-medium text-ink-secondary transition-colors hover:bg-subtle hover:text-ink"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                重設篩選
              </button>
            )}
          </div>
        </div>

        {/* Row 2: Six Academic Track Color Pills */}
        <div className="space-y-1.5">
          <span className="font-mono text-[10px] font-semibold tracking-wider text-ink-muted uppercase">
            演化主線（可複選）
          </span>
          <div className="flex flex-wrap gap-2">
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
                      ? `${accent}20`
                      : 'var(--bg-surface)',
                    color: active ? accent : 'var(--ink-secondary)',
                  }}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors hover:border-border-strong"
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: accent }}
                    aria-hidden="true"
                  />
                  <span>{track.titleZh}</span>
                  <span className="font-mono text-[10px] opacity-75">
                    {count}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Row 3: Quick Attribute Filters + Year Range */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="mr-1 font-mono text-[10px] font-semibold tracking-wider text-ink-muted uppercase">
              快速篩選
            </span>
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
          </div>

          {/* Year Range Filter (1995-2026) */}
          <div className="flex items-center gap-2 text-xs text-ink-secondary">
            <CalendarRange
              className="h-3.5 w-3.5 text-ink-muted"
              aria-hidden="true"
            />
            <span className="font-mono text-[11px] text-ink-muted">年份</span>
            <select
              aria-label="起始年份"
              value={yearMin}
              onChange={(e) => handleYearMinChange(e.target.value)}
              className="rounded-md border border-hairline bg-surface px-2 py-1 font-mono text-xs text-ink focus:border-accent focus:outline-none"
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
              className="rounded-md border border-hairline bg-surface px-2 py-1 font-mono text-xs text-ink focus:border-accent focus:outline-none"
            >
              {YEAR_OPTIONS.map((yr) => (
                <option key={`max-${yr}`} value={yr}>
                  {yr}
                </option>
              ))}
            </select>
          </div>
        </div>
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
      className={`cursor-pointer rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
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
