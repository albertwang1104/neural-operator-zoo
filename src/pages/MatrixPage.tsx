import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  Columns3,
  Copy,
  Download,
  FileSpreadsheet,
  FileText,
  Layers,
  Pin,
  RotateCcw,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { useCorpus } from '../context/CorpusContext';
import { useTheme } from '../context/ThemeContext';
import { searchPapers } from '../components/layout/CommandSearchModal';
import { KaTeXBlock, MathText } from '../components/math/KaTeXMath';
import {
  downloadTextFile,
  exportPapersToBibtex,
  exportPapersToCsv,
  exportPapersToMarkdown,
} from '../components/matrix/exportUtils';
import { DecisionWizardPanel } from '../components/matrix/DecisionWizardPanel';
import type { Paper, Track } from '../types/corpus';

const MAX_PINNED_PAPERS = 4;

type MatrixColumnId =
  | 'method'
  | 'track'
  | 'inputRepresentation'
  | 'discretizationInvariant'
  | 'complexGeometry'
  | 'physicsInformed'
  | 'multiInput'
  | 'uqSupport'
  | 'dataRequirement'
  | 'complexityPdes';

type SortDirection = 'asc' | 'desc';

interface ColumnDef {
  id: MatrixColumnId;
  label: string;
  alwaysVisible?: boolean;
}

const MATRIX_COLUMNS: ColumnDef[] = [
  { id: 'method', label: '方法與年份', alwaysVisible: true },
  { id: 'track', label: '主線' },
  { id: 'inputRepresentation', label: '輸入表示' },
  { id: 'discretizationInvariant', label: '解析度無關性' },
  { id: 'complexGeometry', label: '複雜幾何' },
  { id: 'physicsInformed', label: '物理約束' },
  { id: 'multiInput', label: '多輸入' },
  { id: 'uqSupport', label: 'UQ' },
  { id: 'dataRequirement', label: '資料需求' },
  { id: 'complexityPdes', label: '複雜度 / 主要 PDEs' },
];

const DISCRETIZATION_RANK: Record<string, number> = {
  Yes: 4,
  'Query-only': 3,
  'Token-based': 2,
  'Mesh-dependent': 1,
};

const GEOMETRY_RANK: Record<string, number> = {
  Native: 3,
  Moderate: 2,
  Limited: 1,
};

const DATA_REQ_RANK: Record<string, number> = {
  'Low / Zero interior': 4,
  'Pretrain + Few-shot': 3,
  Medium: 2,
  High: 1,
};

function getTrackColor(track: Track | undefined, isDark: boolean): string {
  if (!track) {
    return isDark ? '#7CB4E8' : '#2B5B84';
  }
  return isDark ? (track.darkColor ?? track.color) : track.color;
}

function comparePapers(
  a: Paper,
  b: Paper,
  sortKey: MatrixColumnId,
  sortDir: SortDirection,
  trackById: Map<string, Track>,
): number {
  let cmp = 0;

  switch (sortKey) {
    case 'method':
      cmp = a.year - b.year;
      if (cmp === 0) {
        cmp = a.shortName.localeCompare(b.shortName, 'en');
      }
      break;
    case 'track': {
      const ta = trackById.get(a.track)?.titleZh ?? a.track;
      const tb = trackById.get(b.track)?.titleZh ?? b.track;
      cmp = ta.localeCompare(tb, 'zh-Hant');
      break;
    }
    case 'inputRepresentation':
      cmp = a.matrixAttributes.inputRepresentation.localeCompare(
        b.matrixAttributes.inputRepresentation,
        'en',
      );
      break;
    case 'discretizationInvariant':
      cmp =
        (DISCRETIZATION_RANK[a.matrixAttributes.discretizationInvariant] ?? 0) -
        (DISCRETIZATION_RANK[b.matrixAttributes.discretizationInvariant] ?? 0);
      break;
    case 'complexGeometry':
      cmp =
        (GEOMETRY_RANK[a.matrixAttributes.complexGeometry] ?? 0) -
        (GEOMETRY_RANK[b.matrixAttributes.complexGeometry] ?? 0);
      break;
    case 'physicsInformed':
      cmp =
        Number(a.matrixAttributes.physicsInformed) -
        Number(b.matrixAttributes.physicsInformed);
      break;
    case 'multiInput':
      cmp =
        Number(a.matrixAttributes.multiInput) -
        Number(b.matrixAttributes.multiInput);
      break;
    case 'uqSupport':
      cmp =
        Number(a.matrixAttributes.uqSupport) -
        Number(b.matrixAttributes.uqSupport);
      break;
    case 'dataRequirement':
      cmp =
        (DATA_REQ_RANK[a.matrixAttributes.dataRequirement] ?? 0) -
        (DATA_REQ_RANK[b.matrixAttributes.dataRequirement] ?? 0);
      break;
    case 'complexityPdes':
      cmp = a.matrixAttributes.complexity.localeCompare(
        b.matrixAttributes.complexity,
        'en',
      );
      break;
  }

  if (cmp === 0) {
    cmp = a.year - b.year || a.shortName.localeCompare(b.shortName, 'en');
  }

  return sortDir === 'asc' ? cmp : -cmp;
}

async function copyTextWithFallback(text: string): Promise<boolean> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
    }
  }

  if (typeof document !== 'undefined') {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    textarea.style.pointerEvents = 'none';
    document.body.appendChild(textarea);
    textarea.select();
    try {
      const ok = document.execCommand('copy');
      document.body.removeChild(textarea);
      return ok;
    } catch {
      document.body.removeChild(textarea);
      return false;
    }
  }

  return false;
}

function BoolBadge({ value }: { value: boolean }) {
  return value ? (
    <span className="inline-flex items-center rounded-full border border-emerald-600/30 bg-emerald-500/10 px-2 py-0.5 text-[13px] font-medium text-emerald-700 dark:text-emerald-300">
      Yes
    </span>
  ) : (
    <span className="text-[13px] text-ink-muted">–</span>
  );
}

export function MatrixPage() {
  const { corpus, paperById, trackById } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [query, setQuery] = useState('');
  const [selectedTracks, setSelectedTracks] = useState<string[]>([]);
  const [filterPhysicsInformed, setFilterPhysicsInformed] = useState(false);
  const [filterMultiInput, setFilterMultiInput] = useState(false);
  const [filterUqSupport, setFilterUqSupport] = useState(false);
  const [filterNativeGeometry, setFilterNativeGeometry] = useState(false);

  const [sort, setSort] = useState<{
    key: MatrixColumnId;
    dir: SortDirection;
  }>({ key: 'method', dir: 'asc' });

  const [hiddenColumns, setHiddenColumns] = useState<Set<MatrixColumnId>>(
    () => new Set(),
  );
  const [columnMenuOpen, setColumnMenuOpen] = useState(false);

  const [pinnedIds, setPinnedIds] = useState<string[]>([]);
  const [compareModalOpen, setCompareModalOpen] = useState(false);

  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'failed'>(
    'idle',
  );
  const copyTimerRef = useRef<number | null>(null);
  const columnMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!columnMenuOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (
        columnMenuRef.current &&
        !columnMenuRef.current.contains(event.target as Node)
      ) {
        setColumnMenuOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setColumnMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [columnMenuOpen]);

  useEffect(() => {
    if (!compareModalOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setCompareModalOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [compareModalOpen]);

  const toggleTrack = useCallback((trackId: string) => {
    setSelectedTracks((prev) =>
      prev.includes(trackId)
        ? prev.filter((id) => id !== trackId)
        : [...prev, trackId],
    );
  }, []);

  const toggleColumn = useCallback((colId: MatrixColumnId) => {
    setHiddenColumns((prev) => {
      const next = new Set(prev);
      if (next.has(colId)) {
        next.delete(colId);
      } else {
        next.add(colId);
      }
      return next;
    });
  }, []);

  const handleSort = useCallback((colId: MatrixColumnId) => {
    setSort((prev) => {
      if (prev.key === colId) {
        return { key: prev.key, dir: prev.dir === 'asc' ? 'desc' : 'asc' };
      }
      const defaultDesc =
        colId === 'physicsInformed' ||
        colId === 'multiInput' ||
        colId === 'uqSupport' ||
        colId === 'discretizationInvariant' ||
        colId === 'complexGeometry';
      return { key: colId, dir: defaultDesc ? 'desc' : 'asc' };
    });
  }, []);

  const togglePin = useCallback((paperId: string) => {
    setPinnedIds((prev) => {
      if (prev.includes(paperId)) {
        return prev.filter((id) => id !== paperId);
      }
      if (prev.length >= MAX_PINNED_PAPERS) {
        return prev;
      }
      return [...prev, paperId];
    });
  }, []);

  const resetFilters = useCallback(() => {
    setQuery('');
    setSelectedTracks([]);
    setFilterPhysicsInformed(false);
    setFilterMultiInput(false);
    setFilterUqSupport(false);
    setFilterNativeGeometry(false);
  }, []);

  const hasActiveFilters =
    query.trim().length > 0 ||
    selectedTracks.length > 0 ||
    filterPhysicsInformed ||
    filterMultiInput ||
    filterUqSupport ||
    filterNativeGeometry;

  const filteredAndSortedPapers = useMemo(() => {
    const searched = query.trim()
      ? searchPapers(corpus.papers, query)
      : corpus.papers;

    const filtered = searched.filter((paper) => {
      if (selectedTracks.length > 0 && !selectedTracks.includes(paper.track)) {
        return false;
      }
      if (filterPhysicsInformed && !paper.matrixAttributes.physicsInformed) {
        return false;
      }
      if (filterMultiInput && !paper.matrixAttributes.multiInput) {
        return false;
      }
      if (filterUqSupport && !paper.matrixAttributes.uqSupport) {
        return false;
      }
      if (
        filterNativeGeometry &&
        paper.matrixAttributes.complexGeometry !== 'Native'
      ) {
        return false;
      }
      return true;
    });

    return [...filtered].sort((a, b) =>
      comparePapers(a, b, sort.key, sort.dir, trackById),
    );
  }, [
    corpus.papers,
    query,
    selectedTracks,
    filterPhysicsInformed,
    filterMultiInput,
    filterUqSupport,
    filterNativeGeometry,
    sort.key,
    sort.dir,
    trackById,
  ]);

  const visibleColumns = useMemo(
    () =>
      MATRIX_COLUMNS.filter(
        (col) => col.alwaysVisible || !hiddenColumns.has(col.id),
      ),
    [hiddenColumns],
  );

  const methodColumn = MATRIX_COLUMNS[0];
  const scrollableColumns = useMemo(
    () => visibleColumns.filter((col) => col.id !== 'method'),
    [visibleColumns],
  );

  const pinnedPapers = useMemo(
    () =>
      pinnedIds
        .map((id) => paperById.get(id))
        .filter((p): p is Paper => Boolean(p)),
    [pinnedIds, paperById],
  );

  const handleExportCsv = useCallback(() => {
    const csv = exportPapersToCsv(filteredAndSortedPapers, trackById);
    downloadTextFile(
      'neural-operator-zoo-matrix.csv',
      csv,
      'text/csv;charset=utf-8',
    );
  }, [filteredAndSortedPapers, trackById]);

  const handleExportMarkdown = useCallback(() => {
    const md = exportPapersToMarkdown(filteredAndSortedPapers, trackById);
    downloadTextFile(
      'neural-operator-zoo-matrix.md',
      md,
      'text/markdown;charset=utf-8',
    );
  }, [filteredAndSortedPapers, trackById]);

  const handleExportBibtex = useCallback(() => {
    const bib = exportPapersToBibtex(filteredAndSortedPapers);
    downloadTextFile(
      'neural-operator-zoo-filtered.bib',
      bib,
      'application/x-bibtex;charset=utf-8',
    );
  }, [filteredAndSortedPapers]);

  const handleExportPinnedBibtex = useCallback(() => {
    const bib = exportPapersToBibtex(pinnedPapers);
    downloadTextFile(
      'neural-operator-zoo-pinned.bib',
      bib,
      'application/x-bibtex;charset=utf-8',
    );
  }, [pinnedPapers]);

  const handleCopyMarkdown = useCallback(async () => {
    const md = exportPapersToMarkdown(filteredAndSortedPapers, trackById);
    const ok = await copyTextWithFallback(md);
    setCopyStatus(ok ? 'copied' : 'failed');
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopyStatus('idle');
      copyTimerRef.current = null;
    }, 2500);
  }, [filteredAndSortedPapers, trackById]);

  const isMethodSorted = sort.key === 'method';
  const methodAriaSort = isMethodSorted
    ? sort.dir === 'asc'
      ? 'ascending'
      : 'descending'
    : 'none';

  return (
    <div className="space-y-4">
      {/* Compact Flat Header & Export Toolbar */}
      <div className="border-b border-hairline pb-4">
        <div className="flex flex-col justify-between gap-3 lg:flex-row lg:items-end">
          <div>
            <h1 className="font-editorial text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
              橫向比較矩陣
            </h1>
            <p className="mt-1 max-w-2xl text-sm leading-relaxed text-ink-secondary tabular-nums">
              跨 {corpus.tracks.length} 大研究主線對照 {corpus.papers.length}{' '}
              篇算子學習文獻的輸入表示、離散無關性、複雜幾何能力、物理約束與計算複雜度；支援多維排序、選型決策精靈、釘選最多{' '}
              {MAX_PINNED_PAPERS} 篇並排比較，以及一鍵匯出 CSV / Markdown /
              BibTeX。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleExportBibtex}
              disabled={filteredAndSortedPapers.length === 0}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Download
                className="h-3.5 w-3.5 text-ink-secondary"
                aria-hidden="true"
              />
              匯出 BibTeX (.bib)
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
            >
              <FileSpreadsheet
                className="h-3.5 w-3.5 text-ink-secondary"
                aria-hidden="true"
              />
              匯出 CSV
            </button>
            <button
              type="button"
              onClick={handleExportMarkdown}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
            >
              <FileText
                className="h-3.5 w-3.5 text-ink-secondary"
                aria-hidden="true"
              />
              匯出 Markdown
            </button>
            <button
              type="button"
              onClick={handleCopyMarkdown}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
            >
              {copyStatus === 'copied' ? (
                <>
                  <Check
                    className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400"
                    aria-hidden="true"
                  />
                  <span aria-live="polite">已複製 Markdown</span>
                </>
              ) : copyStatus === 'failed' ? (
                <>
                  <X
                    className="h-3.5 w-3.5 text-rose-600 dark:text-rose-400"
                    aria-hidden="true"
                  />
                  <span aria-live="polite">複製失敗，請改用匯出</span>
                </>
              ) : (
                <>
                  <Copy
                    className="h-3.5 w-3.5 text-ink-secondary"
                    aria-hidden="true"
                  />
                  <span>複製 Markdown</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible 4-Question Decision Wizard */}
      <DecisionWizardPanel
        papers={corpus.papers}
        trackById={trackById}
        isDark={isDark}
      />

      {/* Hairline-Separated Filter & Column Visibility Bar */}
      <section
        aria-label="矩陣篩選工具列"
        className="space-y-3 border-b border-hairline pb-4"
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          {/* Search Input */}
          <div className="relative flex-1 md:max-w-md">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-ink-muted"
              aria-hidden="true"
            />
            <input
              type="search"
              role="searchbox"
              aria-label="搜尋比較矩陣"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜尋方法名、作者、PDE 或關鍵詞（如 Darcy、POD、FNO）..."
              className="w-full rounded-lg border border-hairline bg-surface py-1.5 pr-3 pl-9 text-sm text-ink placeholder:text-ink-muted focus:border-accent focus:outline-none"
            />
          </div>

          {/* Right Controls: Column Toggle, Count & Reset */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[13px] text-ink-secondary tabular-nums">
              顯示 {filteredAndSortedPapers.length} / {corpus.papers.length} 篇
            </span>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-subtle/70 px-2.5 py-1.5 text-[13px] font-medium text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                重設篩選
              </button>
            )}

            <div ref={columnMenuRef} className="relative">
              <button
                type="button"
                onClick={() => setColumnMenuOpen((prev) => !prev)}
                aria-expanded={columnMenuOpen}
                className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink tabular-nums transition-colors hover:border-border-strong hover:bg-subtle/70"
              >
                <Columns3
                  className="h-3.5 w-3.5 text-ink-secondary"
                  aria-hidden="true"
                />
                顯示欄位 ({visibleColumns.length}/{MATRIX_COLUMNS.length})
              </button>

              {columnMenuOpen && (
                <div
                  role="group"
                  aria-label="切換顯示欄位"
                  className="editorial-card absolute right-0 z-30 mt-2 w-56 rounded-xl p-3"
                >
                  <div className="mb-2 flex items-center justify-between border-b border-hairline pb-1.5">
                    <span className="text-[13px] font-semibold text-ink">
                      選擇顯示欄位
                    </span>
                    <button
                      type="button"
                      onClick={() => setHiddenColumns(new Set())}
                      className="text-[13px] text-accent hover:underline"
                    >
                      全選
                    </button>
                  </div>
                  <div className="space-y-1">
                    {MATRIX_COLUMNS.filter((col) => !col.alwaysVisible).map(
                      (col) => {
                        const visible = !hiddenColumns.has(col.id);
                        return (
                          <label
                            key={col.id}
                            className="flex cursor-pointer items-center gap-2 rounded px-1.5 py-1 text-[13px] text-ink hover:bg-subtle/60"
                          >
                            <input
                              type="checkbox"
                              checked={visible}
                              onChange={() => toggleColumn(col.id)}
                              className="h-3.5 w-3.5 accent-accent"
                            />
                            <span>{col.label}</span>
                          </label>
                        );
                      },
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Multi-Track Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 inline-flex items-center gap-1 text-[13px] font-medium text-ink-muted">
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            主線：
          </span>
          {corpus.tracks.map((track) => {
            const active = selectedTracks.includes(track.id);
            const color = getTrackColor(track, isDark);
            return (
              <button
                key={track.id}
                type="button"
                aria-pressed={active}
                onClick={() => toggleTrack(track.id)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
                  active
                    ? ''
                    : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
                }`}
                style={
                  active
                    ? {
                        borderColor: color,
                        backgroundColor: `${color}1C`,
                        color,
                      }
                    : undefined
                }
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: color }}
                  aria-hidden="true"
                />
                {track.titleZh}
              </button>
            );
          })}
        </div>

        {/* Boolean Attribute Quick Filters */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[13px] font-medium text-ink-muted">
            屬性篩選：
          </span>
          <button
            type="button"
            aria-pressed={filterPhysicsInformed}
            onClick={() => setFilterPhysicsInformed((prev) => !prev)}
            className={`rounded-lg border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
              filterPhysicsInformed
                ? 'border-accent bg-accent/12 text-accent'
                : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
            }`}
          >
            物理約束 (Physics-Informed)
          </button>
          <button
            type="button"
            aria-pressed={filterMultiInput}
            onClick={() => setFilterMultiInput((prev) => !prev)}
            className={`rounded-lg border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
              filterMultiInput
                ? 'border-accent bg-accent/12 text-accent'
                : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
            }`}
          >
            多輸入支援
          </button>
          <button
            type="button"
            aria-pressed={filterUqSupport}
            onClick={() => setFilterUqSupport((prev) => !prev)}
            className={`rounded-lg border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
              filterUqSupport
                ? 'border-accent bg-accent/12 text-accent'
                : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
            }`}
          >
            不確定度量化 (UQ)
          </button>
          <button
            type="button"
            aria-pressed={filterNativeGeometry}
            onClick={() => setFilterNativeGeometry((prev) => !prev)}
            className={`rounded-lg border px-2.5 py-0.5 text-[13px] font-medium transition-colors ${
              filterNativeGeometry
                ? 'border-accent bg-accent/12 text-accent'
                : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
            }`}
          >
            複雜幾何（Native）
          </button>
        </div>
      </section>

      {/* Full-Bleed Academic Booktabs Matrix with Sticky First Column & Mobile Right-Edge Fade */}
      <section className="relative">
        <div className="overflow-x-auto">
          <table className="booktabs-table text-[13px] sm:text-sm">
            <thead>
              <tr className="bg-subtle/40 text-[13px] font-semibold text-ink-secondary">
                {/* Sticky Left First Column: Method & Year */}
                <th
                  aria-sort={methodAriaSort}
                  className="sticky left-0 z-20 min-w-[11rem] border-r border-hairline bg-surface whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort(methodColumn.id)}
                    className={`inline-flex items-center gap-1 font-semibold transition-colors hover:text-ink ${
                      isMethodSorted ? 'text-accent' : 'text-ink-secondary'
                    }`}
                  >
                    <span>{methodColumn.label}</span>
                    {isMethodSorted ? (
                      sort.dir === 'asc' ? (
                        <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
                      )
                    ) : (
                      <ArrowUpDown
                        className="h-3 w-3 opacity-50"
                        aria-hidden="true"
                      />
                    )}
                  </button>
                </th>

                <th className="w-16 text-center whitespace-nowrap">對比</th>

                {scrollableColumns.map((col) => {
                  const isSorted = sort.key === col.id;
                  const ariaSort = isSorted
                    ? sort.dir === 'asc'
                      ? 'ascending'
                      : 'descending'
                    : 'none';
                  return (
                    <th
                      key={col.id}
                      aria-sort={ariaSort}
                      className="whitespace-nowrap"
                    >
                      <button
                        type="button"
                        onClick={() => handleSort(col.id)}
                        className={`inline-flex items-center gap-1 font-semibold transition-colors hover:text-ink ${
                          isSorted ? 'text-accent' : 'text-ink-secondary'
                        }`}
                      >
                        <span>{col.label}</span>
                        {isSorted ? (
                          sort.dir === 'asc' ? (
                            <ArrowUp
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                          ) : (
                            <ArrowDown
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                          )
                        ) : (
                          <ArrowUpDown
                            className="h-3 w-3 opacity-50"
                            aria-hidden="true"
                          />
                        )}
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {filteredAndSortedPapers.length === 0 ? (
                <tr>
                  <td
                    colSpan={visibleColumns.length + 1}
                    className="py-12 text-center text-sm text-ink-secondary"
                  >
                    沒有符合當前篩選條件的文獻。請嘗試放寬關鍵詞或點擊「重設篩選」。
                  </td>
                </tr>
              ) : (
                filteredAndSortedPapers.map((paper) => {
                  const track = trackById.get(paper.track);
                  const trackColor = getTrackColor(track, isDark);
                  const attrs = paper.matrixAttributes;
                  const isPinned = pinnedIds.includes(paper.id);
                  const pinDisabled =
                    !isPinned && pinnedIds.length >= MAX_PINNED_PAPERS;

                  return (
                    <tr
                      key={paper.id}
                      className={`transition-colors hover:bg-subtle/45 ${
                        isPinned ? 'bg-accent/6' : ''
                      }`}
                    >
                      {/* 1. Sticky Left First Column: Method & Year */}
                      <td
                        className="sticky left-0 z-10 min-w-[11rem] border-r border-hairline bg-surface"
                        data-paper-year={paper.year}
                      >
                        <Link
                          to={`/paper/${paper.id}`}
                          className="font-editorial text-sm font-semibold text-ink no-underline hover:text-accent hover:underline"
                        >
                          {paper.shortName}
                        </Link>
                        {' '}
                        <div className="mt-0.5 text-[13px] text-ink-muted tabular-nums">
                          <span>{paper.year}</span>
                          {' · '}
                          <span className="truncate">{paper.venue}</span>
                        </div>
                      </td>

                      {/* Pin Action Cell */}
                      <td className="text-center">
                        <button
                          type="button"
                          onClick={() => togglePin(paper.id)}
                          disabled={pinDisabled}
                          aria-pressed={isPinned}
                          aria-label={
                            isPinned
                              ? `取消釘選對比 ${paper.shortName}`
                              : `釘選對比 ${paper.shortName}`
                          }
                          title={
                            pinDisabled
                              ? `最多可釘選 ${MAX_PINNED_PAPERS} 篇文獻`
                              : isPinned
                                ? '取消釘選'
                                : '釘選對比'
                          }
                          className={`inline-flex h-7 w-7 items-center justify-center rounded-md border transition-colors ${
                            isPinned
                              ? 'border-accent bg-accent text-white dark:text-slate-950'
                              : pinDisabled
                                ? 'cursor-not-allowed border-hairline bg-subtle/40 text-ink-muted opacity-45'
                                : 'border-hairline bg-surface text-ink-secondary hover:border-accent hover:text-accent'
                          }`}
                        >
                          <Pin className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </td>

                      {/* 2. Track */}
                      {!hiddenColumns.has('track') && (
                        <td className="min-w-[8.5rem]">
                          <span
                            className="inline-flex items-center gap-1.5 text-[13px] font-medium"
                            style={{ color: trackColor }}
                          >
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: trackColor }}
                              aria-hidden="true"
                            />
                            {track?.titleZh ?? paper.track}
                          </span>
                        </td>
                      )}

                      {/* 3. Input Representation */}
                      {!hiddenColumns.has('inputRepresentation') && (
                        <td className="min-w-[11rem] max-w-[15rem] break-words text-[13px] leading-relaxed text-ink">
                          {attrs.inputRepresentation}
                        </td>
                      )}

                      {/* 4. Discretization Invariance */}
                      {!hiddenColumns.has('discretizationInvariant') && (
                        <td className="whitespace-nowrap text-[13px] text-ink tabular-nums">
                          {attrs.discretizationInvariant}
                        </td>
                      )}

                      {/* 5. Complex Geometry */}
                      {!hiddenColumns.has('complexGeometry') && (
                        <td className="whitespace-nowrap text-[13px] text-ink tabular-nums">
                          {attrs.complexGeometry}
                        </td>
                      )}

                      {/* 6. Physics Informed */}
                      {!hiddenColumns.has('physicsInformed') && (
                        <td>
                          <BoolBadge value={attrs.physicsInformed} />
                        </td>
                      )}

                      {/* 7. Multi-Input */}
                      {!hiddenColumns.has('multiInput') && (
                        <td>
                          <BoolBadge value={attrs.multiInput} />
                        </td>
                      )}

                      {/* 8. UQ */}
                      {!hiddenColumns.has('uqSupport') && (
                        <td>
                          <BoolBadge value={attrs.uqSupport} />
                        </td>
                      )}

                      {/* 9. Data Requirement */}
                      {!hiddenColumns.has('dataRequirement') && (
                        <td className="min-w-[7.5rem] text-[13px] text-ink-secondary tabular-nums">
                          {attrs.dataRequirement}
                        </td>
                      )}

                      {/* 10. Complexity / Primary PDEs */}
                      {!hiddenColumns.has('complexityPdes') && (
                        <td className="min-w-[13rem] max-w-[18rem] break-words text-[13px]">
                          <p className="font-medium text-ink tabular-nums">
                            {attrs.complexity}
                          </p>
                          {attrs.primaryPdes.length > 0 && (
                            <p className="mt-1 text-[13px] text-ink-muted">
                              {attrs.primaryPdes.slice(0, 4).join(' · ')}
                              {attrs.primaryPdes.length > 4
                                ? ` · +${attrs.primaryPdes.length - 4}`
                                : ''}
                            </p>
                          )}
                        </td>
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Subtle right-edge horizontal scroll fade hint on mobile */}
        <div
          aria-hidden="true"
          data-testid="matrix-scroll-fade"
          className="pointer-events-none absolute top-0 right-0 bottom-0 w-8 bg-gradient-to-l from-canvas to-transparent md:hidden"
        />
      </section>

      {/* Sticky Pin-to-Compare Bar */}
      {pinnedPapers.length > 0 && (
        <aside
          data-testid="pin-compare-bar"
          aria-label="釘選並排對比列"
          className="editorial-card sticky bottom-4 z-30 rounded-xl border-accent/40 p-4 backdrop-blur-md"
          style={{
            backgroundColor: 'var(--bg-header)',
            boxShadow: 'var(--shadow-modal)',
          }}
        >
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-accent tabular-nums">
                <Pin className="h-3.5 w-3.5" aria-hidden="true" />
                已釘選 {pinnedPapers.length} / {MAX_PINNED_PAPERS} 篇
              </span>

              <div className="flex flex-wrap items-center gap-1.5">
                {pinnedPapers.map((paper) => (
                  <span
                    key={paper.id}
                    className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1 text-[13px] font-medium text-ink tabular-nums"
                  >
                    <span>
                      {paper.shortName} ({paper.year})
                    </span>
                    <button
                      type="button"
                      onClick={() => togglePin(paper.id)}
                      aria-label={`移除 ${paper.shortName}`}
                      className="rounded-full p-0.5 text-ink-muted transition-colors hover:bg-subtle hover:text-ink"
                    >
                      <X className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </span>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {pinnedPapers.length === 2 && (
                <Link
                  to={`/studio?tab=diff&paper=${pinnedPapers[0].id}&compare=${pinnedPapers[1].id}`}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-1.5 text-[13px] font-medium text-white no-underline transition-colors hover:bg-accent-hover dark:text-slate-950"
                >
                  <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                  在 Diff Studio 並排對比
                </Link>
              )}

              <button
                type="button"
                onClick={handleExportPinnedBibtex}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
              >
                <Download
                  className="h-3.5 w-3.5 text-ink-secondary"
                  aria-hidden="true"
                />
                匯出釘選 .bib
              </button>

              <button
                type="button"
                disabled={pinnedPapers.length < 2}
                onClick={() => setCompareModalOpen(true)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Columns3
                  className="h-3.5 w-3.5 text-ink-secondary"
                  aria-hidden="true"
                />
                展開並排對照
              </button>

              <button
                type="button"
                onClick={() => {
                  setPinnedIds([]);
                  setCompareModalOpen(false);
                }}
                className="cursor-pointer rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-[13px] text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
              >
                清空釘選
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* Side-by-Side Comparison Modal for Pinned Papers */}
      {compareModalOpen && pinnedPapers.length >= 2 && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-xs"
          onClick={() => setCompareModalOpen(false)}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-label="釘選文獻並排對照"
            onClick={(e) => e.stopPropagation()}
            className="editorial-card max-h-[88vh] w-full max-w-6xl overflow-hidden rounded-2xl"
            style={{ boxShadow: 'var(--shadow-modal)' }}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-6 py-4">
              <div className="flex items-baseline gap-2.5">
                <h2 className="font-editorial text-xl font-semibold text-ink">
                  釘選文獻並排對照
                </h2>
                <span className="text-[13px] text-ink-muted tabular-nums">
                  {pinnedPapers.length} 篇
                </span>
              </div>

              <div className="flex items-center gap-2">
                {pinnedPapers.length === 2 && (
                  <Link
                    to={`/studio?tab=diff&paper=${pinnedPapers[0].id}&compare=${pinnedPapers[1].id}`}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-[13px] font-medium text-white no-underline transition-colors hover:bg-accent-hover dark:text-slate-950"
                  >
                    <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                    在 Diff Studio 並排對比
                  </Link>
                )}
                <button
                  type="button"
                  onClick={() => setCompareModalOpen(false)}
                  aria-label="關閉並排對照"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-hairline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="max-h-[calc(88vh-5rem)] overflow-auto p-6">
              <table className="booktabs-table text-[13px]">
                <thead>
                  <tr>
                    <th className="w-36 font-semibold text-ink-muted">
                      比較維度
                    </th>
                    {pinnedPapers.map((paper) => {
                      const track = trackById.get(paper.track);
                      const color = getTrackColor(track, isDark);
                      return (
                        <th key={paper.id} className="min-w-[14rem]">
                          <Link
                            to={`/paper/${paper.id}`}
                            className="font-editorial text-base font-semibold text-ink tabular-nums no-underline hover:text-accent hover:underline"
                          >
                            {paper.shortName} ({paper.year})
                          </Link>
                          <div className="mt-1 flex items-center gap-1.5 text-[13px] font-normal text-ink-secondary">
                            <span
                              className="h-2 w-2 rounded-full"
                              style={{ backgroundColor: color }}
                              aria-hidden="true"
                            />
                            <span>{track?.titleZh ?? paper.track}</span>
                          </div>
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="font-medium text-ink-secondary">發表出處</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="text-ink tabular-nums">
                        {p.venue} ({p.year})
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">核心公式</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="max-w-[18rem]">
                        <KaTeXBlock math={p.mathFormulation.equation} />
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">輸入表示</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="break-words text-ink">
                        {p.matrixAttributes.inputRepresentation}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">
                      解析度無關性
                    </td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="text-ink tabular-nums">
                        {p.matrixAttributes.discretizationInvariant}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">複雜幾何</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="text-ink tabular-nums">
                        {p.matrixAttributes.complexGeometry}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">
                      物理約束 / 多輸入 / UQ
                    </td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="text-ink tabular-nums">
                        {[
                          p.matrixAttributes.physicsInformed
                            ? 'PI: Yes'
                            : 'PI: No',
                          p.matrixAttributes.multiInput
                            ? 'Multi: Yes'
                            : 'Multi: No',
                          p.matrixAttributes.uqSupport ? 'UQ: Yes' : 'UQ: No',
                        ].join(' · ')}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">資料需求</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="text-ink tabular-nums">
                        {p.matrixAttributes.dataRequirement}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">複雜度</td>
                    {pinnedPapers.map((p) => (
                      <td
                        key={p.id}
                        className="break-words text-ink tabular-nums"
                      >
                        {p.matrixAttributes.complexity}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">主要 PDEs</td>
                    {pinnedPapers.map((p) => (
                      <td key={p.id} className="break-words text-ink">
                        {p.matrixAttributes.primaryPdes.join(', ')}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="font-medium text-ink-secondary">核心摘要</td>
                    {pinnedPapers.map((p) => (
                      <td
                        key={p.id}
                        className="max-w-[18rem] break-words leading-relaxed text-ink-secondary"
                      >
                        <MathText text={p.summary} />
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default MatrixPage;
