import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, GitBranch, RotateCcw } from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import { MathText } from '../math/KaTeXMath';
import { getTrackAccentColor } from './layoutDagre';
import type { Paper } from '../../types/corpus';

type DirectorySortKey = 'year-asc' | 'year-desc' | 'name-asc' | 'impact-desc';

export interface DirectoryGridProps {
  papers: Paper[];
  selectedPaperId: string | null;
  onSelectPaper: (paperId: string) => void;
  onResetFilters?: () => void;
}

export function DirectoryGrid({
  papers,
  selectedPaperId,
  onSelectPaper,
  onResetFilters,
}: DirectoryGridProps) {
  const { trackById, incomingEdges, outgoingEdges } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [sortKey, setSortKey] = useState<DirectorySortKey>('year-asc');

  const sortedPapers = useMemo(() => {
    return [...papers].sort((a, b) => {
      switch (sortKey) {
        case 'year-desc':
          return (
            b.year - a.year || a.shortName.localeCompare(b.shortName, 'en')
          );
        case 'name-asc':
          return a.shortName.localeCompare(b.shortName, 'en');
        case 'impact-desc': {
          const degA =
            (incomingEdges.get(a.id)?.length ?? 0) +
            (outgoingEdges.get(a.id)?.length ?? 0);
          const degB =
            (incomingEdges.get(b.id)?.length ?? 0) +
            (outgoingEdges.get(b.id)?.length ?? 0);
          return degB - degA || a.year - b.year;
        }
        case 'year-asc':
        default:
          return (
            a.year - b.year || a.shortName.localeCompare(b.shortName, 'en')
          );
      }
    });
  }, [papers, sortKey, incomingEdges, outgoingEdges]);

  if (papers.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-hairline bg-subtle/40 px-6 py-16 text-center">
        <p className="font-editorial text-lg font-medium text-ink">
          沒有符合目前篩選條件的文獻
        </p>
        <p className="mt-1.5 text-sm text-ink-secondary">
          請嘗試放寬年份範圍或移除部分主線與屬性篩選條件。
        </p>
        {onResetFilters && (
          <button
            type="button"
            onClick={onResetFilters}
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-border-strong bg-surface px-3.5 py-2 text-[13px] font-medium text-ink transition-colors hover:bg-subtle"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            重設篩選
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4" data-testid="directory-grid">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[13px] text-ink-muted tabular-nums">
          共 {sortedPapers.length} 篇文獻 · 點擊卡片預覽摘要與系譜
        </p>
        <label className="inline-flex items-center gap-2 text-[13px] text-ink-secondary">
          <span>排序</span>
          <select
            aria-label="目錄排序方式"
            value={sortKey}
            onChange={(e) => setSortKey(e.target.value as DirectorySortKey)}
            className="rounded-md border border-hairline bg-surface px-2.5 py-1 text-[13px] text-ink focus:border-accent focus:outline-none"
          >
            <option value="year-asc">年份（由舊到新）</option>
            <option value="year-desc">年份（由新到舊）</option>
            <option value="impact-desc">系譜關聯度</option>
            <option value="name-asc">名稱（A–Z）</option>
          </select>
        </label>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {sortedPapers.map((paper) => {
          const track = trackById.get(paper.track);
          const accentColor = getTrackAccentColor(track, isDark);
          const isSelected = selectedPaperId === paper.id;
          const inCount = incomingEdges.get(paper.id)?.length ?? 0;
          const outCount = outgoingEdges.get(paper.id)?.length ?? 0;

          const metaSegments: string[] = [
            String(paper.year),
            paper.venue,
          ];
          if (paper.matrixAttributes.physicsInformed) {
            metaSegments.push('Physics-Informed');
          }
          if (paper.matrixAttributes.complexGeometry === 'Native') {
            metaSegments.push('複雜幾何');
          }
          if (paper.pdeDemoIds.length > 0) {
            metaSegments.push('含 PDE 實證');
          }
          if (paper.links.code) {
            metaSegments.push('Repo');
          }

          return (
            <article
              key={paper.id}
              data-testid="directory-paper-card"
              data-paper-id={paper.id}
              onClick={() => onSelectPaper(paper.id)}
              style={{
                borderColor: isSelected
                  ? accentColor
                  : 'var(--border-hairline)',
                boxShadow: isSelected
                  ? `0 0 0 1.5px ${accentColor}`
                  : undefined,
              }}
              className="group flex cursor-pointer flex-col overflow-hidden rounded-xl border bg-surface transition-[transform,border-color,box-shadow] duration-150 hover:-translate-y-0.5 hover:border-border-strong"
            >
              {/* Top track accent hairline */}
              <div
                className="h-1 w-full"
                style={{ backgroundColor: accentColor }}
                aria-hidden="true"
              />

              <div className="flex flex-1 flex-col p-4">
                {/* Track + Year typographic row */}
                <div className="flex items-center justify-between gap-2 text-[13px]">
                  <span
                    className="inline-flex items-center gap-1.5 font-medium"
                    style={{ color: accentColor }}
                  >
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: accentColor }}
                      aria-hidden="true"
                    />
                    {track?.titleZh ?? paper.track}
                  </span>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {paper.architectureDiff.family === 'interface_solver' && (
                      <span
                        data-testid="precursor-badge"
                        title="單實例介面求解器前驅（非參數化算子）"
                        className="inline-flex items-center rounded border border-rose-600/35 bg-rose-500/10 px-1 py-0.5 text-[10.5px] font-semibold text-rose-700 dark:border-rose-400/35 dark:bg-rose-400/15 dark:text-rose-300"
                      >
                        前驅
                      </span>
                    )}
                    <span className="font-semibold text-ink-secondary tabular-nums">
                      {paper.year}
                    </span>
                  </div>
                </div>

                {/* Title */}
                <h3 className="font-editorial mt-2 text-lg leading-snug font-semibold text-ink group-hover:text-accent">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectPaper(paper.id);
                    }}
                    className="cursor-pointer text-left focus:underline focus:outline-none"
                  >
                    {paper.shortName}
                  </button>
                </h3>
                <p className="mt-0.5 line-clamp-2 text-[13px] text-ink-muted">
                  {paper.title}
                </p>

                {/* Authors */}
                <p className="mt-1.5 truncate text-[13px] text-ink-secondary">
                  {paper.authors.slice(0, 2).join(', ')}
                  {paper.authors.length > 2 ? ' et al.' : ''}
                </p>

                {/* Summary with MathText */}
                <p className="mt-2 line-clamp-3 flex-1 text-sm leading-relaxed text-ink-secondary">
                  <MathText text={paper.summary} />
                </p>

                {/* Quiet typographic metadata row */}
                <p className="mt-3 text-[13px] leading-snug text-ink-muted tabular-nums">
                  {metaSegments.join(' · ')}
                </p>

                {/* Footer */}
                <div className="mt-3 flex items-center justify-between border-t border-hairline pt-2.5 text-[13px]">
                  <span className="inline-flex items-center gap-1 text-ink-muted tabular-nums">
                    <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
                    ↑{inCount} · ↓{outCount}
                  </span>
                  <Link
                    to={`/paper/${paper.id}`}
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1 font-medium text-accent hover:text-accent-hover"
                  >
                    深度解析
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </Link>
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
