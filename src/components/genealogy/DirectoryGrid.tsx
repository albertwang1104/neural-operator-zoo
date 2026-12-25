import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Code2,
  FlaskConical,
  GitBranch,
  RotateCcw,
} from 'lucide-react';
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
      <div className="editorial-card flex flex-col items-center justify-center rounded-xl px-6 py-16 text-center">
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
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-border-strong bg-surface px-3.5 py-2 text-xs font-medium text-ink transition-colors hover:bg-subtle"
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
      <div className="flex items-center justify-between gap-3">
        <p className="font-mono text-xs text-ink-muted">
          共 {sortedPapers.length} 篇文獻 · 點擊卡片預覽摘要與系譜
        </p>
        <label className="inline-flex items-center gap-2 text-xs text-ink-secondary">
          <span>排序</span>
          <select
            aria-label="目錄排序方式"
            value={sortKey}
            onChange={(e) => setSortKey(e.target.value as DirectorySortKey)}
            className="rounded-md border border-hairline bg-surface px-2.5 py-1 text-xs text-ink focus:border-accent focus:outline-none"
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

          return (
            <article
              key={paper.id}
              data-testid="directory-paper-card"
              onClick={() => onSelectPaper(paper.id)}
              style={{
                borderColor: isSelected
                  ? accentColor
                  : 'var(--border-hairline)',
                boxShadow: isSelected
                  ? `0 0 0 1.5px ${accentColor}, var(--shadow-card)`
                  : undefined,
              }}
              className="editorial-card group flex cursor-pointer flex-col overflow-hidden rounded-xl transition-[transform,border-color,box-shadow] duration-150 hover:-translate-y-0.5 hover:border-border-strong"
            >
              {/* Top track bar */}
              <div
                className="h-1 w-full"
                style={{ backgroundColor: accentColor }}
                aria-hidden="true"
              />

              <div className="flex flex-1 flex-col p-4">
                {/* Track badge + year */}
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="inline-flex items-center rounded-full px-2 py-0.5 text-[11px] font-medium"
                    style={{
                      backgroundColor: `${accentColor}18`,
                      color: accentColor,
                    }}
                  >
                    {track?.titleZh ?? paper.track}
                  </span>
                  <span className="font-mono text-xs font-semibold text-ink-secondary">
                    {paper.year}
                  </span>
                </div>

                {/* Title */}
                <h3 className="font-editorial mt-2.5 text-lg leading-snug font-semibold text-ink group-hover:text-accent">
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
                <p className="mt-0.5 line-clamp-2 text-xs text-ink-muted">
                  {paper.title}
                </p>

                {/* Authors & venue */}
                <p className="mt-2 truncate text-[11px] text-ink-secondary">
                  {paper.authors.slice(0, 2).join(', ')}
                  {paper.authors.length > 2 ? ' et al.' : ''} · {paper.venue}
                </p>

                {/* Summary with MathText */}
                <p className="mt-2.5 line-clamp-3 flex-1 text-xs leading-relaxed text-ink-secondary">
                  <MathText text={paper.summary} />
                </p>

                {/* Capability pills */}
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {paper.matrixAttributes.physicsInformed && (
                    <span className="rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                      Physics-Informed
                    </span>
                  )}
                  {paper.matrixAttributes.complexGeometry === 'Native' && (
                    <span className="rounded border border-hairline bg-subtle px-1.5 py-0.5 text-[10px] text-ink-secondary">
                      複雜幾何
                    </span>
                  )}
                  {paper.pdeDemoIds.length > 0 && (
                    <span className="inline-flex items-center gap-1 rounded border border-hairline bg-subtle px-1.5 py-0.5 text-[10px] text-accent">
                      <FlaskConical
                        className="h-2.5 w-2.5"
                        aria-hidden="true"
                      />
                      PDE 實證
                    </span>
                  )}
                  {paper.links.code && (
                    <span className="inline-flex items-center gap-1 rounded border border-hairline bg-subtle px-1.5 py-0.5 text-[10px] text-ink-secondary">
                      <Code2 className="h-2.5 w-2.5" aria-hidden="true" />
                      Repo
                    </span>
                  )}
                </div>

                {/* Footer */}
                <div className="mt-3.5 flex items-center justify-between border-t border-hairline pt-2.5 text-[11px]">
                  <span className="inline-flex items-center gap-1 font-mono text-ink-muted">
                    <GitBranch className="h-3 w-3" aria-hidden="true" />
                    ↑{inCount} · ↓{outCount}
                  </span>
                  <Link
                    to={`/paper/${paper.id}`}
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1 font-medium text-accent hover:text-accent-hover"
                  >
                    深度解析
                    <ArrowRight className="h-3 w-3" aria-hidden="true" />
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
