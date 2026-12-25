import { useMemo } from 'react';
import { Code2, FlaskConical, GitBranch, RotateCcw } from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import { MathText } from '../math/KaTeXMath';
import { getTrackAccentColor } from './layoutDagre';
import type { Paper } from '../../types/corpus';

export interface TimelineEra {
  id: string;
  title: string;
  subtitle: string;
  rangeLabel: string;
  matches: (year: number) => boolean;
}

export const TIMELINE_ERAS: TimelineEra[] = [
  {
    id: 'era-1995',
    title: '1995 理論奠基',
    subtitle: '泛函通用逼近定理奠定算子學習與 Branch–Trunk 結構的理論基石',
    rangeLabel: '1995',
    matches: (year) => year <= 2018,
  },
  {
    id: 'era-2019-2021',
    title: '2019–2021 算子網路誕生',
    subtitle: 'DeepONet、FNO 與 PI-DeepONet 確立現代神經算子的深度學習範式',
    rangeLabel: '2019–2021',
    matches: (year) => year >= 2019 && year <= 2021,
  },
  {
    id: 'era-2022-2023',
    title: '2022–2023 基底／物理／幾何擴展',
    subtitle:
      '誤差上界與 n-width 分析、POD／正交基底、弱形式、UQ 與非結構幾何全面展開',
    rangeLabel: '2022–2023',
    matches: (year) => year >= 2022 && year <= 2023,
  },
  {
    id: 'era-2024-2026',
    title: '2024–2026 基礎算子模型與跨 PDE 統一',
    subtitle: '跨 PDE 預訓練、物理注意力與大規模基礎算子模型邁向通用求解器',
    rangeLabel: '2024–2026',
    matches: (year) => year >= 2024,
  },
];

export interface TimelineViewProps {
  papers: Paper[];
  selectedPaperId: string | null;
  onSelectPaper: (paperId: string) => void;
  onResetFilters?: () => void;
}

export function TimelineView({
  papers,
  selectedPaperId,
  onSelectPaper,
  onResetFilters,
}: TimelineViewProps) {
  const { trackById, incomingEdges, outgoingEdges } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const groupedEras = useMemo(() => {
    const sorted = [...papers].sort((a, b) => {
      if (a.year !== b.year) return a.year - b.year;
      return a.shortName.localeCompare(b.shortName, 'en');
    });

    return TIMELINE_ERAS.map((era) => ({
      era,
      items: sorted.filter((paper) => era.matches(paper.year)),
    }));
  }, [papers]);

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
    <div className="space-y-8" data-testid="timeline-view">
      {groupedEras.map(({ era, items }) => {
        if (items.length === 0) {
          return null;
        }
        return (
          <section
            key={era.id}
            aria-labelledby={`heading-${era.id}`}
            className="relative pl-6 sm:pl-8"
          >
            {/* Vertical editorial timeline spine */}
            <div
              className="absolute top-2 bottom-0 left-2 w-px bg-border-strong sm:left-3"
              aria-hidden="true"
            />
            <div
              className="absolute top-2 left-[3px] h-2.5 w-2.5 rounded-full border-2 border-accent bg-canvas sm:left-[7px]"
              aria-hidden="true"
            />

            {/* Era Header */}
            <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-hairline pb-2.5">
              <div>
                <h2
                  id={`heading-${era.id}`}
                  className="font-editorial text-xl font-semibold text-ink sm:text-2xl"
                >
                  {era.title}
                </h2>
                <p className="mt-0.5 text-xs text-ink-secondary sm:text-sm">
                  {era.subtitle}
                </p>
              </div>
              <span className="rounded-full border border-hairline bg-subtle px-2.5 py-0.5 font-mono text-xs text-ink-secondary">
                {items.length} 篇
              </span>
            </div>

            {/* Paper Cards in Era */}
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
              {items.map((paper) => {
                const track = trackById.get(paper.track);
                const accentColor = getTrackAccentColor(track, isDark);
                const isSelected = selectedPaperId === paper.id;
                const inCount = incomingEdges.get(paper.id)?.length ?? 0;
                const outCount = outgoingEdges.get(paper.id)?.length ?? 0;

                return (
                  <button
                    key={paper.id}
                    type="button"
                    data-testid="timeline-paper-card"
                    aria-label={`預覽 ${paper.shortName} (${paper.year})`}
                    onClick={() => onSelectPaper(paper.id)}
                    style={{
                      borderColor: isSelected
                        ? accentColor
                        : 'var(--border-hairline)',
                      boxShadow: isSelected
                        ? `0 0 0 1.5px ${accentColor}, var(--shadow-card)`
                        : undefined,
                    }}
                    className="editorial-card group relative flex w-full cursor-pointer overflow-hidden rounded-xl text-left transition-[transform,border-color,box-shadow] duration-150 hover:-translate-y-0.5 hover:border-border-strong"
                  >
                    <div
                      className="w-1.5 shrink-0"
                      style={{ backgroundColor: accentColor }}
                      aria-hidden="true"
                    />
                    <div className="flex min-w-0 flex-1 flex-col p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-ink-secondary">
                            {paper.year}
                          </span>
                          <span
                            className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium"
                            style={{
                              backgroundColor: `${accentColor}18`,
                              color: accentColor,
                            }}
                          >
                            {track?.titleZh ?? paper.track}
                          </span>
                        </div>
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-ink-muted">
                          <GitBranch className="h-3 w-3" aria-hidden="true" />
                          ↑{inCount} · ↓{outCount}
                        </span>
                      </div>

                      <h3 className="font-editorial mt-2 text-base font-semibold text-ink group-hover:text-accent">
                        {paper.shortName}
                      </h3>
                      <p className="mt-0.5 line-clamp-1 text-xs text-ink-muted">
                        {paper.authors.slice(0, 3).join(', ')}
                        {paper.authors.length > 3 ? ' et al.' : ''} ·{' '}
                        {paper.venue}
                      </p>

                      <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-ink-secondary">
                        <MathText text={paper.summary} />
                      </p>

                      <div className="mt-3 flex flex-wrap items-center gap-1.5">
                        {paper.matrixAttributes.physicsInformed && (
                          <span className="rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                            Physics-Informed
                          </span>
                        )}
                        {paper.matrixAttributes.complexGeometry ===
                          'Native' && (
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
                            <Code2
                              className="h-2.5 w-2.5"
                              aria-hidden="true"
                            />
                            Repo
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        );
      })}
    </div>
  );
}
