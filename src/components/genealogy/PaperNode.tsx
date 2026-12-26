import { memo } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import { Code2, FlaskConical, Sparkles } from 'lucide-react';
import { useTheme } from '../../context/ThemeContext';
import {
  NODE_HEIGHT,
  NODE_WIDTH,
  type PaperFlowNode,
} from './layoutDagre';

function getFirstAuthorSurname(authors: string[]): string {
  const first = authors[0] ?? '';
  const parts = first.trim().split(/\s+/);
  return parts[parts.length - 1] ?? first;
}

export const PaperNode = memo(function PaperNode({
  data,
}: NodeProps<PaperFlowNode>) {
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const {
    paper,
    trackColor,
    trackDarkColor,
    incomingCount,
    outgoingCount,
    isSelected,
    isHovered,
    isInChain,
    isDimmed,
    chainRole,
  } = data;

  const accentColor = isDark ? trackDarkColor : trackColor;
  const authorSummary =
    paper.authors.length > 1
      ? `${getFirstAuthorSurname(paper.authors)} et al.`
      : getFirstAuthorSurname(paper.authors);

  const isHighlighted = isSelected || isHovered || isInChain;

  return (
    <div
      data-paper-id={paper.id}
      aria-label={`${paper.shortName} (${paper.year})`}
      style={{
        width: NODE_WIDTH,
        minHeight: NODE_HEIGHT,
        borderColor: isHighlighted ? accentColor : 'var(--border-hairline)',
        boxShadow: isSelected
          ? `0 0 0 2px ${accentColor}, var(--shadow-card)`
          : isHighlighted
            ? `0 0 0 1px ${accentColor}, var(--shadow-card)`
            : 'var(--shadow-card)',
      }}
      className={`group relative flex cursor-pointer overflow-hidden rounded-lg border bg-surface text-left transition-[transform,opacity,border-color,box-shadow] duration-150 ${
        isDimmed ? 'opacity-25' : 'opacity-100 hover:-translate-y-0.5'
      }`}
    >
      {/* Left academic track color stripe */}
      <div
        className="w-1.5 shrink-0"
        style={{ backgroundColor: accentColor }}
        aria-hidden="true"
      />

      {/* Card body */}
      <div className="flex min-w-0 flex-1 flex-col justify-between px-3 py-2">
        {/* Top metadata row */}
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-semibold text-ink-secondary tabular-nums">
              {paper.year}
            </span>
            {chainRole === 'ancestor' && (
              <span className="rounded bg-subtle px-1 py-0.5 text-[11px] font-medium text-ink-secondary">
                上游
              </span>
            )}
            {chainRole === 'descendant' && (
              <span className="rounded bg-subtle px-1 py-0.5 text-[11px] font-medium text-ink-secondary">
                下游
              </span>
            )}
            {chainRole === 'focus' && (
              <span
                className="rounded px-1 py-0.5 text-[11px] font-semibold text-white dark:text-slate-950"
                style={{ backgroundColor: accentColor }}
              >
                聚焦
              </span>
            )}
          </div>

          <div className="flex items-center gap-1 text-ink-muted">
            {paper.architectureDiff.family === 'interface_solver' && (
              <span
                data-testid="precursor-badge"
                title="單實例介面求解器前驅（非參數化算子）"
                className="inline-flex items-center rounded border border-rose-600/35 bg-rose-500/10 px-1 py-0.5 text-[10.5px] font-semibold text-rose-700 dark:border-rose-400/35 dark:bg-rose-400/15 dark:text-rose-300"
              >
                前驅
              </span>
            )}
            {paper.matrixAttributes.physicsInformed && (
              <span
                title="Physics-Informed"
                className="inline-flex items-center rounded bg-subtle px-1 py-0.5 text-[11px] font-medium text-ink-secondary"
              >
                PI
              </span>
            )}
            {paper.pdeDemoIds.length > 0 && (
              <FlaskConical
                className="h-3 w-3 text-accent"
                aria-label="含 PDE 實證"
              />
            )}
            {paper.links.code && (
              <Code2
                className="h-3 w-3 text-ink-muted"
                aria-label="有官方 Repo"
              />
            )}
            {paper.matrixAttributes.complexGeometry === 'Native' && (
              <Sparkles
                className="h-3 w-3 text-ink-muted"
                aria-label="原生支援複雜幾何"
              />
            )}
          </div>
        </div>

        {/* Paper shortName */}
        <h3 className="font-editorial mt-1 line-clamp-2 text-[13px] leading-snug font-semibold text-ink">
          {paper.shortName}
        </h3>

        {/* Bottom row: first author + degree */}
        <div className="mt-1.5 flex items-center justify-between gap-2 text-xs text-ink-muted">
          <span className="truncate">{authorSummary}</span>
          <span className="shrink-0 tabular-nums">
            ↑{incomingCount} · ↓{outgoingCount}
          </span>
        </div>
      </div>

      {/* Subtle React Flow handles */}
      <Handle
        type="target"
        position={Position.Left}
        className="!h-2 !w-2 !border !border-surface !bg-border-strong"
      />
      <Handle
        type="source"
        position={Position.Right}
        className="!h-2 !w-2 !border !border-surface !bg-border-strong"
      />
    </div>
  );
});
