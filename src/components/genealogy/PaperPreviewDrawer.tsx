import { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BookOpen,
  Code2,
  ExternalLink,
  GitBranch,
  Layers,
  X,
} from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import { KaTeXBlock, MathText } from '../math/KaTeXMath';
import {
  EDGE_RELATION_STYLES,
  getTrackAccentColor,
} from './layoutDagre';
import type {
  BlockChangeType,
  BlueprintFamily,
  DeepONetBlockId,
  Paper,
} from '../../types/corpus';

const BLOCK_LABELS: Record<DeepONetBlockId, string> = {
  input: '輸入感測點',
  branch: 'Branch 網路',
  trunk: 'Trunk 網路',
  fusion: '融合 / 內積',
  loss: '損失 / 物理約束',
  geometry: '幾何域表示',
};

const CHANGE_TYPE_STYLE: Record<
  BlockChangeType,
  { label: string; className: string }
> = {
  added: {
    label: '新增',
    className:
      'border-emerald-600/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300',
  },
  modified: {
    label: '改動',
    className:
      'border-amber-600/30 bg-amber-500/10 text-amber-700 dark:text-amber-300',
  },
  replaced: {
    label: '替換',
    className:
      'border-rose-600/30 bg-rose-500/10 text-rose-700 dark:text-rose-300',
  },
};

const FAMILY_LABELS: Record<BlueprintFamily, string> = {
  deeponet: 'DeepONet 家族',
  fno: 'FNO 頻域算子',
  gno: 'GNO 圖積分算子',
  cno: 'CNO 卷積算子',
  transformer: 'Transformer 算子',
  foundation: '基礎算子模型',
  interface_solver: '單實例介面求解器（前驅）',
};

export interface PaperPreviewDrawerProps {
  paper: Paper | null;
  onClose: () => void;
  onSelectPaper: (paperId: string) => void;
}

export function PaperPreviewDrawer({
  paper,
  onClose,
  onSelectPaper,
}: PaperPreviewDrawerProps) {
  const { paperById, trackById, incomingEdges, outgoingEdges } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0;
    }
  }, [paper?.id]);

  useEffect(() => {
    if (!paper) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [paper, onClose]);

  if (!paper) {
    return null;
  }

  const track = trackById.get(paper.track);
  const accentColor = getTrackAccentColor(track, isDark);
  const incoming = incomingEdges.get(paper.id) ?? [];
  const outgoing = outgoingEdges.get(paper.id) ?? [];
  const { architectureDiff } = paper;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      {/* Backdrop */}
      <div
        data-testid="drawer-backdrop"
        onClick={onClose}
        className="fixed inset-0 bg-black/35 backdrop-blur-[1px] transition-opacity dark:bg-black/60"
        aria-hidden="true"
      />

      {/* Slide-over panel */}
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="preview-drawer-title"
        className="relative z-10 flex h-full w-full max-w-xl flex-col border-l border-hairline bg-surface text-ink shadow-2xl"
        style={{ boxShadow: 'var(--shadow-modal)' }}
      >
        {/* Top accent stripe */}
        <div
          className="h-1.5 w-full shrink-0"
          style={{ backgroundColor: accentColor }}
          aria-hidden="true"
        />

        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-hairline px-5 py-4 sm:px-6">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2 text-[13px]">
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
              <span className="text-ink-muted tabular-nums">
                · {paper.year} · {paper.venue}
              </span>
              {paper.architectureDiff.family === 'interface_solver' && (
                <span
                  data-testid="precursor-callout-chip"
                  title="單實例介面求解器前驅（非參數化算子）"
                  className="inline-flex items-center rounded-full border border-rose-600/35 bg-rose-500/10 px-2 py-0.5 text-[12px] font-medium text-rose-700 dark:border-rose-400/35 dark:bg-rose-400/15 dark:text-rose-300"
                >
                  單實例介面求解器前驅
                </span>
              )}
            </div>

            <h2
              id="preview-drawer-title"
              className="font-editorial mt-2 text-2xl leading-tight font-semibold text-ink"
            >
              {paper.shortName}
            </h2>
            <p className="mt-1 text-sm leading-snug text-ink-secondary">
              {paper.title}
            </p>
            <p className="mt-1.5 text-[13px] text-ink-muted">
              {paper.authors.join(', ')}
            </p>

            {/* Verified external quick links */}
            {(paper.links.arxiv || paper.links.doi || paper.links.code) && (
              <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[13px]">
                {paper.links.arxiv && (
                  <a
                    href={paper.links.arxiv}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-hairline bg-subtle/70 px-2.5 py-0.5 text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
                  >
                    arXiv
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                )}
                {paper.links.doi && (
                  <a
                    href={paper.links.doi}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-hairline bg-subtle/70 px-2.5 py-0.5 text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
                  >
                    DOI
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                  </a>
                )}
                {paper.links.code && (
                  <a
                    href={paper.links.code}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-md border border-hairline bg-subtle/70 px-2.5 py-0.5 text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
                  >
                    <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Code
                  </a>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="關閉預覽"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-hairline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div
          ref={bodyRef}
          data-testid="drawer-scroll-body"
          className="flex-1 space-y-5 overflow-y-auto px-5 py-5 sm:px-6"
        >
          {/* Summary */}
          <section>
            <h3 className="text-[13px] font-semibold text-ink-muted">
              核心摘要
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-ink">
              <MathText text={paper.summary} />
            </p>
          </section>

          {/* Key Equation */}
          <section className="border-t border-hairline pt-4">
            <h3 className="text-[13px] font-semibold text-ink-muted">
              核心數學算子形式
            </h3>
            <div className="mt-2 rounded-lg bg-subtle/70 px-3 py-2">
              <KaTeXBlock math={paper.mathFormulation.equation} />
            </div>
            <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
              <MathText text={paper.mathFormulation.explanation} />
            </p>
          </section>

          {/* Architecture Modification Pills */}
          <section className="border-t border-hairline pt-4">
            <h3 className="text-[13px] font-semibold text-ink-muted">
              架構改動模組
            </h3>
            <div className="mt-2 space-y-2">
              {architectureDiff.baseDiagram === 'deeponet' ? (
                architectureDiff.modifiedBlocks.length > 0 ? (
                  <div className="flex flex-wrap gap-2">
                    {architectureDiff.modifiedBlocks.map((blockId) => {
                      const ann = architectureDiff.blockAnnotations[blockId];
                      const changeStyle = ann
                        ? CHANGE_TYPE_STYLE[ann.changeType]
                        : null;
                      return (
                        <div
                          key={blockId}
                          className="rounded-lg bg-subtle/60 px-3 py-2 text-[13px]"
                        >
                          <div className="flex items-center gap-1.5">
                            <span className="font-medium text-ink">
                              {BLOCK_LABELS[blockId]}
                            </span>
                            {changeStyle && (
                              <span
                                className={`rounded border px-1.5 py-0.5 text-[12px] font-medium ${changeStyle.className}`}
                              >
                                {changeStyle.label}
                              </span>
                            )}
                          </div>
                          {ann && (
                            <>
                              <p className="mt-1 text-[13px] font-medium text-ink-secondary">
                                <MathText text={ann.title} />
                              </p>
                              <p className="mt-0.5 line-clamp-2 text-[13px] leading-snug text-ink-muted">
                                <MathText text={ann.delta} />
                              </p>
                            </>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <span className="inline-flex items-center rounded-md bg-subtle px-2.5 py-1 text-[13px] text-ink-secondary">
                    基準範式 / 理論奠基（Vanilla DeepONet 主幹）
                  </span>
                )
              ) : (
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center rounded-md bg-subtle px-2.5 py-1 text-[13px] font-medium text-ink">
                    {FAMILY_LABELS[architectureDiff.baseDiagram]}
                  </span>
                  {architectureDiff.deeponetContrast && (
                    <span className="text-[13px] text-ink-secondary">
                      <MathText
                        text={architectureDiff.deeponetContrast.paradigm}
                      />
                    </span>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* Upstream & Downstream Lineage Chips */}
          <section className="space-y-3 border-t border-hairline pt-4">
            <h3 className="flex items-center gap-1.5 text-[13px] font-semibold text-ink-muted">
              <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
              系譜關聯（點擊切換預覽）
            </h3>

            {/* Upstream */}
            <div>
              <p className="text-[13px] font-medium text-ink-secondary tabular-nums">
                上游奠基（{incoming.length}）
              </p>
              {incoming.length > 0 ? (
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {incoming.map((edge) => {
                    const sourcePaper = paperById.get(edge.source);
                    if (!sourcePaper) return null;
                    const relMeta = EDGE_RELATION_STYLES[edge.relation];
                    return (
                      <button
                        key={`in-${edge.source}-${edge.relation}`}
                        type="button"
                        onClick={() => onSelectPaper(sourcePaper.id)}
                        title={edge.label}
                        className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-subtle/60 px-2.5 py-1 text-left text-[13px] text-ink transition-colors hover:border-accent hover:bg-subtle"
                      >
                        <span className="font-medium">
                          {sourcePaper.shortName}
                        </span>
                        <span className="text-ink-muted tabular-nums">
                          {sourcePaper.year}
                        </span>
                        <span className="text-ink-secondary">
                          · {relMeta.labelZh}
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <p className="mt-1 text-[13px] text-ink-muted">
                  無上游文獻（為本圖譜之奠基起點之一）
                </p>
              )}
            </div>

            {/* Downstream */}
            <div>
              <p className="text-[13px] font-medium text-ink-secondary tabular-nums">
                下游延伸（{outgoing.length}）
              </p>
              {outgoing.length > 0 ? (
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {outgoing.map((edge) => {
                    const targetPaper = paperById.get(edge.target);
                    if (!targetPaper) return null;
                    const relMeta = EDGE_RELATION_STYLES[edge.relation];
                    return (
                      <button
                        key={`out-${edge.target}-${edge.relation}`}
                        type="button"
                        onClick={() => onSelectPaper(targetPaper.id)}
                        title={edge.label}
                        className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline bg-subtle/60 px-2.5 py-1 text-left text-[13px] text-ink transition-colors hover:border-accent hover:bg-subtle"
                      >
                        <span className="font-medium">
                          {targetPaper.shortName}
                        </span>
                        <span className="text-ink-muted tabular-nums">
                          {targetPaper.year}
                        </span>
                        <span className="text-ink-secondary">
                          · {relMeta.labelZh}
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <p className="mt-1 text-[13px] text-ink-muted">
                  目前為該分支之最新前沿文獻
                </p>
              )}
            </div>
          </section>
        </div>

        {/* Sticky Footer CTAs */}
        <div className="flex flex-wrap items-center gap-2.5 border-t border-hairline bg-subtle/50 px-5 py-4 sm:px-6">
          <Link
            to={`/paper/${paper.id}`}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white no-underline transition-colors hover:bg-accent-hover dark:text-slate-950"
          >
            <BookOpen className="h-4 w-4" aria-hidden="true" />
            閱讀深度解析
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>
          <Link
            to={`/studio?tab=diff&paper=${paper.id}`}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg border border-border-strong bg-surface px-4 py-2.5 text-sm font-medium text-ink no-underline transition-colors hover:bg-subtle"
          >
            <Layers className="h-4 w-4 text-accent" aria-hidden="true" />
            在 Diff Studio 中拆解
          </Link>
        </div>
      </aside>
    </div>
  );
}
