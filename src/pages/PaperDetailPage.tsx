import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ComponentType,
} from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  ExternalLink,
  FlaskConical,
  GitBranch,
  Globe,
  Layers,
  Sparkles,
} from 'lucide-react';
import { useCorpus } from '../context/CorpusContext';
import { useTheme } from '../context/ThemeContext';
import { KaTeXBlock, MathText } from '../components/math/KaTeXMath';
import { PdeBenchmarkExplorer } from '../components/pde/PdeBenchmarkExplorer';
import {
  DEEPONET_BLOCK_IDS,
  type BlockChangeType,
  type DeepONetBlockId,
  type EdgeRelation,
  type Paper,
  type Track,
} from '../types/corpus';

export interface PdeMiniPreviewSlotProps {
  demoIds: string[];
  paper: Paper;
}

export interface PaperDetailPageProps {
  PdeMiniPreviewSlot?: ComponentType<PdeMiniPreviewSlotProps>;
}

const BLOCK_META: Record<DeepONetBlockId, { zh: string; en: string }> = {
  input: { zh: '輸入感測點', en: 'Input u(x)' },
  branch: { zh: 'Branch 網路', en: 'Branch Net' },
  trunk: { zh: 'Trunk 網路', en: 'Trunk Net' },
  fusion: { zh: '特徵融合 / 內積', en: 'Fusion / Inner Product' },
  loss: { zh: '損失函數 / 物理約束', en: 'Loss / Physics' },
  geometry: { zh: '幾何域 / 邊界表示', en: 'Geometry / Domain' },
};

const CHANGE_TYPE_META: Record<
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

const EDGE_RELATION_LABELS: Record<EdgeRelation, string> = {
  extends: '直接延伸',
  replaces_trunk: '替換 Trunk 基底',
  adds_physics: '引入物理約束',
  overcomes_nwidth: '突破 n-width',
  generalizes: '範式推廣',
  hybrids_with: '架構混合',
  contrasts_with: '範式對照',
  foundation_evolution: '基礎模型演進',
};

const PDE_DEMO_META: Record<
  string,
  { title: string; subtitle: string; badge: string }
> = {
  antiderivative_1d: {
    title: '1D Antiderivative',
    subtitle: 's′(x) = u(x) · Vanilla vs POD vs Two-Step QR 基底收斂對比',
    badge: '1D ODE',
  },
  advection_1d: {
    title: '1D Linear Advection',
    subtitle: 'u_t + c u_x = 0 · 線性內積 n-width 瓶頸 vs Shift-DeepONet',
    badge: '1D 遷移波',
  },
  burgers_1d: {
    title: '1D Viscous Burgers',
    subtitle: 'u_t + u u_x = ν u_xx · 資料受限下 PI-DeepONet 物理殘差優勢',
    badge: '1D 非線性 PDE',
  },
  darcy_2d: {
    title: '2D Darcy Flow',
    subtitle: '−∇·(a∇u) = 1 · 2D 空間場重建與 POD / Trunk 模態視覺化',
    badge: '2D 橢圓 PDE',
  },
};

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

function getTrackColor(track: Track | undefined, isDark: boolean): string {
  if (!track) {
    return isDark ? '#7CB4E8' : '#2B5B84';
  }
  return isDark ? (track.darkColor ?? track.color) : track.color;
}

function ProseParagraphs({ text }: { text: string }) {
  const paragraphs = text
    .split(/\n{2,}/)
    .map((segment) => segment.trim())
    .filter(Boolean);

  return (
    <div className="editorial-prose min-w-0 max-w-[65ch] space-y-3.5 text-[0.97rem] leading-[1.82] text-ink">
      {paragraphs.map((paragraph, index) => (
        <p key={index} className="break-words">
          <MathText text={paragraph} />
        </p>
      ))}
    </div>
  );
}

export function PaperDetailPage({
  PdeMiniPreviewSlot,
}: PaperDetailPageProps = {}) {
  const { id } = useParams<{ id: string }>();
  const { corpus, paperById, trackById, incomingEdges, outgoingEdges } =
    useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';

  const [bibtexCopyStatus, setBibtexCopyStatus] = useState<
    'idle' | 'copied' | 'failed'
  >('idle');
  const [showBibtex, setShowBibtex] = useState(false);
  const [showCompactBar, setShowCompactBar] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const citationHeaderRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    setBibtexCopyStatus('idle');
    setShowBibtex(false);
    setShowCompactBar(false);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
  }, [id]);

  useEffect(() => {
    const headerEl = citationHeaderRef.current;
    if (!headerEl || typeof IntersectionObserver === 'undefined') {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        setShowCompactBar(!entry.isIntersecting);
      },
      {
        rootMargin: '-61px 0px 0px 0px',
        threshold: 0,
      },
    );
    observer.observe(headerEl);
    return () => {
      observer.disconnect();
    };
  }, [id]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const paper = id ? paperById.get(id) : undefined;

  const handleCopyBibtex = useCallback(async () => {
    if (!paper) return;
    const ok = await copyTextWithFallback(paper.bibtex);
    setBibtexCopyStatus(ok ? 'copied' : 'failed');
    if (!ok) {
      setShowBibtex(true);
    }
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setBibtexCopyStatus('idle');
      copyTimerRef.current = null;
    }, 2500);
  }, [paper]);

  if (!paper) {
    const suggestedIds = ['lu2021deeponet', 'wang2021pideeponet', 'li2021fno'];
    const suggestedPapers = suggestedIds
      .map((pid) => paperById.get(pid))
      .filter((p): p is Paper => Boolean(p));
    const fallbackSuggestions =
      suggestedPapers.length > 0
        ? suggestedPapers
        : corpus.papers.slice(0, 3);

    return (
      <section className="mx-auto max-w-2xl py-10">
        <div className="editorial-card rounded-xl p-8 sm:p-10">
          <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
            404 · Document Not Found
          </p>
          <h1 className="font-editorial mt-2 text-3xl font-semibold text-ink">
            找不到文獻
          </h1>
          <p className="mt-3 text-sm leading-relaxed text-ink-secondary">
            語料庫中不存在識別碼為{' '}
            <code className="rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-xs text-ink">
              {id ?? '(unknown)'}
            </code>{' '}
            的論文條目。請確認連結是否正確，或從下方導航返回探索全體文獻。
          </p>

          <div className="mt-6 flex flex-wrap gap-3">
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white no-underline transition-colors hover:bg-accent-hover dark:text-slate-950"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              返回全景演化
            </Link>
            <Link
              to="/matrix"
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-4 py-2 text-sm font-medium text-ink no-underline transition-colors hover:border-border-strong hover:bg-subtle/60"
            >
              瀏覽比較矩陣
            </Link>
          </div>

          {fallbackSuggestions.length > 0 && (
            <div className="mt-8 border-t border-hairline pt-6">
              <p className="text-xs font-medium tracking-wider text-ink-muted uppercase">
                推薦起點文獻
              </p>
              <div className="mt-3 grid gap-2.5 sm:grid-cols-3">
                {fallbackSuggestions.map((item) => (
                  <Link
                    key={item.id}
                    to={`/paper/${item.id}`}
                    className="group rounded-lg border border-hairline bg-subtle/40 p-3 no-underline transition-colors hover:border-accent"
                  >
                    <p className="font-editorial text-sm font-semibold text-ink group-hover:text-accent">
                      {item.shortName}
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] text-ink-muted">
                      {item.year} · {item.venue}
                    </p>
                  </Link>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>
    );
  }

  const track = trackById.get(paper.track);
  const trackColor = getTrackColor(track, isDark);
  const incoming = incomingEdges.get(paper.id) ?? [];
  const outgoing = outgoingEdges.get(paper.id) ?? [];
  const modifiedSet = new Set<DeepONetBlockId>(
    paper.architectureDiff.modifiedBlocks,
  );
  const blockAnnotationEntries = Object.entries(
    paper.architectureDiff.blockAnnotations,
  );

  const externalLinks = [
    paper.links.arxiv
      ? { label: 'arXiv', href: paper.links.arxiv, icon: ExternalLink }
      : null,
    paper.links.doi
      ? { label: 'DOI', href: paper.links.doi, icon: ExternalLink }
      : null,
    paper.links.code
      ? { label: 'GitHub Code', href: paper.links.code, icon: Code2 }
      : null,
    paper.links.project
      ? { label: 'Project', href: paper.links.project, icon: Globe }
      : null,
  ].filter((entry): entry is NonNullable<typeof entry> => entry !== null);

  return (
    <article className="min-w-0 max-w-full space-y-8">
      {/* Compact Single-Line Sticky Mini-Bar (desktop only, visible when scrolled past full header) */}
      {showCompactBar && (
        <div
          data-testid="compact-sticky-bar"
          role="region"
          aria-label="論文快速操作列"
          className="hidden h-[46px] items-center justify-between gap-3 rounded-xl border border-hairline px-4 shadow-xs backdrop-blur-md md:sticky md:top-[61px] md:z-20 md:flex"
          style={{ backgroundColor: 'var(--bg-header)' }}
        >
          <div className="flex min-w-0 items-center gap-2">
            <span
              className="h-2 w-2 shrink-0 rounded-full"
              style={{ backgroundColor: trackColor }}
              aria-hidden="true"
            />
            <span className="truncate font-editorial text-sm font-semibold text-ink">
              {paper.shortName}
            </span>
            <span className="shrink-0 font-mono text-xs text-ink-muted">
              ({paper.year})
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            {externalLinks.map(({ label, href, icon: Icon }) => (
              <a
                key={`compact-${label}`}
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                title={label}
                aria-label={label}
                className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-surface px-2 text-[11px] font-medium text-ink-secondary no-underline transition-colors hover:border-border-strong hover:text-ink"
              >
                <Icon className="h-3 w-3" aria-hidden="true" />
                <span className="hidden lg:inline">{label === 'GitHub Code' ? 'Code' : label}</span>
              </a>
            ))}

            <button
              type="button"
              onClick={handleCopyBibtex}
              className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-surface px-2.5 text-[11px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
            >
              {bibtexCopyStatus === 'copied' ? (
                <>
                  <Check
                    className="h-3 w-3 text-emerald-600 dark:text-emerald-400"
                    aria-hidden="true"
                  />
                  <span>已複製</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3 text-ink-secondary" aria-hidden="true" />
                  <span>複製 BibTeX</span>
                </>
              )}
            </button>

            <Link
              to={`/studio?tab=diff&paper=${paper.id}`}
              className="inline-flex h-7 items-center gap-1 rounded-md bg-accent px-2.5 text-[11px] font-medium text-on-accent no-underline transition-colors hover:bg-accent-hover"
            >
              <Layers className="h-3 w-3" aria-hidden="true" />
              <span>Diff Studio</span>
            </Link>
          </div>
        </div>
      )}

      {/* Full Paper Citation Header (normal document flow) */}
      <header
        ref={citationHeaderRef}
        data-testid="sticky-citation-header"
        className="editorial-card static min-w-0 max-w-full rounded-xl p-5 sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <Link
              to="/"
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-ink-secondary no-underline transition-colors hover:bg-subtle hover:text-ink"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              全景演化
            </Link>
            <span className="text-border-strong" aria-hidden="true">
              /
            </span>
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium"
              style={{
                borderColor: `${trackColor}44`,
                backgroundColor: `${trackColor}14`,
                color: trackColor,
              }}
            >
              <span
                className="h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: trackColor }}
                aria-hidden="true"
              />
              {track?.titleZh ?? paper.track}
            </span>
            <span className="rounded-md border border-hairline bg-subtle/70 px-2 py-0.5 font-medium text-ink">
              {paper.shortName}
            </span>
          </div>

          <div className="flex min-w-0 flex-wrap items-center gap-2 font-mono text-[11px] text-ink-muted">
            <span className="break-all">{paper.id}</span>
            <span aria-hidden="true">·</span>
            <span>
              {paper.venue} ({paper.year})
            </span>
          </div>
        </div>

        <h1 className="font-editorial mt-3 break-words text-2xl leading-snug font-semibold text-ink sm:text-3xl">
          {paper.title}
        </h1>

        <p className="mt-1.5 break-words text-sm text-ink-secondary">
          {paper.authors.join(', ')}
        </p>

        {/* External Links & Primary Actions */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-hairline pt-3.5">
          <div className="flex flex-wrap items-center gap-2">
            {externalLinks.map(({ label, href, icon: Icon }) => (
              <a
                key={label}
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-xs font-medium text-ink no-underline transition-colors hover:border-border-strong hover:bg-subtle/70"
              >
                <Icon className="h-3.5 w-3.5 text-ink-secondary" aria-hidden="true" />
                {label}
              </a>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopyBibtex}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-xs font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle/70"
            >
              {bibtexCopyStatus === 'copied' ? (
                <>
                  <Check
                    className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400"
                    aria-hidden="true"
                  />
                  <span aria-live="polite">已複製 BibTeX</span>
                </>
              ) : bibtexCopyStatus === 'failed' ? (
                <>
                  <AlertCircle
                    className="h-3.5 w-3.5 text-rose-600 dark:text-rose-400"
                    aria-hidden="true"
                  />
                  <span aria-live="polite">複製失敗，請手動複製</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5 text-ink-secondary" aria-hidden="true" />
                  <span>複製 BibTeX</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setShowBibtex((prev) => !prev)}
              aria-expanded={showBibtex}
              className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
            >
              <span>{showBibtex ? '收合 BibTeX' : '檢視 BibTeX'}</span>
              {showBibtex ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>

            <Link
              to={`/studio?tab=diff&paper=${paper.id}`}
              className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-1.5 text-xs font-medium text-on-accent no-underline transition-colors hover:bg-accent-hover"
            >
              <Layers className="h-3.5 w-3.5" aria-hidden="true" />
              在 Diff Studio 開啟
            </Link>
          </div>
        </div>

        {/* Toggleable Raw BibTeX Drawer */}
        {showBibtex && (
          <div className="mt-3.5 min-w-0 max-w-full overflow-x-auto rounded-lg border border-hairline bg-subtle/80 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-[11px] font-medium tracking-wider text-ink-muted uppercase">
                BibTeX Citation
              </span>
              <button
                type="button"
                onClick={handleCopyBibtex}
                className="font-mono text-[11px] text-accent hover:underline"
              >
                {bibtexCopyStatus === 'copied'
                  ? '已複製'
                  : bibtexCopyStatus === 'failed'
                    ? '複製失敗，請手動選取'
                    : '複製全文'}
              </button>
            </div>
            <pre className="min-w-0 max-w-full overflow-x-auto font-mono text-xs leading-relaxed text-ink">
              {paper.bibtex}
            </pre>
          </div>
        )}
      </header>

      {/* Executive Summary & Structured Snapshot */}
      <section className="editorial-card min-w-0 max-w-full rounded-xl p-6 sm:p-8">
        <div className="flex min-w-0 flex-col gap-6 lg:flex-row lg:items-start lg:justify-between">
          <div className="min-w-0 flex-1 space-y-4">
            <p className="font-mono text-[11px] tracking-wider text-ink-muted uppercase">
              Abstract Summary
            </p>
            <div className="editorial-prose min-w-0 max-w-[65ch] break-words text-base leading-[1.8] text-ink">
              <MathText text={paper.summary} />
            </div>
            {paper.tags.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {paper.tags.map((tag) => (
                  <span
                    key={tag}
                    className="rounded-md border border-hairline bg-subtle/60 px-2 py-0.5 font-mono text-[11px] text-ink-secondary"
                  >
                    #{tag}
                  </span>
                ))}
              </div>
            )}
          </div>

          <aside className="w-full min-w-0 shrink-0 rounded-lg border border-hairline bg-subtle/50 p-4 lg:w-72">
            <p className="font-mono text-[11px] font-medium tracking-wider text-ink-muted uppercase">
              技術屬性速覽
            </p>
            <dl className="mt-3 space-y-2 text-xs">
              <div className="flex items-start justify-between gap-3">
                <dt className="text-ink-muted">解析度無關性</dt>
                <dd className="text-right font-mono font-medium text-ink">
                  {paper.matrixAttributes.discretizationInvariant}
                </dd>
              </div>
              <div className="flex items-start justify-between gap-3">
                <dt className="text-ink-muted">複雜幾何</dt>
                <dd className="text-right font-mono font-medium text-ink">
                  {paper.matrixAttributes.complexGeometry}
                </dd>
              </div>
              <div className="flex items-start justify-between gap-3">
                <dt className="text-ink-muted">資料需求</dt>
                <dd className="text-right font-mono font-medium text-ink">
                  {paper.matrixAttributes.dataRequirement}
                </dd>
              </div>
              <div className="flex items-start justify-between gap-3">
                <dt className="text-ink-muted">物理約束 / 多輸入 / UQ</dt>
                <dd className="text-right font-mono font-medium text-ink">
                  {[
                    paper.matrixAttributes.physicsInformed ? 'PI' : '—',
                    paper.matrixAttributes.multiInput ? 'Multi' : '—',
                    paper.matrixAttributes.uqSupport ? 'UQ' : '—',
                  ].join(' / ')}
                </dd>
              </div>
            </dl>
          </aside>
        </div>
      </section>

      {/* Section 1: Problem Background */}
      <section
        id="section-background"
        className="editorial-card min-w-0 max-w-full rounded-xl p-6 sm:p-8"
      >
        <div className="mb-4 flex items-center gap-2.5">
          <span className="font-mono text-xs font-semibold text-accent">
            01
          </span>
          <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
            問題背景與核心痛點
          </h2>
        </div>
        <ProseParagraphs text={paper.problemBackground} />
      </section>

      {/* Section 2: Math Formulation & Architecture Diff */}
      <section
        id="section-math"
        className="editorial-card min-w-0 max-w-full space-y-6 rounded-xl p-6 sm:p-8"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-xs font-semibold text-accent">
              02
            </span>
            <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
              數學公式與架構改動
            </h2>
          </div>
          <span className="rounded-md border border-hairline bg-subtle/70 px-2.5 py-1 font-mono text-[11px] text-ink-secondary uppercase">
            Family: {paper.architectureDiff.family}
          </span>
        </div>

        {/* Core Mathematical Equation */}
        <div className="min-w-0 max-w-full overflow-x-auto rounded-xl border border-hairline bg-subtle/55 px-4 py-4 sm:px-6">
          <p className="mb-1.5 font-mono text-[11px] tracking-wider text-ink-muted uppercase">
            Core Operator Formulation
          </p>
          <KaTeXBlock math={paper.mathFormulation.equation} />
        </div>

        <ProseParagraphs text={paper.mathFormulation.explanation} />

        {/* Modified Architecture Component Pills (for DeepONet family) */}
        {paper.architectureDiff.baseDiagram === 'deeponet' && (
          <div className="min-w-0 space-y-4 border-t border-hairline pt-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-editorial text-lg font-semibold text-ink">
                DeepONet 六區塊改動總覽
              </h3>
              {paper.architectureDiff.isBaselineOrTheory &&
                paper.architectureDiff.modifiedBlocks.length === 0 && (
                  <span className="rounded-full border border-hairline bg-subtle px-2.5 py-0.5 text-xs text-ink-secondary">
                    基準架構 / 理論奠基
                  </span>
                )}
            </div>

            <div className="flex flex-wrap gap-2">
              {DEEPONET_BLOCK_IDS.map((blockId) => {
                const isModified = modifiedSet.has(blockId);
                const annotation =
                  paper.architectureDiff.blockAnnotations[blockId];
                const changeMeta = annotation
                  ? CHANGE_TYPE_META[annotation.changeType]
                  : null;
                return (
                  <span
                    key={blockId}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${
                      isModified
                        ? 'border-accent/40 bg-accent/10 font-medium text-ink'
                        : 'border-hairline bg-subtle/40 text-ink-muted'
                    }`}
                  >
                    <span>{BLOCK_META[blockId].zh}</span>
                    {isModified && changeMeta && (
                      <span
                        className={`rounded border px-1.5 py-0.2 text-[10px] font-medium ${changeMeta.className}`}
                      >
                        {changeMeta.label}
                      </span>
                    )}
                  </span>
                );
              })}
            </div>

            {blockAnnotationEntries.length > 0 && (
              <div className="grid min-w-0 gap-3 md:grid-cols-2">
                {blockAnnotationEntries.map(([blockKey, annotation]) => {
                  const blockLabel =
                    BLOCK_META[blockKey as DeepONetBlockId]?.zh ?? blockKey;
                  const changeMeta = CHANGE_TYPE_META[annotation.changeType];
                  return (
                    <div
                      key={blockKey}
                      className="min-w-0 rounded-lg border border-hairline bg-subtle/45 p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-[11px] font-medium text-ink-muted uppercase">
                          {blockLabel} ({blockKey})
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${changeMeta.className}`}
                        >
                          {changeMeta.label}
                        </span>
                      </div>
                      <h4 className="mt-1.5 break-words text-sm font-semibold text-ink">
                        <MathText text={annotation.title} />
                      </h4>
                      <p className="mt-1.5 break-words text-xs leading-relaxed text-ink-secondary">
                        <MathText text={annotation.delta} />
                      </p>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Vanilla vs Variant Formula Contrast */}
            <div className="grid min-w-0 gap-3 pt-1 lg:grid-cols-2">
              <div className="min-w-0 max-w-full overflow-x-auto rounded-lg border border-hairline bg-surface p-3.5">
                <p className="font-mono text-[11px] text-ink-muted uppercase">
                  Vanilla DeepONet 基準式
                </p>
                <KaTeXBlock math={paper.architectureDiff.vanillaFormula} />
              </div>
              <div className="min-w-0 max-w-full overflow-x-auto rounded-lg border border-accent/35 bg-surface p-3.5">
                <p className="font-mono text-[11px] text-accent uppercase">
                  {paper.shortName} 公式演進
                </p>
                <KaTeXBlock math={paper.architectureDiff.variantFormula} />
              </div>
            </div>
          </div>
        )}

        {/* Non-DeepONet Paradigm Contrast Panel */}
        {paper.architectureDiff.deeponetContrast && (
          <div className="min-w-0 space-y-4 border-t border-hairline pt-5">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-accent" aria-hidden="true" />
              <h3 className="font-editorial text-lg font-semibold text-ink">
                與 DeepONet 範式對照
              </h3>
            </div>

            <div className="grid min-w-0 gap-3 md:grid-cols-3">
              <div className="min-w-0 rounded-lg border border-hairline bg-subtle/45 p-4">
                <p className="font-mono text-[11px] text-ink-muted uppercase">
                  算子範式
                </p>
                <p className="mt-1.5 break-words text-xs leading-relaxed text-ink">
                  <MathText
                    text={paper.architectureDiff.deeponetContrast.paradigm}
                  />
                </p>
              </div>
              <div className="min-w-0 rounded-lg border border-hairline bg-subtle/45 p-4">
                <p className="font-mono text-[11px] text-ink-muted uppercase">
                  輸入處理機制
                </p>
                <p className="mt-1.5 break-words text-xs leading-relaxed text-ink">
                  <MathText
                    text={paper.architectureDiff.deeponetContrast.inputHandling}
                  />
                </p>
              </div>
              <div className="min-w-0 rounded-lg border border-hairline bg-subtle/45 p-4">
                <p className="font-mono text-[11px] text-ink-muted uppercase">
                  離散無關性對比
                </p>
                <p className="mt-1.5 break-words text-xs leading-relaxed text-ink">
                  <MathText
                    text={
                      paper.architectureDiff.deeponetContrast.discretization
                    }
                  />
                </p>
              </div>
            </div>

            <div className="grid min-w-0 gap-3 md:grid-cols-2">
              <div className="min-w-0 rounded-lg border border-emerald-600/25 bg-emerald-500/5 p-4">
                <p className="text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                  相較 DeepONet 之優勢
                </p>
                <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-ink">
                  {paper.architectureDiff.deeponetContrast.strengthsVsDeepONet.map(
                    (item, idx) => (
                      <li key={idx} className="break-words">
                        <MathText text={item} />
                      </li>
                    ),
                  )}
                </ul>
              </div>
              <div className="min-w-0 rounded-lg border border-amber-600/25 bg-amber-500/5 p-4">
                <p className="text-xs font-semibold text-amber-700 dark:text-amber-300">
                  相較 DeepONet 之權衡與限制
                </p>
                <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-ink">
                  {paper.architectureDiff.deeponetContrast.tradeoffsVsDeepONet.map(
                    (item, idx) => (
                      <li key={idx} className="break-words">
                        <MathText text={item} />
                      </li>
                    ),
                  )}
                </ul>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Section 3: Theory Guarantees */}
      <section
        id="section-theory"
        className="editorial-card min-w-0 max-w-full rounded-xl p-6 sm:p-8"
      >
        <div className="mb-4 flex items-center gap-2.5">
          <span className="font-mono text-xs font-semibold text-accent">
            03
          </span>
          <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
            理論保證（收斂率 / n-width / 逼近界）
          </h2>
        </div>
        <ProseParagraphs text={paper.theoryGuarantees} />
      </section>

      {/* Section 4: Benchmarks & PDE Demo Slot */}
      <section
        id="section-benchmarks"
        className="editorial-card min-w-0 max-w-full space-y-6 rounded-xl p-6 sm:p-8"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-xs font-semibold text-accent">
              04
            </span>
            <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
              Benchmark PDEs 與量化表現
            </h2>
          </div>
          <span className="font-mono text-xs text-ink-muted">
            {paper.benchmarks.length} 項已驗證基準出處
          </span>
        </div>

        {paper.benchmarks.length > 0 ? (
          <div className="min-w-0 max-w-full overflow-x-auto">
            <table className="booktabs-table text-sm">
              <thead>
                <tr className="text-xs font-semibold tracking-wide text-ink-secondary uppercase">
                  <th className="w-[22%] min-w-[10rem]">Benchmark PDE</th>
                  <th className="w-[16%] min-w-[8rem]">評估指標</th>
                  <th className="w-[30%] min-w-[14rem]">量化表現 / 結果</th>
                  <th className="w-[32%] min-w-[14rem]">出處與備註</th>
                </tr>
              </thead>
              <tbody>
                {paper.benchmarks.map((entry, idx) => (
                  <tr key={idx} className="hover:bg-subtle/35">
                    <td className="break-words font-medium text-ink">
                      <MathText text={entry.pde} />
                    </td>
                    <td className="break-words font-mono text-xs text-ink-secondary">
                      <MathText text={entry.metric} />
                    </td>
                    <td className="break-words font-mono text-xs leading-relaxed text-ink">
                      <MathText text={entry.result} />
                    </td>
                    <td className="break-words text-xs leading-relaxed text-ink-secondary">
                      <p className="font-medium text-ink">
                        <MathText text={entry.source} />
                      </p>
                      {entry.notes && (
                        <p className="mt-1 text-ink-secondary">
                          <MathText text={entry.notes} />
                        </p>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-ink-secondary">
            此文獻以理論分析或方法學為主，尚未收錄表格化數值基準。
          </p>
        )}

        {/* Dedicated PDE Demo Integration Slot */}
        {paper.pdeDemoIds.length > 0 && (
          <div
            data-testid="pde-demo-slot"
            className="min-w-0 max-w-full rounded-xl border border-accent/25 bg-subtle/50 p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FlaskConical
                  className="h-4 w-4 text-accent"
                  aria-hidden="true"
                />
                <h3 className="font-editorial text-lg font-semibold text-ink">
                  關聯 PDE 數值實證
                </h3>
              </div>
              <span className="font-mono text-[11px] text-ink-muted">
                {paper.pdeDemoIds.length} 個互動基準實驗
              </span>
            </div>

            {PdeMiniPreviewSlot ? (
              <div className="mt-4 min-w-0 max-w-full">
                <PdeMiniPreviewSlot demoIds={paper.pdeDemoIds} paper={paper} />
              </div>
            ) : (
              <div className="mt-4 min-w-0 max-w-full space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  {paper.pdeDemoIds.map((demoId) => {
                    const meta = PDE_DEMO_META[demoId] ?? {
                      title: demoId,
                      subtitle: '前往互動實驗室檢視數值預測、誤差場與基底分解',
                      badge: 'PDE Demo',
                    };
                    return (
                      <Link
                        key={demoId}
                        to={`/studio?tab=lab&pde=${demoId}`}
                        className="group inline-flex items-center gap-2 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-xs font-medium text-ink no-underline transition-colors hover:border-accent hover:text-accent"
                      >
                        <span className="font-editorial font-semibold">
                          {meta.title}
                        </span>
                        <span className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
                          {meta.badge}
                        </span>
                        <ArrowRight
                          className="h-3.5 w-3.5 text-ink-muted transition-transform group-hover:translate-x-0.5 group-hover:text-accent"
                          aria-hidden="true"
                        />
                      </Link>
                    );
                  })}
                </div>

                <PdeBenchmarkExplorer
                  allowedProblemIds={paper.pdeDemoIds}
                  initialProblemId={paper.pdeDemoIds[0]}
                  compact
                />
              </div>
            )}
          </div>
        )}
      </section>

      {/* Section 5: Limitations & Extensions */}
      <section
        id="section-limitations"
        className="editorial-card min-w-0 max-w-full rounded-xl p-6 sm:p-8"
      >
        <div className="mb-5 flex items-center gap-2.5">
          <span className="font-mono text-xs font-semibold text-accent">
            05
          </span>
          <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
            限制與後續延伸
          </h2>
        </div>

        <div className="grid min-w-0 gap-6 md:grid-cols-2">
          <div className="min-w-0 rounded-lg border border-hairline bg-subtle/40 p-5">
            <h3 className="font-editorial text-base font-semibold text-ink">
              主要限制與開放挑戰
            </h3>
            {paper.limitations.length > 0 ? (
              <ul className="mt-3 list-disc space-y-2.5 pl-4 text-sm leading-relaxed text-ink">
                {paper.limitations.map((item, idx) => (
                  <li key={idx} className="break-words">
                    <MathText text={item} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-xs text-ink-muted">尚無列舉限制項目。</p>
            )}
          </div>

          <div className="min-w-0 rounded-lg border border-hairline bg-subtle/40 p-5">
            <h3 className="font-editorial text-base font-semibold text-ink">
              後續延伸與學術影響
            </h3>
            {paper.extensions.length > 0 ? (
              <ul className="mt-3 list-disc space-y-2.5 pl-4 text-sm leading-relaxed text-ink">
                {paper.extensions.map((item, idx) => (
                  <li key={idx} className="break-words">
                    <MathText text={item} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-xs text-ink-muted">尚無列舉延伸方向。</p>
            )}
          </div>
        </div>
      </section>

      {/* Lineage Footer: Upstream & Downstream */}
      <footer
        aria-label="演化系譜連結"
        className="editorial-card min-w-0 max-w-full rounded-xl p-6 sm:p-8"
      >
        <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-accent" aria-hidden="true" />
            <h2 className="font-editorial text-xl font-semibold text-ink">
              演化系譜連結
            </h2>
          </div>
          <Link
            to="/matrix"
            className="inline-flex items-center gap-1 text-xs font-medium text-accent no-underline hover:underline"
          >
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            前往比較矩陣對照全體文獻
          </Link>
        </div>

        <div className="grid min-w-0 gap-6 md:grid-cols-2">
          {/* Incoming (Upstream) */}
          <div className="min-w-0 space-y-3">
            <h3 className="font-mono text-xs font-semibold tracking-wider text-ink-muted uppercase">
              上游奠基 ({incoming.length})
            </h3>
            {incoming.length === 0 ? (
              <p className="rounded-lg border border-dashed border-hairline p-4 text-xs text-ink-muted">
                此文獻為當前系譜圖中的源頭奠基工作，無上游前置節點。
              </p>
            ) : (
              <div className="space-y-2.5">
                {incoming.map((edge) => {
                  const sourcePaper = paperById.get(edge.source);
                  const sourceTrack = sourcePaper
                    ? trackById.get(sourcePaper.track)
                    : undefined;
                  const dotColor = getTrackColor(sourceTrack, isDark);
                  return (
                    <Link
                      key={`${edge.source}-${edge.relation}`}
                      to={`/paper/${edge.source}`}
                      className="group block min-w-0 rounded-lg border border-hairline bg-surface p-3.5 no-underline transition-colors hover:border-accent"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-2 font-editorial text-sm font-semibold text-ink group-hover:text-accent">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: dotColor }}
                            aria-hidden="true"
                          />
                          {sourcePaper
                            ? `${sourcePaper.shortName} (${sourcePaper.year})`
                            : edge.source}
                        </span>
                        <span className="rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                          {EDGE_RELATION_LABELS[edge.relation] ?? edge.relation}
                        </span>
                      </div>
                      <p className="mt-1.5 break-words text-xs leading-relaxed text-ink-secondary">
                        <MathText text={edge.label} />
                      </p>
                    </Link>
                  );
                })}
              </div>
            )}
          </div>

          {/* Outgoing (Downstream) */}
          <div className="min-w-0 space-y-3">
            <h3 className="font-mono text-xs font-semibold tracking-wider text-ink-muted uppercase">
              下游延伸 ({outgoing.length})
            </h3>
            {outgoing.length === 0 ? (
              <p className="rounded-lg border border-dashed border-hairline p-4 text-xs text-ink-muted">
                目前語料庫中尚無直接指向此文獻的後續衍生節點。
              </p>
            ) : (
              <div className="space-y-2.5">
                {outgoing.map((edge) => {
                  const targetPaper = paperById.get(edge.target);
                  const targetTrack = targetPaper
                    ? trackById.get(targetPaper.track)
                    : undefined;
                  const dotColor = getTrackColor(targetTrack, isDark);
                  return (
                    <Link
                      key={`${edge.target}-${edge.relation}`}
                      to={`/paper/${edge.target}`}
                      className="group block min-w-0 rounded-lg border border-hairline bg-surface p-3.5 no-underline transition-colors hover:border-accent"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-2 font-editorial text-sm font-semibold text-ink group-hover:text-accent">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: dotColor }}
                            aria-hidden="true"
                          />
                          {targetPaper
                            ? `${targetPaper.shortName} (${targetPaper.year})`
                            : edge.target}
                        </span>
                        <span className="rounded border border-hairline bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                          {EDGE_RELATION_LABELS[edge.relation] ?? edge.relation}
                        </span>
                      </div>
                      <p className="mt-1.5 break-words text-xs leading-relaxed text-ink-secondary">
                        <MathText text={edge.label} />
                      </p>
                    </Link>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </footer>
    </article>
  );
}

export default PaperDetailPage;
