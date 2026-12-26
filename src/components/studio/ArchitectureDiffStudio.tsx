import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  ArrowLeftRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  Columns2,
  GitCompareArrows,
  Search,
  Sparkles,
  X,
} from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import { KaTeXBlock, MathText } from '../math/KaTeXMath';
import {
  DEEPONET_BASELINE_BLOCKS,
  VanillaDeepONetBlueprint,
} from './VanillaDeepONetBlueprint';
import {
  DeeponetContrastPanel,
  NON_DEEPONET_SCHEMATICS,
  NonDeepONetBlueprint,
  type NonDeepONetFamily,
} from './NonDeepONetBlueprints';
import type {
  BlueprintFamily,
  DeepONetBlockId,
  Paper,
  Track,
} from '../../types/corpus';

export interface ArchitectureDiffStudioProps {
  initialPaperId?: string;
  initialCompareId?: string;
}

const DEFAULT_PAPER_A_ID = 'wang2021pideeponet';
const DEFAULT_PAPER_B_ID = 'lu2022comprehensive';

const FAMILY_LABELS: Record<BlueprintFamily, { label: string; short: string }> = {
  deeponet: { label: 'DeepONet 6-Block', short: 'DeepONet' },
  fno: { label: 'Fourier Neural Operator', short: 'FNO' },
  gno: { label: 'Graph Neural Operator', short: 'GNO' },
  cno: { label: 'Convolutional Neural Operator', short: 'CNO' },
  transformer: { label: 'Transformer Operator', short: 'Transformer' },
  foundation: { label: 'Foundation Operator', short: 'Foundation' },
  interface_solver: {
    label: 'Interface Neural Solver (Precursor)',
    short: 'Interface Solver',
  },
};

const QUICK_PRESETS: Array<{
  label: string;
  paperA: string;
  paperB?: string;
}> = [
  { label: 'PI-DeepONet', paperA: 'wang2021pideeponet' },
  { label: 'POD-DeepONet', paperA: 'lu2022comprehensive' },
  { label: 'FNO', paperA: 'li2021fno' },
  { label: 'Transolver', paperA: 'wu2024transolver' },
  { label: 'ICON', paperA: 'yang2023icon' },
  { label: 'XI-DeepONet', paperA: 'bi2024xideeponet' },
  { label: 'Stokes DCC-PINN', paperA: 'tseng2023stokesdccpinn' },
  {
    label: '對比：PI vs POD',
    paperA: 'wang2021pideeponet',
    paperB: 'lu2022comprehensive',
  },
  {
    label: '對比：DeepONet vs FNO',
    paperA: 'lu2021deeponet',
    paperB: 'li2021fno',
  },
  {
    label: '對比：IONet vs XI-DeepONet',
    paperA: 'wu2024ionet',
    paperB: 'bi2024xideeponet',
  },
];

interface EquationTermMapping {
  targetId: string;
  latex: string;
  roleZh: string;
}

export const EQUATION_TERM_STRIPS: Record<
  BlueprintFamily,
  readonly EquationTermMapping[]
> = {
  deeponet: [
    { targetId: 'input', latex: '$u(x)$', roleZh: '輸入感測' },
    { targetId: 'branch', latex: '$b_k(u)$', roleZh: 'Branch 係數' },
    { targetId: 'geometry', latex: '$y \\in \\Omega$', roleZh: '幾何座標' },
    { targetId: 'trunk', latex: '$\\tau_k(y)$', roleZh: 'Trunk 基底' },
    {
      targetId: 'fusion',
      latex: '$\\sum b_k \\cdot \\tau_k + b_0$',
      roleZh: '內積融合',
    },
    {
      targetId: 'loss',
      latex: '$\\mathcal{L}_{\\text{physics}} / \\mathcal{L}_{\\text{data}}$',
      roleZh: '損失與物理',
    },
  ],
  fno: [
    { targetId: 'lifting', latex: '$P(a)$', roleZh: '升維' },
    { targetId: 'fft', latex: '$\\mathcal{F}(v_t)$', roleZh: 'FFT' },
    {
      targetId: 'spectral_conv',
      latex: '$R_\\phi \\cdot \\mathcal{F} v_t$',
      roleZh: '譜卷積',
    },
    { targetId: 'ifft', latex: '$\\mathcal{F}^{-1}$', roleZh: 'IFFT' },
    { targetId: 'local_skip', latex: '$W v_t(x)$', roleZh: '局部殘差' },
    { targetId: 'projection', latex: '$Q(v_T)$', roleZh: '解場投影' },
  ],
  gno: [
    { targetId: 'graph_build', latex: '$N_r(x)$', roleZh: '鄰域圖' },
    { targetId: 'edge_kernel', latex: '$\\kappa_\\phi(x, y)$', roleZh: '邊核網路' },
    {
      targetId: 'message_passing',
      latex: '$\\frac{1}{|N_r|}\\sum \\kappa_\\phi v_t$',
      roleZh: '積分聚合',
    },
    {
      targetId: 'node_update',
      latex: '$\\sigma(W v_t + \\mathcal{K}_\\phi) \\to Q$',
      roleZh: '節點更新',
    },
  ],
  cno: [
    { targetId: 'cno_lifting', latex: '$P(u)$', roleZh: '帶限升維' },
    { targetId: 'cno_skip', latex: '$\\mathcal{I}_l$', roleZh: '跳躍不變' },
    {
      targetId: 'cno_encoder_decoder',
      latex: '$\\mathcal{D}/\\mathcal{U},\\, \\mathcal{K}_w$',
      roleZh: '多尺度 U-Net',
    },
    {
      targetId: 'cno_antialias',
      latex: '$\\widetilde{\\sigma}_w$',
      roleZh: '防混疊激活',
    },
    { targetId: 'cno_projection', latex: '$Q(v_L)$', roleZh: '輸出投影' },
  ],
  transformer: [
    {
      targetId: 'tokenization',
      latex: '$\\mathbf{x}^0 \\in \\mathbb{R}^{N\\times C}$',
      roleZh: 'Token 化',
    },
    {
      targetId: 'physics_attention',
      latex: '$\\operatorname{Attn}(\\mathbf{z}_{1:M})$',
      roleZh: '算子注意力',
    },
    {
      targetId: 'ffn_operator',
      latex: '$\\operatorname{FFN}(\\operatorname{LN}(\\hat{\\mathbf{x}}))$',
      roleZh: '前饋混合',
    },
    {
      targetId: 'coord_decoding',
      latex: '$\\operatorname{Dec}(y, \\mathbf{x}^L)$',
      roleZh: '座標解碼',
    },
  ],
  foundation: [
    {
      targetId: 'task_prompts',
      latex: '$\\{(c_j, v_j)\\}_{j=1}^K$',
      roleZh: '多 PDE 提示',
    },
    {
      targetId: 'unified_backbone',
      latex: '$\\operatorname{Backbone}_\\Theta(\\mathcal{P}; \\Delta t)$',
      roleZh: '預訓練骨幹',
    },
    {
      targetId: 'readout',
      latex: '$\\hat{v}_q(y)$',
      roleZh: '目標推論',
    },
  ],
  interface_solver: [
    {
      targetId: 'coord_interface',
      latex: '$\\mathbf{x} \\in \\Omega^\\pm, \\Gamma$',
      roleZh: '座標與介面',
    },
    {
      targetId: 'augmentation',
      latex: '$z(\\mathbf{x}) \\in \\{I_\\Omega, |\\phi|, \\sigma_m\\}$',
      roleZh: '特徵擴增',
    },
    {
      targetId: 'subnetworks',
      latex: '$\\mathcal{N}_u, \\mathcal{N}_p$',
      roleZh: '擴增子網路',
    },
    {
      targetId: 'jump_coupling',
      latex: '$[u]_\\Gamma, [\\alpha\\partial_n u]_\\Gamma, [\\boldsymbol{\\sigma}\\cdot\\mathbf{n}]_\\Gamma$',
      roleZh: '跳躍與應力',
    },
    {
      targetId: 'pde_solver',
      latex: '$\\mathcal{L}_{\\text{PDE}} / \\text{MAC}$',
      roleZh: '子域／混合求解',
    },
    {
      targetId: 'operator_bridge',
      latex: '$\\mathcal{G}: (\\phi, f) \\mapsto (u, p)$',
      roleZh: '算子化延伸',
    },
  ],
};

function getTrackAccentColor(track: Track | undefined, isDark: boolean): string {
  if (!track) return isDark ? '#7CB4E8' : '#2B5B84';
  return isDark ? (track.darkColor ?? track.color) : track.color;
}

function getDefaultSelectedBlock(paper: Paper): DeepONetBlockId {
  return paper.architectureDiff.modifiedBlocks[0] ?? 'fusion';
}

function getDefaultSelectedModule(family: NonDeepONetFamily): string {
  return NON_DEEPONET_SCHEMATICS[family].modules[0]?.id ?? '';
}

interface PaperSelectorProps {
  slot: 'a' | 'b';
  label: string;
  selectedPaper: Paper;
  tracks: Track[];
  papers: Paper[];
  isDark: boolean;
  onSelect: (paperId: string) => void;
}

function PaperSelector({
  slot,
  label,
  selectedPaper,
  tracks,
  papers,
  isDark,
  onSelect,
}: PaperSelectorProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const containerRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    searchInputRef.current?.focus();

    const handlePointerDown = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  const trackById = useMemo(
    () => new Map(tracks.map((t) => [t.id, t])),
    [tracks],
  );

  const groupedPapers = useMemo(() => {
    const q = query.trim().toLowerCase();
    const groups: Array<{ track: Track; items: Paper[] }> = [];
    for (const track of tracks) {
      const items = papers
        .filter((p) => p.track === track.id)
        .filter((p) => {
          if (!q) return true;
          const haystack = [
            p.id,
            p.shortName,
            p.title,
            String(p.year),
            p.architectureDiff.baseDiagram,
            track.titleZh,
            track.titleEn,
            ...p.authors,
            ...p.tags,
          ]
            .join(' ')
            .toLowerCase();
          return haystack.includes(q);
        })
        .sort((a, b) => a.year - b.year || a.shortName.localeCompare(b.shortName));
      if (items.length > 0) {
        groups.push({ track, items });
      }
    }
    return groups;
  }, [papers, tracks, query]);

  const selectedTrack = trackById.get(selectedPaper.track);
  const selectedColor = getTrackAccentColor(selectedTrack, isDark);

  return (
    <div ref={containerRef} className="relative min-w-0 flex-1">
      <span className="mb-1 block text-[13px] font-medium text-ink-muted">
        {label}
      </span>
      <button
        type="button"
        data-testid={`paper-selector-${slot}-trigger`}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => {
          setOpen((prev) => !prev);
          setQuery('');
        }}
        className="flex w-full items-center justify-between gap-2 rounded-lg border border-hairline bg-surface px-3 py-2 text-left text-sm transition-colors hover:border-border-strong focus:outline-none focus:ring-2 focus:ring-accent/40"
      >
        <span className="flex min-w-0 items-center gap-2">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ backgroundColor: selectedColor }}
            aria-hidden="true"
          />
          <span className="truncate font-semibold text-ink">
            {selectedPaper.shortName}
          </span>
          <span className="shrink-0 text-[13px] text-ink-muted tabular-nums">
            ({selectedPaper.year})
          </span>
          <span className="hidden shrink-0 rounded bg-subtle px-1.5 py-0.5 text-xs text-ink-secondary sm:inline">
            {FAMILY_LABELS[selectedPaper.architectureDiff.baseDiagram].short}
          </span>
        </span>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-ink-muted transition-transform ${
            open ? 'rotate-180' : ''
          }`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          role="listbox"
          aria-label={`${label} 論文清單`}
          className="absolute left-0 right-0 z-30 mt-1.5 overflow-hidden rounded-xl border border-hairline bg-elevated shadow-lg"
          style={{ boxShadow: 'var(--shadow-modal)' }}
        >
          <div className="flex items-center gap-2 border-b border-hairline bg-subtle/60 px-3 py-2">
            <Search
              className="h-3.5 w-3.5 shrink-0 text-ink-muted"
              aria-hidden="true"
            />
            <input
              ref={searchInputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              data-testid={`paper-selector-${slot}-search`}
              placeholder="搜尋論文簡稱、標題、年份或家族…"
              aria-label={`搜尋 ${label}`}
              className="w-full bg-transparent text-[13px] text-ink placeholder:text-ink-muted focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery('')}
                aria-label="清除搜尋"
                className="text-ink-muted hover:text-ink"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="max-h-72 overflow-y-auto p-1.5">
            {groupedPapers.length === 0 ? (
              <p className="px-3 py-4 text-center text-[13px] text-ink-muted">
                找不到符合「{query}」的論文
              </p>
            ) : (
              groupedPapers.map(({ track, items }) => {
                const trackColor = getTrackAccentColor(track, isDark);
                return (
                  <div key={track.id} className="mb-2 last:mb-0">
                    <div className="flex items-center gap-1.5 px-2 py-1 text-[13px] font-semibold text-ink-muted">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: trackColor }}
                        aria-hidden="true"
                      />
                      <span>{track.titleZh}</span>
                    </div>
                    <div className="space-y-0.5">
                      {items.map((paper) => {
                        const isCurrent = paper.id === selectedPaper.id;
                        return (
                          <button
                            key={paper.id}
                            type="button"
                            role="option"
                            aria-selected={isCurrent}
                            data-testid={`paper-selector-${slot}-option-${paper.id}`}
                            onClick={() => {
                              onSelect(paper.id);
                              setOpen(false);
                            }}
                            className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] transition-colors ${
                              isCurrent
                                ? 'bg-accent font-medium text-white dark:text-slate-950'
                                : 'text-ink hover:bg-subtle'
                            }`}
                          >
                            <span className="flex min-w-0 items-center gap-1.5">
                              {isCurrent ? (
                                <Check className="h-3.5 w-3.5 shrink-0" />
                              ) : (
                                <span className="h-3.5 w-3.5 shrink-0" />
                              )}
                              <span className="truncate font-medium">
                                {paper.shortName}
                              </span>
                              <span
                                className={`shrink-0 text-[13px] tabular-nums ${
                                  isCurrent ? 'opacity-85' : 'text-ink-muted'
                                }`}
                              >
                                {paper.year}
                              </span>
                            </span>
                            <span
                              className={`shrink-0 rounded px-1.5 py-0.5 text-xs ${
                                isCurrent
                                  ? 'bg-black/15 text-current'
                                  : 'bg-subtle text-ink-secondary'
                              }`}
                            >
                              {
                                FAMILY_LABELS[paper.architectureDiff.baseDiagram]
                                  .short
                              }
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}

interface PaperDiffPanelProps {
  slot: 'a' | 'b';
  paper: Paper;
  track: Track | undefined;
  isDark: boolean;
  compact: boolean;
  selectedBlock: DeepONetBlockId;
  onSelectBlock: (blockId: DeepONetBlockId) => void;
  selectedModule: string;
  onSelectModule: (moduleId: string) => void;
}

function PaperDiffPanel({
  slot,
  paper,
  track,
  isDark,
  compact,
  selectedBlock,
  onSelectBlock,
  selectedModule,
  onSelectModule,
}: PaperDiffPanelProps) {
  const trackColor = getTrackAccentColor(track, isDark);
  const { architectureDiff } = paper;
  const isDeepONet = architectureDiff.baseDiagram === 'deeponet';
  const familyInfo = FAMILY_LABELS[architectureDiff.baseDiagram];
  const [hoveredTarget, setHoveredTarget] = useState<string | null>(null);

  const activeTargetId = isDeepONet ? selectedBlock : selectedModule;
  const equationTerms = EQUATION_TERM_STRIPS[architectureDiff.baseDiagram];

  const handleSelectTarget = (targetId: string) => {
    if (isDeepONet) {
      onSelectBlock(targetId as DeepONetBlockId);
    } else {
      onSelectModule(targetId);
    }
  };

  return (
    <article
      data-testid={`studio-panel-${slot}`}
      className="flex flex-col gap-4 rounded-xl border border-hairline bg-surface p-4 sm:p-5"
      style={{ borderTopWidth: '3px', borderTopColor: trackColor }}
    >
      {/* Paper Header */}
      <header className="space-y-2 border-b border-hairline pb-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
          <div className="flex flex-wrap items-center gap-2">
            {compact && (
              <span className="rounded bg-subtle px-1.5 py-0.5 font-semibold text-ink-secondary">
                Paper {slot.toUpperCase()}
              </span>
            )}
            <span
              className="inline-flex items-center gap-1.5 font-medium"
              style={{ color: trackColor }}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: trackColor }}
                aria-hidden="true"
              />
              {track?.titleZh ?? paper.track}
            </span>
            <span className="text-ink-muted">· {familyInfo.label}</span>
            <span className="text-ink-muted tabular-nums">· {paper.year}</span>
          </div>

          <Link
            to={`/paper/${paper.id}`}
            className="inline-flex items-center gap-1 text-[13px] font-medium text-accent transition-colors hover:text-accent-hover"
          >
            閱讀深度解析
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>

        <div>
          <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
            {paper.shortName}
          </h2>
          <p className="mt-0.5 text-[13px] text-ink-muted">{paper.title}</p>
        </div>

        <p className="text-sm leading-relaxed text-ink-secondary">
          <MathText text={paper.summary} />
        </p>
      </header>

      {/* Interactive Equation ↔ Diagram Bidirectional Term Strip */}
      <div
        data-testid="equation-term-strip"
        role="group"
        aria-label="公式符號與架構模組雙向聯動"
        className="flex flex-wrap items-center gap-1.5 rounded-lg bg-subtle/60 px-3 py-2"
      >
        <span className="mr-1 text-[13px] font-medium text-ink-muted">
          符號 ↔ 模組：
        </span>
        {equationTerms.map((term) => {
          const isSelected = activeTargetId === term.targetId;
          const isHovered = hoveredTarget === term.targetId;
          const isActive = isSelected || isHovered;
          return (
            <button
              key={term.targetId}
              type="button"
              data-testid={`eq-term-${term.targetId}`}
              data-target-id={term.targetId}
              data-active={isActive ? 'true' : 'false'}
              aria-label={`${term.roleZh} (${term.targetId})`}
              aria-pressed={isSelected}
              onClick={() => handleSelectTarget(term.targetId)}
              onMouseEnter={() => setHoveredTarget(term.targetId)}
              onMouseLeave={() => setHoveredTarget(null)}
              style={
                isActive
                  ? {
                      borderColor: trackColor,
                      backgroundColor: `${trackColor}18`,
                    }
                  : undefined
              }
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[13px] transition-colors ${
                isActive
                  ? 'font-semibold text-ink'
                  : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              <span className="text-ink" aria-hidden="true">
                <MathText text={term.latex} />
              </span>
              <span className="text-xs text-ink-muted">{term.roleZh}</span>
            </button>
          );
        })}
      </div>

      {/* Interactive Blueprint (DeepONet 6-Block OR 1 of 5 Non-DeepONet Schematics) */}
      {isDeepONet ? (
        <VanillaDeepONetBlueprint
          paper={paper}
          trackColor={trackColor}
          selectedBlock={selectedBlock}
          onSelectBlock={onSelectBlock}
          hoveredBlock={hoveredTarget as DeepONetBlockId | null}
          onHoverBlock={setHoveredTarget}
          compact={compact}
        />
      ) : (
        <NonDeepONetBlueprint
          family={architectureDiff.baseDiagram as NonDeepONetFamily}
          paper={paper}
          trackColor={trackColor}
          selectedModule={selectedModule}
          onSelectModule={onSelectModule}
          hoveredModule={hoveredTarget}
          onHoverModule={setHoveredTarget}
          compact={compact}
        />
      )}

      {/* Vanilla vs Variant KaTeX Formula Diff */}
      <section
        data-testid="formula-diff-card"
        aria-label={`${paper.shortName} 公式對比`}
        className="border-t border-hairline pt-4"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-ink-secondary">
            <Sparkles
              className="h-3.5 w-3.5"
              style={{ color: trackColor }}
              aria-hidden="true"
            />
            Vanilla DeepONet vs. {paper.shortName} 公式對比
          </span>
        </div>

        <div
          className={`grid gap-3 ${
            compact ? 'grid-cols-1' : 'grid-cols-1 lg:grid-cols-2'
          }`}
        >
          <div className="rounded-lg bg-subtle/60 p-3.5">
            <div className="mb-1.5 text-[13px] font-medium text-ink-muted">
              Baseline · Vanilla DeepONet
            </div>
            <KaTeXBlock math={architectureDiff.vanillaFormula} />
          </div>

          <div
            className="rounded-lg bg-subtle/60 p-3.5"
            style={{ borderLeftWidth: '3px', borderLeftColor: trackColor }}
          >
            <div
              className="mb-1.5 text-[13px] font-semibold"
              style={{ color: trackColor }}
            >
              {isDeepONet ? 'Variant' : 'Operator'} · {paper.shortName}
            </div>
            <KaTeXBlock math={architectureDiff.variantFormula} />
          </div>
        </div>
      </section>

      {/* DeepONet-base theory papers that also provide a deeponetContrast (e.g. kovachki2023neural) */}
      {isDeepONet && architectureDiff.deeponetContrast && (
        <DeeponetContrastPanel
          paper={paper}
          contrast={architectureDiff.deeponetContrast}
          trackColor={trackColor}
          compact={compact}
        />
      )}
    </article>
  );
}

function CompareDiffSummary({
  paperA,
  paperB,
  colorA,
  colorB,
}: {
  paperA: Paper;
  paperB: Paper;
  colorA: string;
  colorB: string;
}) {
  const bothDeepONet =
    paperA.architectureDiff.baseDiagram === 'deeponet' &&
    paperB.architectureDiff.baseDiagram === 'deeponet';

  const setA = new Set(paperA.architectureDiff.modifiedBlocks);
  const setB = new Set(paperB.architectureDiff.modifiedBlocks);
  const sharedBlocks = paperA.architectureDiff.modifiedBlocks.filter((b) =>
    setB.has(b),
  );
  const onlyABlocks = paperA.architectureDiff.modifiedBlocks.filter(
    (b) => !setB.has(b),
  );
  const onlyBBlocks = paperB.architectureDiff.modifiedBlocks.filter(
    (b) => !setA.has(b),
  );

  const formatBlockList = (blocks: DeepONetBlockId[]) =>
    blocks.length > 0
      ? blocks.map((b) => DEEPONET_BASELINE_BLOCKS[b].zhLabel).join('、')
      : '無';

  const formatCapabilities = (paper: Paper) => {
    const caps: string[] = [];
    if (paper.matrixAttributes.physicsInformed) caps.push('物理約束');
    if (paper.matrixAttributes.multiInput) caps.push('多輸入');
    if (paper.matrixAttributes.uqSupport) caps.push('UQ 不確定性');
    return caps.length > 0 ? caps.join(' · ') : '標準單輸入監督';
  };

  return (
    <section
      data-testid="compare-diff-summary"
      className="border-t border-hairline pt-6"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitCompareArrows
            className="h-4 w-4 text-accent"
            aria-hidden="true"
          />
          <h3 className="font-editorial text-lg font-semibold text-ink">
            雙篇結構化差異摘要
          </h3>
        </div>
        <span className="text-[13px] text-ink-muted">
          {paperA.shortName} vs. {paperB.shortName}
        </span>
      </div>

      {bothDeepONet && (
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-lg bg-subtle/60 p-3.5">
            <div className="text-[13px] font-medium text-ink-muted tabular-nums">
              共同改動模組 ({sharedBlocks.length})
            </div>
            <p className="mt-1 text-sm font-medium text-ink">
              {formatBlockList(sharedBlocks)}
            </p>
          </div>
          <div
            className="rounded-lg bg-subtle/60 p-3.5"
            style={{ borderLeftWidth: '3px', borderLeftColor: colorA }}
          >
            <div className="text-[13px] font-medium text-ink-muted tabular-nums">
              僅 {paperA.shortName} 改動 ({onlyABlocks.length})
            </div>
            <p className="mt-1 text-sm font-medium text-ink">
              {formatBlockList(onlyABlocks)}
            </p>
          </div>
          <div
            className="rounded-lg bg-subtle/60 p-3.5"
            style={{ borderLeftWidth: '3px', borderLeftColor: colorB }}
          >
            <div className="text-[13px] font-medium text-ink-muted tabular-nums">
              僅 {paperB.shortName} 改動 ({onlyBBlocks.length})
            </div>
            <p className="mt-1 text-sm font-medium text-ink">
              {formatBlockList(onlyBBlocks)}
            </p>
          </div>
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="booktabs-table text-[13px] sm:text-sm">
          <thead>
            <tr>
              <th className="w-36 font-semibold text-ink-muted">比較維度</th>
              <th className="font-semibold text-ink tabular-nums">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: colorA }}
                    aria-hidden="true"
                  />
                  {paperA.shortName} ({paperA.year})
                </span>
              </th>
              <th className="font-semibold text-ink tabular-nums">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: colorB }}
                    aria-hidden="true"
                  />
                  {paperB.shortName} ({paperB.year})
                </span>
              </th>
            </tr>
          </thead>
          <tbody className="text-ink-secondary">
            <tr>
              <td className="font-medium text-ink">架構藍圖</td>
              <td>
                {FAMILY_LABELS[paperA.architectureDiff.baseDiagram].label}
              </td>
              <td>
                {FAMILY_LABELS[paperB.architectureDiff.baseDiagram].label}
              </td>
            </tr>
            <tr>
              <td className="font-medium text-ink">輸入表示</td>
              <td>
                <MathText text={paperA.matrixAttributes.inputRepresentation} />
              </td>
              <td>
                <MathText text={paperB.matrixAttributes.inputRepresentation} />
              </td>
            </tr>
            <tr>
              <td className="font-medium text-ink">離散無關性</td>
              <td className="tabular-nums">
                {paperA.matrixAttributes.discretizationInvariant}
              </td>
              <td className="tabular-nums">
                {paperB.matrixAttributes.discretizationInvariant}
              </td>
            </tr>
            <tr>
              <td className="font-medium text-ink">複雜幾何支援</td>
              <td className="tabular-nums">
                {paperA.matrixAttributes.complexGeometry}
              </td>
              <td className="tabular-nums">
                {paperB.matrixAttributes.complexGeometry}
              </td>
            </tr>
            <tr>
              <td className="font-medium text-ink">能力標記</td>
              <td>{formatCapabilities(paperA)}</td>
              <td>{formatCapabilities(paperB)}</td>
            </tr>
            <tr>
              <td className="font-medium text-ink">資料需求</td>
              <td>{paperA.matrixAttributes.dataRequirement}</td>
              <td>{paperB.matrixAttributes.dataRequirement}</td>
            </tr>
            <tr>
              <td className="font-medium text-ink">計算複雜度</td>
              <td className="tabular-nums">
                <MathText text={paperA.matrixAttributes.complexity} />
              </td>
              <td className="tabular-nums">
                <MathText text={paperB.matrixAttributes.complexity} />
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function ArchitectureDiffStudio({
  initialPaperId,
  initialCompareId,
}: ArchitectureDiffStudioProps) {
  const { corpus, paperById, trackById } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const [searchParams, setSearchParams] = useSearchParams();

  const resolveValidPaperId = useCallback(
    (candidate: string | null | undefined, fallbackId: string): string => {
      if (candidate && paperById.has(candidate)) {
        return candidate;
      }
      if (paperById.has(fallbackId)) {
        return fallbackId;
      }
      return corpus.papers[0]?.id ?? '';
    },
    [corpus.papers, paperById],
  );

  const urlPaperParam = searchParams.get('paper');
  const urlCompareParam = searchParams.get('compare');

  const [paperAId, setPaperAId] = useState<string>(() =>
    resolveValidPaperId(urlPaperParam ?? initialPaperId, DEFAULT_PAPER_A_ID),
  );
  const [compareMode, setCompareMode] = useState<boolean>(() => {
    const candidate = urlCompareParam ?? initialCompareId;
    return Boolean(candidate && paperById.has(candidate));
  });
  const [paperBId, setPaperBId] = useState<string>(() => {
    const candidate = urlCompareParam ?? initialCompareId;
    const fallback =
      (urlPaperParam ?? initialPaperId ?? DEFAULT_PAPER_A_ID) ===
      DEFAULT_PAPER_B_ID
        ? DEFAULT_PAPER_A_ID
        : DEFAULT_PAPER_B_ID;
    return resolveValidPaperId(candidate, fallback);
  });

  const prevUrlPaperRef = useRef<string | null>(urlPaperParam);
  const prevUrlCompareRef = useRef<string | null>(urlCompareParam);

  // Sync from external URL search param navigations (e.g., deep links or browser Back/Forward)
  useEffect(() => {
    if (urlPaperParam !== prevUrlPaperRef.current) {
      prevUrlPaperRef.current = urlPaperParam;
      if (urlPaperParam && paperById.has(urlPaperParam)) {
        setPaperAId(urlPaperParam);
      }
    }
  }, [urlPaperParam, paperById]);

  useEffect(() => {
    if (urlCompareParam !== prevUrlCompareRef.current) {
      prevUrlCompareRef.current = urlCompareParam;
      if (urlCompareParam && paperById.has(urlCompareParam)) {
        setCompareMode(true);
        setPaperBId(urlCompareParam);
      } else if (urlCompareParam === null) {
        setCompareMode(false);
      }
    }
  }, [urlCompareParam, paperById]);

  const paperA = paperById.get(paperAId) ?? corpus.papers[0];
  const paperB = paperById.get(paperBId) ?? corpus.papers[1] ?? corpus.papers[0];

  // Track active interactive selection per panel, keyed by paper id so switching papers resets cleanly
  const [selectionA, setSelectionA] = useState<{
    paperId: string;
    block: DeepONetBlockId;
    module: string;
  }>(() => ({
    paperId: paperA.id,
    block: getDefaultSelectedBlock(paperA),
    module:
      paperA.architectureDiff.baseDiagram === 'deeponet'
        ? ''
        : getDefaultSelectedModule(
            paperA.architectureDiff.baseDiagram as NonDeepONetFamily,
          ),
  }));

  const [selectionB, setSelectionB] = useState<{
    paperId: string;
    block: DeepONetBlockId;
    module: string;
  }>(() => ({
    paperId: paperB.id,
    block: getDefaultSelectedBlock(paperB),
    module:
      paperB.architectureDiff.baseDiagram === 'deeponet'
        ? ''
        : getDefaultSelectedModule(
            paperB.architectureDiff.baseDiagram as NonDeepONetFamily,
          ),
  }));

  const activeBlockA =
    selectionA.paperId === paperA.id
      ? selectionA.block
      : getDefaultSelectedBlock(paperA);
  const activeModuleA =
    selectionA.paperId === paperA.id && selectionA.module
      ? selectionA.module
      : paperA.architectureDiff.baseDiagram === 'deeponet'
        ? ''
        : getDefaultSelectedModule(
            paperA.architectureDiff.baseDiagram as NonDeepONetFamily,
          );

  const activeBlockB =
    selectionB.paperId === paperB.id
      ? selectionB.block
      : getDefaultSelectedBlock(paperB);
  const activeModuleB =
    selectionB.paperId === paperB.id && selectionB.module
      ? selectionB.module
      : paperB.architectureDiff.baseDiagram === 'deeponet'
        ? ''
        : getDefaultSelectedModule(
            paperB.architectureDiff.baseDiagram as NonDeepONetFamily,
          );

  const syncUrlParams = useCallback(
    (nextA: string, nextCompare: boolean, nextB: string) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set('paper', nextA);
          if (nextCompare) {
            next.set('compare', nextB);
          } else {
            next.delete('compare');
          }
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const handleSelectPaperA = (nextId: string) => {
    setPaperAId(nextId);
    syncUrlParams(nextId, compareMode, paperBId);
  };

  const handleSelectPaperB = (nextId: string) => {
    setPaperBId(nextId);
    syncUrlParams(paperAId, true, nextId);
  };

  const handleToggleCompare = () => {
    const nextCompare = !compareMode;
    let nextB = paperBId;
    if (nextCompare && nextB === paperAId) {
      nextB =
        paperAId === DEFAULT_PAPER_B_ID
          ? DEFAULT_PAPER_A_ID
          : DEFAULT_PAPER_B_ID;
      setPaperBId(nextB);
    }
    setCompareMode(nextCompare);
    syncUrlParams(paperAId, nextCompare, nextB);
  };

  const handleSwapPapers = () => {
    const nextA = paperBId;
    const nextB = paperAId;
    setPaperAId(nextA);
    setPaperBId(nextB);
    syncUrlParams(nextA, compareMode, nextB);
  };

  const handleApplyPreset = (presetA: string, presetB?: string) => {
    const validA = resolveValidPaperId(presetA, DEFAULT_PAPER_A_ID);
    const nextCompare = Boolean(presetB && paperById.has(presetB));
    const validB = nextCompare
      ? resolveValidPaperId(presetB, DEFAULT_PAPER_B_ID)
      : paperBId;

    setPaperAId(validA);
    setCompareMode(nextCompare);
    if (nextCompare) {
      setPaperBId(validB);
    }
    syncUrlParams(validA, nextCompare, validB);
  };

  const trackA = trackById.get(paperA.track);
  const trackB = trackById.get(paperB.track);
  const colorA = getTrackAccentColor(trackA, isDark);
  const colorB = getTrackAccentColor(trackB, isDark);

  return (
    <div className="space-y-5">
      {/* Flat Control Toolbar */}
      <section className="space-y-3 border-b border-hairline pb-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end">
          <PaperSelector
            slot="a"
            label={compareMode ? 'Paper A（主分析架構）' : '選擇拆解架構（Paper A）'}
            selectedPaper={paperA}
            tracks={corpus.tracks}
            papers={corpus.papers}
            isDark={isDark}
            onSelect={handleSelectPaperA}
          />

          <div className="flex flex-wrap items-center gap-2 lg:pb-0.5">
            <button
              type="button"
              onClick={handleToggleCompare}
              aria-pressed={compareMode}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-2 text-[13px] font-medium transition-colors ${
                compareMode
                  ? 'border-accent bg-accent text-white dark:text-slate-950'
                  : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle'
              }`}
            >
              <Columns2 className="h-4 w-4" aria-hidden="true" />
              雙篇並排對比（Compare Mode）
            </button>

            {compareMode && (
              <button
                type="button"
                onClick={handleSwapPapers}
                aria-label="對調 Paper A 與 Paper B"
                title="對調 A ↔ B"
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2.5 py-2 text-[13px] font-medium text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
              >
                <ArrowLeftRight className="h-4 w-4" aria-hidden="true" />
                <span className="hidden sm:inline">對調</span>
              </button>
            )}
          </div>

          {compareMode && (
            <PaperSelector
              slot="b"
              label="Paper B（對照架構）"
              selectedPaper={paperB}
              tracks={corpus.tracks}
              papers={corpus.papers}
              isDark={isDark}
              onSelect={handleSelectPaperB}
            />
          )}
        </div>

        {/* Quick-Pick Representative Presets */}
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          <span className="mr-1 text-[13px] text-ink-muted">快速範例：</span>
          {QUICK_PRESETS.map((preset) => {
            const isActive = preset.paperB
              ? compareMode &&
                paperA.id === preset.paperA &&
                paperB.id === preset.paperB
              : !compareMode && paperA.id === preset.paperA;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => handleApplyPreset(preset.paperA, preset.paperB)}
                className={`rounded-full border px-2.5 py-0.5 text-[13px] transition-colors ${
                  isActive
                    ? 'border-accent bg-accent font-medium text-white dark:text-slate-950'
                    : 'border-hairline bg-subtle/60 text-ink-secondary hover:border-border-strong hover:text-ink'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </section>

      {/* Main Blueprint Stage (Single OR Side-by-Side) */}
      <div
        className={`grid gap-5 ${
          compareMode ? 'grid-cols-1 xl:grid-cols-2' : 'grid-cols-1'
        }`}
      >
        <PaperDiffPanel
          slot="a"
          paper={paperA}
          track={trackA}
          isDark={isDark}
          compact={compareMode}
          selectedBlock={activeBlockA}
          onSelectBlock={(block) =>
            setSelectionA({
              paperId: paperA.id,
              block,
              module: activeModuleA,
            })
          }
          selectedModule={activeModuleA}
          onSelectModule={(module) =>
            setSelectionA({
              paperId: paperA.id,
              block: activeBlockA,
              module,
            })
          }
        />

        {compareMode && (
          <PaperDiffPanel
            slot="b"
            paper={paperB}
            track={trackB}
            isDark={isDark}
            compact
            selectedBlock={activeBlockB}
            onSelectBlock={(block) =>
              setSelectionB({
                paperId: paperB.id,
                block,
                module: activeModuleB,
              })
            }
            selectedModule={activeModuleB}
            onSelectModule={(module) =>
              setSelectionB({
                paperId: paperB.id,
                block: activeBlockB,
                module,
              })
            }
          />
        )}
      </div>

      {/* Structured Side-by-Side Comparison Summary */}
      {compareMode && (
        <CompareDiffSummary
          paperA={paperA}
          paperB={paperB}
          colorA={colorA}
          colorB={colorB}
        />
      )}
    </div>
  );
}

export default ArchitectureDiffStudio;
