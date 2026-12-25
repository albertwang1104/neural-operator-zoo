import { useId, type KeyboardEvent } from 'react';
import { Info, Layers, Sparkles } from 'lucide-react';
import { KaTeXBlock, MathText } from '../math/KaTeXMath';
import {
  DEEPONET_BLOCK_IDS,
  type BlockChangeType,
  type DeepONetBlockId,
  type Paper,
} from '../../types/corpus';
import { SVG_TEXT_HALO_PROPS, renderSvgMathSpans } from './svgMathText';

export interface VanillaDeepONetBlueprintProps {
  paper: Paper;
  trackColor: string;
  selectedBlock: DeepONetBlockId | null;
  onSelectBlock: (blockId: DeepONetBlockId) => void;
  hoveredBlock?: DeepONetBlockId | null;
  onHoverBlock?: (blockId: DeepONetBlockId | null) => void;
  compact?: boolean;
}

export interface DeepONetBaselineBlockInfo {
  id: DeepONetBlockId;
  shortLabel: string;
  zhLabel: string;
  subLabel: string;
  baselineRole: string;
  baselineEquation: string;
  box: { x: number; y: number; w: number; h: number };
}

export const DEEPONET_BASELINE_BLOCKS: Record<
  DeepONetBlockId,
  DeepONetBaselineBlockInfo
> = {
  input: {
    id: 'input',
    shortLabel: 'Input Sensors',
    zhLabel: '輸入感測點',
    subLabel: 'u(x₁), …, u(xₘ)',
    baselineRole:
      '基準保留（未改動）：於固定感測點 $\\{x_1, \\dots, x_m\\}$ 離散採樣輸入函數 $u$，形成有限維向量 $\\mathbf{u} \\in \\mathbb{R}^m$ 送入 Branch 網路。',
    baselineEquation:
      '\\mathbf{u} = \\big[u(x_1),\\, u(x_2),\\, \\dots,\\, u(x_m)\\big]^\\top \\in \\mathbb{R}^m',
    box: { x: 24, y: 46, w: 176, h: 86 },
  },
  branch: {
    id: 'branch',
    shortLabel: 'Branch Net',
    zhLabel: 'Branch 網路',
    subLabel: 'b₁(u), …, bₚ(u)',
    baselineRole:
      '基準保留（未改動）：以標準前饋網路（MLP/CNN）將感測向量 $\\mathbf{u}$ 編碼為 $p$ 維基底展開係數 $\\mathbf{b}(u) \\in \\mathbb{R}^p$。',
    baselineEquation:
      '\\mathbf{b}(u) = \\big[b_1(u),\\, \\dots,\\, b_p(u)\\big]^\\top = \\operatorname{Branch}_\\theta(\\mathbf{u})',
    box: { x: 256, y: 46, w: 186, h: 86 },
  },
  geometry: {
    id: 'geometry',
    shortLabel: 'Geometry',
    zhLabel: '幾何域與查詢座標',
    subLabel: 'y ∈ Ω, ∂Ω',
    baselineRole:
      '基準保留（未改動）：直接以歐氏空間單點查詢座標 $y \\in \\Omega \\subset \\mathbb{R}^d$ 作為輸入，未引入額外幾何編碼、符號距離場（SDF）或流形微分算子。',
    baselineEquation: 'y \\in \\Omega \\subset \\mathbb{R}^d',
    box: { x: 24, y: 172, w: 176, h: 86 },
  },
  trunk: {
    id: 'trunk',
    shortLabel: 'Trunk Net',
    zhLabel: 'Trunk 網路',
    subLabel: 'τ₁(y), …, τₚ(y)',
    baselineRole:
      '基準保留（未改動）：以全連接 MLP 接收查詢座標 $y$ 並輸出 $p$ 個可學習連續空間基底函數 $\\boldsymbol{\\tau}(y) \\in \\mathbb{R}^p$。',
    baselineEquation:
      '\\boldsymbol{\\tau}(y) = \\big[\\tau_1(y),\\, \\dots,\\, \\tau_p(y)\\big]^\\top = \\operatorname{Trunk}_\\theta(y)',
    box: { x: 256, y: 172, w: 186, h: 86 },
  },
  fusion: {
    id: 'fusion',
    shortLabel: 'Fusion',
    zhLabel: '特徵融合 / 內積',
    subLabel: '∑ bₖ(u) τₖ(y) + b₀',
    baselineRole:
      '基準保留（未改動）：於末層對 Branch 係數與 Trunk 基底執行靜態線性內積並加上常數偏置 $b_0$，將算子輸出展開於 $p$ 維線性子空間。',
    baselineEquation:
      '\\mathcal{G}_\\theta(u)(y) = \\sum_{k=1}^{p} b_k(u)\\,\\tau_k(y) + b_0',
    box: { x: 500, y: 108, w: 158, h: 92 },
  },
  loss: {
    id: 'loss',
    shortLabel: 'Loss / Objective',
    zhLabel: '損失函數 / 物理約束',
    subLabel: 'ℒ_{data}(G_{θ}(u)(y), G(u)(y))',
    baselineRole:
      '基準保留（未改動）：純資料驅動的均方誤差（MSE）監督損失，於成對觀測三元組 $(u^{(i)}, y_j, G(u^{(i)})(y_j))$ 上最小化預測殘差。',
    baselineEquation:
      '\\mathcal{L}_{\\text{data}}(\\theta) = \\frac{1}{NQ}\\sum_{i=1}^{N}\\sum_{j=1}^{Q}\\left|\\mathcal{G}_\\theta(u^{(i)})(y_j) - \\mathcal{G}(u^{(i)})(y_j)\\right|^2',
    box: { x: 256, y: 298, w: 402, h: 76 },
  },
};

const CHANGE_BADGE_STYLE: Record<
  BlockChangeType,
  {
    en: string;
    zh: string;
    svgFill: string;
    svgText: string;
    pillClass: string;
  }
> = {
  added: {
    en: 'Added',
    zh: '新增',
    svgFill: '#15803D',
    svgText: '#FFFFFF',
    pillClass:
      'border-emerald-600/35 bg-emerald-500/10 text-emerald-800 dark:text-emerald-300',
  },
  modified: {
    en: 'Modified',
    zh: '改動',
    svgFill: '#B45309',
    svgText: '#FFFFFF',
    pillClass:
      'border-amber-600/35 bg-amber-500/10 text-amber-800 dark:text-amber-300',
  },
  replaced: {
    en: 'Replaced',
    zh: '替換',
    svgFill: '#BE123C',
    svgText: '#FFFFFF',
    pillClass:
      'border-rose-600/35 bg-rose-500/10 text-rose-800 dark:text-rose-300',
  },
};

export function VanillaDeepONetBlueprint({
  paper,
  trackColor,
  selectedBlock,
  onSelectBlock,
  hoveredBlock = null,
  onHoverBlock,
  compact = false,
}: VanillaDeepONetBlueprintProps) {
  const rawUid = useId();
  const uid = rawUid.replace(/[^a-zA-Z0-9_-]/g, '');
  const arrowNeutralId = `dn-arrow-neutral-${uid}`;
  const arrowAccentId = `dn-arrow-accent-${uid}`;
  const dotGridId = `dn-grid-${uid}`;

  const { architectureDiff } = paper;
  const modifiedSet = new Set<DeepONetBlockId>(architectureDiff.modifiedBlocks);

  const isBlockModified = (blockId: DeepONetBlockId): boolean =>
    modifiedSet.has(blockId) || Boolean(architectureDiff.blockAnnotations[blockId]);

  const getChangeType = (blockId: DeepONetBlockId): BlockChangeType | null => {
    const ann = architectureDiff.blockAnnotations[blockId];
    if (ann) return ann.changeType;
    if (modifiedSet.has(blockId)) return 'modified';
    return null;
  };

  const handleKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    blockId: DeepONetBlockId,
  ) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectBlock(blockId);
    }
  };

  const activeBlockId: DeepONetBlockId =
    selectedBlock ?? architectureDiff.modifiedBlocks[0] ?? 'fusion';
  const activeBaseline = DEEPONET_BASELINE_BLOCKS[activeBlockId];
  const activeAnnotation = architectureDiff.blockAnnotations[activeBlockId];
  const activeChangeType = getChangeType(activeBlockId);

  // Determine which signal paths carry architectural diffs
  const inputToBranchActive =
    isBlockModified('input') || isBlockModified('branch');
  const branchToFusionActive =
    isBlockModified('branch') || isBlockModified('fusion');
  const geomToTrunkActive =
    isBlockModified('geometry') || isBlockModified('trunk');
  const trunkToFusionActive =
    isBlockModified('trunk') || isBlockModified('fusion');
  const fusionToOutputActive = isBlockModified('fusion');
  const lossActive = isBlockModified('loss');

  return (
    <div className="space-y-3">
      {/* Legend & Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium text-ink-secondary">
            <Layers className="h-3.5 w-3.5" aria-hidden="true" />
            DeepONet 6-Block Blueprint
          </span>
          {architectureDiff.isBaselineOrTheory ? (
            <span className="text-[13px] font-medium text-ink-muted">
              · 基準架構 / 理論框架
            </span>
          ) : (
            <span
              className="rounded-full px-2 py-0.5 text-[13px] font-medium tabular-nums"
              style={{
                backgroundColor: `${trackColor}1a`,
                color: trackColor,
                border: `1px solid ${trackColor}44`,
              }}
            >
              {architectureDiff.modifiedBlocks.length} / 6 模組改動
            </span>
          )}
        </div>

        <div
          className="flex flex-wrap items-center gap-2.5 text-[13px] text-ink-muted"
          aria-label="變更類型圖例"
        >
          <span className="inline-flex items-center gap-1">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: CHANGE_BADGE_STYLE.added.svgFill }}
            />
            Added 新增
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: CHANGE_BADGE_STYLE.modified.svgFill }}
            />
            Modified 改動
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: CHANGE_BADGE_STYLE.replaced.svgFill }}
            />
            Replaced 替換
          </span>
        </div>
      </div>

      {/* Interactive Distill-style 6-Block SVG (horizontally scrollable on 390px mobile) */}
      <div
        data-testid="blueprint-scroll-container"
        className="overflow-x-auto rounded-xl border border-hairline bg-subtle/60 p-2 sm:p-3"
      >
        <svg
          viewBox="0 0 820 398"
          className="h-auto w-full min-w-[640px] select-none"
          role="group"
          aria-label={`${paper.shortName} DeepONet 6-block architecture diff schematic`}
          data-blueprint="deeponet"
        >
          <defs>
            <pattern
              id={dotGridId}
              width="20"
              height="20"
              patternUnits="userSpaceOnUse"
            >
              <circle
                cx="1.5"
                cy="1.5"
                r="0.9"
                fill="var(--border-strong)"
                fillOpacity="0.45"
              />
            </pattern>
            <marker
              id={arrowNeutralId}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--ink-muted)" />
            </marker>
            <marker
              id={arrowAccentId}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={trackColor} />
            </marker>
          </defs>

          {/* Subtle academic graph-paper dot background */}
          <rect
            x="4"
            y="4"
            width="812"
            height="390"
            rx="12"
            fill="var(--bg-canvas)"
            stroke="var(--border-hairline)"
            strokeWidth="1"
          />
          <rect
            x="4"
            y="4"
            width="812"
            height="390"
            rx="12"
            fill={`url(#${dotGridId})`}
          />

          {/* Track section captions */}
          <text
            x="28"
            y="26"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            letterSpacing="0.06em"
            {...SVG_TEXT_HALO_PROPS}
          >
            INPUT FUNCTION PATHWAY (BRANCH)
          </text>
          <text
            x="28"
            y="154"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            letterSpacing="0.06em"
            {...SVG_TEXT_HALO_PROPS}
          >
            QUERY COORDINATE &amp; DOMAIN PATHWAY (TRUNK)
          </text>

          {/* Signal Flow Connectors */}
          {/* 1. input -> branch */}
          <path
            d="M 200 89 L 248 89"
            fill="none"
            stroke={inputToBranchActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={inputToBranchActive ? 2 : 1.5}
            markerEnd={`url(#${inputToBranchActive ? arrowAccentId : arrowNeutralId})`}
          />
          {inputToBranchActive && (
            <path
              d="M 200 89 L 248 89"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 2. geometry -> trunk */}
          <path
            d="M 200 215 L 248 215"
            fill="none"
            stroke={geomToTrunkActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={geomToTrunkActive ? 2 : 1.5}
            markerEnd={`url(#${geomToTrunkActive ? arrowAccentId : arrowNeutralId})`}
          />
          {geomToTrunkActive && (
            <path
              d="M 200 215 L 248 215"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 3. branch -> fusion */}
          <path
            d="M 442 89 C 474 89, 472 140, 493 140"
            fill="none"
            stroke={branchToFusionActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={branchToFusionActive ? 2 : 1.5}
            markerEnd={`url(#${branchToFusionActive ? arrowAccentId : arrowNeutralId})`}
          />
          {branchToFusionActive && (
            <path
              d="M 442 89 C 474 89, 472 140, 493 140"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 4. trunk -> fusion */}
          <path
            d="M 442 215 C 474 215, 472 168, 493 168"
            fill="none"
            stroke={trunkToFusionActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={trunkToFusionActive ? 2 : 1.5}
            markerEnd={`url(#${trunkToFusionActive ? arrowAccentId : arrowNeutralId})`}
          />
          {trunkToFusionActive && (
            <path
              d="M 442 215 C 474 215, 472 168, 493 168"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 5. fusion -> output */}
          <path
            d="M 658 154 L 693 154"
            fill="none"
            stroke={fusionToOutputActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={fusionToOutputActive ? 2 : 1.5}
            markerEnd={`url(#${fusionToOutputActive ? arrowAccentId : arrowNeutralId})`}
          />
          {fusionToOutputActive && (
            <path
              d="M 658 154 L 693 154"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 6. Output -> Loss residual evaluation feedback */}
          <path
            d="M 748 190 L 748 336 L 666 336"
            fill="none"
            stroke={lossActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={lossActive ? 2 : 1.4}
            strokeDasharray={lossActive ? undefined : '4 4'}
            markerEnd={`url(#${lossActive ? arrowAccentId : arrowNeutralId})`}
          />
          {lossActive && (
            <path
              d="M 748 190 L 748 336 L 666 336"
              fill="none"
              stroke={trackColor}
              strokeWidth="2.4"
              className="studio-signal-flow"
            />
          )}

          {/* 7. Autograd / gradient feedback from Loss to Trunk */}
          <path
            d="M 349 298 L 349 266"
            fill="none"
            stroke={lossActive ? trackColor : 'var(--border-strong)'}
            strokeWidth={lossActive ? 1.8 : 1.25}
            strokeDasharray="3 3"
            markerEnd={`url(#${lossActive ? arrowAccentId : arrowNeutralId})`}
          />
          <text
            x="358"
            y="283"
            fill={lossActive ? trackColor : 'var(--ink-muted)'}
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            {renderSvgMathSpans('∇_{θ} / ∂y autograd')}
          </text>

          {/* Terminal Output Node G_θ(u)(y) */}
          <g aria-label="Operator Output G(u)(y)">
            <rect
              x="700"
              y="118"
              width="96"
              height="72"
              rx="10"
              fill="var(--bg-subtle)"
              stroke="var(--border-strong)"
              strokeWidth="1.4"
              strokeDasharray="3 2"
            />
            <text
              x="748"
              y="142"
              textAnchor="middle"
              fill="var(--ink-muted)"
              fontSize="10"
              fontFamily="var(--font-mono)"
            >
              OUTPUT
            </text>
            <text
              x="748"
              y="164"
              textAnchor="middle"
              fill="var(--ink-primary)"
              fontSize="13.5"
              fontWeight="600"
              fontFamily="var(--font-serif)"
            >
              {renderSvgMathSpans('G_{θ}(u)(y)')}
            </text>
            <text
              x="748"
              y="180"
              textAnchor="middle"
              fill="var(--ink-secondary)"
              fontSize="10"
            >
              連續解場預測
            </text>
          </g>

          {/* 6 Interactive Semantic DeepONet Blocks */}
          {DEEPONET_BLOCK_IDS.map((blockId) => {
            const info = DEEPONET_BASELINE_BLOCKS[blockId];
            const { x, y, w, h } = info.box;
            const modified = isBlockModified(blockId);
            const changeType = getChangeType(blockId);
            const badge = changeType ? CHANGE_BADGE_STYLE[changeType] : null;
            const isSelected = activeBlockId === blockId;
            const isHovered = hoveredBlock === blockId;
            const isHighlighted = isSelected || isHovered;
            const strokeColor = modified
              ? trackColor
              : isHighlighted
                ? 'var(--accent-primary)'
                : 'var(--border-strong)';

            return (
              <g
                key={blockId}
                role="button"
                tabIndex={0}
                aria-pressed={isSelected}
                aria-label={`${info.zhLabel} (${info.shortLabel})：${
                  badge ? `${badge.zh} (${badge.en})` : '基準保留'
                }`}
                data-testid={`deeponet-block-${blockId}`}
                data-block-id={blockId}
                data-modified={modified ? 'true' : 'false'}
                data-highlighted={isHighlighted ? 'true' : 'false'}
                data-change-type={changeType ?? 'unchanged'}
                onClick={() => onSelectBlock(blockId)}
                onMouseEnter={() => onHoverBlock?.(blockId)}
                onMouseLeave={() => onHoverBlock?.(null)}
                onKeyDown={(e) => handleKeyDown(e, blockId)}
                className="studio-svg-hit"
              >
                {/* Selection / bidirectional hover halo */}
                {isHighlighted && (
                  <rect
                    x={x - 4}
                    y={y - 4}
                    width={w + 8}
                    height={h + 8}
                    rx="13"
                    fill="none"
                    stroke={modified ? trackColor : 'var(--accent-primary)'}
                    strokeWidth={isSelected ? '2.2' : '1.8'}
                    strokeDasharray={isSelected ? undefined : '4 3'}
                    strokeOpacity={isSelected ? '0.62' : '0.72'}
                  />
                )}

                {/* Base card surface */}
                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  rx="10"
                  fill="var(--bg-surface)"
                  stroke={strokeColor}
                  strokeWidth={modified ? (isHighlighted ? 2.4 : 2) : isHighlighted ? 1.8 : 1.35}
                />

                {/* Accent tint overlay for modified or hovered blocks */}
                {(modified || isHovered) && (
                  <rect
                    x={x + 1}
                    y={y + 1}
                    width={w - 2}
                    height={h - 2}
                    rx="9"
                    fill={modified ? trackColor : 'var(--accent-primary)'}
                    fillOpacity={isHighlighted ? 0.14 : 0.08}
                  />
                )}

                {/* Left accent bar on modified blocks */}
                {modified && (
                  <rect
                    x={x}
                    y={y + 8}
                    width="4.5"
                    height={h - 16}
                    rx="2"
                    fill={trackColor}
                  />
                )}

                {/* Diff badge pill floated cleanly above top-right corner for generous breathing room */}
                {badge && (
                  <g>
                    <rect
                      x={x + w - 68}
                      y={y - 10}
                      width="62"
                      height="19"
                      rx="9.5"
                      fill={badge.svgFill}
                      stroke="var(--bg-canvas)"
                      strokeWidth="2.2"
                    />
                    <text
                      x={x + w - 37}
                      y={y + 2.8}
                      textAnchor="middle"
                      fill={badge.svgText}
                      fontSize="9.5"
                      fontWeight="600"
                      fontFamily="var(--font-mono)"
                    >
                      {badge.en}
                    </text>
                  </g>
                )}

                {/* Block Title (EN + ZH) with clean top clearance */}
                <text
                  x={x + 14}
                  y={y + 25}
                  fill="var(--ink-muted)"
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                >
                  {info.shortLabel.toUpperCase()}
                </text>
                <text
                  x={x + 14}
                  y={y + 47}
                  fill="var(--ink-primary)"
                  fontSize="13.5"
                  fontWeight="600"
                >
                  {info.zhLabel}
                </text>
                <text
                  x={x + 14}
                  y={y + h - 13}
                  fill={modified ? trackColor : 'var(--ink-secondary)'}
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                >
                  {renderSvgMathSpans(info.subLabel)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Interactive Block Selector Pills (quick overview & mobile fallback) */}
      <div
        className="flex flex-wrap items-center gap-1.5"
        role="group"
        aria-label="快速切換 6 個 DeepONet 模組"
      >
        {DEEPONET_BLOCK_IDS.map((blockId) => {
          const info = DEEPONET_BASELINE_BLOCKS[blockId];
          const modified = isBlockModified(blockId);
          const changeType = getChangeType(blockId);
          const isSelected = activeBlockId === blockId;
          const isHovered = hoveredBlock === blockId;
          return (
            <button
              key={blockId}
              type="button"
              onClick={() => onSelectBlock(blockId)}
              onMouseEnter={() => onHoverBlock?.(blockId)}
              onMouseLeave={() => onHoverBlock?.(null)}
              aria-pressed={isSelected}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[13px] transition-colors ${
                isSelected
                  ? 'border-accent bg-accent font-medium text-white dark:text-slate-950'
                  : isHovered
                    ? 'border-accent bg-subtle text-ink'
                    : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              {changeType && (
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{
                    backgroundColor: isSelected
                      ? 'currentColor'
                      : CHANGE_BADGE_STYLE[changeType].svgFill,
                  }}
                  aria-hidden="true"
                />
              )}
              <span>{info.zhLabel}</span>
              {modified && changeType && (
                <span className="text-xs opacity-85">
                  {CHANGE_BADGE_STYLE[changeType].en}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Selected Block Annotation Inspector */}
      <div
        data-testid="deeponet-block-inspector"
        className={`rounded-lg bg-subtle/60 ${
          compact ? 'p-3.5' : 'p-4 sm:p-5'
        }`}
        style={
          activeChangeType
            ? { borderLeftWidth: '3px', borderLeftColor: trackColor }
            : undefined
        }
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[13px] font-medium text-ink-muted">
              {activeBaseline.shortLabel}
            </span>
            <span className="text-sm font-semibold text-ink">
              {activeBaseline.zhLabel}
            </span>
          </div>

          {activeChangeType ? (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[13px] font-medium ${CHANGE_BADGE_STYLE[activeChangeType].pillClass}`}
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              {CHANGE_BADGE_STYLE[activeChangeType].zh} ·{' '}
              {CHANGE_BADGE_STYLE[activeChangeType].en}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full bg-surface px-2.5 py-0.5 text-[13px] text-ink-secondary">
              <Info className="h-3.5 w-3.5" aria-hidden="true" />
              基準保留 · Unchanged
            </span>
          )}
        </div>

        {activeAnnotation ? (
          <div className="mt-2.5 space-y-1.5">
            <h4 className="text-base font-semibold text-ink">
              <MathText text={activeAnnotation.title} />
            </h4>
            <p className="text-sm leading-relaxed text-ink-secondary">
              <MathText text={activeAnnotation.delta} />
            </p>
          </div>
        ) : (
          <div className="mt-2.5 space-y-2">
            <p className="text-sm leading-relaxed text-ink-secondary">
              <MathText text={activeBaseline.baselineRole} />
            </p>
            <div className="rounded-lg bg-surface px-3 py-1.5">
              <KaTeXBlock math={activeBaseline.baselineEquation} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
