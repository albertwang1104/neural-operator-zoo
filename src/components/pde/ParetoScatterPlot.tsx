import { useMemo, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import {
  buildLogTicks,
  formatRelL2Scientific,
  formatScientificValue,
} from './colormaps';
import { serializeStandaloneSvg } from './ScientificPlot1D';

export interface ParetoPoint {
  id: string;
  problemId: string;
  problemShort: string;
  modelId: string;
  modelName: string;
  params: number;
  meanRelL2: number;
  color: string;
}

export interface ParetoScatterPlotProps {
  points: ParetoPoint[];
  activeProblemId?: string;
  onSelectProblem?: (problemId: string) => void;
  showExport?: boolean;
}

const SVG_WIDTH = 660;
const SVG_HEIGHT = 310;
const PAD_LEFT = 62;
const PAD_RIGHT = 26;
const PAD_TOP = 24;
const PAD_BOTTOM = 44;
const PLOT_W = SVG_WIDTH - PAD_LEFT - PAD_RIGHT;
const PLOT_H = SVG_HEIGHT - PAD_TOP - PAD_BOTTOM;
const SVG_NS = 'http://www.w3.org/2000/svg';

function formatParamShort(p: number): string {
  if (p >= 1_000_000) return `${(p / 1_000_000).toFixed(1)}M`;
  if (p >= 1_000) {
    const k = p / 1_000;
    return k >= 100 ? `${Math.round(k)}k` : `${k.toFixed(1)}k`;
  }
  return String(Math.round(p));
}

function compactModelName(name: string): string {
  return name
    .replace(/\s*\(Low-Data\)/i, '')
    .replace(/\s*\(Autograd PDE\)/i, '')
    .replace(/\s*\(Spectral Rollout\)/i, '')
    .replace('Two-Step QR-DeepONet', 'Two-Step QR')
    .replace('Vanilla DeepONet', 'Vanilla')
    .replace('POD-DeepONet', 'POD')
    .replace('Shift-DeepONet', 'Shift')
    .replace('PI-DeepONet', 'PI-DeepONet');
}

interface PlacedLabel {
  point: ParetoPoint;
  cx: number;
  cy: number;
  lx: number;
  ly: number;
  anchor: 'start' | 'end';
  text: string;
  widthEst: number;
}

function computeLabelBoxes(
  rawPoints: Array<{ point: ParetoPoint; cx: number; cy: number; text: string }>,
): PlacedLabel[] {
  const placed: PlacedLabel[] = [];
  const labelHeight = 13;

  // Sort from lowest Y (top of plot) to highest Y (bottom) for deterministic greedy de-overlap
  const ordered = [...rawPoints].sort((a, b) => a.cy - b.cy || a.cx - b.cx);

  for (const item of ordered) {
    const widthEst = Math.max(54, item.text.length * 5.6);
    const preferLeft = item.cx + 10 + widthEst > PAD_LEFT + PLOT_W - 4;

    const candidates: Array<{
      dx: number;
      dy: number;
      anchor: 'start' | 'end';
    }> = preferLeft
      ? [
          { dx: -9, dy: -6, anchor: 'end' },
          { dx: -9, dy: 12, anchor: 'end' },
          { dx: -9, dy: -19, anchor: 'end' },
          { dx: -9, dy: 24, anchor: 'end' },
          { dx: 9, dy: -6, anchor: 'start' },
          { dx: 9, dy: 12, anchor: 'start' },
        ]
      : [
          { dx: 9, dy: -5, anchor: 'start' },
          { dx: 9, dy: 12, anchor: 'start' },
          { dx: -9, dy: -5, anchor: 'end' },
          { dx: -9, dy: 12, anchor: 'end' },
          { dx: 9, dy: -19, anchor: 'start' },
          { dx: 9, dy: 24, anchor: 'start' },
          { dx: -9, dy: -19, anchor: 'end' },
          { dx: -9, dy: 24, anchor: 'end' },
        ];

    let best: PlacedLabel | null = null;
    let bestPenalty = Number.POSITIVE_INFINITY;

    for (const cand of candidates) {
      const lx = item.cx + cand.dx;
      const ly = Math.max(
        PAD_TOP + 12,
        Math.min(PAD_TOP + PLOT_H - 18, item.cy + cand.dy),
      );
      const x0 = cand.anchor === 'start' ? lx : lx - widthEst;
      const x1 = cand.anchor === 'start' ? lx + widthEst : lx;
      const y0 = ly - labelHeight + 2;
      const y1 = ly + 2;

      let penalty = 0;
      // Keep inside plot horizontal bounds
      if (x0 < PAD_LEFT + 2) penalty += (PAD_LEFT + 2 - x0) * 10;
      if (x1 > PAD_LEFT + PLOT_W - 2)
        penalty += (x1 - (PAD_LEFT + PLOT_W - 2)) * 10;

      // Avoid the quiet bottom-left directional cue zone
      if (x0 < PAD_LEFT + 132 && y1 > PAD_TOP + PLOT_H - 26) {
        penalty += 400;
      }

      // Penalize overlap with already placed labels
      for (const other of placed) {
        const ox0 =
          other.anchor === 'start' ? other.lx : other.lx - other.widthEst;
        const ox1 =
          other.anchor === 'start' ? other.lx + other.widthEst : other.lx;
        const oy0 = other.ly - labelHeight + 2;
        const oy1 = other.ly + 2;
        const overlapX = Math.max(0, Math.min(x1, ox1) - Math.max(x0, ox0) + 4);
        const overlapY = Math.max(0, Math.min(y1, oy1) - Math.max(y0, oy0) + 2);
        if (overlapX > 0 && overlapY > 0) {
          penalty += overlapX * overlapY + 200;
        }
      }

      // Penalize covering any data marker
      for (const pt of ordered) {
        if (
          pt.cx >= x0 - 6 &&
          pt.cx <= x1 + 6 &&
          pt.cy >= y0 - 6 &&
          pt.cy <= y1 + 6
        ) {
          penalty += 120;
        }
      }

      // Slight distance tie-breaker
      penalty += Math.hypot(lx - item.cx, ly - item.cy) * 0.1;

      if (penalty < bestPenalty) {
        bestPenalty = penalty;
        best = {
          point: item.point,
          cx: item.cx,
          cy: item.cy,
          lx,
          ly,
          anchor: cand.anchor,
          text: item.text,
          widthEst,
        };
      }
    }

    if (best) {
      placed.push(best);
    }
  }

  return placed;
}

/**
 * Compute non-dominated Pareto frontier (lower params AND lower meanRelL2).
 */
function computeParetoFrontier(points: ParetoPoint[]): ParetoPoint[] {
  const valid = points.filter((p) => p.params > 0 && p.meanRelL2 > 0);
  const sorted = [...valid].sort(
    (a, b) => a.params - b.params || a.meanRelL2 - b.meanRelL2,
  );
  const frontier: ParetoPoint[] = [];
  let minErrSoFar = Number.POSITIVE_INFINITY;
  for (const pt of sorted) {
    if (pt.meanRelL2 < minErrSoFar - 1e-9) {
      frontier.push(pt);
      minErrSoFar = pt.meanRelL2;
    }
  }
  return frontier;
}

/**
 * Borderless academic Log-Log Pareto Scatter comparing Mean Relative L² Error (%)
 * against model parameter count across implemented neural operator benchmarks.
 * Uses direct point labels with solid ground halos (zero detached legend) and a
 * quiet directional cue in the lower-left corner.
 */
export function ParetoScatterPlot({
  points,
  activeProblemId,
  onSelectProblem,
  showExport = true,
}: ParetoScatterPlotProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [scope, setScope] = useState<'all' | 'active'>('all');
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const uniqueProblemCount = useMemo(
    () => new Set(points.map((p) => p.problemId)).size,
    [points],
  );

  const visiblePoints = useMemo(() => {
    const valid = points.filter(
      (p) =>
        Number.isFinite(p.params) &&
        p.params > 0 &&
        Number.isFinite(p.meanRelL2) &&
        p.meanRelL2 > 0,
    );
    if (scope === 'active' && activeProblemId && uniqueProblemCount > 1) {
      const subset = valid.filter((p) => p.problemId === activeProblemId);
      if (subset.length > 0) return subset;
    }
    return valid;
  }, [points, scope, activeProblemId, uniqueProblemCount]);

  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    if (visiblePoints.length === 0) {
      return { xMin: 1e3, xMax: 1e6, yMin: 0.5, yMax: 100 };
    }
    let loX = Number.POSITIVE_INFINITY;
    let hiX = Number.NEGATIVE_INFINITY;
    let loY = Number.POSITIVE_INFINITY;
    let hiY = Number.NEGATIVE_INFINITY;

    for (const p of visiblePoints) {
      const errPct = p.meanRelL2 * 100;
      if (p.params < loX) loX = p.params;
      if (p.params > hiX) hiX = p.params;
      if (errPct < loY) loY = errPct;
      if (errPct > hiY) hiY = errPct;
    }

    const logLoX = Math.log10(loX);
    const logHiX = Math.log10(hiX);
    const padX = Math.max(0.24 * Math.max(0.4, logHiX - logLoX), 0.22);

    const logLoY = Math.log10(loY);
    const logHiY = Math.log10(hiY);
    const padY = Math.max(0.2 * Math.max(0.4, logHiY - logLoY), 0.18);

    return {
      xMin: Math.pow(10, logLoX - padX),
      xMax: Math.pow(10, logHiX + padX),
      yMin: Math.pow(10, logLoY - padY),
      yMax: Math.pow(10, logHiY + padY),
    };
  }, [visiblePoints]);

  const toX = (params: number): number => {
    const lo = Math.log10(xMin);
    const hi = Math.log10(xMax);
    const span = hi - lo;
    if (span <= 0) return PAD_LEFT + PLOT_W * 0.5;
    return PAD_LEFT + ((Math.log10(params) - lo) / span) * PLOT_W;
  };

  const toY = (errPct: number): number => {
    const lo = Math.log10(yMin);
    const hi = Math.log10(yMax);
    const span = hi - lo;
    if (span <= 0) return PAD_TOP + PLOT_H * 0.5;
    return PAD_TOP + (1 - (Math.log10(errPct) - lo) / span) * PLOT_H;
  };

  const xTicks = useMemo(() => buildLogTicks(xMin, xMax), [xMin, xMax]);
  const yTicks = useMemo(() => buildLogTicks(yMin, yMax), [yMin, yMax]);

  const showProblemTag = scope === 'all' && uniqueProblemCount > 1;

  const placedLabels = useMemo(() => {
    const raw = visiblePoints.map((pt) => {
      const errPct = pt.meanRelL2 * 100;
      const baseName = showProblemTag
        ? compactModelName(pt.modelName)
        : pt.modelName;
      const tag = showProblemTag ? ` · ${pt.problemShort}` : '';
      return {
        point: pt,
        cx: toX(pt.params),
        cy: toY(errPct),
        text: `${baseName} ${errPct.toFixed(2)}%${tag}`,
      };
    });
    return computeLabelBoxes(raw);
  }, [visiblePoints, xMin, xMax, yMin, yMax, showProblemTag]);

  const frontierPath = useMemo(() => {
    const frontier = computeParetoFrontier(visiblePoints);
    if (frontier.length < 2) return '';
    return frontier
      .map(
        (pt, idx) =>
          `${idx === 0 ? 'M' : 'L'}${toX(pt.params).toFixed(2)} ${toY(pt.meanRelL2 * 100).toFixed(2)}`,
      )
      .join(' ');
  }, [visiblePoints, xMin, xMax, yMin, yMax]);

  const hoveredPoint = useMemo(
    () => visiblePoints.find((p) => p.id === hoveredId) ?? null,
    [visiblePoints, hoveredId],
  );

  const handleExportSvg = () => {
    const svgEl = svgRef.current;
    if (!svgEl || typeof XMLSerializer === 'undefined') return;
    try {
      const source = serializeStandaloneSvg(
        svgEl,
        'Accuracy (Mean Relative L² Error) vs Parameters — Log-Log Pareto',
      );
      const blob = new Blob([source], {
        type: 'image/svg+xml;charset=utf-8',
      });
      if (
        typeof URL === 'undefined' ||
        typeof URL.createObjectURL !== 'function'
      ) {
        return;
      }
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'neural-operator-pareto-rel-l2.svg';
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      if (typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(url);
      }
    } catch {
      // Ignore export errors in headless environments
    }
  };

  if (visiblePoints.length === 0) return null;

  return (
    <figure
      data-testid="pareto-scatter-plot"
      className="space-y-2 border-t border-hairline pt-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <figcaption className="text-sm font-semibold text-ink">
            精準度 vs. 參數量對數 Pareto 散佈圖（Mean Relative L² Error vs. Parameters）
          </figcaption>
          <p className="mt-0.5 text-xs text-ink-muted">
            雙對數尺度直接標註模型與測試集平均相對 L² 誤差；點選任一節點可切換至對應 PDE 基準分頁
          </p>
        </div>

        <div className="flex items-center gap-2">
          {uniqueProblemCount > 1 && activeProblemId && (
            <div
              role="group"
              aria-label="Pareto 散佈圖顯示範圍"
              className="inline-flex overflow-hidden rounded-md border border-hairline bg-subtle text-xs"
            >
              <button
                type="button"
                aria-pressed={scope === 'all'}
                onClick={() => setScope('all')}
                className={`px-2.5 py-1 font-medium transition-colors ${
                  scope === 'all'
                    ? 'bg-accent text-white dark:text-slate-950'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                全部基準
              </button>
              <button
                type="button"
                aria-pressed={scope === 'active'}
                onClick={() => setScope('active')}
                className={`border-l border-hairline px-2.5 py-1 font-medium transition-colors ${
                  scope === 'active'
                    ? 'bg-accent text-white dark:text-slate-950'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                目前基準
              </button>
            </div>
          )}

          {showExport && (
            <button
              type="button"
              onClick={handleExportSvg}
              aria-label="Export Pareto scatter as SVG"
              title="Export SVG"
              className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-subtle px-2 py-1 text-xs text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
            >
              <Download className="h-3 w-3" aria-hidden="true" />
              <span>SVG</span>
            </button>
          )}
        </div>
      </div>

      <svg
        ref={svgRef}
        xmlns={SVG_NS}
        role="group"
        aria-label="Mean Relative L² Error vs Parameters Log-Log Pareto Scatter"
        viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
        className="w-full select-none overflow-visible"
      >
        {/* Subtle plot frame (borderless academic style: left & bottom spines only) */}
        <line
          x1={PAD_LEFT}
          x2={PAD_LEFT}
          y1={PAD_TOP}
          y2={PAD_TOP + PLOT_H}
          stroke="var(--border-strong)"
          strokeWidth="1"
        />
        <line
          x1={PAD_LEFT}
          x2={PAD_LEFT + PLOT_W}
          y1={PAD_TOP + PLOT_H}
          y2={PAD_TOP + PLOT_H}
          stroke="var(--border-strong)"
          strokeWidth="1"
        />

        {/* Horizontal log gridlines & Y ticks */}
        {yTicks.map((tick, idx) => {
          const yPos = toY(tick);
          if (yPos < PAD_TOP - 1 || yPos > PAD_TOP + PLOT_H + 1) return null;
          return (
            <g key={`py-${idx}`} data-testid="pareto-ytick">
              <line
                x1={PAD_LEFT}
                x2={PAD_LEFT + PLOT_W}
                y1={yPos}
                y2={yPos}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray="2 3"
              />
              <text
                x={PAD_LEFT - 8}
                y={yPos + 3.5}
                textAnchor="end"
                fill="var(--ink-muted)"
                style={{ fontFamily: 'var(--font-mono)', fontSize: '10px' }}
              >
                {formatScientificValue(tick, 2)}%
              </text>
            </g>
          );
        })}

        {/* Vertical log gridlines & X ticks */}
        {xTicks.map((tick, idx) => {
          const xPos = toX(tick);
          if (xPos < PAD_LEFT - 1 || xPos > PAD_LEFT + PLOT_W + 1) return null;
          return (
            <g key={`px-${idx}`} data-testid="pareto-xtick">
              <line
                x1={xPos}
                x2={xPos}
                y1={PAD_TOP}
                y2={PAD_TOP + PLOT_H}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray="2 3"
              />
              <text
                x={xPos}
                y={PAD_TOP + PLOT_H + 15}
                textAnchor="middle"
                fill="var(--ink-muted)"
                style={{ fontFamily: 'var(--font-mono)', fontSize: '10px' }}
              >
                {formatParamShort(tick)}
              </text>
            </g>
          );
        })}

        {/* Axis labels */}
        <text
          x={PAD_LEFT + PLOT_W / 2}
          y={SVG_HEIGHT - 8}
          textAnchor="middle"
          fill="var(--ink-secondary)"
          style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}
        >
          Parameters (log scale)
        </text>
        <text
          x={15}
          y={PAD_TOP + PLOT_H / 2}
          textAnchor="middle"
          transform={`rotate(-90 15 ${PAD_TOP + PLOT_H / 2})`}
          fill="var(--ink-secondary)"
          style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}
        >
          Mean Relative L² Error (%) [log]
        </text>

        {/* Quiet lower-left directional cue with solid ground halo */}
        <text
          data-testid="pareto-direction-cue"
          x={PAD_LEFT + 10}
          y={PAD_TOP + PLOT_H - 10}
          textAnchor="start"
          fill="var(--accent-primary)"
          paintOrder="stroke"
          stroke="var(--bg-surface)"
          strokeWidth="4"
          strokeLinejoin="round"
          style={{
            fontFamily: 'var(--font-sans)',
            fontSize: '11px',
            fontWeight: 600,
          }}
        >
          更精準且更輕量 ↙
        </text>

        {/* Subtle non-dominated Pareto frontier hairline */}
        {frontierPath && (
          <path
            data-testid="pareto-frontier"
            d={frontierPath}
            fill="none"
            stroke="var(--accent-primary)"
            strokeWidth="1.25"
            strokeDasharray="4 4"
            strokeOpacity="0.45"
            pointerEvents="none"
          />
        )}

        {/* Direct point markers & haloed labels (zero detached legend) */}
        {placedLabels.map((item) => {
          const { point, cx, cy, lx, ly, anchor, text } = item;
          const isCurrentProblem =
            !activeProblemId || point.problemId === activeProblemId;
          const isHovered = hoveredId === point.id;
          const dimOther =
            scope === 'all' &&
            uniqueProblemCount > 1 &&
            !isCurrentProblem &&
            !isHovered;
          const dist = Math.hypot(lx - cx, ly - cy);

          return (
            <g
              key={point.id}
              data-testid={`pareto-point-${point.problemId}-${point.modelId}`}
              role="button"
              tabIndex={0}
              aria-label={`${point.modelName} (${point.problemShort}): Mean Relative L² ${(point.meanRelL2 * 100).toFixed(2)}%, ${formatParamShort(point.params)} parameters`}
              onClick={() => onSelectProblem?.(point.problemId)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectProblem?.(point.problemId);
                }
              }}
              onMouseEnter={() => setHoveredId(point.id)}
              onMouseLeave={() => setHoveredId(null)}
              className="studio-svg-hit"
            >
              {dist > 14 && (
                <line
                  x1={cx}
                  y1={cy}
                  x2={anchor === 'start' ? lx - 2 : lx + 2}
                  y2={ly - 3}
                  stroke={point.color}
                  strokeWidth="0.9"
                  strokeOpacity={dimOther ? 0.25 : 0.5}
                />
              )}

              {(isHovered || (isCurrentProblem && scope === 'all' && uniqueProblemCount > 1)) && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={isHovered ? 8 : 7}
                  fill="none"
                  stroke={point.color}
                  strokeWidth={isHovered ? 1.8 : 1.2}
                  strokeOpacity={isHovered ? 0.8 : 0.45}
                />
              )}

              <circle
                cx={cx}
                cy={cy}
                r={isHovered ? 5.2 : 4.4}
                fill={point.color}
                fillOpacity={dimOther ? 0.5 : 0.95}
                stroke="var(--bg-surface)"
                strokeWidth="1.6"
              />

              <text
                data-pareto-label={point.id}
                x={lx}
                y={ly}
                textAnchor={anchor}
                fill={dimOther ? 'var(--ink-muted)' : 'var(--ink-primary)'}
                fillOpacity={dimOther ? 0.85 : 1}
                paintOrder="stroke"
                stroke="var(--bg-surface)"
                strokeWidth="4"
                strokeLinejoin="round"
                style={{
                  fontFamily: 'var(--font-sans)',
                  fontSize: '10px',
                  fontWeight: isCurrentProblem || isHovered ? 600 : 500,
                }}
              >
                {text}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Subtle hover readout strip */}
      <div className="flex min-h-6 flex-wrap items-center justify-between gap-2 text-xs text-ink-muted tabular-nums">
        {hoveredPoint ? (
          <span className="text-ink">
            <strong>{hoveredPoint.modelName}</strong> ({hoveredPoint.problemShort})
            {' · '}Mean Rel L² ={' '}
            <strong>{(hoveredPoint.meanRelL2 * 100).toFixed(2)}%</strong> (
            {formatRelL2Scientific(hoveredPoint.meanRelL2)}){' · '}
            {hoveredPoint.params.toLocaleString()} params
          </span>
        ) : (
          <span>
            虛線標示非支配 Pareto 前緣；懸停節點可檢視精確科學記號誤差與參數量。
          </span>
        )}
      </div>
    </figure>
  );
}

export default ParetoScatterPlot;
