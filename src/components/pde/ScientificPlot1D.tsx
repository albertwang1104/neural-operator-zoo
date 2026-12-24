import { useMemo, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import { formatScientificValue, mapClientCoordToGridIndex } from './colormaps';

export interface PlotSeries1D {
  id: string;
  label: string;
  values: number[];
  color: string;
  dashed?: boolean;
  strokeWidth?: number;
  opacity?: number;
}

export interface ScientificPlot1DProps {
  x: number[];
  series: PlotSeries1D[];
  xLabel: string;
  yLabel: string;
  title?: string;
  height?: number;
  yDomain?: [number, number];
  highlightXIndex?: number | null;
  onHoverIndex?: (idx: number | null) => void;
  showExport?: boolean;
  className?: string;
}

const SVG_WIDTH = 640;
const PAD_LEFT = 58;
const PAD_RIGHT = 18;
const PAD_TOP = 16;
const PAD_BOTTOM = 42;

function slugifyFilename(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned || 'pde-plot-1d';
}

function buildTicks(min: number, max: number, count: number): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || count <= 1) {
    return [Number.isFinite(min) ? min : 0];
  }
  const ticks: number[] = [];
  for (let i = 0; i < count; i++) {
    ticks.push(min + ((max - min) * i) / (count - 1));
  }
  return ticks;
}

export function ScientificPlot1D({
  x,
  series,
  xLabel,
  yLabel,
  title,
  height = 240,
  yDomain,
  highlightXIndex,
  onHoverIndex,
  showExport = false,
  className = '',
}: ScientificPlot1DProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [internalHoverIdx, setInternalHoverIdx] = useState<number | null>(null);

  const safeHeight = Math.max(
    140,
    Number.isFinite(height) ? Math.round(height) : 240,
  );
  const plotWidth = SVG_WIDTH - PAD_LEFT - PAD_RIGHT;
  const plotHeight = safeHeight - PAD_TOP - PAD_BOTTOM;

  const { xMin, xMax } = useMemo(() => {
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      if (!Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      return { xMin: 0, xMax: 1 };
    }
    return { xMin: lo, xMax: hi };
  }, [x]);

  const { yMin, yMax } = useMemo(() => {
    if (
      yDomain &&
      Number.isFinite(yDomain[0]) &&
      Number.isFinite(yDomain[1])
    ) {
      let lo = Math.min(yDomain[0], yDomain[1]);
      let hi = Math.max(yDomain[0], yDomain[1]);
      if (lo === hi) {
        const pad = Math.max(Math.abs(lo) * 0.1, 0.5);
        lo -= pad;
        hi += pad;
      }
      return { yMin: lo, yMax: hi };
    }

    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (const s of series) {
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i];
        if (!Number.isFinite(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }

    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      return { yMin: -1, yMax: 1 };
    }
    if (lo === hi) {
      const pad = Math.max(Math.abs(lo) * 0.1, 0.5);
      return { yMin: lo - pad, yMax: hi + pad };
    }
    const margin = (hi - lo) * 0.08;
    return { yMin: lo - margin, yMax: hi + margin };
  }, [series, yDomain]);

  const toSvgX = (xv: number): number => {
    if (!Number.isFinite(xv)) return PAD_LEFT;
    if (xMax === xMin) return PAD_LEFT + plotWidth * 0.5;
    return PAD_LEFT + ((xv - xMin) / (xMax - xMin)) * plotWidth;
  };

  const toSvgY = (yv: number): number => {
    if (!Number.isFinite(yv)) return PAD_TOP + plotHeight * 0.5;
    const span = yMax - yMin;
    if (span <= 0 || !Number.isFinite(span)) {
      return PAD_TOP + plotHeight * 0.5;
    }
    return PAD_TOP + (1 - (yv - yMin) / span) * plotHeight;
  };

  const xTicks = useMemo(() => buildTicks(xMin, xMax, 5), [xMin, xMax]);
  const yTicks = useMemo(() => buildTicks(yMin, yMax, 5), [yMin, yMax]);

  const seriesPaths = useMemo(() => {
    return series.map((s) => {
      const len = Math.min(x.length, s.values.length);
      const parts: string[] = [];
      let inSegment = false;
      let pointCount = 0;
      let firstPt: [number, number] | null = null;

      for (let i = 0; i < len; i++) {
        const xv = x[i];
        const yv = s.values[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
          inSegment = false;
          continue;
        }
        const sx = toSvgX(xv);
        const sy = toSvgY(yv);
        if (!Number.isFinite(sx) || !Number.isFinite(sy)) {
          inSegment = false;
          continue;
        }
        if (!firstPt) firstPt = [sx, sy];
        parts.push(`${inSegment ? 'L' : 'M'}${sx.toFixed(2)} ${sy.toFixed(2)}`);
        inSegment = true;
        pointCount++;
      }

      if (pointCount === 1 && firstPt) {
        parts.push(`L${firstPt[0].toFixed(2)} ${firstPt[1].toFixed(2)}`);
      }

      return {
        series: s,
        d: parts.join(' '),
      };
    });
  }, [series, x, xMin, xMax, yMin, yMax, plotWidth, plotHeight]);

  const activeIndex = useMemo(() => {
    const raw =
      highlightXIndex !== undefined ? highlightXIndex : internalHoverIdx;
    if (raw === null || raw === undefined || x.length === 0) {
      return null;
    }
    if (!Number.isFinite(raw)) return null;
    return Math.max(0, Math.min(x.length - 1, Math.round(raw)));
  }, [highlightXIndex, internalHoverIdx, x.length]);

  const activeSvgX = useMemo(() => {
    if (activeIndex === null) return null;
    const xv = x[activeIndex];
    if (!Number.isFinite(xv)) return null;
    return toSvgX(xv);
  }, [activeIndex, x, xMin, xMax, plotWidth]);

  const lastHoverIdxRef = useRef<number | null>(null);

  const handleClientX = (clientX: number, target: SVGRectElement) => {
    if (x.length === 0 || !Number.isFinite(clientX)) return;
    const rect = target.getBoundingClientRect();
    const idx = mapClientCoordToGridIndex(
      clientX - rect.left,
      rect.width,
      x.length,
      false,
    );
    if (lastHoverIdxRef.current === idx) return;
    lastHoverIdxRef.current = idx;
    if (highlightXIndex === undefined) {
      setInternalHoverIdx(idx);
    }
    onHoverIndex?.(idx);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGRectElement>) => {
    handleClientX(e.clientX, e.currentTarget);
  };

  const handleMouseMove = (e: React.MouseEvent<SVGRectElement>) => {
    handleClientX(e.clientX, e.currentTarget);
  };

  const handleLeave = () => {
    lastHoverIdxRef.current = null;
    if (highlightXIndex === undefined) {
      setInternalHoverIdx(null);
    }
    onHoverIndex?.(null);
  };

  const handleExportSvg = () => {
    const svgEl = svgRef.current;
    if (!svgEl || typeof XMLSerializer === 'undefined') return;
    try {
      const serializer = new XMLSerializer();
      const source = serializer.serializeToString(svgEl);
      const blob = new Blob([source], {
        type: 'image/svg+xml;charset=utf-8',
      });
      if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
        return;
      }
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `${slugifyFilename(title ?? `${yLabel}-vs-${xLabel}`)}.svg`;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      if (typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(url);
      }
    } catch {
      // Ignore export errors in restricted/headless environments
    }
  };

  const ariaLabel = title
    ? `${title} (${yLabel} vs ${xLabel})`
    : `1D scientific plot of ${yLabel} vs ${xLabel}`;

  return (
    <figure className={`editorial-card flex flex-col rounded-xl p-4 ${className}`}>
      {/* Header & Legend Row */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          {title && (
            <figcaption className="text-sm font-medium text-ink">
              {title}
            </figcaption>
          )}
          <div className="flex flex-wrap items-center gap-3">
            {series.map((s) => (
              <span
                key={s.id}
                className="inline-flex items-center gap-1.5 text-xs text-ink-secondary"
              >
                <svg
                  width="18"
                  height="8"
                  viewBox="0 0 18 8"
                  aria-hidden="true"
                  className="shrink-0"
                >
                  <line
                    x1="0"
                    y1="4"
                    x2="18"
                    y2="4"
                    stroke={s.color}
                    strokeWidth={s.strokeWidth ?? 2}
                    strokeDasharray={s.dashed ? '4 2.5' : undefined}
                    strokeOpacity={s.opacity ?? 1}
                    strokeLinecap="round"
                  />
                </svg>
                <span>{s.label}</span>
              </span>
            ))}
          </div>
        </div>

        {showExport && (
          <button
            type="button"
            onClick={handleExportSvg}
            aria-label={`Export ${title ?? 'plot'} as SVG`}
            title="Export SVG"
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-subtle px-2 py-1 font-mono text-[11px] text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <Download className="h-3 w-3" aria-hidden="true" />
            <span>SVG</span>
          </button>
        )}
      </div>

      {/* Main Academic SVG Plot */}
      <svg
        ref={svgRef}
        xmlns="http://www.w3.org/2000/svg"
        role="group"
        aria-label={ariaLabel}
        viewBox={`0 0 ${SVG_WIDTH} ${safeHeight}`}
        className="w-full select-none overflow-visible"
      >
        {/* Plot backdrop */}
        <rect
          x={PAD_LEFT}
          y={PAD_TOP}
          width={plotWidth}
          height={plotHeight}
          fill="var(--bg-subtle)"
          fillOpacity="0.45"
          stroke="var(--border-hairline)"
          strokeWidth="1"
          rx="3"
        />

        {/* Horizontal gridlines & Y ticks */}
        {yTicks.map((tick, idx) => {
          const yPos = toSvgY(tick);
          return (
            <g key={`yt-${idx}`}>
              <line
                x1={PAD_LEFT}
                x2={PAD_LEFT + plotWidth}
                y1={yPos}
                y2={yPos}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={idx === 0 || idx === yTicks.length - 1 ? undefined : '2 3'}
              />
              <text
                x={PAD_LEFT - 8}
                y={yPos + 3.5}
                textAnchor="end"
                fill="var(--ink-muted)"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '10px',
                }}
              >
                {formatScientificValue(tick, 3)}
              </text>
            </g>
          );
        })}

        {/* Vertical gridlines & X ticks */}
        {xTicks.map((tick, idx) => {
          const xPos = toSvgX(tick);
          return (
            <g key={`xt-${idx}`}>
              <line
                x1={xPos}
                x2={xPos}
                y1={PAD_TOP}
                y2={PAD_TOP + plotHeight}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={idx === 0 || idx === xTicks.length - 1 ? undefined : '2 3'}
              />
              <text
                x={xPos}
                y={PAD_TOP + plotHeight + 15}
                textAnchor="middle"
                fill="var(--ink-muted)"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '10px',
                }}
              >
                {formatScientificValue(tick, 3)}
              </text>
            </g>
          );
        })}

        {/* Axis labels */}
        <text
          x={PAD_LEFT + plotWidth / 2}
          y={safeHeight - 6}
          textAnchor="middle"
          fill="var(--ink-secondary)"
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
          }}
        >
          {xLabel}
        </text>
        <text
          x={14}
          y={PAD_TOP + plotHeight / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${PAD_TOP + plotHeight / 2})`}
          fill="var(--ink-secondary)"
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
          }}
        >
          {yLabel}
        </text>

        {/* Series curves */}
        {seriesPaths.map(({ series: s, d }) =>
          d ? (
            <path
              key={s.id}
              data-series-id={s.id}
              aria-label={s.label}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth={s.strokeWidth ?? 2}
              strokeDasharray={s.dashed ? '6 4' : undefined}
              strokeOpacity={s.opacity ?? 1}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ) : null,
        )}

        {/* Active vertical crosshair & point markers */}
        {activeIndex !== null && activeSvgX !== null && (
          <g>
            <line
              data-testid="plot1d-crosshair"
              x1={activeSvgX}
              x2={activeSvgX}
              y1={PAD_TOP}
              y2={PAD_TOP + plotHeight}
              stroke="var(--ink-secondary)"
              strokeWidth="1"
              strokeDasharray="3 3"
              pointerEvents="none"
            />
            {series.map((s) => {
              const val = s.values[activeIndex];
              if (!Number.isFinite(val)) return null;
              return (
                <circle
                  key={`pt-${s.id}`}
                  cx={activeSvgX}
                  cy={toSvgY(val)}
                  r={3.5}
                  fill={s.color}
                  stroke="var(--bg-surface)"
                  strokeWidth="1.5"
                  pointerEvents="none"
                />
              );
            })}
          </g>
        )}

        {/* Interactive pointer hit region */}
        <rect
          data-testid="plot1d-hit-area"
          x={PAD_LEFT}
          y={PAD_TOP}
          width={plotWidth}
          height={plotHeight}
          fill="transparent"
          className="cursor-crosshair"
          onPointerMove={handlePointerMove}
          onPointerLeave={handleLeave}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleLeave}
        />
      </svg>

      {/* Interactive numeric readout bar */}
      <div
        data-testid="plot1d-readout"
        className="mt-2 flex min-h-7 flex-wrap items-center gap-x-4 gap-y-1 rounded-md border border-hairline bg-subtle/70 px-2.5 py-1 font-mono text-[11px] tabular-nums"
      >
        {activeIndex !== null && x[activeIndex] !== undefined ? (
          <>
            <span className="text-ink">
              <span className="text-ink-muted">{xLabel}=</span>
              <strong>{formatScientificValue(x[activeIndex], 4)}</strong>
            </span>
            {series.map((s) => {
              const val = s.values[activeIndex];
              return (
                <span key={`rd-${s.id}`} className="inline-flex items-center gap-1.5 text-ink">
                  <span
                    aria-hidden="true"
                    className="inline-block h-2 w-2 rounded-full"
                    style={{ backgroundColor: s.color }}
                  />
                  <span className="text-ink-muted">{s.label}:</span>
                  <span>{formatScientificValue(val, 4)}</span>
                </span>
              );
            })}
          </>
        ) : (
          <span className="text-ink-muted">
            Hover curve to inspect exact values along {xLabel}
          </span>
        )}
      </div>
    </figure>
  );
}

export default ScientificPlot1D;
