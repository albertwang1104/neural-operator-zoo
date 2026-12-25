import { useId, useMemo, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import {
  buildLogTicks,
  buildNiceTicks,
  formatScientificValue,
  mapClientCoordToGridIndex,
} from './colormaps';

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
  /** Render integer-only X-axis ticks (e.g., Rank p axes) without fractional labels like 3.75 or 6.5. */
  integerXTicks?: boolean;
  /** Y-axis scale mode (default 'linear'). */
  yScale?: 'linear' | 'log';
  /** Render collision-avoiding direct endpoint labels at the right edge of each curve. */
  directLabels?: boolean;
}

const SVG_WIDTH = 640;
const PAD_LEFT = 58;
const PAD_RIGHT_DEFAULT = 18;
const PAD_RIGHT_DIRECT = 132;
const PAD_TOP = 16;
const PAD_BOTTOM = 42;
const SVG_NS = 'http://www.w3.org/2000/svg';

function slugifyFilename(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned || 'pde-plot-1d';
}

function getFallbackCssVars(): Record<string, string> {
  const isDark =
    typeof document !== 'undefined' &&
    (document.documentElement.dataset.theme === 'dark' ||
      document.documentElement.classList.contains('dark'));

  if (isDark) {
    return {
      '--bg-canvas': '#111317',
      '--bg-surface': '#181C22',
      '--bg-subtle': '#1F242D',
      '--bg-elevated': '#222832',
      '--border-hairline': '#2A303B',
      '--border-strong': '#3B4454',
      '--ink-primary': '#E8E6E1',
      '--ink-secondary': '#9AA4B2',
      '--ink-muted': '#8D98A7',
      '--accent-primary': '#7CB4E8',
      '--accent-hover': '#9BC7F0',
      '--font-sans': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
      '--font-serif': 'Newsreader, Georgia, serif',
      '--font-mono': 'JetBrains Mono, ui-monospace, monospace',
    };
  }

  return {
    '--bg-canvas': '#FFFFFF',
    '--bg-surface': '#FFFFFF',
    '--bg-subtle': '#F6F7F9',
    '--bg-elevated': '#FFFFFF',
    '--border-hairline': '#D8DCE0',
    '--border-strong': '#B8C0C8',
    '--ink-primary': '#111111',
    '--ink-secondary': '#4A5058',
    '--ink-muted': '#5E6670',
    '--accent-primary': '#2B5B84',
    '--accent-hover': '#1E4466',
    '--font-sans': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
    '--font-serif': 'Newsreader, Georgia, serif',
    '--font-mono': 'JetBrains Mono, ui-monospace, monospace',
  };
}

function resolveCssVarValue(
  varName: string,
  computed: CSSStyleDeclaration | null,
  fallbacks: Record<string, string>,
  inlineFallback?: string,
): string {
  const fromComputed = computed?.getPropertyValue(varName).trim();
  if (fromComputed) {
    return fromComputed;
  }
  if (fallbacks[varName]) {
    return fallbacks[varName];
  }
  if (inlineFallback && inlineFallback.trim()) {
    return inlineFallback.trim();
  }
  return '#111111';
}

function replaceCssVarsInString(
  input: string,
  computed: CSSStyleDeclaration | null,
  fallbacks: Record<string, string>,
): string {
  if (!input.includes('var(--')) {
    return input;
  }
  // Iteratively resolve nested var(--a, var(--b)) references cleanly
  let current = input;
  for (let pass = 0; pass < 4 && current.includes('var(--'); pass++) {
    current = current.replace(
      /var\(\s*(--[a-zA-Z0-9_-]+)\s*(?:,\s*([^)]+))?\)/g,
      (_match, varName: string, fallbackArg?: string) =>
        resolveCssVarValue(varName, computed, fallbacks, fallbackArg),
    );
  }
  return current;
}

/**
 * Clone an SVG element into a standalone, publication-ready SVG XML string:
 * - Resolves every `var(--...)` custom property into literal hex colors / font families
 * - Inserts a solid theme-aware background `<rect>` and optional title `<text>`
 * - Strips interactive hit overlays so exported vectors open cleanly in browsers,
 *   Illustrator, and Keynote.
 */
export function serializeStandaloneSvg(
  svgEl: SVGSVGElement,
  title?: string,
): string {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const computed =
    typeof window !== 'undefined' && typeof getComputedStyle === 'function'
      ? getComputedStyle(document.documentElement)
      : null;
  const fallbacks = getFallbackCssVars();

  // Remove interactive hit area from exported vector graphic
  clone.querySelectorAll('[data-testid="plot1d-hit-area"]').forEach((node) => {
    node.remove();
  });

  // Resolve all CSS custom properties in attributes and inline styles across the tree
  const allNodes: Element[] = [clone, ...Array.from(clone.querySelectorAll('*'))];
  for (const el of allNodes) {
    for (const attr of Array.from(el.attributes)) {
      if (attr.value.includes('var(--')) {
        el.setAttribute(
          attr.name,
          replaceCssVarsInString(attr.value, computed, fallbacks),
        );
      }
    }
  }

  // Parse viewBox dimensions to expand cleanly for solid backdrop and title
  const rawViewBox = clone.getAttribute('viewBox') ?? `0 0 ${SVG_WIDTH} 240`;
  const vbParts = rawViewBox.split(/\s+/).map(Number);
  const vbX = Number.isFinite(vbParts[0]) ? vbParts[0] : 0;
  const vbY = Number.isFinite(vbParts[1]) ? vbParts[1] : 0;
  const vbW = Number.isFinite(vbParts[2]) && vbParts[2] > 0 ? vbParts[2] : SVG_WIDTH;
  const vbH = Number.isFinite(vbParts[3]) && vbParts[3] > 0 ? vbParts[3] : 240;

  const hasTitle = Boolean(title && title.trim().length > 0);
  const titleBand = hasTitle ? 28 : 0;
  const outVbY = vbY - titleBand;
  const outVbH = vbH + titleBand;

  clone.setAttribute('xmlns', SVG_NS);
  clone.setAttribute('viewBox', `${vbX} ${outVbY} ${vbW} ${outVbH}`);
  clone.setAttribute('width', String(vbW));
  clone.setAttribute('height', String(outVbH));

  const doc = svgEl.ownerDocument ?? document;
  const bgColor = resolveCssVarValue('--bg-surface', computed, fallbacks);
  const inkColor = resolveCssVarValue('--ink-primary', computed, fallbacks);
  const fontSans = resolveCssVarValue('--font-sans', computed, fallbacks);

  const bgRect = doc.createElementNS(SVG_NS, 'rect');
  bgRect.setAttribute('data-export-backdrop', 'true');
  bgRect.setAttribute('x', String(vbX));
  bgRect.setAttribute('y', String(outVbY));
  bgRect.setAttribute('width', String(vbW));
  bgRect.setAttribute('height', String(outVbH));
  bgRect.setAttribute('fill', bgColor);

  const defsEl = clone.querySelector('defs');
  if (defsEl && defsEl.parentNode === clone) {
    clone.insertBefore(bgRect, defsEl.nextSibling);
  } else {
    clone.insertBefore(bgRect, clone.firstChild);
  }

  if (hasTitle && title) {
    const titleText = doc.createElementNS(SVG_NS, 'text');
    titleText.setAttribute('data-export-title', 'true');
    titleText.setAttribute('x', String(PAD_LEFT));
    titleText.setAttribute('y', String(vbY - 10));
    titleText.setAttribute('fill', inkColor);
    titleText.setAttribute('font-family', fontSans);
    titleText.setAttribute('font-size', '13');
    titleText.setAttribute('font-weight', '600');
    titleText.textContent = title.trim();
    clone.insertBefore(titleText, bgRect.nextSibling);
  }

  const serializer = new XMLSerializer();
  const serialized = serializer.serializeToString(clone);
  return replaceCssVarsInString(serialized, computed, fallbacks);
}

interface DirectLabelPlacement {
  id: string;
  label: string;
  color: string;
  y: number;
  endX: number;
  endY: number;
}

function deoverlapDirectLabels(
  items: DirectLabelPlacement[],
  minY: number,
  maxY: number,
  minGap = 13,
): DirectLabelPlacement[] {
  if (items.length === 0) return [];
  const sorted = [...items]
    .map((item) => ({
      ...item,
      y: Math.max(minY, Math.min(maxY, item.y)),
    }))
    .sort((a, b) => a.y - b.y);

  // Forward pass: push overlapping labels downward
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    if (sorted[i].y - prev.y < minGap) {
      sorted[i].y = prev.y + minGap;
    }
  }

  // Clamp bottom and backward pass: push upward if exceeding maxY
  const last = sorted[sorted.length - 1];
  if (last.y > maxY) {
    last.y = maxY;
    for (let i = sorted.length - 2; i >= 0; i--) {
      if (sorted[i + 1].y - sorted[i].y < minGap) {
        sorted[i].y = sorted[i + 1].y - minGap;
      }
    }
  }

  // Final guard so labels remain inside vertical bounds
  for (const item of sorted) {
    item.y = Math.max(minY, Math.min(maxY, item.y));
  }

  return sorted;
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
  integerXTicks = false,
  yScale = 'linear',
  directLabels = false,
}: ScientificPlot1DProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [internalHoverIdx, setInternalHoverIdx] = useState<number | null>(null);
  const rawId = useId();
  const clipId = `plot1d-clip-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  const safeHeight = Math.max(
    140,
    Number.isFinite(height) ? Math.round(height) : 240,
  );
  const padRight = directLabels ? PAD_RIGHT_DIRECT : PAD_RIGHT_DEFAULT;
  const plotWidth = SVG_WIDTH - PAD_LEFT - padRight;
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
    if (yScale === 'log') {
      if (
        yDomain &&
        Number.isFinite(yDomain[0]) &&
        Number.isFinite(yDomain[1]) &&
        yDomain[0] > 0 &&
        yDomain[1] > 0
      ) {
        const lo = Math.min(yDomain[0], yDomain[1]);
        const hi = Math.max(yDomain[0], yDomain[1]);
        if (lo === hi) {
          return { yMin: lo / 10, yMax: hi * 10 };
        }
        return { yMin: lo, yMax: hi };
      }

      let lo = Number.POSITIVE_INFINITY;
      let hi = Number.NEGATIVE_INFINITY;
      for (const s of series) {
        for (let i = 0; i < s.values.length; i++) {
          const v = s.values[i];
          if (!Number.isFinite(v) || v <= 0) continue;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= 0) {
        return { yMin: 1e-4, yMax: 1 };
      }
      if (lo === hi) {
        return { yMin: lo / 10, yMax: hi * 10 };
      }
      const logLo = Math.log10(lo);
      const logHi = Math.log10(hi);
      const pad = Math.max(0.08 * (logHi - logLo), 0.12);
      return {
        yMin: Math.pow(10, logLo - pad),
        yMax: Math.pow(10, logHi + pad),
      };
    }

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
  }, [series, yDomain, yScale]);

  const toSvgX = (xv: number): number => {
    if (!Number.isFinite(xv)) return PAD_LEFT;
    if (xMax === xMin) return PAD_LEFT + plotWidth * 0.5;
    return PAD_LEFT + ((xv - xMin) / (xMax - xMin)) * plotWidth;
  };

  const toSvgY = (yv: number): number => {
    if (!Number.isFinite(yv)) return PAD_TOP + plotHeight * 0.5;
    if (yScale === 'log') {
      if (yv <= 0 || yMin <= 0 || yMax <= 0) {
        return PAD_TOP + plotHeight;
      }
      const logMin = Math.log10(yMin);
      const logMax = Math.log10(yMax);
      const span = logMax - logMin;
      if (span <= 0 || !Number.isFinite(span)) {
        return PAD_TOP + plotHeight * 0.5;
      }
      return PAD_TOP + (1 - (Math.log10(yv) - logMin) / span) * plotHeight;
    }
    const span = yMax - yMin;
    if (span <= 0 || !Number.isFinite(span)) {
      return PAD_TOP + plotHeight * 0.5;
    }
    return PAD_TOP + (1 - (yv - yMin) / span) * plotHeight;
  };

  const xTicks = useMemo(
    () => buildNiceTicks(xMin, xMax, 5, integerXTicks),
    [xMin, xMax, integerXTicks],
  );
  const yTicks = useMemo(
    () =>
      yScale === 'log'
        ? buildLogTicks(yMin, yMax)
        : buildNiceTicks(yMin, yMax, 5, false),
    [yMin, yMax, yScale],
  );

  const seriesPaths = useMemo(() => {
    return series.map((s) => {
      const len = Math.min(x.length, s.values.length);
      const parts: string[] = [];
      let inSegment = false;
      let pointCount = 0;
      let firstPt: [number, number] | null = null;
      let lastPt: [number, number] | null = null;

      for (let i = 0; i < len; i++) {
        const xv = x[i];
        const yv = s.values[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv) || (yScale === 'log' && yv <= 0)) {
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
        lastPt = [sx, sy];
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
        lastPt,
      };
    });
  }, [series, x, xMin, xMax, yMin, yMax, yScale, plotWidth, plotHeight]);

  const directLabelItems = useMemo(() => {
    if (!directLabels) return [];
    const raw: DirectLabelPlacement[] = [];
    for (const { series: s, lastPt } of seriesPaths) {
      if (!lastPt) continue;
      raw.push({
        id: s.id,
        label: s.label,
        color: s.color,
        y: lastPt[1],
        endX: lastPt[0],
        endY: lastPt[1],
      });
    }
    return deoverlapDirectLabels(raw, PAD_TOP + 7, PAD_TOP + plotHeight - 7, 13);
  }, [directLabels, seriesPaths, plotHeight]);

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
  const isHoveringRef = useRef<boolean>(false);

  const handleClientX = (clientX: number, target: SVGRectElement) => {
    if (x.length === 0 || !Number.isFinite(clientX)) return;
    const rect = target.getBoundingClientRect();
    const idx = mapClientCoordToGridIndex(
      clientX - rect.left,
      rect.width,
      x.length,
      false,
    );
    isHoveringRef.current = true;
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
    if (!isHoveringRef.current && lastHoverIdxRef.current === null) {
      return;
    }
    isHoveringRef.current = false;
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
      const source = serializeStandaloneSvg(svgEl, title);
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
    <figure className={`editorial-card flex min-w-0 flex-col rounded-xl p-4 ${className}`}>
      {/* Header & Legend Row */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1">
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
        xmlns={SVG_NS}
        role="group"
        aria-label={ariaLabel}
        viewBox={`0 0 ${SVG_WIDTH} ${safeHeight}`}
        className="w-full select-none overflow-visible"
      >
        <defs>
          <clipPath id={clipId}>
            <rect
              x={PAD_LEFT}
              y={PAD_TOP}
              width={plotWidth}
              height={plotHeight}
            />
          </clipPath>
        </defs>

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
          if (yPos < PAD_TOP - 1 || yPos > PAD_TOP + plotHeight + 1) {
            return null;
          }
          return (
            <g key={`yt-${idx}`} data-testid="plot1d-ytick">
              <line
                x1={PAD_LEFT}
                x2={PAD_LEFT + plotWidth}
                y1={yPos}
                y2={yPos}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={
                  idx === 0 || idx === yTicks.length - 1 ? undefined : '2 3'
                }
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
          if (xPos < PAD_LEFT - 1 || xPos > PAD_LEFT + plotWidth + 1) {
            return null;
          }
          return (
            <g key={`xt-${idx}`} data-testid="plot1d-xtick">
              <line
                x1={xPos}
                x2={xPos}
                y1={PAD_TOP}
                y2={PAD_TOP + plotHeight}
                stroke="var(--border-hairline)"
                strokeWidth="1"
                strokeDasharray={
                  idx === 0 || idx === xTicks.length - 1 ? undefined : '2 3'
                }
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
                {formatScientificValue(tick, integerXTicks ? 0 : 3)}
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

        {/* Series curves (strictly clipped to inner plot frame) */}
        <g clipPath={`url(#${clipId})`}>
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
        </g>

        {/* Optional direct endpoint labels with solid ground halo + collision avoidance */}
        {directLabels && directLabelItems.length > 0 && (
          <g data-testid="plot1d-direct-labels" pointerEvents="none">
            {directLabelItems.map((item) => (
              <g key={`dl-${item.id}`}>
                {Math.abs(item.y - item.endY) > 2 && (
                  <line
                    x1={PAD_LEFT + plotWidth + 1}
                    y1={Math.max(PAD_TOP, Math.min(PAD_TOP + plotHeight, item.endY))}
                    x2={PAD_LEFT + plotWidth + 5}
                    y2={item.y}
                    stroke={item.color}
                    strokeWidth="1"
                    strokeOpacity="0.65"
                  />
                )}
                <text
                  data-direct-label={item.id}
                  x={PAD_LEFT + plotWidth + 7}
                  y={item.y + 3.5}
                  textAnchor="start"
                  fill={item.color}
                  paintOrder="stroke"
                  stroke="var(--bg-surface)"
                  strokeWidth="3.5"
                  strokeLinejoin="round"
                  style={{
                    fontFamily: 'var(--font-sans)',
                    fontSize: '10px',
                    fontWeight: 600,
                  }}
                >
                  {item.label}
                </text>
              </g>
            ))}
          </g>
        )}

        {/* Active vertical crosshair & clipped point markers */}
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
            <g clipPath={`url(#${clipId})`}>
              {series.map((s) => {
                const val = s.values[activeIndex];
                if (!Number.isFinite(val) || (yScale === 'log' && val <= 0)) {
                  return null;
                }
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
              <strong>
                {formatScientificValue(x[activeIndex], integerXTicks ? 0 : 4)}
              </strong>
            </span>
            {series.map((s) => {
              const val = s.values[activeIndex];
              return (
                <span
                  key={`rd-${s.id}`}
                  className="inline-flex items-center gap-1.5 text-ink"
                >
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
