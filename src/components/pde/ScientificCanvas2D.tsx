import { useEffect, useMemo, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import {
  computeFieldRange,
  formatScientificValue,
  getColormapGradientCSS,
  mapClientCoordToGridIndex,
  normalizeValue,
  sampleColormap,
  type ColormapName,
} from './colormaps';

export interface ScientificCanvas2DProps {
  data: number[][];
  xAxis: number[];
  yAxis: number[];
  colormap: ColormapName;
  min?: number;
  max?: number;
  title: string;
  xLabel?: string;
  yLabel?: string;
  unitLabel?: string;
  crosshair?: { ix: number; iy: number } | null;
  onHover?: (pos: { ix: number; iy: number } | null) => void;
  showExport?: boolean;
  className?: string;
  compact?: boolean;
  /** Enforce 1:1 square canvas geometry (default true for 2D spatial domains [0,1]^2; set false for space-time 4:3 panels). */
  aspectSquare?: boolean;
  /** Optional 2D signed level-set field phi(x, y) whose zero contour (phi = 0) is drawn over the heatmap. */
  contourField?: number[][];
}

function formatContourCoord(value: number): string {
  const rounded = Math.round(value * 1000) / 1000;
  return Object.is(rounded, -0) ? '0' : String(rounded);
}

/**
 * Pure marching-squares zero-contour extractor aligned with ScientificCanvas2D's
 * bottom-up mathematical orientation (iy = 0 at bottom -> canvas row ny - 1).
 *
 * Grid point (ix, iy) maps to cell center (ix + 0.5, (ny - 1 - iy) + 0.5) inside
 * viewBox="0 0 nx ny". Returns an empty string when no valid zero-crossings exist.
 */
export function extractZeroContourPath(field: number[][]): string {
  const ny = field.length;
  if (ny < 2) {
    return '';
  }
  const nx = field[0]?.length ?? 0;
  if (nx < 2) {
    return '';
  }

  const segments: string[] = [];

  const interpEdge = (
    ax: number,
    ay: number,
    va: number,
    bx: number,
    by: number,
    vb: number,
  ): [number, number] => {
    const denom = vb - va;
    const rawT = Math.abs(denom) < 1e-12 ? 0.5 : -va / denom;
    const t = Math.max(0, Math.min(1, rawT));
    return [ax + t * (bx - ax), ay + t * (by - ay)];
  };

  for (let iy = 0; iy < ny - 1; iy++) {
    const rowBottom = field[iy];
    const rowTop = field[iy + 1];
    if (!rowBottom || !rowTop) {
      continue;
    }

    const yBottom = ny - 1 - iy + 0.5;
    const yTop = ny - 2 - iy + 0.5;

    for (let ix = 0; ix < nx - 1; ix++) {
      const v0 = rowBottom[ix]; // BL: (ix, iy)
      const v1 = rowBottom[ix + 1]; // BR: (ix + 1, iy)
      const v2 = rowTop[ix + 1]; // TR: (ix + 1, iy + 1)
      const v3 = rowTop[ix]; // TL: (ix, iy + 1)

      if (
        !Number.isFinite(v0) ||
        !Number.isFinite(v1) ||
        !Number.isFinite(v2) ||
        !Number.isFinite(v3)
      ) {
        continue;
      }

      const mask =
        (v0 >= 0 ? 1 : 0) |
        (v1 >= 0 ? 2 : 0) |
        (v2 >= 0 ? 4 : 0) |
        (v3 >= 0 ? 8 : 0);

      if (mask === 0 || mask === 15) {
        continue;
      }

      const xLeft = ix + 0.5;
      const xRight = ix + 1.5;

      const edgePoint = (edge: number): [number, number] => {
        switch (edge) {
          case 0: // Bottom: BL -> BR
            return interpEdge(xLeft, yBottom, v0, xRight, yBottom, v1);
          case 1: // Right: BR -> TR
            return interpEdge(xRight, yBottom, v1, xRight, yTop, v2);
          case 2: // Top: TL -> TR
            return interpEdge(xLeft, yTop, v3, xRight, yTop, v2);
          case 3: // Left: BL -> TL
          default:
            return interpEdge(xLeft, yBottom, v0, xLeft, yTop, v3);
        }
      };

      let pairs: Array<[number, number]>;
      switch (mask) {
        case 1:
        case 14:
          pairs = [[3, 0]];
          break;
        case 2:
        case 13:
          pairs = [[0, 1]];
          break;
        case 3:
        case 12:
          pairs = [[3, 1]];
          break;
        case 4:
        case 11:
          pairs = [[1, 2]];
          break;
        case 5: {
          const center = 0.25 * (v0 + v1 + v2 + v3);
          pairs =
            center >= 0
              ? [
                  [0, 1],
                  [2, 3],
                ]
              : [
                  [3, 0],
                  [1, 2],
                ];
          break;
        }
        case 6:
        case 9:
          pairs = [[0, 2]];
          break;
        case 7:
        case 8:
          pairs = [[2, 3]];
          break;
        case 10: {
          const center = 0.25 * (v0 + v1 + v2 + v3);
          pairs =
            center >= 0
              ? [
                  [3, 0],
                  [1, 2],
                ]
              : [
                  [0, 1],
                  [2, 3],
                ];
          break;
        }
        default:
          pairs = [];
      }

      for (const [eA, eB] of pairs) {
        const [ax, ay] = edgePoint(eA);
        const [bx, by] = edgePoint(eB);
        if (
          !Number.isFinite(ax) ||
          !Number.isFinite(ay) ||
          !Number.isFinite(bx) ||
          !Number.isFinite(by)
        ) {
          continue;
        }
        if (Math.hypot(bx - ax, by - ay) < 1e-9) {
          continue;
        }
        segments.push(
          `M ${formatContourCoord(ax)} ${formatContourCoord(ay)} L ${formatContourCoord(bx)} ${formatContourCoord(by)}`,
        );
      }
    }
  }

  return segments.join(' ');
}

function slugifyFilename(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned || 'pde-field';
}

function readThemePalette(): {
  bg: string;
  border: string;
  ink: string;
  inkSecondary: string;
  inkMuted: string;
  fontSans: string;
  fontMono: string;
} {
  const isDark =
    typeof document !== 'undefined' &&
    (document.documentElement.dataset.theme === 'dark' ||
      document.documentElement.classList.contains('dark'));

  const defaults = isDark
    ? {
        bg: '#181C22',
        border: '#2A303B',
        ink: '#E8E6E1',
        inkSecondary: '#9AA4B2',
        inkMuted: '#8D98A7',
      }
    : {
        bg: '#FFFFFF',
        border: '#D8DCE0',
        ink: '#111111',
        inkSecondary: '#4A5058',
        inkMuted: '#5E6670',
      };

  if (typeof window === 'undefined' || typeof getComputedStyle !== 'function') {
    return {
      ...defaults,
      fontSans: 'Inter, sans-serif',
      fontMono: 'JetBrains Mono, monospace',
    };
  }

  const cs = getComputedStyle(document.documentElement);
  const pick = (varName: string, fallback: string) => {
    const val = cs.getPropertyValue(varName).trim();
    return val || fallback;
  };

  return {
    bg: pick('--bg-surface', defaults.bg),
    border: pick('--border-hairline', defaults.border),
    ink: pick('--ink-primary', defaults.ink),
    inkSecondary: pick('--ink-secondary', defaults.inkSecondary),
    inkMuted: pick('--ink-muted', defaults.inkMuted),
    fontSans: pick('--font-sans', 'Inter, sans-serif'),
    fontMono: pick('--font-mono', 'JetBrains Mono, monospace'),
  };
}

export function ScientificCanvas2D({
  data,
  xAxis,
  yAxis,
  colormap,
  min,
  max,
  title,
  xLabel = 'x',
  yLabel = 'y',
  unitLabel,
  crosshair,
  onHover,
  showExport = false,
  className = '',
  compact = false,
  aspectSquare = true,
  contourField,
}: ScientificCanvas2DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [internalHover, setInternalHover] = useState<{
    ix: number;
    iy: number;
  } | null>(null);

  const ny = data.length;
  const nx = ny > 0 ? (data[0]?.length ?? 0) : 0;

  const contour = useMemo(() => {
    if (!contourField || contourField.length < 2) {
      return null;
    }
    const cny = contourField.length;
    const cnx = contourField[0]?.length ?? 0;
    if (cnx < 2) {
      return null;
    }
    const path = extractZeroContourPath(contourField);
    if (!path) {
      return null;
    }
    return { path, nx: cnx, ny: cny };
  }, [contourField]);

  const { domainMin, domainMax, domainMid } = useMemo(() => {
    const autoRange = computeFieldRange(data);
    const resolvedMin =
      min !== undefined && Number.isFinite(min) ? min : autoRange.min;
    const resolvedMax =
      max !== undefined && Number.isFinite(max) ? max : autoRange.max;
    const lo = Math.min(resolvedMin, resolvedMax);
    const hi = Math.max(resolvedMin, resolvedMax);
    return {
      domainMin: lo,
      domainMax: hi,
      domainMid: lo + (hi - lo) * 0.5,
    };
  }, [data, min, max]);

  const activeCrosshair = useMemo(() => {
    const raw = crosshair !== undefined ? crosshair : internalHover;
    if (
      !raw ||
      nx <= 0 ||
      ny <= 0 ||
      !Number.isFinite(raw.ix) ||
      !Number.isFinite(raw.iy)
    ) {
      return null;
    }
    const ix = Math.max(0, Math.min(nx - 1, Math.round(raw.ix)));
    const iy = Math.max(0, Math.min(ny - 1, Math.round(raw.iy)));
    return { ix, iy };
  }, [crosshair, internalHover, nx, ny]);

  // Draw 2D heatmap into canvas with bottom-up mathematical orientation (iy = 0 at bottom)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    const ctx = canvas.getContext('2d');
    if (nx <= 0 || ny <= 0) {
      if (ctx && typeof ctx.clearRect === 'function') {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }

    if (!ctx || typeof ctx.createImageData !== 'function') {
      return;
    }

    const dpr =
      typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio)
        ? Math.min(3, Math.max(1, window.devicePixelRatio))
        : 1;
    const baseLongest = compact ? 224 : 320;
    const scale = Math.max(1, Math.ceil((baseLongest * dpr) / Math.max(nx, ny)));
    const targetW = Math.min(1024, nx * scale);
    const targetH = Math.min(1024, ny * scale);

    // Populate nx x ny RGBA buffer bottom-up: canvas row 0 (top) = iy = ny - 1
    const imgData = ctx.createImageData(nx, ny);
    const buf = imgData.data;

    for (let canvasRow = 0; canvasRow < ny; canvasRow++) {
      const iy = ny - 1 - canvasRow;
      const row = data[iy];
      const rowOffset = canvasRow * nx * 4;
      for (let ix = 0; ix < nx; ix++) {
        const rawVal = row ? row[ix] : Number.NaN;
        const t = normalizeValue(rawVal, domainMin, domainMax);
        const [r, g, b] = sampleColormap(colormap, t);
        const p = rowOffset + ix * 4;
        buf[p] = r;
        buf[p + 1] = g;
        buf[p + 2] = b;
        buf[p + 3] = 255;
      }
    }

    // Use offscreen canvas to upscale cleanly onto hi-DPI display canvas when available
    if (
      typeof document !== 'undefined' &&
      (targetW !== nx || targetH !== ny) &&
      typeof ctx.drawImage === 'function'
    ) {
      const offscreen = document.createElement('canvas');
      offscreen.width = nx;
      offscreen.height = ny;
      const offCtx = offscreen.getContext('2d');
      if (offCtx && typeof offCtx.putImageData === 'function') {
        offCtx.putImageData(imgData, 0, 0);
        canvas.width = targetW;
        canvas.height = targetH;
        ctx.imageSmoothingEnabled = false;
        ctx.clearRect(0, 0, targetW, targetH);
        ctx.drawImage(offscreen, 0, 0, targetW, targetH);
        return;
      }
    }

    canvas.width = nx;
    canvas.height = ny;
    ctx.putImageData(imgData, 0, 0);
  }, [data, nx, ny, colormap, domainMin, domainMax, compact]);

  const lastHoverRef = useRef<{ ix: number; iy: number } | null>(null);
  const isHoveringRef = useRef<boolean>(false);

  const handleClientCoords = (
    clientX: number,
    clientY: number,
    target: HTMLDivElement,
  ) => {
    if (nx <= 0 || ny <= 0 || !Number.isFinite(clientX) || !Number.isFinite(clientY)) {
      return;
    }
    const rect = target.getBoundingClientRect();
    const ix = mapClientCoordToGridIndex(clientX - rect.left, rect.width, nx, false);
    const iy = mapClientCoordToGridIndex(clientY - rect.top, rect.height, ny, true);
    isHoveringRef.current = true;
    if (lastHoverRef.current?.ix === ix && lastHoverRef.current?.iy === iy) {
      return;
    }
    const next = { ix, iy };
    lastHoverRef.current = next;
    if (crosshair === undefined) {
      setInternalHover(next);
    }
    onHover?.(next);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    handleClientCoords(e.clientX, e.clientY, e.currentTarget);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    handleClientCoords(e.clientX, e.clientY, e.currentTarget);
  };

  const handleLeave = () => {
    if (!isHoveringRef.current && lastHoverRef.current === null) {
      return;
    }
    isHoveringRef.current = false;
    lastHoverRef.current = null;
    if (crosshair === undefined) {
      setInternalHover(null);
    }
    onHover?.(null);
  };

  const xTicks = useMemo(() => {
    if (xAxis.length === 0) return { start: '—', mid: '—', end: '—' };
    const midIdx = Math.floor((xAxis.length - 1) / 2);
    return {
      start: formatScientificValue(xAxis[0], 2),
      mid: formatScientificValue(xAxis[midIdx], 2),
      end: formatScientificValue(xAxis[xAxis.length - 1], 2),
    };
  }, [xAxis]);

  const yTicks = useMemo(() => {
    if (yAxis.length === 0) return { top: '—', mid: '—', bottom: '—' };
    const midIdx = Math.floor((yAxis.length - 1) / 2);
    return {
      top: formatScientificValue(yAxis[yAxis.length - 1], 2),
      mid: formatScientificValue(yAxis[midIdx], 2),
      bottom: formatScientificValue(yAxis[0], 2),
    };
  }, [yAxis]);

  const colorbarTicks = useMemo(
    () => ({
      max: formatScientificValue(domainMax, 3),
      mid: formatScientificValue(domainMid, 3),
      min: formatScientificValue(domainMin, 3),
    }),
    [domainMax, domainMid, domainMin],
  );

  const handleExportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      let dataUrl: string | null = null;

      // Render a publication-ready composite offscreen canvas with backdrop,
      // title, scaled heatmap, Y/X axes & ticks, and colorbar gradient + labels.
      if (typeof document !== 'undefined') {
        const plotW = aspectSquare ? 480 : 560;
        const plotH = aspectSquare ? 480 : 420;
        const padTop = unitLabel ? 72 : 54;
        const padLeft = 78;
        const padBottom = 64;
        const cbGap = 20;
        const cbW = 18;
        const padRight = 104;

        const outW = padLeft + plotW + cbGap + cbW + padRight;
        const outH = padTop + plotH + padBottom;

        const composite = document.createElement('canvas');
        composite.width = outW;
        composite.height = outH;
        const outCtx = composite.getContext('2d');

        if (
          outCtx &&
          typeof outCtx.fillRect === 'function' &&
          typeof outCtx.drawImage === 'function'
        ) {
          const palette = readThemePalette();

          // Solid crisp backdrop
          outCtx.fillStyle = palette.bg;
          outCtx.fillRect(0, 0, outW, outH);

          // Title & optional unit subtitle
          if (typeof outCtx.fillText === 'function') {
            outCtx.fillStyle = palette.ink;
            outCtx.font = `600 18px ${palette.fontSans}`;
            outCtx.textAlign = 'left';
            outCtx.textBaseline = 'top';
            outCtx.fillText(title, padLeft, 18);

            if (unitLabel) {
              outCtx.fillStyle = palette.inkMuted;
              outCtx.font = `400 12px ${palette.fontMono}`;
              outCtx.fillText(unitLabel, padLeft, 44);
            }
          }

          // Heatmap image & frame border
          outCtx.imageSmoothingEnabled = false;
          outCtx.drawImage(canvas, padLeft, padTop, plotW, plotH);
          if (typeof outCtx.strokeRect === 'function') {
            outCtx.strokeStyle = palette.border;
            outCtx.lineWidth = 1;
            outCtx.strokeRect(padLeft + 0.5, padTop + 0.5, plotW - 1, plotH - 1);
          }

          // Y-axis ticks & rotated label
          if (typeof outCtx.fillText === 'function') {
            outCtx.fillStyle = palette.inkMuted;
            outCtx.font = `400 12px ${palette.fontMono}`;
            outCtx.textAlign = 'right';
            outCtx.textBaseline = 'top';
            outCtx.fillText(yTicks.top, padLeft - 10, padTop);
            outCtx.textBaseline = 'middle';
            outCtx.fillText(yTicks.mid, padLeft - 10, padTop + plotH / 2);
            outCtx.textBaseline = 'bottom';
            outCtx.fillText(yTicks.bottom, padLeft - 10, padTop + plotH);

            if (
              typeof outCtx.save === 'function' &&
              typeof outCtx.translate === 'function' &&
              typeof outCtx.rotate === 'function' &&
              typeof outCtx.restore === 'function'
            ) {
              outCtx.save();
              outCtx.translate(20, padTop + plotH / 2);
              outCtx.rotate(-Math.PI / 2);
              outCtx.fillStyle = palette.inkSecondary;
              outCtx.font = `500 13px ${palette.fontMono}`;
              outCtx.textAlign = 'center';
              outCtx.textBaseline = 'middle';
              outCtx.fillText(yLabel, 0, 0);
              outCtx.restore();
            }

            // X-axis ticks & centered label
            outCtx.fillStyle = palette.inkMuted;
            outCtx.font = `400 12px ${palette.fontMono}`;
            outCtx.textBaseline = 'top';
            outCtx.textAlign = 'left';
            outCtx.fillText(xTicks.start, padLeft, padTop + plotH + 10);
            outCtx.textAlign = 'center';
            outCtx.fillText(xTicks.mid, padLeft + plotW / 2, padTop + plotH + 10);
            outCtx.textAlign = 'right';
            outCtx.fillText(xTicks.end, padLeft + plotW, padTop + plotH + 10);

            outCtx.fillStyle = palette.inkSecondary;
            outCtx.font = `500 13px ${palette.fontMono}`;
            outCtx.textAlign = 'center';
            outCtx.fillText(xLabel, padLeft + plotW / 2, padTop + plotH + 34);
          }

          // Vertical perceptual colorbar gradient
          const cbX = padLeft + plotW + cbGap;
          const steps = plotH;
          for (let row = 0; row < steps; row++) {
            const t = 1 - row / Math.max(1, steps - 1);
            const [r, g, b] = sampleColormap(colormap, t);
            outCtx.fillStyle = `rgb(${r}, ${g}, ${b})`;
            outCtx.fillRect(cbX, padTop + row, cbW, 1);
          }
          if (typeof outCtx.strokeRect === 'function') {
            outCtx.strokeStyle = palette.border;
            outCtx.lineWidth = 1;
            outCtx.strokeRect(cbX + 0.5, padTop + 0.5, cbW - 1, plotH - 1);
          }

          // Colorbar min / mid / max labels
          if (typeof outCtx.fillText === 'function') {
            const labelX = cbX + cbW + 8;
            outCtx.fillStyle = palette.inkMuted;
            outCtx.font = `400 12px ${palette.fontMono}`;
            outCtx.textAlign = 'left';
            outCtx.textBaseline = 'top';
            outCtx.fillText(colorbarTicks.max, labelX, padTop);
            outCtx.textBaseline = 'middle';
            outCtx.fillText(colorbarTicks.mid, labelX, padTop + plotH / 2);
            outCtx.textBaseline = 'bottom';
            outCtx.fillText(colorbarTicks.min, labelX, padTop + plotH);
          }

          dataUrl = composite.toDataURL('image/png');
        }
      }

      if (!dataUrl) {
        dataUrl = canvas.toDataURL('image/png');
      }
      if (!dataUrl) return;

      const anchor = document.createElement('a');
      anchor.href = dataUrl;
      anchor.download = `${slugifyFilename(title)}.png`;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
    } catch {
      // Ignore export errors in restricted/headless environments
    }
  };

  const colorbarGradient = useMemo(
    () => getColormapGradientCSS(colormap, 'to top'),
    [colormap],
  );

  const readout = useMemo(() => {
    if (!activeCrosshair) return null;
    const { ix, iy } = activeCrosshair;
    const xVal = xAxis[ix] ?? ix;
    const yVal = yAxis[iy] ?? iy;
    const cellVal = data[iy]?.[ix] ?? Number.NaN;
    return {
      xStr: formatScientificValue(xVal, 3),
      yStr: formatScientificValue(yVal, 3),
      valStr: formatScientificValue(cellVal, 4),
    };
  }, [activeCrosshair, xAxis, yAxis, data]);

  const crosshairLeftPct =
    activeCrosshair && nx > 0 ? ((activeCrosshair.ix + 0.5) / nx) * 100 : null;
  const crosshairTopPct =
    activeCrosshair && ny > 0
      ? ((ny - 1 - activeCrosshair.iy + 0.5) / ny) * 100
      : null;

  return (
    <figure
      className={`flex min-w-0 flex-col bg-transparent ${
        compact ? 'p-1.5' : 'p-2'
      } ${className}`}
    >
      {/* Header: title, unit label, and optional PNG export */}
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="min-w-0">
          <figcaption
            className={`truncate font-medium text-ink ${
              compact ? 'text-[13px]' : 'text-sm'
            }`}
          >
            {title}
          </figcaption>
          {unitLabel && (
            <span className="text-xs text-ink-muted tabular-nums">
              {unitLabel}
            </span>
          )}
        </div>
        {showExport && (
          <button
            type="button"
            onClick={handleExportPng}
            aria-label={`Export ${title} as PNG`}
            title="Export PNG"
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-subtle px-2 py-1 text-xs text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <Download className="h-3 w-3" aria-hidden="true" />
            <span>PNG</span>
          </button>
        )}
      </div>

      {/* Exact 2-row x 3-column CSS Grid:
          Row 1: [Y-axis (auto)] | [Canvas (minmax(0,1fr))] | [Colorbar + fixed-width ticks (auto)]
          Row 2: [empty]         | [X-axis ticks & label]   | [empty] */}
      <div
        data-testid="canvas2d-grid"
        className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-stretch gap-x-2 gap-y-1"
      >
        {/* Row 1, Col 1: Y-axis label and ticks (exact canvas height) */}
        <div className="flex items-stretch gap-1">
          <div className="flex items-center justify-center">
            <span className="font-mono text-[10px] text-ink-muted [writing-mode:vertical-rl] rotate-180">
              {yLabel}
            </span>
          </div>
          <div className="flex flex-col justify-between text-right font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span>{yTicks.top}</span>
            <span>{yTicks.mid}</span>
            <span>{yTicks.bottom}</span>
          </div>
        </div>

        {/* Row 1, Col 2: Interactive canvas plot area */}
        <div
          data-testid="canvas2d-plot-area"
          onPointerMove={handlePointerMove}
          onPointerLeave={handleLeave}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleLeave}
          className={`relative w-full min-w-0 cursor-crosshair overflow-hidden rounded-md border border-hairline bg-subtle ${
            aspectSquare ? 'aspect-square' : 'aspect-[4/3]'
          }`}
        >
          <canvas
            ref={canvasRef}
            aria-label={`${title} 2D heatmap`}
            role="img"
            className="block h-full w-full"
            style={{ imageRendering: 'pixelated' }}
          />

          {/* Zero-level-set interface contour overlay (phi = 0) */}
          {contour && (
            <svg
              data-testid="interface-contour-overlay"
              aria-hidden="true"
              viewBox={`0 0 ${contour.nx} ${contour.ny}`}
              preserveAspectRatio="none"
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              <path
                d={contour.path}
                fill="none"
                stroke="rgba(15, 23, 42, 0.85)"
                strokeWidth={2.75}
                strokeLinecap="round"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
              <path
                d={contour.path}
                fill="none"
                stroke="rgba(255, 255, 255, 0.96)"
                strokeWidth={1.35}
                strokeDasharray="5 3"
                strokeLinecap="round"
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
            </svg>
          )}

          {/* Synchronized crosshair overlay */}
          {crosshairLeftPct !== null && crosshairTopPct !== null && (
            <>
              <div
                data-testid="canvas2d-crosshair-v"
                aria-hidden="true"
                className="pointer-events-none absolute top-0 bottom-0 w-px -translate-x-1/2 bg-white/90 shadow-[0_0_0_1px_rgba(0,0,0,0.45)]"
                style={{ left: `${crosshairLeftPct}%` }}
              />
              <div
                data-testid="canvas2d-crosshair-h"
                aria-hidden="true"
                className="pointer-events-none absolute right-0 left-0 h-px -translate-y-1/2 bg-white/90 shadow-[0_0_0_1px_rgba(0,0,0,0.45)]"
                style={{ top: `${crosshairTopPct}%` }}
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-black/75 bg-white"
                style={{
                  left: `${crosshairLeftPct}%`,
                  top: `${crosshairTopPct}%`,
                }}
              />
            </>
          )}
        </div>

        {/* Row 1, Col 3: Perceptual Colorbar + fixed-width numeric ticks (exact canvas height) */}
        <div
          data-testid="canvas2d-colorbar"
          className="flex shrink-0 items-stretch gap-1.5"
        >
          <div
            aria-hidden="true"
            className={`shrink-0 rounded-sm border border-hairline ${
              compact ? 'w-2.5' : 'w-3'
            }`}
            style={{ backgroundImage: colorbarGradient }}
          />
          <div className="flex w-[4.25rem] shrink-0 flex-col justify-between text-left font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span className="truncate">{colorbarTicks.max}</span>
            <span className="truncate">{colorbarTicks.mid}</span>
            <span className="truncate">{colorbarTicks.min}</span>
          </div>
        </div>

        {/* Row 2, Col 1: empty corner */}
        <div aria-hidden="true" />

        {/* Row 2, Col 2: X-axis ticks & label */}
        <div className="min-w-0">
          <div className="flex items-center justify-between font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span>{xTicks.start}</span>
            <span>{xTicks.mid}</span>
            <span>{xTicks.end}</span>
          </div>
          <div className="mt-0.5 text-center font-mono text-[10px] text-ink-muted">
            {xLabel}
          </div>
        </div>

        {/* Row 2, Col 3: empty corner */}
        <div aria-hidden="true" />
      </div>

      {/* Synchronized numeric readout pill */}
      <div
        data-testid="canvas2d-readout"
        className="mt-2 flex min-h-6 items-center justify-between rounded-md border border-hairline bg-subtle/70 px-2.5 py-1 font-mono text-[11px] tabular-nums"
      >
        {readout ? (
          <span className="truncate text-ink">
            <span className="text-ink-muted">{xLabel}=</span>
            {readout.xStr}
            <span className="mx-1.5 text-ink-muted">·</span>
            <span className="text-ink-muted">{yLabel}=</span>
            {readout.yStr}
            <span className="mx-1.5 text-ink-muted">→</span>
            <strong className="font-semibold text-ink">{readout.valStr}</strong>
          </span>
        ) : (
          <span className="text-ink-muted">
            Hover field to inspect ({xLabel}, {yLabel})
          </span>
        )}
      </div>
    </figure>
  );
}

export default ScientificCanvas2D;
