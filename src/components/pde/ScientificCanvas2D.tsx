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
}

function slugifyFilename(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned || 'pde-field';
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
}: ScientificCanvas2DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [internalHover, setInternalHover] = useState<{
    ix: number;
    iy: number;
  } | null>(null);

  const ny = data.length;
  const nx = ny > 0 ? (data[0]?.length ?? 0) : 0;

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
    if (!raw || nx <= 0 || ny <= 0) {
      return null;
    }
    const ix = Math.max(0, Math.min(nx - 1, Math.round(raw.ix)));
    const iy = Math.max(0, Math.min(ny - 1, Math.round(raw.iy)));
    return { ix, iy };
  }, [crosshair, internalHover, nx, ny]);

  // Draw 2D heatmap into canvas with bottom-up mathematical orientation (iy = 0 at bottom)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || nx <= 0 || ny <= 0) {
      return;
    }

    const ctx = canvas.getContext('2d');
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
    lastHoverRef.current = null;
    if (crosshair === undefined) {
      setInternalHover(null);
    }
    onHover?.(null);
  };

  const handleExportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      const dataUrl = canvas.toDataURL('image/png');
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
      className={`editorial-card flex flex-col rounded-xl ${
        compact ? 'p-3' : 'p-4'
      } ${className}`}
    >
      {/* Header: title, unit label, and optional PNG export */}
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <div className="min-w-0">
          <figcaption
            className={`truncate font-medium text-ink ${
              compact ? 'text-xs' : 'text-sm'
            }`}
          >
            {title}
          </figcaption>
          {unitLabel && (
            <span className="font-mono text-[11px] text-ink-muted">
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
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-hairline bg-subtle px-2 py-1 font-mono text-[11px] text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <Download className="h-3 w-3" aria-hidden="true" />
            <span>PNG</span>
          </button>
        )}
      </div>

      {/* Main plot row: Y-axis ticks + Canvas with crosshair + Perceptual Colorbar */}
      <div className="flex items-stretch gap-2">
        {/* Y-axis label and ticks */}
        <div className="flex shrink-0 items-stretch gap-1">
          <div className="flex items-center justify-center">
            <span className="font-mono text-[10px] text-ink-muted [writing-mode:vertical-rl] rotate-180">
              {yLabel}
            </span>
          </div>
          <div className="flex flex-col justify-between py-0.5 text-right font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span>{yTicks.top}</span>
            <span>{yTicks.mid}</span>
            <span>{yTicks.bottom}</span>
          </div>
        </div>

        {/* Interactive canvas plot area */}
        <div className="min-w-0 flex-1">
          <div
            data-testid="canvas2d-plot-area"
            onPointerMove={handlePointerMove}
            onPointerLeave={handleLeave}
            onMouseMove={handleMouseMove}
            onMouseLeave={handleLeave}
            className={`relative w-full cursor-crosshair overflow-hidden rounded-md border border-hairline bg-subtle ${
              compact ? 'aspect-square max-h-52' : 'aspect-[4/3]'
            }`}
          >
            <canvas
              ref={canvasRef}
              aria-label={`${title} 2D heatmap`}
              role="img"
              className="block h-full w-full"
              style={{ imageRendering: 'pixelated' }}
            />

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

          {/* X-axis ticks & label */}
          <div className="mt-1 flex items-center justify-between font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span>{xTicks.start}</span>
            <span>{xTicks.mid}</span>
            <span>{xTicks.end}</span>
          </div>
          <div className="mt-0.5 text-center font-mono text-[10px] text-ink-muted">
            {xLabel}
          </div>
        </div>

        {/* Perceptual Colorbar */}
        <div
          data-testid="canvas2d-colorbar"
          className="flex shrink-0 items-stretch gap-1.5 pb-4"
        >
          <div
            aria-hidden="true"
            className={`rounded-sm border border-hairline ${
              compact ? 'w-2.5' : 'w-3'
            }`}
            style={{ backgroundImage: colorbarGradient }}
          />
          <div className="flex flex-col justify-between py-0.5 font-mono text-[10px] leading-none text-ink-muted tabular-nums">
            <span>{formatScientificValue(domainMax, 3)}</span>
            <span>{formatScientificValue(domainMid, 3)}</span>
            <span>{formatScientificValue(domainMin, 3)}</span>
          </div>
        </div>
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
