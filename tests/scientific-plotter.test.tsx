// @vitest-environment jsdom
import { StrictMode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import {
  buildLogTicks,
  buildNiceTicks,
  computeFieldRange,
  computeRelativeL2,
  formatScientificValue,
  mapClientCoordToGridIndex,
  normalizeValue,
  sampleColormap,
  synthesizeBasisPartialSum,
  type ColormapName,
} from '../src/components/pde/colormaps';
import {
  ScientificPlot1D,
  serializeStandaloneSvg,
  type PlotSeries1D,
} from '../src/components/pde/ScientificPlot1D';
import {
  ScientificCanvas2D,
  extractZeroContourPath,
} from '../src/components/pde/ScientificCanvas2D';
import { PdeDatasetSchema } from '../src/types/pde';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('colormaps & normalization', () => {
  it('handles normal ranges, clamping, constant fields (min === max), inverted bounds, and non-finite inputs safely', () => {
    expect(normalizeValue(0, 0, 10)).toBe(0);
    expect(normalizeValue(5, 0, 10)).toBeCloseTo(0.5, 10);
    expect(normalizeValue(10, 0, 10)).toBe(1);
    expect(normalizeValue(-4, 0, 10)).toBe(0);
    expect(normalizeValue(25, 0, 10)).toBe(1);

    // Constant field (min === max) returns 0.5 for finite values
    expect(normalizeValue(3.14, 3.14, 3.14)).toBe(0.5);
    expect(normalizeValue(0, 0, 0)).toBe(0.5);

    // Inverted bounds (min > max) stays finite in [0, 1]
    const inv = normalizeValue(4, 10, 0);
    expect(Number.isFinite(inv)).toBe(true);
    expect(inv).toBeGreaterThanOrEqual(0);
    expect(inv).toBeLessThanOrEqual(1);

    // Non-finite inputs return 0 and never NaN
    expect(normalizeValue(Number.NaN, 0, 1)).toBe(0);
    expect(normalizeValue(Number.POSITIVE_INFINITY, 0, 1)).toBe(0);
    expect(normalizeValue(Number.NEGATIVE_INFINITY, 0, 1)).toBe(0);
    expect(normalizeValue(0.5, Number.NaN, 1)).toBe(0);
    expect(normalizeValue(0.5, 0, Number.POSITIVE_INFINITY)).toBe(0);
    expect(normalizeValue(Number.NaN, 5, 5)).toBe(0);
  });

  it('maps 0, 0.5, 1 accurately for viridis, inferno, and rdbu_r', () => {
    // Viridis: deep purple -> teal -> bright yellow
    const v0 = sampleColormap('viridis', 0);
    const vMid = sampleColormap('viridis', 0.5);
    const v1 = sampleColormap('viridis', 1);
    expect(v0).toEqual([68, 1, 84]);
    expect(vMid[0]).toBeGreaterThanOrEqual(25);
    expect(vMid[0]).toBeLessThanOrEqual(42);
    expect(vMid[1]).toBeGreaterThanOrEqual(135);
    expect(vMid[1]).toBeLessThanOrEqual(155);
    expect(vMid[2]).toBeGreaterThanOrEqual(130);
    expect(vMid[2]).toBeLessThanOrEqual(150);
    expect(v1).toEqual([253, 231, 37]);

    // Inferno: near black -> crimson -> pale yellow
    const i0 = sampleColormap('inferno', 0);
    const iMid = sampleColormap('inferno', 0.5);
    const i1 = sampleColormap('inferno', 1);
    expect(i0).toEqual([0, 0, 4]);
    expect(iMid[0]).toBeGreaterThanOrEqual(175);
    expect(iMid[0]).toBeLessThanOrEqual(200);
    expect(iMid[1]).toBeGreaterThanOrEqual(45);
    expect(iMid[1]).toBeLessThanOrEqual(70);
    expect(iMid[2]).toBeGreaterThanOrEqual(72);
    expect(iMid[2]).toBeLessThanOrEqual(96);
    expect(i1).toEqual([252, 255, 164]);

    // RdBu_r: deep blue -> neutral near-white -> deep red
    const r0 = sampleColormap('rdbu_r', 0);
    const rMid = sampleColormap('rdbu_r', 0.5);
    const r1 = sampleColormap('rdbu_r', 1);
    expect(r0).toEqual([5, 48, 97]);
    expect(rMid[0]).toBeGreaterThanOrEqual(240);
    expect(rMid[1]).toBeGreaterThanOrEqual(240);
    expect(rMid[2]).toBeGreaterThanOrEqual(240);
    expect(r1).toEqual([103, 0, 31]);
  });

  it('guards NaN and out-of-range t values in sampleColormap without producing NaN RGB channels', () => {
    const names: ColormapName[] = ['viridis', 'inferno', 'rdbu_r'];
    const weirdTs = [
      Number.NaN,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
      -10,
      -0.001,
      1.001,
      42,
    ];

    for (const name of names) {
      for (const t of weirdTs) {
        const rgb = sampleColormap(name, t);
        expect(rgb).toHaveLength(3);
        for (const ch of rgb) {
          expect(Number.isFinite(ch)).toBe(true);
          expect(Number.isInteger(ch)).toBe(true);
          expect(ch).toBeGreaterThanOrEqual(0);
          expect(ch).toBeLessThanOrEqual(255);
        }
      }
    }

    // Mutating returned tuple must not corrupt the cached LUT
    const sample = sampleColormap('viridis', 0);
    sample[0] = 0;
    expect(sampleColormap('viridis', 0)).toEqual([68, 1, 84]);
  });

  it('computes field ranges while ignoring non-finite cells and handling empty fields', () => {
    expect(
      computeFieldRange([
        [1, Number.NaN, -2.5],
        [Number.POSITIVE_INFINITY, 4.25, Number.NEGATIVE_INFINITY],
      ]),
    ).toEqual({ min: -2.5, max: 4.25 });

    expect(computeFieldRange([])).toEqual({ min: 0, max: 0 });
    expect(computeFieldRange([[], []])).toEqual({ min: 0, max: 0 });
    expect(
      computeFieldRange([[Number.NaN, Number.POSITIVE_INFINITY]]),
    ).toEqual({ min: 0, max: 0 });
  });
});

describe('synthesizeBasisPartialSum & computeRelativeL2', () => {
  it('computes b0 + sum_{k=1}^p b_k * tau_k(y) accurately for rank p = 0..P and clamps out-of-range rank', () => {
    const coeffs = [2, -0.5, 4];
    const trunkModes = [
      [1, 2, 3],
      [10, 0, -4],
      [0.25, 0.5, 1],
    ];
    const bias = 1.5;

    // p = 0 -> constant bias
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, 0)).toEqual([
      1.5, 1.5, 1.5,
    ]);

    // p = 1 -> 1.5 + 2*[1, 2, 3] = [3.5, 5.5, 7.5]
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, 1)).toEqual([
      3.5, 5.5, 7.5,
    ]);

    // p = 2 -> [3.5, 5.5, 7.5] - 0.5*[10, 0, -4] = [-1.5, 5.5, 9.5]
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, 2)).toEqual([
      -1.5, 5.5, 9.5,
    ]);

    // p = 3 -> [-1.5, 5.5, 9.5] + 4*[0.25, 0.5, 1] = [-0.5, 7.5, 13.5]
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, 3)).toEqual([
      -0.5, 7.5, 13.5,
    ]);

    // Clamping rank > P and rank < 0
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, 99)).toEqual([
      -0.5, 7.5, 13.5,
    ]);
    expect(synthesizeBasisPartialSum(coeffs, trunkModes, bias, -3)).toEqual([
      1.5, 1.5, 1.5,
    ]);
    expect(
      synthesizeBasisPartialSum(coeffs, trunkModes, bias, Number.NaN),
    ).toEqual([1.5, 1.5, 1.5]);

    // Empty trunkModes returns []
    expect(synthesizeBasisPartialSum(coeffs, [], bias, 2)).toEqual([]);
  });

  it('computes safe relative L2 error and returns 0 when target norm is 0', () => {
    // ||[1, 1] - [1, 1]|| / ||[1, 1]|| = 0
    expect(computeRelativeL2([1, 1], [1, 1])).toBe(0);

    // ||[4, 0] - [1, 4]|| = sqrt(9 + 16) = 5; ||[1, 4]|| = sqrt(17)
    expect(computeRelativeL2([4, 0], [1, 4])).toBeCloseTo(
      5 / Math.sqrt(17),
      10,
    );

    // Zero target norm -> 0 (not NaN/Infinity)
    expect(computeRelativeL2([1, 2], [0, 0])).toBe(0);
    expect(computeRelativeL2([], [])).toBe(0);
  });
});

describe('mapClientCoordToGridIndex', () => {
  it('maps pixel offsets to valid grid indices for normal and inverted axes', () => {
    expect(mapClientCoordToGridIndex(0, 100, 4, false)).toBe(0);
    expect(mapClientCoordToGridIndex(24, 100, 4, false)).toBe(0);
    expect(mapClientCoordToGridIndex(25, 100, 4, false)).toBe(1);
    expect(mapClientCoordToGridIndex(99, 100, 4, false)).toBe(3);
    expect(mapClientCoordToGridIndex(100, 100, 4, false)).toBe(3);
    expect(mapClientCoordToGridIndex(-20, 100, 4, false)).toBe(0);
    expect(mapClientCoordToGridIndex(200, 100, 4, false)).toBe(3);

    // Inverted y-axis: top pixel (0) -> iy = count - 1, bottom pixel (99) -> iy = 0
    expect(mapClientCoordToGridIndex(0, 100, 4, true)).toBe(3);
    expect(mapClientCoordToGridIndex(24, 100, 4, true)).toBe(3);
    expect(mapClientCoordToGridIndex(25, 100, 4, true)).toBe(2);
    expect(mapClientCoordToGridIndex(99, 100, 4, true)).toBe(0);
    expect(mapClientCoordToGridIndex(100, 100, 4, true)).toBe(0);

    // Degenerate dimensions
    expect(mapClientCoordToGridIndex(10, 0, 4, false)).toBe(0);
    expect(mapClientCoordToGridIndex(10, 100, 1, true)).toBe(0);
    expect(mapClientCoordToGridIndex(Number.NaN, 100, 4, false)).toBe(0);
  });
});

describe('ScientificPlot1D', () => {
  const x = [0, 0.25, 0.5, 0.75, 1.0];
  const series: PlotSeries1D[] = [
    {
      id: 'gt',
      label: 'Ground Truth',
      values: [0, 0.5, 1.0, 0.5, 0],
      color: '#1A1D21',
    },
    {
      id: 'deeponet',
      label: 'DeepONet',
      values: [0.02, 0.48, 0.96, 0.52, -0.01],
      color: '#2B5B84',
      dashed: true,
    },
  ];

  it('renders SVG paths for each series with accessible labels and legend', () => {
    const { container } = render(
      <StrictMode>
        <ScientificPlot1D
          x={x}
          series={series}
          xLabel="x"
          yLabel="u(x)"
          title="1D Antiderivative Prediction"
        />
      </StrictMode>,
    );

    const svg = screen.getByRole('group', {
      name: /1D Antiderivative Prediction/i,
    });
    expect(svg.tagName.toLowerCase()).toBe('svg');

    const gtPath = container.querySelector('path[data-series-id="gt"]');
    const deepPath = container.querySelector('path[data-series-id="deeponet"]');
    expect(gtPath).not.toBeNull();
    expect(deepPath).not.toBeNull();
    expect(gtPath?.getAttribute('d')).toMatch(/^M/);
    expect(gtPath?.getAttribute('d')).not.toContain('NaN');
    expect(deepPath?.getAttribute('stroke-dasharray')).toBeTruthy();

    expect(screen.getByText('Ground Truth')).toBeInTheDocument();
    expect(screen.getByText('DeepONet')).toBeInTheDocument();
  });

  it('handles constant fields (min === max) and NaN points without producing NaN SVG coordinates', () => {
    const constantSeries: PlotSeries1D[] = [
      {
        id: 'flat',
        label: 'Constant Field',
        values: [2.5, 2.5, Number.NaN, 2.5, 2.5],
        color: '#9C4A2D',
      },
    ];

    const { container } = render(
      <StrictMode>
        <ScientificPlot1D
          x={x}
          series={constantSeries}
          xLabel="x"
          yLabel="u(x)"
          title="Constant Field Check"
        />
      </StrictMode>,
    );

    const flatPath = container.querySelector('path[data-series-id="flat"]');
    expect(flatPath).not.toBeNull();
    const d = flatPath?.getAttribute('d') ?? '';
    expect(d).toMatch(/^M/);
    expect(d).not.toContain('NaN');
    expect(d).not.toContain('Infinity');
  });

  it('renders crosshair and exact numeric readout on highlightXIndex and fires onHoverIndex on pointer events', () => {
    const onHoverIndex = vi.fn();
    const { container } = render(
      <StrictMode>
        <ScientificPlot1D
          x={x}
          series={series}
          xLabel="x"
          yLabel="u(x)"
          title="Interactive 1D Plot"
          highlightXIndex={2}
          onHoverIndex={onHoverIndex}
          showExport
        />
      </StrictMode>,
    );

    // Crosshair line and exact readout at x[2] = 0.5, gt = 1.0, deeponet = 0.96
    const crosshair = container.querySelector('[data-testid="plot1d-crosshair"]');
    expect(crosshair).not.toBeNull();
    const readout = screen.getByTestId('plot1d-readout');
    expect(readout.textContent).toContain('0.5');
    expect(readout.textContent).toContain('0.96');

    // Pointer hover invokes onHoverIndex
    const hitArea = screen.getByTestId('plot1d-hit-area');
    vi.spyOn(hitArea, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 500,
      height: 200,
      right: 500,
      bottom: 200,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });

    fireEvent.mouseMove(hitArea, { clientX: 250, clientY: 100 });
    expect(onHoverIndex).toHaveBeenCalledWith(2);

    fireEvent.mouseLeave(hitArea);
    expect(onHoverIndex).toHaveBeenCalledWith(null);

    // Export button present and triggers SVG blob download cleanly
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const createObjUrlMock = vi.fn().mockReturnValue('blob:mock-svg');
    const revokeObjUrlMock = vi.fn();
    URL.createObjectURL = createObjUrlMock;
    URL.revokeObjectURL = revokeObjUrlMock;

    try {
      const exportBtn = screen.getByRole('button', { name: /export.*svg/i });
      expect(exportBtn).toBeInTheDocument();
      fireEvent.click(exportBtn);
      expect(createObjUrlMock).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);
      expect(revokeObjUrlMock).toHaveBeenCalledWith('blob:mock-svg');
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });

  it('guards constant yDomain and single-point x arrays without emitting NaN', () => {
    const { container } = render(
      <StrictMode>
        <ScientificPlot1D
          x={[0.5]}
          series={[{ id: 'pt', label: 'Single Point', values: [4], color: '#2B5B84' }]}
          xLabel="x"
          yLabel="u(x)"
          yDomain={[4, 4]}
          title="Degenerate Domain"
        />
      </StrictMode>,
    );

    const path = container.querySelector('path[data-series-id="pt"]');
    expect(path).not.toBeNull();
    expect(path?.getAttribute('d')).toMatch(/^M/);
    expect(path?.getAttribute('d')).not.toContain('NaN');
  });
});

describe('ScientificCanvas2D', () => {
  const xAxis = [0, 0.5, 1.0];
  const yAxis = [0, 0.5, 1.0];
  const data = [
    [0.0, 0.2, 0.4], // iy = 0 (bottom)
    [0.5, 0.7, 0.9], // iy = 1 (middle)
    [1.0, 1.2, 1.4], // iy = 2 (top)
  ];

  it('degrades cleanly in jsdom (null 2d context) and renders title, colorbar ticks, crosshair, and readout', () => {
    render(
      <StrictMode>
        <ScientificCanvas2D
          data={data}
          xAxis={xAxis}
          yAxis={yAxis}
          colormap="viridis"
          title="Darcy Flow Prediction"
          xLabel="x"
          yLabel="y"
          unitLabel="u(x,y)"
          crosshair={{ ix: 1, iy: 2 }}
        />
      </StrictMode>,
    );

    expect(screen.getByText('Darcy Flow Prediction')).toBeInTheDocument();
    expect(screen.getByText('u(x,y)')).toBeInTheDocument();

    const colorbar = screen.getByTestId('canvas2d-colorbar');
    expect(colorbar.textContent).toContain('0');
    expect(colorbar.textContent).toContain('1.4');

    // Crosshair overlay and readout for (ix=1, iy=2) => x=0.5, y=1, val=1.2
    expect(screen.getByTestId('canvas2d-crosshair-h')).toBeInTheDocument();
    expect(screen.getByTestId('canvas2d-crosshair-v')).toBeInTheDocument();
    const readout = screen.getByTestId('canvas2d-readout');
    expect(readout.textContent).toContain('0.5');
    expect(readout.textContent).toContain('1.2');
  });

  it('handles constant fields, NaN cells, compact mode, and empty fields without throwing or showing NaN ticks', () => {
    const constantWithNaN = [
      [3, Number.NaN],
      [3, 3],
    ];
    render(
      <StrictMode>
        <ScientificCanvas2D
          data={constantWithNaN}
          xAxis={[0, 1]}
          yAxis={[0, 1]}
          colormap="inferno"
          title="Constant NaN Field"
          compact
        />
        <ScientificCanvas2D
          data={[]}
          xAxis={[]}
          yAxis={[]}
          colormap="viridis"
          title="Empty Field"
        />
      </StrictMode>,
    );

    const colorbars = screen.getAllByTestId('canvas2d-colorbar');
    expect(colorbars[0].textContent).not.toContain('NaN');
    expect(colorbars[0].textContent).toContain('3');
    expect(colorbars[1].textContent).not.toContain('NaN');
  });

  it('maps pointer hover with mathematical y-axis orientation and triggers PNG export', () => {
    const onHover = vi.fn();
    const toDataURLSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'toDataURL')
      .mockReturnValue('data:image/png;base64,AAAA');
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    render(
      <StrictMode>
        <ScientificCanvas2D
          data={data}
          xAxis={xAxis}
          yAxis={yAxis}
          colormap="rdbu_r"
          title="Burgers Spacetime"
          xLabel="x"
          yLabel="t"
          onHover={onHover}
          showExport
        />
      </StrictMode>,
    );

    const plotArea = screen.getByTestId('canvas2d-plot-area');
    vi.spyOn(plotArea, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 300,
      height: 300,
      right: 300,
      bottom: 300,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });

    // Top-left pixel -> ix = 0, iy = 2 (top row = yAxis[2])
    fireEvent.mouseMove(plotArea, { clientX: 10, clientY: 10 });
    expect(onHover).toHaveBeenLastCalledWith({ ix: 0, iy: 2 });

    // Bottom-right pixel -> ix = 2, iy = 0 (bottom row = yAxis[0])
    fireEvent.mouseMove(plotArea, { clientX: 290, clientY: 290 });
    expect(onHover).toHaveBeenLastCalledWith({ ix: 2, iy: 0 });

    fireEvent.mouseLeave(plotArea);
    expect(onHover).toHaveBeenLastCalledWith(null);

    const exportBtn = screen.getByRole('button', { name: /export.*png/i });
    fireEvent.click(exportBtn);
    expect(toDataURLSpy).toHaveBeenCalledWith('image/png');
    expect(clickSpy).toHaveBeenCalledTimes(1);
  });

  it('draws pixels bottom-up (iy = 0 at bottom canvas row) when 2D canvas context is available', () => {
    const capturedPixels: { data: Uint8ClampedArray; width: number; height: number }[] = [];
    const mockCtx = {
      imageSmoothingEnabled: true,
      createImageData: vi.fn((w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      })),
      putImageData: vi.fn((imgData: { data: Uint8ClampedArray; width: number; height: number }) => {
        capturedPixels.push(imgData);
      }),
      drawImage: vi.fn(),
      clearRect: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx);

    render(
      <StrictMode>
        <ScientificCanvas2D
          data={[
            [0, 0], // iy = 0 (bottom, min -> viridis(0) = [68, 1, 84])
            [1, 1], // iy = 1 (top, max -> viridis(1) = [253, 231, 37])
          ]}
          xAxis={[0, 1]}
          yAxis={[0, 1]}
          colormap="viridis"
          min={0}
          max={1}
          title="Orientation Test"
        />
      </StrictMode>,
    );

    expect(capturedPixels.length).toBeGreaterThan(0);
    const img = capturedPixels[capturedPixels.length - 1];
    expect(img.width).toBe(2);
    expect(img.height).toBe(2);

    // Top row of canvas (row 0, offset 0) should be iy = 1 (value 1 -> viridis max)
    expect([img.data[0], img.data[1], img.data[2], img.data[3]]).toEqual([
      253, 231, 37, 255,
    ]);
    // Bottom row of canvas (row 1, offset 2*4 = 8) should be iy = 0 (value 0 -> viridis min)
    expect([img.data[8], img.data[9], img.data[10], img.data[11]]).toEqual([
      68, 1, 84, 255,
    ]);
  });

  it('uses an exact 2-row x 3-column CSS Grid with square canvas default, guards non-finite crosshair, clears canvas on empty data, and dedupes leave callbacks', () => {
    const onHover = vi.fn();
    const clearRect = vi.fn();
    const mockCtx = {
      imageSmoothingEnabled: true,
      createImageData: vi.fn((w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      })),
      putImageData: vi.fn(),
      drawImage: vi.fn(),
      clearRect,
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      fillText: vi.fn(),
      save: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      restore: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx);

    const { rerender } = render(
      <StrictMode>
        <ScientificCanvas2D
          data={data}
          xAxis={xAxis}
          yAxis={yAxis}
          colormap="viridis"
          title="Darcy Square Grid"
          crosshair={{ ix: Number.NaN, iy: Number.POSITIVE_INFINITY }}
          onHover={onHover}
        />
      </StrictMode>,
    );

    // 2-row x 3-column CSS Grid (6 direct grid cells)
    const grid = screen.getByTestId('canvas2d-grid');
    expect(grid.className).toContain('grid-cols-[auto_minmax(0,1fr)_auto]');
    expect(grid.children).toHaveLength(6);

    // Default aspectSquare=true renders square plot area
    const plotArea = screen.getByTestId('canvas2d-plot-area');
    expect(plotArea.className).toContain('aspect-square');

    // Non-finite crosshair must NOT render crosshair lines
    expect(screen.queryByTestId('canvas2d-crosshair-v')).toBeNull();
    expect(screen.queryByTestId('canvas2d-crosshair-h')).toBeNull();

    // Dedupe pointerLeave + mouseLeave firing consecutively
    vi.spyOn(plotArea, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 300,
      height: 300,
      right: 300,
      bottom: 300,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    fireEvent.mouseMove(plotArea, { clientX: 50, clientY: 50 });
    onHover.mockClear();
    fireEvent.pointerLeave(plotArea);
    fireEvent.mouseLeave(plotArea);
    expect(onHover).toHaveBeenCalledTimes(1);
    expect(onHover).toHaveBeenCalledWith(null);

    // Switching aspectSquare=false switches to 4:3, and transitioning to empty data calls clearRect
    clearRect.mockClear();
    rerender(
      <StrictMode>
        <ScientificCanvas2D
          data={[]}
          xAxis={[]}
          yAxis={[]}
          colormap="viridis"
          title="Darcy Square Grid"
          aspectSquare={false}
        />
      </StrictMode>,
    );
    expect(screen.getByTestId('canvas2d-plot-area').className).toContain(
      'aspect-[4/3]',
    );
    expect(clearRect).toHaveBeenCalled();
  });

  it('exports a composite publication PNG with backdrop, title, axes, and colorbar when 2D context is available', () => {
    const fillText = vi.fn();
    const fillRect = vi.fn();
    const drawImage = vi.fn();
    const mockCtx = {
      imageSmoothingEnabled: true,
      createImageData: vi.fn((w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      })),
      putImageData: vi.fn(),
      drawImage,
      clearRect: vi.fn(),
      fillRect,
      strokeRect: vi.fn(),
      fillText,
      save: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      restore: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx);
    const toDataURLSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'toDataURL')
      .mockReturnValue('data:image/png;base64,COMPOSITE');
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    render(
      <StrictMode>
        <ScientificCanvas2D
          data={data}
          xAxis={xAxis}
          yAxis={yAxis}
          colormap="viridis"
          title="Composite Export Field"
          unitLabel="Shared Viridis Scale"
          showExport
        />
      </StrictMode>,
    );

    fireEvent.click(screen.getByRole('button', { name: /export.*png/i }));
    expect(toDataURLSpy).toHaveBeenCalledWith('image/png');
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(drawImage).toHaveBeenCalled();
    expect(fillRect.mock.calls.length).toBeGreaterThan(100); // backdrop + colorbar scanlines
    const drawnTexts = fillText.mock.calls.map((c) => String(c[0]));
    expect(drawnTexts).toContain('Composite Export Field');
    expect(drawnTexts).toContain('Shared Viridis Scale');
  });
});

describe('formatScientificValue, buildNiceTicks, buildLogTicks & ScientificPlot1D Wave 1 features', () => {
  it('formats precision=0 integers cleanly and normalizes -0 to "0"', () => {
    expect(formatScientificValue(-0, 3)).toBe('0');
    expect(formatScientificValue(-1e-14, 3)).toBe('0');
    expect(formatScientificValue(-0.0001, 0)).toBe('-1e-4');
    expect(formatScientificValue(-0.04, 0)).toBe('0');
    expect(formatScientificValue(100, 0)).toBe('100');
    expect(formatScientificValue(10, 0)).toBe('10');
    expect(formatScientificValue(12.4, 0)).toBe('12');
    expect(formatScientificValue(12.6, 0)).toBe('13');
    expect(formatScientificValue(0, 0)).toBe('0');
    expect(formatScientificValue(Number.NaN, 0)).toBe('—');
  });

  it('generates integer-only nice ticks for Rank p axes without fractional labels like 3.75 or 6.5', () => {
    const rank12 = buildNiceTicks(1, 12, 5, true);
    expect(rank12.length).toBeGreaterThanOrEqual(3);
    for (const t of rank12) {
      expect(Number.isInteger(t)).toBe(true);
      expect(t).toBeGreaterThanOrEqual(1);
      expect(t).toBeLessThanOrEqual(12);
    }
    expect(rank12).not.toContain(3.75);
    expect(rank12).not.toContain(6.5);

    const rank5 = buildNiceTicks(1, 5, 5, true);
    expect(rank5).toEqual([1, 2, 3, 4, 5]);

    const linear = buildNiceTicks(0, 1, 5, false);
    expect(linear[0]).toBe(0);
    expect(linear[linear.length - 1]).toBe(1);
  });

  it('generates clean logarithmic ticks for multi-decade and single-decade positive ranges', () => {
    const decades = buildLogTicks(1e-3, 10);
    expect(decades).toEqual([0.001, 0.01, 0.1, 1, 10]);

    const narrow = buildLogTicks(0.15, 0.9);
    expect(narrow.length).toBeGreaterThanOrEqual(2);
    for (const t of narrow) {
      expect(t).toBeGreaterThanOrEqual(0.15);
      expect(t).toBeLessThanOrEqual(0.9);
    }
  });

  it('renders clipPath, integer X ticks, log Y scale, directLabels with collision avoidance, and standalone SVG export with zero var(-- references', () => {
    const rankX = Array.from({ length: 12 }, (_, i) => i + 1);
    const convSeries: PlotSeries1D[] = [
      {
        id: 'vanilla',
        label: 'Vanilla DeepONet',
        values: [40, 32, 26, 21, 17, 14, 12, 10, 9, 8.2, 7.6, 7.2],
        color: '#2B5B84',
      },
      {
        id: 'pod',
        label: 'POD-DeepONet',
        values: [30, 18, 10, 6, 4, 2.8, 2.2, 1.9, 1.7, 1.6, 1.55, 1.5],
        color: '#2E6F5E',
      },
      {
        id: 'qr',
        label: 'Two-Step QR',
        values: [28, 16, 9, 5.5, 3.8, 2.7, 2.1, 1.85, 1.68, 1.58, 1.52, 1.48],
        color: '#9C4A2D',
      },
    ];

    const { container } = render(
      <StrictMode>
        <ScientificPlot1D
          x={rankX}
          series={convSeries}
          xLabel="Rank p"
          yLabel="Relative L² Error (%)"
          title="Rank-p Convergence"
          integerXTicks
          yScale="log"
          directLabels
          highlightXIndex={5}
          showExport
        />
      </StrictMode>,
    );

    // 1. <defs><clipPath> present and applied to series paths
    const clipPath = container.querySelector('defs clipPath');
    expect(clipPath).not.toBeNull();
    const clipId = clipPath?.getAttribute('id');
    expect(clipId).toBeTruthy();
    const clippedGroups = container.querySelectorAll(
      `g[clip-path="url(#${clipId})"]`,
    );
    expect(clippedGroups.length).toBeGreaterThanOrEqual(2);

    // 2. Integer X-axis ticks (no 3.75 or 6.5)
    const xTickTexts = Array.from(
      container.querySelectorAll('[data-testid="plot1d-xtick"] text'),
    ).map((el) => el.textContent ?? '');
    expect(xTickTexts.length).toBeGreaterThanOrEqual(3);
    for (const label of xTickTexts) {
      expect(label).not.toContain('.');
    }

    // 3. Direct endpoint labels rendered & de-overlapped (>= 12px vertical separation)
    const directLabelEls = Array.from(
      container.querySelectorAll('[data-direct-label]'),
    );
    expect(directLabelEls).toHaveLength(3);
    const ys = directLabelEls
      .map((el) => Number(el.getAttribute('y')))
      .sort((a, b) => a - b);
    for (let i = 1; i < ys.length; i++) {
      expect(ys[i] - ys[i - 1]).toBeGreaterThanOrEqual(12);
    }

    // 4. Standalone SVG export resolves ALL var(--...) variables and inserts backdrop + title
    const svgEl = container.querySelector('svg[role="group"]') as SVGSVGElement;
    expect(svgEl).not.toBeNull();
    const exportedSvg = serializeStandaloneSvg(svgEl, 'Rank-p Convergence');
    expect(exportedSvg).not.toContain('var(--');
    expect(exportedSvg).toContain('data-export-backdrop="true"');
    expect(exportedSvg).toContain('data-export-title="true"');
    expect(exportedSvg).toContain('Rank-p Convergence');

    // Verify handleExportSvg passes standalone SVG (with zero var(--) to Blob
    const origBlob = globalThis.Blob;
    const capturedBlobs: string[] = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn().mockReturnValue('blob:standalone-svg');
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    globalThis.Blob = class extends origBlob {
      constructor(parts?: BlobPart[], options?: BlobPropertyBag) {
        super(parts, options);
        if (parts && typeof parts[0] === 'string') {
          capturedBlobs.push(parts[0]);
        }
      }
    };
    try {
      fireEvent.click(screen.getByRole('button', { name: /export.*svg/i }));
      expect(capturedBlobs).toHaveLength(1);
      expect(capturedBlobs[0]).not.toContain('var(--');
      expect(capturedBlobs[0]).toContain('Rank-p Convergence');
    } finally {
      globalThis.Blob = origBlob;
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });
});

describe('PdeDatasetSchema 2D interfaceLevelSet validation', () => {
  const make2DDataset = (interfaceLevelSet?: number[][]) => {
    const zeroGrid = [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7, 0.8],
      [0.9, 1.0, 1.1, 1.2],
    ];
    return {
      id: 'elliptic_interface_2d',
      dimension: '2d' as const,
      title: '2D Elliptic Interface',
      titleZh: '2D 橢圓介面問題',
      equation: '-\\nabla\\cdot(\\beta\\nabla u) = f',
      description: '2D elliptic interface problem with discontinuous coefficient.',
      relatedPaperIds: ['fno_2020'],
      grid: {
        x: [0, 0.33, 0.66, 1],
        y: [0, 0.5, 1],
        xLabel: 'x',
        yLabel: 'y',
      },
      models: [
        {
          id: 'fno2d',
          name: 'FNO-2D',
          paperId: 'fno_2020',
          meanRelL2: 0.04,
          params: 12000,
          color: '#2B5B84',
        },
      ],
      samples: [
        {
          id: 's0',
          label: 'Circle Interface',
          inputLabel: 'β(x, y)',
          outputLabel: 'u(x, y)',
          input: zeroGrid,
          groundTruth: zeroGrid,
          ...(interfaceLevelSet !== undefined ? { interfaceLevelSet } : {}),
          predictions: {
            fno2d: {
              pred: zeroGrid,
              absError: [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
              ],
              relL2: 0.04,
            },
          },
        },
      ],
    };
  };

  it('accepts a 2D dataset with a valid ny x nx interfaceLevelSet', () => {
    const phi = [
      [0.5, 0.2, 0.2, 0.5],
      [0.2, -0.3, -0.3, 0.2],
      [0.5, 0.2, 0.2, 0.5],
    ];
    const parsed = PdeDatasetSchema.parse(make2DDataset(phi));
    expect(parsed.dimension).toBe('2d');
    if (parsed.dimension === '2d') {
      expect(parsed.samples[0].interfaceLevelSet).toEqual(phi);
    }
  });

  it('accepts a 2D dataset without interfaceLevelSet for backward compatibility', () => {
    const parsed = PdeDatasetSchema.parse(make2DDataset(undefined));
    expect(parsed.dimension).toBe('2d');
    if (parsed.dimension === '2d') {
      expect(parsed.samples[0].interfaceLevelSet).toBeUndefined();
    }
  });

  it('rejects a 2D dataset whose interfaceLevelSet has mismatched dimensions or non-finite entries', () => {
    // Wrong row count (2x4 instead of 3x4)
    expect(() =>
      PdeDatasetSchema.parse(
        make2DDataset([
          [1, 1, 1, 1],
          [-1, -1, -1, -1],
        ]),
      ),
    ).toThrow();

    // Wrong column count (3x3 instead of 3x4)
    expect(() =>
      PdeDatasetSchema.parse(
        make2DDataset([
          [1, 1, 1],
          [0, -1, 0],
          [1, 1, 1],
        ]),
      ),
    ).toThrow();

    // Non-finite value inside interfaceLevelSet
    expect(() =>
      PdeDatasetSchema.parse(
        make2DDataset([
          [1, Number.NaN, 1, 1],
          [0, -1, -1, 0],
          [1, 1, 1, 1],
        ]),
      ),
    ).toThrow();
  });
});

describe('ScientificCanvas2D zero-level-set contour overlay', () => {
  const buildCirclePhi = (n: number): number[][] => {
    const coords = Array.from({ length: n }, (_, i) => i / (n - 1));
    return coords.map((y) =>
      coords.map((x) => Math.hypot(x - 0.5, y - 0.5) - 0.28),
    );
  };

  it('renders data-testid="interface-contour-overlay" with non-empty SVG path when contourField crosses zero', () => {
    const n = 9;
    const axis = Array.from({ length: n }, (_, i) => i / (n - 1));
    const circlePhi = buildCirclePhi(n);

    render(
      <StrictMode>
        <ScientificCanvas2D
          data={circlePhi}
          xAxis={axis}
          yAxis={axis}
          colormap="viridis"
          title="Elliptic Interface Field"
          contourField={circlePhi}
        />
      </StrictMode>,
    );

    const overlay = screen.getByTestId('interface-contour-overlay');
    expect(overlay.tagName.toLowerCase()).toBe('svg');
    expect(overlay.getAttribute('viewBox')).toBe(`0 0 ${n} ${n}`);
    expect(overlay.getAttribute('class')).toContain('pointer-events-none');

    const paths = overlay.querySelectorAll('path');
    expect(paths.length).toBeGreaterThanOrEqual(2);
    for (const path of paths) {
      const d = path.getAttribute('d') ?? '';
      expect(d).toMatch(/^M\s*-?[\d.]+\s+-?[\d.]+\s+L\s*-?[\d.]+\s+-?[\d.]+/);
      expect(d).not.toContain('NaN');
      expect(d).not.toContain('Infinity');
    }
  });

  it('omits interface-contour-overlay when contourField is absent or has no zero-crossings', () => {
    const axis = [0, 0.5, 1];
    const positiveField = [
      [1, 2, 3],
      [2, 3, 4],
      [3, 4, 5],
    ];

    const { rerender } = render(
      <StrictMode>
        <ScientificCanvas2D
          data={positiveField}
          xAxis={axis}
          yAxis={axis}
          colormap="viridis"
          title="No Contour Prop"
        />
      </StrictMode>,
    );
    expect(screen.queryByTestId('interface-contour-overlay')).toBeNull();

    rerender(
      <StrictMode>
        <ScientificCanvas2D
          data={positiveField}
          xAxis={axis}
          yAxis={axis}
          colormap="viridis"
          title="All Positive Contour Field"
          contourField={positiveField}
        />
      </StrictMode>,
    );
    expect(screen.queryByTestId('interface-contour-overlay')).toBeNull();
  });

  it('aligns extractZeroContourPath with bottom-up math coordinates and guards exact zeros, saddles, and degenerate inputs', () => {
    // Horizontal zero-crossing between iy = 0 (phi = -1) and iy = 1 (phi = +1) on 3x3 grid.
    // Bottom-up cell centers: iy=0 -> svgY = 2.5, iy=1 -> svgY = 1.5, midpoint -> svgY = 2.
    const horizontalPhi = [
      [-1, -1, -1],
      [1, 1, 1],
      [2, 2, 2],
    ];
    const hPath = extractZeroContourPath(horizontalPhi);
    expect(hPath).toContain('M 0.5 2 L 1.5 2');
    expect(hPath).toContain('M 1.5 2 L 2.5 2');
    expect(hPath).not.toContain('NaN');
    expect(hPath).not.toContain('Infinity');

    // Exact zeros along vertical center column (ix = 1 -> svgX = 1.5)
    const exactZeroPhi = [
      [-1, 0, 1],
      [-1, 0, 1],
      [-1, 0, 1],
    ];
    const vPath = extractZeroContourPath(exactZeroPhi);
    expect(vPath).toContain('1.5');
    expect(vPath).not.toContain('NaN');
    expect(vPath).not.toContain('Infinity');

    // Saddle cell + tiny/empty/non-finite fields never throw or emit NaN
    const saddlePhi = [
      [1, -1],
      [-1, 1],
    ];
    const sPath = extractZeroContourPath(saddlePhi);
    expect(sPath).toMatch(/^M /);
    expect(sPath).not.toContain('NaN');

    expect(extractZeroContourPath([])).toBe('');
    expect(extractZeroContourPath([[0]])).toBe('');
    expect(
      extractZeroContourPath([
        [0, 0],
        [0, 0],
      ]),
    ).toBe('');
    expect(
      extractZeroContourPath([
        [Number.NaN, 1],
        [-1, 1],
      ]),
    ).toBe('');
  });
});
