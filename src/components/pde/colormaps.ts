export type ColormapName = 'viridis' | 'inferno' | 'rdbu_r';

type RgbTuple = readonly [number, number, number];

const COLORMAP_STOPS: Record<ColormapName, readonly RgbTuple[]> = {
  // Canonical matplotlib Viridis control points (0.0 .. 1.0 in steps of 0.1)
  viridis: [
    [68, 1, 84],
    [72, 36, 117],
    [65, 68, 135],
    [53, 95, 141],
    [42, 120, 142],
    [33, 145, 140],
    [34, 168, 132],
    [68, 191, 112],
    [122, 209, 81],
    [189, 223, 38],
    [253, 231, 37],
  ],
  // Canonical matplotlib Inferno control points (0.0 .. 1.0 in steps of 0.125)
  inferno: [
    [0, 0, 4],
    [33, 12, 74],
    [87, 16, 110],
    [138, 34, 106],
    [188, 55, 84],
    [228, 90, 49],
    [249, 142, 9],
    [249, 203, 53],
    [252, 255, 164],
  ],
  // Canonical ColorBrewer / matplotlib RdBu_r diverging stops (blue -> neutral -> red)
  rdbu_r: [
    [5, 48, 97],
    [33, 102, 172],
    [67, 147, 195],
    [146, 197, 222],
    [209, 229, 240],
    [247, 247, 247],
    [253, 219, 199],
    [244, 165, 130],
    [214, 96, 77],
    [178, 24, 43],
    [103, 0, 31],
  ],
};

function buildLut256(stops: readonly RgbTuple[]): readonly RgbTuple[] {
  const lut: RgbTuple[] = new Array(256);
  const segCount = stops.length - 1;
  for (let i = 0; i < 256; i++) {
    const u = (i / 255) * segCount;
    const idx = Math.min(segCount - 1, Math.floor(u));
    const frac = u - idx;
    const c0 = stops[idx];
    const c1 = stops[idx + 1];
    lut[i] = [
      Math.max(0, Math.min(255, Math.round(c0[0] + (c1[0] - c0[0]) * frac))),
      Math.max(0, Math.min(255, Math.round(c0[1] + (c1[1] - c0[1]) * frac))),
      Math.max(0, Math.min(255, Math.round(c0[2] + (c1[2] - c0[2]) * frac))),
    ];
  }
  return lut;
}

const COLORMAP_LUTS: Record<ColormapName, readonly RgbTuple[]> = {
  viridis: buildLut256(COLORMAP_STOPS.viridis),
  inferno: buildLut256(COLORMAP_STOPS.inferno),
  rdbu_r: buildLut256(COLORMAP_STOPS.rdbu_r),
};

/**
 * Normalize a scalar value into [0, 1].
 * Safely guards constant fields (min === max -> 0.5), inverted bounds (min > max),
 * and non-finite (NaN / ±Infinity -> 0) inputs without ever returning NaN.
 */
export function normalizeValue(val: number, min: number, max: number): number {
  if (!Number.isFinite(val) || !Number.isFinite(min) || !Number.isFinite(max)) {
    return 0;
  }
  if (min === max) {
    return 0.5;
  }
  const lo = min < max ? min : max;
  const hi = min < max ? max : min;
  const span = hi - lo;
  if (!Number.isFinite(span) || span <= 0) {
    return 0.5;
  }
  const t = (val - lo) / span;
  if (!Number.isFinite(t)) {
    return 0;
  }
  if (t <= 0) {
    return 0;
  }
  if (t >= 1) {
    return 1;
  }
  return t;
}

/**
 * Sample an RGB tuple [0..255, 0..255, 0..255] from a perceptual 256-entry LUT.
 * Clamps out-of-range inputs and guards NaN safely.
 */
export function sampleColormap(
  name: ColormapName,
  t: number,
): [number, number, number] {
  const lut = COLORMAP_LUTS[name] ?? COLORMAP_LUTS.viridis;
  let idx: number;
  if (Number.isNaN(t) || t <= 0) {
    idx = 0;
  } else if (t >= 1) {
    idx = 255;
  } else {
    idx = Math.max(0, Math.min(255, Math.round(t * 255)));
  }
  const rgb = lut[idx];
  return [rgb[0], rgb[1], rgb[2]];
}

/**
 * Build a CSS linear-gradient string for a perceptual colorbar legend.
 */
export function getColormapGradientCSS(
  name: ColormapName,
  direction = 'to top',
): string {
  const stops: string[] = [];
  const samples = 11;
  for (let i = 0; i < samples; i++) {
    const t = i / (samples - 1);
    const [r, g, b] = sampleColormap(name, t);
    stops.push(`rgb(${r}, ${g}, ${b}) ${Math.round(t * 100)}%`);
  }
  return `linear-gradient(${direction}, ${stops.join(', ')})`;
}

/**
 * Compute finite { min, max } range over a 2D field, ignoring non-finite cells.
 * Returns { min: 0, max: 0 } if empty or all cells are non-finite.
 */
export function computeFieldRange(data: number[][]): {
  min: number;
  max: number;
} {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let iy = 0; iy < data.length; iy++) {
    const row = data[iy];
    if (!row) continue;
    for (let ix = 0; ix < row.length; ix++) {
      const v = row[ix];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 0 };
  }
  return { min, max };
}

/**
 * Compute DeepONet rank-p basis partial sum:
 *   G_p(u)(y) = bias + sum_{k=0}^{p-1} branchCoeffs[k] * trunkModes[k][y]
 * Pure and allocation-lean for 60fps interactive rank sliders.
 */
export function synthesizeBasisPartialSum(
  branchCoeffs: number[],
  trunkModes: number[][],
  bias: number,
  rankP: number,
): number[] {
  if (trunkModes.length === 0) {
    return [];
  }
  const n = trunkModes[0]?.length ?? 0;
  if (n === 0) {
    return [];
  }

  const safeBias = Number.isFinite(bias) ? bias : 0;
  const out = new Array<number>(n).fill(safeBias);

  const maxRank = Math.min(branchCoeffs.length, trunkModes.length);
  const clampedRank = Number.isFinite(rankP)
    ? Math.max(0, Math.min(maxRank, Math.floor(rankP)))
    : 0;

  for (let k = 0; k < clampedRank; k++) {
    const coeff = branchCoeffs[k];
    const mode = trunkModes[k];
    if (!Number.isFinite(coeff) || coeff === 0 || !mode) {
      continue;
    }
    const len = Math.min(n, mode.length);
    for (let j = 0; j < len; j++) {
      const mVal = mode[j];
      if (Number.isFinite(mVal)) {
        out[j] += coeff * mVal;
      }
    }
  }

  return out;
}

/**
 * Safe relative L2 norm: ||pred - target||_2 / ||target||_2.
 * Returns 0 if target norm is 0 or arrays are empty.
 */
export function computeRelativeL2(pred: number[], target: number[]): number {
  const len = Math.min(pred.length, target.length);
  if (len === 0) {
    return 0;
  }
  let diffSq = 0;
  let targetSq = 0;
  for (let i = 0; i < len; i++) {
    const p = pred[i];
    const t = target[i];
    if (!Number.isFinite(p) || !Number.isFinite(t)) {
      continue;
    }
    const d = p - t;
    diffSq += d * d;
    targetSq += t * t;
  }
  if (targetSq <= 0 || !Number.isFinite(targetSq) || !Number.isFinite(diffSq)) {
    return 0;
  }
  return Math.sqrt(diffSq / targetSq);
}

/**
 * Map a pointer pixel offset within a box of dimension `size` to a valid grid
 * index in [0, count - 1]. When `invert` is true, offset = 0 maps to count - 1
 * (mathematical y-axis orientation where row 0 is at the bottom).
 */
export function mapClientCoordToGridIndex(
  offset: number,
  size: number,
  count: number,
  invert = false,
): number {
  if (
    !Number.isFinite(offset) ||
    !Number.isFinite(size) ||
    !Number.isFinite(count) ||
    size <= 0 ||
    count <= 1
  ) {
    return 0;
  }
  const n = Math.floor(count);
  const ratio = Math.max(0, Math.min(1, offset / size));
  const rawIdx = Math.min(n - 1, Math.max(0, Math.floor(ratio * n)));
  return invert ? n - 1 - rawIdx : rawIdx;
}

/**
 * Clean academic numeric formatting for axis ticks and interactive readouts.
 */
export function formatScientificValue(val: number, precision = 3): string {
  if (!Number.isFinite(val)) {
    return '—';
  }
  const clean = Math.abs(val) < 1e-12 ? 0 : val;
  const abs = Math.abs(clean);
  if (abs === 0) {
    return '0';
  }
  if (abs < 1e-3 || abs >= 1e4) {
    return clean.toExponential(Math.max(1, precision - 1));
  }
  // Strip trailing insignificant zeros while keeping readable precision
  const fixed =
    abs >= 100
      ? clean.toFixed(1)
      : abs >= 10
        ? clean.toFixed(2)
        : clean.toFixed(precision);
  return fixed.replace(/\.?0+$/, '');
}
