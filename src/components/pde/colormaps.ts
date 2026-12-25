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
 * Compute 2D DeepONet rank-p basis partial sum:
 *   u_p(x, y) = bias + sum_{k=0}^{p-1} branchCoeffs[k] * trunkModes2D[k][y][x]
 * Pure and allocation-lean for interactive 2D rank sliders (e.g., 32x32 Darcy).
 */
export function synthesize2DBasisPartialSum(
  branchCoeffs: number[],
  trunkModes2D: number[][][],
  bias: number,
  rankP: number,
): number[][] {
  if (trunkModes2D.length === 0) {
    return [];
  }
  const firstMode = trunkModes2D[0];
  const ny = firstMode?.length ?? 0;
  const nx = firstMode?.[0]?.length ?? 0;
  if (ny === 0 || nx === 0) {
    return [];
  }

  const safeBias = Number.isFinite(bias) ? bias : 0;
  const out: number[][] = Array.from({ length: ny }, () =>
    new Array<number>(nx).fill(safeBias),
  );

  const maxRank = Math.min(branchCoeffs.length, trunkModes2D.length);
  const clampedRank = Number.isFinite(rankP)
    ? Math.max(0, Math.min(maxRank, Math.floor(rankP)))
    : 0;

  for (let k = 0; k < clampedRank; k++) {
    const coeff = branchCoeffs[k];
    const mode = trunkModes2D[k];
    if (!Number.isFinite(coeff) || coeff === 0 || !mode) {
      continue;
    }
    const rows = Math.min(ny, mode.length);
    for (let iy = 0; iy < rows; iy++) {
      const mRow = mode[iy];
      const oRow = out[iy];
      if (!mRow) continue;
      const cols = Math.min(nx, mRow.length);
      for (let ix = 0; ix < cols; ix++) {
        const mv = mRow[ix];
        if (Number.isFinite(mv)) {
          oRow[ix] += coeff * mv;
        }
      }
    }
  }

  return out;
}

/**
 * Compute pointwise absolute error field |target - pred| for 2D grids.
 */
export function computeAbsError2D(
  pred: number[][],
  target: number[][],
): number[][] {
  const ny = Math.min(pred.length, target.length);
  const out: number[][] = new Array(ny);
  for (let iy = 0; iy < ny; iy++) {
    const pRow = pred[iy] ?? [];
    const tRow = target[iy] ?? [];
    const nx = Math.min(pRow.length, tRow.length);
    const row = new Array<number>(nx);
    for (let ix = 0; ix < nx; ix++) {
      const d = (tRow[ix] ?? 0) - (pRow[ix] ?? 0);
      row[ix] = Number.isFinite(d) ? Math.abs(d) : 0;
    }
    out[iy] = row;
  }
  return out;
}

/**
 * Safe 2D relative L2 norm: ||pred - target||_F / ||target||_F.
 */
export function computeRelativeL22D(
  pred: number[][],
  target: number[][],
): number {
  const ny = Math.min(pred.length, target.length);
  if (ny === 0) return 0;
  let diffSq = 0;
  let targetSq = 0;
  for (let iy = 0; iy < ny; iy++) {
    const pRow = pred[iy] ?? [];
    const tRow = target[iy] ?? [];
    const nx = Math.min(pRow.length, tRow.length);
    for (let ix = 0; ix < nx; ix++) {
      const p = pRow[ix];
      const t = tRow[ix];
      if (!Number.isFinite(p) || !Number.isFinite(t)) continue;
      const d = p - t;
      diffSq += d * d;
      targetSq += t * t;
    }
  }
  if (targetSq <= 0 || !Number.isFinite(targetSq) || !Number.isFinite(diffSq)) {
    return 0;
  }
  return Math.sqrt(diffSq / targetSq);
}

/**
 * Format a Relative L2 error in compact scientific e-notation (e.g. `2.00e-2`).
 */
export function formatRelL2Scientific(val: number): string {
  if (!Number.isFinite(val)) return '—';
  if (Math.abs(val) < 1e-12) return '0.00e+0';
  return val.toExponential(2);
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
 * Handles `precision = 0` (integer formatting without stripping trailing zeros
 * from integers like `100`) and normalizes `-0` to `'0'`.
 */
export function formatScientificValue(val: number, precision = 3): string {
  if (!Number.isFinite(val)) {
    return '—';
  }
  const safePrecision = Number.isFinite(precision)
    ? Math.max(0, Math.floor(precision))
    : 3;
  const clean = Math.abs(val) < 1e-12 || Object.is(val, -0) ? 0 : val;
  const abs = Math.abs(clean);
  if (abs === 0) {
    return '0';
  }
  if (safePrecision === 0) {
    if (abs >= 1e4 || abs < 1e-3) {
      const exp = clean.toExponential(0);
      return exp === '-0e+0' ? '0' : exp;
    }
    const rounded = Math.round(clean);
    return rounded === 0 ? '0' : String(rounded);
  }
  if (abs < 1e-3 || abs >= 1e4) {
    return clean.toExponential(Math.max(1, safePrecision - 1));
  }
  const fixed =
    abs >= 100
      ? clean.toFixed(Math.min(1, safePrecision))
      : abs >= 10
        ? clean.toFixed(Math.min(2, safePrecision))
        : clean.toFixed(safePrecision);
  const trimmed = fixed.includes('.')
    ? fixed.replace(/\.?0+$/, '')
    : fixed;
  if (trimmed === '-0' || trimmed === '' || trimmed === '-') {
    return '0';
  }
  return trimmed;
}

function normalizeTickNumber(v: number): number {
  if (Math.abs(v) < 1e-12 || Object.is(v, -0)) {
    return 0;
  }
  const rounded = Number(v.toPrecision(12));
  return Object.is(rounded, -0) ? 0 : rounded;
}

/**
 * Generate clean Wilkinson/Heckbert-style axis ticks within [min, max].
 * When `integerOnly` is true, every returned tick is guaranteed to be an exact
 * integer (never emitting fractional labels like 3.75 or 6.5 on Rank axes).
 */
export function buildNiceTicks(
  min: number,
  max: number,
  targetCount = 5,
  integerOnly = false,
): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return [0];
  }
  const safeTarget = Math.max(2, Math.floor(Number.isFinite(targetCount) ? targetCount : 5));
  const loRaw = Math.min(min, max);
  const hiRaw = Math.max(min, max);

  if (integerOnly) {
    const lo = Math.ceil(loRaw - 1e-9);
    const hi = Math.floor(hiRaw + 1e-9);
    if (lo > hi) {
      return [Math.round(loRaw)];
    }
    const span = hi - lo;
    if (span === 0) {
      return [lo];
    }
    if (span + 1 <= safeTarget) {
      const all: number[] = [];
      for (let v = lo; v <= hi; v++) {
        all.push(v);
      }
      return all;
    }

    const roughStep = span / Math.max(1, safeTarget - 1);
    const exp = Math.floor(Math.log10(Math.max(1, roughStep)));
    const bases = [1, 2, 5, 10];
    const candidates = new Set<number>();
    for (let e = Math.max(0, exp - 1); e <= exp + 1; e++) {
      const mag = Math.pow(10, e);
      for (const b of bases) {
        const s = Math.round(b * mag);
        if (s >= 1) candidates.add(s);
      }
    }

    let bestTicks: number[] = [];
    let bestScore = Number.POSITIVE_INFINITY;

    for (const step of candidates) {
      const first = Math.ceil(lo / step) * step;
      const ticks: number[] = [];
      for (let v = first; v <= hi; v += step) {
        ticks.push(v === 0 ? 0 : v);
        if (ticks.length > 50) break;
      }
      if (ticks.length < 2) continue;
      const score = Math.abs(ticks.length - safeTarget) + (ticks.length > safeTarget + 2 ? 2 : 0);
      if (score < bestScore) {
        bestScore = score;
        bestTicks = ticks;
      }
    }

    if (bestTicks.length >= 2) {
      return bestTicks;
    }
    return [lo, hi];
  }

  if (loRaw === hiRaw) {
    return [normalizeTickNumber(loRaw)];
  }

  const span = hiRaw - loRaw;
  const roughStep = span / Math.max(1, safeTarget - 1);
  const exp = Math.floor(Math.log10(roughStep));
  const bases = [1, 2, 2.5, 5, 10];
  const candidates: number[] = [];
  for (let e = exp - 1; e <= exp + 1; e++) {
    const mag = Math.pow(10, e);
    for (const b of bases) {
      const step = b * mag;
      if (step > 0 && Number.isFinite(step)) {
        candidates.push(step);
      }
    }
  }

  let bestTicks: number[] = [];
  let bestScore = Number.POSITIVE_INFINITY;
  const eps = span * 1e-9;

  for (const step of candidates) {
    const startIdx = Math.ceil((loRaw - eps) / step);
    const endIdx = Math.floor((hiRaw + eps) / step);
    const count = endIdx - startIdx + 1;
    if (count < 2 || count > safeTarget + 4) continue;
    const ticks: number[] = [];
    for (let i = startIdx; i <= endIdx; i++) {
      ticks.push(normalizeTickNumber(i * step));
    }
    const score = Math.abs(count - safeTarget);
    if (score < bestScore) {
      bestScore = score;
      bestTicks = ticks;
    }
  }

  if (bestTicks.length >= 2) {
    return bestTicks;
  }

  const fallback: number[] = [];
  for (let i = 0; i < safeTarget; i++) {
    fallback.push(normalizeTickNumber(loRaw + (span * i) / (safeTarget - 1)));
  }
  return fallback;
}

/**
 * Generate clean logarithmic ticks (powers of 10, falling back to 1-2-5
 * sub-decade ticks for narrow positive intervals) within [min, max].
 */
export function buildLogTicks(min: number, max: number): number[] {
  if (!Number.isFinite(max) || max <= 0) {
    return [1];
  }
  const hi = max;
  const lo = Number.isFinite(min) && min > 0 && min < hi ? min : hi / 1000;

  const loExp = Math.ceil(Math.log10(lo) - 1e-9);
  const hiExp = Math.floor(Math.log10(hi) + 1e-9);

  const decadeTicks: number[] = [];
  for (let e = loExp; e <= hiExp; e++) {
    const val = normalizeTickNumber(Math.pow(10, e));
    if (val >= lo * (1 - 1e-9) && val <= hi * (1 + 1e-9)) {
      decadeTicks.push(val);
    }
  }

  if (decadeTicks.length >= 2) {
    if (decadeTicks.length <= 7) {
      return decadeTicks;
    }
    const stride = Math.ceil(decadeTicks.length / 6);
    return decadeTicks.filter((_, idx) => idx % stride === 0 || idx === decadeTicks.length - 1);
  }

  // Narrow range (< 2 decades): generate 1-2-5 sub-decade ticks
  const subTicks: number[] = [];
  const startExp = Math.floor(Math.log10(lo));
  const endExp = Math.ceil(Math.log10(hi));
  for (let e = startExp; e <= endExp; e++) {
    const mag = Math.pow(10, e);
    for (const mult of [1, 2, 5]) {
      const val = normalizeTickNumber(mult * mag);
      if (val >= lo * (1 - 1e-9) && val <= hi * (1 + 1e-9)) {
        subTicks.push(val);
      }
    }
  }

  if (subTicks.length >= 2) {
    return subTicks;
  }
  return [normalizeTickNumber(lo), normalizeTickNumber(hi)];
}
