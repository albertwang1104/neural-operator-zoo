import { useEffect, useMemo, useState } from 'react';
import { AlertCircle, Sliders, Sparkles } from 'lucide-react';
import {
  PdeDataset1DSchema,
  type BasisDecomposition,
  type PdeDataset1D,
} from '../../types/pde';
import {
  computeRelativeL2,
  formatScientificValue,
  synthesizeBasisPartialSum,
} from '../pde/colormaps';
import { ScientificPlot1D, type PlotSeries1D } from '../pde/ScientificPlot1D';
import { KaTeXBlock, MathText } from '../math/KaTeXMath';

const SUBSCRIPT_MAP: Record<string, string> = {
  '0': '₀',
  '1': '₁',
  '2': '₂',
  '3': '₃',
  '4': '₄',
  '5': '₅',
  '6': '₆',
  '7': '₇',
  '8': '₈',
  '9': '₉',
  k: 'ₖ',
  p: 'ₚ',
};

function toUnicodeSubscript(value: number | string): string {
  return String(value)
    .split('')
    .map((ch) => SUBSCRIPT_MAP[ch] ?? ch)
    .join('');
}

export type BranchTrunkProblemId = 'antiderivative_1d' | 'advection_1d';

export interface BranchTrunkLabProps {
  initialProblemId?: BranchTrunkProblemId;
  initialDatasets?: Partial<Record<string, PdeDataset1D>>;
  onProblemChange?: (problemId: BranchTrunkProblemId) => void;
}

interface ProblemTabMeta {
  id: BranchTrunkProblemId;
  label: string;
  labelZh: string;
  tagline: string;
  insightTitle: string;
  insightBody: string;
}

const LAB_PROBLEMS: readonly ProblemTabMeta[] = [
  {
    id: 'antiderivative_1d',
    label: '1D Antiderivative',
    labelZh: '一維反導數算子',
    tagline: '比較 MLP Trunk 與 POD / Two-Step QR 正交基底之低秩收斂效率',
    insightTitle: '為何正交基底（POD / Two-Step QR）能大幅加速秩收斂？',
    insightBody:
      'Vanilla DeepONet 聯合訓練 Branch 與 MLP Trunk 時，各基底函數 $\\tau_k(y)$ 之間往往存在高度共線性，導致單一模態貢獻雜亂且前幾階截斷誤差偏高。POD-DeepONet 直接採用目標場的精確 SVD 正交特徵模態，Two-Step QR 則透過 QR 分解正交化神經 Trunk 基底並以線性最小平方精確求解 Branch 權重，使能量集中於低階模態。',
  },
  {
    id: 'advection_1d',
    label: '1D Advection',
    labelZh: '一維遷移波 · Kolmogorov n-Width 瓶頸',
    tagline: '對比固定線性內積 Gibbs 振盪與 Shift-DeepONet 動態座標偏移',
    insightTitle: 'Kolmogorov n-Width 瓶頸與 Shift-DeepONet 突破機制',
    insightBody:
      '遷移方程 $\\partial_t u + c \\partial_x u = 0$ 將陡峭脈衝平移至不同位置，其解流形在固定線性子空間中的 Kolmogorov $n$-width 衰減極慢。Vanilla DeepONet 的固定線性內積 $\\sum_k b_k(u)\\tau_k(y)$ 在有限秩 $p$ 下無可避免產生 Gibbs 振盪；Shift-DeepONet 透過輸入相依的平移/縮放網路動態形變座標 $y \\mapsto s(u)y + t(u)$，讓基底隨波前移動，僅需極少模態即可精準重構陡峭波前。',
  },
];

const BASIS_FAMILY_DISPLAY: Record<
  string,
  { short: string; detail: string }
> = {
  vanilla_deeponet: {
    short: 'MLP Trunk',
    detail: '聯合訓練線性內積',
  },
  pod_deeponet: {
    short: 'POD Basis',
    detail: '精確 SVD 正交模態',
  },
  two_step_qr_deeponet: {
    short: 'Two-Step QR',
    detail: 'QR 正交化神經基底',
  },
  shift_deeponet: {
    short: 'Shift-DeepONet',
    detail: '輸入相依座標形變基底',
  },
};

function getBasisFamilyLabel(
  problemId: BranchTrunkProblemId,
  modelId: string,
  fallbackName: string,
): { short: string; detail: string } {
  if (problemId === 'advection_1d' && modelId === 'vanilla_deeponet') {
    return {
      short: 'Vanilla Linear Inner Product',
      detail: '固定空間基底（受限於 n-width）',
    };
  }
  return (
    BASIS_FAMILY_DISPLAY[modelId] ?? {
      short: fallbackName,
      detail: 'Branch–Trunk 分解',
    }
  );
}

function resolveTrunkModes(
  dataset: PdeDataset1D,
  modelId: string,
  decomp: BasisDecomposition | undefined,
): number[][] {
  if (decomp?.trunkModes && decomp.trunkModes.length > 0) {
    return decomp.trunkModes;
  }
  return dataset.sharedBasisModes?.[modelId]?.modes ?? [];
}

export function BranchTrunkLab({
  initialProblemId,
  initialDatasets,
  onProblemChange,
}: BranchTrunkLabProps) {
  const [activeProblemId, setActiveProblemId] =
    useState<BranchTrunkProblemId>(initialProblemId ?? 'antiderivative_1d');
  const [fetchedDatasets, setFetchedDatasets] = useState<
    Partial<Record<BranchTrunkProblemId, PdeDataset1D>>
  >({});
  const [loadingProblem, setLoadingProblem] =
    useState<BranchTrunkProblemId | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);

  const [selectedModelByProblem, setSelectedModelByProblem] = useState<
    Partial<Record<BranchTrunkProblemId, string>>
  >({});
  const [sampleIdxByProblem, setSampleIdxByProblem] = useState<
    Partial<Record<BranchTrunkProblemId, number>>
  >({});
  const [rankP, setRankP] = useState<number>(6);
  const [pinnedModeIdx, setPinnedModeIdx] = useState<number>(0);
  const [hoveredModeIdx, setHoveredModeIdx] = useState<number | null>(null);
  const [syncHoverX, setSyncHoverX] = useState<number | null>(null);

  // Sync external initialProblemId updates only when explicitly provided
  useEffect(() => {
    if (initialProblemId) {
      setActiveProblemId(initialProblemId);
    }
  }, [initialProblemId]);

  const activeDataset: PdeDataset1D | undefined =
    initialDatasets?.[activeProblemId] ?? fetchedDatasets[activeProblemId];

  // Fetch active 1D dataset lazily when not supplied via initialDatasets
  useEffect(() => {
    if (activeDataset) {
      setFetchError(null);
      return;
    }

    let cancelled = false;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;

    setLoadingProblem(activeProblemId);
    setFetchError(null);

    const url = `${import.meta.env.BASE_URL}data/pde/${activeProblemId}.json`;
    fetch(url, controller ? { signal: controller.signal } : undefined)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} (${url})`);
        }
        return res.json();
      })
      .then((raw) => {
        if (cancelled) return;
        const parsed = PdeDataset1DSchema.safeParse(raw);
        if (!parsed.success) {
          throw new Error(
            parsed.error.issues[0]?.message ?? '1D PDE 資料格式驗證失敗',
          );
        }
        setFetchedDatasets((prev) => ({
          ...prev,
          [activeProblemId]: parsed.data,
        }));
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setFetchError(
          err instanceof Error ? err.message : '無法載入基底分解資料集',
        );
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingProblem((prev) => (prev === activeProblemId ? null : prev));
        }
      });

    return () => {
      cancelled = true;
      controller?.abort();
    };
  }, [activeProblemId, activeDataset]);

  const problemMeta =
    LAB_PROBLEMS.find((p) => p.id === activeProblemId) ?? LAB_PROBLEMS[0];

  const sampleIdx = useMemo(() => {
    if (!activeDataset || activeDataset.samples.length === 0) return 0;
    const raw = sampleIdxByProblem[activeProblemId] ?? 0;
    return Math.max(0, Math.min(activeDataset.samples.length - 1, raw));
  }, [activeDataset, sampleIdxByProblem, activeProblemId]);

  const activeSample = activeDataset?.samples[sampleIdx];

  // Models in the current dataset that carry a basisDecomposition for the active sample
  const availableModels = useMemo(() => {
    if (!activeDataset || !activeSample?.basisDecomposition) return [];
    return activeDataset.models.filter((m) =>
      Boolean(activeSample.basisDecomposition?.[m.id]),
    );
  }, [activeDataset, activeSample]);

  const activeModel = useMemo(() => {
    if (availableModels.length === 0) return undefined;
    const preferred = selectedModelByProblem[activeProblemId];
    return (
      availableModels.find((m) => m.id === preferred) ?? availableModels[0]
    );
  }, [availableModels, selectedModelByProblem, activeProblemId]);

  const activeDecomp = useMemo(() => {
    if (!activeSample?.basisDecomposition || !activeModel) return undefined;
    return activeSample.basisDecomposition[activeModel.id];
  }, [activeSample, activeModel]);

  const activeTrunkModes = useMemo(() => {
    if (!activeDataset || !activeModel || !activeDecomp) return [];
    return resolveTrunkModes(activeDataset, activeModel.id, activeDecomp);
  }, [activeDataset, activeModel, activeDecomp]);

  const maxRank = useMemo(() => {
    if (!activeDecomp) return 1;
    const len = Math.min(
      activeDecomp.branchCoeffs.length,
      activeTrunkModes.length || activeDecomp.branchCoeffs.length,
    );
    return Math.max(1, len);
  }, [activeDecomp, activeTrunkModes]);

  const effectiveRankP = Math.max(1, Math.min(maxRank, rankP));
  const highlightedModeIdx = useMemo(() => {
    const raw = hoveredModeIdx !== null ? hoveredModeIdx : pinnedModeIdx;
    return Math.max(0, Math.min(maxRank - 1, raw));
  }, [hoveredModeIdx, pinnedModeIdx, maxRank]);

  // Real-time 60fps rank-p partial sum synthesis & live relative L2 calculation
  const partialSum = useMemo(() => {
    if (!activeDecomp || activeTrunkModes.length === 0) return [];
    return synthesizeBasisPartialSum(
      activeDecomp.branchCoeffs,
      activeTrunkModes,
      activeDecomp.bias,
      effectiveRankP,
    );
  }, [activeDecomp, activeTrunkModes, effectiveRankP]);

  const liveRelL2 = useMemo(() => {
    if (!activeSample || partialSum.length === 0) return 0;
    return computeRelativeL2(partialSum, activeSample.groundTruth);
  }, [partialSum, activeSample]);

  const pointwiseResidual = useMemo(() => {
    if (!activeSample || partialSum.length === 0) return [];
    return activeSample.groundTruth.map((gt, i) =>
      Math.abs(gt - (partialSum[i] ?? 0)),
    );
  }, [activeSample, partialSum]);

  const maxAbsCoeff = useMemo(() => {
    if (!activeDecomp) return 1;
    let m = 0;
    for (const c of activeDecomp.branchCoeffs) {
      const a = Math.abs(c);
      if (Number.isFinite(a) && a > m) m = a;
    }
    return m > 1e-12 ? m : 1;
  }, [activeDecomp]);

  // Series for Ground Truth vs Partial Sum plot
  const reconSeries = useMemo<PlotSeries1D[]>(() => {
    if (!activeSample || !activeModel) return [];
    const list: PlotSeries1D[] = [
      {
        id: 'ground-truth',
        label: 'Ground Truth G(u)(y)',
        values: activeSample.groundTruth,
        color: 'var(--ink-primary)',
        strokeWidth: 2.2,
      },
    ];
    if (partialSum.length > 0) {
      list.push({
        id: 'partial-sum',
        label: `Rank p=${effectiveRankP} 合成 Ĝₚ(u)(y)`,
        values: partialSum,
        color: activeModel.color,
        dashed: true,
        strokeWidth: 2.5,
      });
    }
    return list;
  }, [activeSample, activeModel, partialSum, effectiveRankP]);

  const residualSeries = useMemo<PlotSeries1D[]>(() => {
    if (!activeModel || pointwiseResidual.length === 0) return [];
    return [
      {
        id: 'residual',
        label: `|G(u) − Ĝ${toUnicodeSubscript(effectiveRankP)}(u)|`,
        values: pointwiseResidual,
        color: '#D95F02',
        strokeWidth: 1.9,
      },
    ];
  }, [activeModel, pointwiseResidual, effectiveRankP]);

  // Series for highlighted trunk basis function tau_k(y) + faint context modes
  const basisSeries = useMemo<PlotSeries1D[]>(() => {
    if (!activeModel || activeTrunkModes.length === 0) return [];
    const list: PlotSeries1D[] = [];
    const contextCount = Math.min(4, activeTrunkModes.length);
    for (let k = 0; k < contextCount; k++) {
      if (k === highlightedModeIdx) continue;
      list.push({
        id: `ctx-mode-${k + 1}`,
        label: `τ${toUnicodeSubscript(k + 1)}(y)`,
        values: activeTrunkModes[k],
        color: 'var(--ink-muted)',
        strokeWidth: 1.1,
        opacity: 0.3,
      });
    }
    const targetMode = activeTrunkModes[highlightedModeIdx];
    if (targetMode) {
      list.push({
        id: `active-mode-${highlightedModeIdx + 1}`,
        label: `焦點基底 τ${toUnicodeSubscript(highlightedModeIdx + 1)}(y)`,
        values: targetMode,
        color: activeModel.color,
        strokeWidth: 2.7,
        opacity: 1,
      });
    }
    return list;
  }, [activeModel, activeTrunkModes, highlightedModeIdx]);

  // Series for Rank-p convergence curves across all models on the active sample
  const rankAxis = useMemo(
    () => Array.from({ length: maxRank }, (_, idx) => idx + 1),
    [maxRank],
  );

  const convergenceSeries = useMemo<PlotSeries1D[]>(() => {
    if (!activeSample?.basisDecomposition) return [];
    return availableModels
      .map((model) => {
        const decomp = activeSample.basisDecomposition?.[model.id];
        if (!decomp) return null;
        const meta = getBasisFamilyLabel(activeProblemId, model.id, model.name);
        return {
          id: `conv-${model.id}`,
          label: meta.short,
          values: decomp.relL2ByRank.map((v) => v * 100),
          color: model.color,
          strokeWidth: model.id === activeModel?.id ? 2.7 : 1.8,
          opacity: model.id === activeModel?.id ? 1 : 0.72,
        };
      })
      .filter((s): s is NonNullable<typeof s> => s !== null);
  }, [activeSample, availableModels, activeProblemId, activeModel]);

  const handleSelectProblem = (nextProblem: BranchTrunkProblemId) => {
    setActiveProblemId(nextProblem);
    setPinnedModeIdx(0);
    setHoveredModeIdx(null);
    setSyncHoverX(null);
    onProblemChange?.(nextProblem);
  };

  const handleSelectModel = (modelId: string) => {
    setSelectedModelByProblem((prev) => ({
      ...prev,
      [activeProblemId]: modelId,
    }));
  };

  const handleSelectSample = (idx: number) => {
    setSampleIdxByProblem((prev) => ({
      ...prev,
      [activeProblemId]: idx,
    }));
  };

  const highlightedCoeff =
    activeDecomp?.branchCoeffs[highlightedModeIdx] ?? Number.NaN;
  const isHighlightedActive = highlightedModeIdx < effectiveRankP;

  return (
    <section
      data-testid="branch-trunk-lab"
      aria-label="Branch-Trunk 基底合成互動實驗室"
      className="space-y-5"
    >
      {/* Flat Section Header & Problem Switcher */}
      <div className="space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div className="space-y-1">
            <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
              Branch–Trunk 基底合成與截斷秩實驗室
            </h2>
            <p className="max-w-2xl text-sm leading-relaxed text-ink-secondary">
              <MathText text="即時調整秩數滑桿 $p$ 觀察各基底家族之截斷重構與誤差收斂，並點選或懸停係數條 $b_k(u)$ 檢視對應 Trunk 基底函數 $\tau_k(y)$。" />
            </p>
          </div>

          {/* Interactive Problem Toggle */}
          <div className="inline-flex flex-wrap gap-2">
            {LAB_PROBLEMS.map((prob) => {
              const active = prob.id === activeProblemId;
              return (
                <button
                  key={prob.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleSelectProblem(prob.id)}
                  className={`flex flex-col items-start rounded-lg border px-3.5 py-2 text-left transition-colors ${
                    active
                      ? 'border-accent bg-accent text-white dark:text-slate-950'
                      : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/70'
                  }`}
                >
                  <span className="text-[13px] font-semibold">{prob.label}</span>
                  <span
                    className={`mt-0.5 text-xs ${
                      active
                        ? 'text-white/85 dark:text-slate-900/80'
                        : 'text-ink-muted'
                    }`}
                  >
                    {prob.labelZh}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Formula Banner */}
        <div className="rounded-lg bg-subtle/60 px-4 py-2.5">
          <KaTeXBlock
            math={`\\hat{G}_{p}(u)(y) = b_0 + \\sum_{k=1}^{p} b_k(u)\\,\\tau_k(y),\\qquad p = ${effectiveRankP} / ${maxRank}`}
          />
        </div>
      </div>

      {/* Loading / Error fallback */}
      {!activeDataset && loadingProblem && (
        <div className="rounded-lg bg-subtle/60 p-8 text-center text-sm text-ink-secondary">
          正在載入 {problemMeta.label} 基底分解資料…
        </div>
      )}

      {!activeDataset && fetchError && (
        <div
          role="alert"
          className="flex items-center gap-3 rounded-lg border border-rose-500/35 bg-rose-500/5 p-5 text-sm text-rose-700 dark:text-rose-300"
        >
          <AlertCircle className="h-5 w-5 shrink-0" aria-hidden="true" />
          <span>無法載入 {problemMeta.label} 資料集：{fetchError}</span>
        </div>
      )}

      {activeDataset && activeSample && activeModel && activeDecomp && (
        <>
          {/* Flat Controls Strip: Basis Family + Sample Selector + Rank p Slider */}
          <div className="grid gap-5 border-y border-hairline py-4 lg:grid-cols-12">
            {/* Basis Family Switcher */}
            <div className="space-y-2 lg:col-span-5">
              <p className="text-[13px] font-semibold text-ink-muted">
                基底家族切換 (Basis Family)
              </p>
              <div className="flex flex-wrap gap-2">
                {availableModels.map((model) => {
                  const isActive = model.id === activeModel.id;
                  const meta = getBasisFamilyLabel(
                    activeProblemId,
                    model.id,
                    model.name,
                  );
                  return (
                    <button
                      key={model.id}
                      type="button"
                      aria-pressed={isActive}
                      onClick={() => handleSelectModel(model.id)}
                      className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors ${
                        isActive
                          ? 'border-accent bg-accent text-white dark:text-slate-950'
                          : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/70'
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{
                          backgroundColor: isActive
                            ? 'currentColor'
                            : model.color,
                        }}
                        aria-hidden="true"
                      />
                      <span>{meta.short}</span>
                    </button>
                  );
                })}
              </div>
              <p className="text-[13px] text-ink-secondary tabular-nums">
                {
                  getBasisFamilyLabel(
                    activeProblemId,
                    activeModel.id,
                    activeModel.name,
                  ).detail
                }{' '}
                · Full-rank Mean Rel L²:{' '}
                <strong className="font-semibold text-ink">
                  {(activeModel.meanRelL2 * 100).toFixed(2)}%
                </strong>
              </p>
            </div>

            {/* Sample Selector */}
            <div className="space-y-2 lg:col-span-3">
              <label
                htmlFor={`lab-sample-${activeProblemId}`}
                className="block text-[13px] font-semibold text-ink-muted"
              >
                測試函數樣本
              </label>
              <select
                id={`lab-sample-${activeProblemId}`}
                value={sampleIdx}
                onChange={(e) => handleSelectSample(Number(e.target.value))}
                className="w-full rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink focus:border-accent focus-visible:ring-2 focus-visible:ring-accent/40 focus-visible:outline-none"
              >
                {activeDataset.samples.map((s, idx) => (
                  <option key={s.id} value={idx}>
                    #{idx + 1} · {s.label}
                  </option>
                ))}
              </select>
              <p className="text-[13px] text-ink-muted tabular-nums">
                Bias b₀ = {formatScientificValue(activeDecomp.bias, 4)}
              </p>
            </div>

            {/* Live Rank p Slider */}
            <div className="space-y-2 lg:col-span-4">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="branch-trunk-rank-slider"
                  className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-ink-muted"
                >
                  <Sliders className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                  截斷秩數 Rank p
                </label>
                <span
                  data-testid="live-rel-l2"
                  className="rounded-md bg-accent/10 px-2 py-0.5 text-[13px] font-semibold text-accent tabular-nums"
                >
                  Rel L² = {(liveRelL2 * 100).toFixed(2)}%
                </span>
              </div>

              <div className="flex items-center gap-3">
                <input
                  id="branch-trunk-rank-slider"
                  data-testid="rank-p-slider"
                  type="range"
                  min={1}
                  max={maxRank}
                  step={1}
                  value={effectiveRankP}
                  onChange={(e) => setRankP(Number(e.target.value))}
                  aria-label="基底秩數 Rank p"
                  className="h-2 flex-1 cursor-pointer accent-accent"
                />
                <span className="min-w-14 text-right text-[13px] font-semibold text-ink tabular-nums">
                  p = {effectiveRankP}/{maxRank}
                </span>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {[1, 2, 4, 8, maxRank]
                  .filter((v, idx, arr) => v <= maxRank && arr.indexOf(v) === idx)
                  .map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setRankP(preset)}
                      className={`rounded border px-2 py-0.5 text-xs tabular-nums transition-colors ${
                        effectiveRankP === preset
                          ? 'border-accent bg-accent text-white dark:text-slate-950'
                          : 'border-hairline bg-subtle/60 text-ink-secondary hover:border-border-strong hover:text-ink'
                      }`}
                    >
                      p={preset}
                    </button>
                  ))}
              </div>
            </div>
          </div>

          {/* Row (a): Reconstruction vs Ground Truth + Pointwise Residual */}
          <div className="grid gap-4 lg:grid-cols-2">
            <ScientificPlot1D
              x={activeDataset.grid.x}
              series={reconSeries}
              xLabel={activeDataset.grid.xLabel}
              yLabel={activeSample.outputLabel}
              title={`Rank p = ${effectiveRankP} 基底部分和重構 vs 真實解`}
              height={240}
              highlightXIndex={syncHoverX}
              onHoverIndex={setSyncHoverX}
              showExport
            />
            <ScientificPlot1D
              x={activeDataset.grid.x}
              series={residualSeries}
              xLabel={activeDataset.grid.xLabel}
              yLabel="|G(u) − Ĝₚ(u)|"
              title={`逐點絕對殘差（Rel L² = ${(liveRelL2 * 100).toFixed(2)}%）`}
              height={240}
              highlightXIndex={syncHoverX}
              onHoverIndex={setSyncHoverX}
              showExport
            />
          </div>

          {/* Row (b): Interactive bₖ(u) Weight Bar Chart + Dedicated τₖ(y) Basis Function Plot */}
          <div className="grid gap-5 border-t border-hairline pt-5 lg:grid-cols-12">
            <figure className="flex flex-col lg:col-span-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <figcaption className="text-sm font-medium text-ink">
                    Branch 權重係數 bₖ(u)（點選 / 懸停高亮 τₖ）
                  </figcaption>
                  <p className="mt-0.5 text-[13px] text-ink-muted tabular-nums">
                    實色為已納入前 p={effectiveRankP} 階模態，淡色為截斷模態
                  </p>
                </div>
                <span className="text-xs text-ink-muted tabular-nums">
                  k = 1..{maxRank}
                </span>
              </div>

              <div
                role="group"
                aria-label="Branch 係數 bₖ(u) 互動長條圖"
                className="flex-1 space-y-1.5 overflow-y-auto pr-1"
              >
                {activeDecomp.branchCoeffs.slice(0, maxRank).map((coeff, idx) => {
                  const k = idx + 1;
                  const included = idx < effectiveRankP;
                  const isHighlighted = idx === highlightedModeIdx;
                  const widthPct = Math.max(
                    3,
                    Math.min(100, (Math.abs(coeff) / maxAbsCoeff) * 100),
                  );
                  const isPositive = coeff >= 0;
                  return (
                    <button
                      key={k}
                      type="button"
                      data-testid={`weight-bar-${k}`}
                      aria-pressed={idx === pinnedModeIdx}
                      onClick={() => setPinnedModeIdx(idx)}
                      onMouseEnter={() => setHoveredModeIdx(idx)}
                      onMouseLeave={() => setHoveredModeIdx(null)}
                      className={`flex w-full items-center gap-2 rounded-md border px-2 py-1 text-left transition-colors ${
                        isHighlighted
                          ? 'border-accent bg-accent/10'
                          : 'border-transparent hover:border-hairline hover:bg-subtle/60'
                      }`}
                    >
                      <span className="w-9 shrink-0 text-xs font-medium text-ink-secondary tabular-nums">
                        k={k}
                      </span>
                      <div className="relative h-3.5 flex-1 overflow-hidden rounded-sm bg-subtle">
                        <div
                          className="h-full w-full origin-left rounded-sm transition-[transform,opacity] duration-150"
                          style={{
                            transform: `scaleX(${(widthPct / 100).toFixed(4)})`,
                            backgroundColor: isPositive
                              ? activeModel.color
                              : '#B2182B',
                            opacity: included ? 0.92 : 0.25,
                          }}
                        />
                      </div>
                      <span
                        className={`w-16 shrink-0 text-right text-xs tabular-nums ${
                          included ? 'font-medium text-ink' : 'text-ink-muted'
                        }`}
                      >
                        {formatScientificValue(coeff, 3)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </figure>

            {/* Dedicated Trunk Basis Function Plot */}
            <div className="flex flex-col gap-3 lg:col-span-7">
              <div
                data-testid="highlighted-basis-info"
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-subtle/60 px-3.5 py-2 text-[13px]"
              >
                <span className="font-medium text-ink tabular-nums">
                  目前檢視基底模態{' '}
                  <strong className="text-accent">
                    k = {highlightedModeIdx + 1}
                  </strong>{' '}
                  (τ{toUnicodeSubscript(highlightedModeIdx + 1)}(y))
                </span>
                <div className="flex flex-wrap items-center gap-3 text-[13px] tabular-nums">
                  <span className="text-ink-secondary">
                    b{toUnicodeSubscript(highlightedModeIdx + 1)}(u) ={' '}
                    <strong className="text-ink">
                      {formatScientificValue(highlightedCoeff, 4)}
                    </strong>
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                      isHighlightedActive
                        ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                        : 'bg-surface text-ink-muted'
                    }`}
                  >
                    {isHighlightedActive
                      ? `已計入前 p=${effectiveRankP} 項`
                      : `已截斷 (k > ${effectiveRankP})`}
                  </span>
                </div>
              </div>

              <ScientificPlot1D
                x={activeDataset.grid.x}
                series={basisSeries}
                xLabel={activeDataset.grid.xLabel}
                yLabel={`τ${toUnicodeSubscript(highlightedModeIdx + 1)}(y)`}
                title={`Trunk 基底函數 τ${toUnicodeSubscript(highlightedModeIdx + 1)}(y)（${getBasisFamilyLabel(activeProblemId, activeModel.id, activeModel.name).short}）`}
                height={250}
                showExport
              />
            </div>
          </div>

          {/* Row (c): Rank-p Relative L2 Error Convergence Curve + Scientific Insight */}
          <div className="grid gap-5 border-t border-hairline pt-5 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <ScientificPlot1D
                x={rankAxis}
                series={convergenceSeries}
                xLabel="截斷秩數 Rank p"
                yLabel="Relative L² Error (%)"
                title="各基底家族隨秩數 p 之相對 L² 誤差收斂曲線"
                height={230}
                highlightXIndex={effectiveRankP - 1}
                showExport
                integerXTicks
                directLabels
              />
            </div>

            <aside className="flex flex-col justify-between rounded-lg bg-subtle/60 p-5 lg:col-span-4">
              <div>
                <div className="flex items-center gap-2 text-accent">
                  <Sparkles className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <p className="text-[13px] font-semibold">物理與數值洞見</p>
                </div>
                <h3 className="font-editorial mt-2 text-base font-semibold text-ink">
                  {problemMeta.insightTitle}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
                  <MathText text={problemMeta.insightBody} />
                </p>
              </div>

              <div className="mt-4 border-t border-hairline pt-3">
                <p className="text-[13px] text-ink-muted tabular-nums">
                  當前樣本 Rank p = {effectiveRankP} 跨模型對比：
                </p>
                <ul className="mt-1.5 space-y-1 text-[13px] tabular-nums">
                  {availableModels.map((m) => {
                    const d = activeSample.basisDecomposition?.[m.id];
                    const errVal =
                      d?.relL2ByRank[
                        Math.min(effectiveRankP - 1, d.relL2ByRank.length - 1)
                      ] ?? 0;
                    const meta = getBasisFamilyLabel(
                      activeProblemId,
                      m.id,
                      m.name,
                    );
                    return (
                      <li
                        key={m.id}
                        className="flex items-center justify-between gap-2"
                      >
                        <span className="inline-flex items-center gap-1.5 truncate text-ink">
                          <span
                            className="h-2 w-2 shrink-0 rounded-full"
                            style={{ backgroundColor: m.color }}
                            aria-hidden="true"
                          />
                          <span className="truncate">{meta.short}</span>
                        </span>
                        <span className="font-semibold text-ink">
                          {(errVal * 100).toFixed(2)}%
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            </aside>
          </div>
        </>
      )}
    </section>
  );
}

export default BranchTrunkLab;
