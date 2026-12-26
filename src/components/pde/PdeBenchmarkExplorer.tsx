import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Clock,
  ExternalLink,
  Grid2x2,
  Sliders,
  Sparkles,
  X,
} from 'lucide-react';
import {
  PdeDatasetSchema,
  PdeManifestSchema,
  type PdeDataset,
  type PdeDataset1D,
  type PdeDataset1DSpacetime,
  type PdeDataset2D,
  type PdeManifest,
  type PdeManifestEntry,
} from '../../types/pde';
import { useCorpus } from '../../context/CorpusContext';
import { KaTeXBlock } from '../math/KaTeXMath';
import {
  computeAbsError2D,
  computeFieldRange,
  computeRelativeL22D,
  formatRelL2Scientific,
  formatScientificValue,
  synthesize2DBasisPartialSum,
} from './colormaps';
import { ScientificCanvas2D } from './ScientificCanvas2D';
import { ScientificPlot1D, type PlotSeries1D } from './ScientificPlot1D';
import { LocalDatasetDropzone } from './LocalDatasetDropzone';
import { RelL2ComparisonBar } from './RelL2ComparisonBar';
import { ParetoScatterPlot, type ParetoPoint } from './ParetoScatterPlot';

const SUBSCRIPT_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];

function toUnicodeSubscript(n: number): string {
  return String(n)
    .split('')
    .map((ch) => {
      const idx = Number(ch);
      return Number.isInteger(idx) && idx >= 0 && idx <= 9
        ? SUBSCRIPT_DIGITS[idx]
        : ch;
    })
    .join('');
}

export interface PdeBenchmarkExplorerProps {
  initialProblemId?: string;
  allowedProblemIds?: string[];
  compact?: boolean;
  preloadedManifest?: PdeManifest;
  preloadedDatasets?: Record<string, PdeDataset>;
  onActiveProblemChange?: (problemId: string) => void;
}

interface LocalPreviewEntry {
  tabId: string;
  dataset: PdeDataset;
}

const DIMENSION_BADGE: Record<PdeDataset['dimension'], string> = {
  '1d': '1D',
  '1d_spacetime': '1D+t',
  '2d': '2D',
};

function formatParamCount(params: number): string {
  if (params >= 1_000_000) return `${(params / 1_000_000).toFixed(2)}M`;
  if (params >= 1_000) return `${(params / 1_000).toFixed(1)}k`;
  return String(params);
}

function computeJointRange(a: number[][], b: number[][]): {
  min: number;
  max: number;
} {
  const ra = computeFieldRange(a);
  const rb = computeFieldRange(b);
  return {
    min: Math.min(ra.min, rb.min),
    max: Math.max(ra.max, rb.max),
  };
}

function computeSymmetricAbsMax(field: number[][]): number {
  const r = computeFieldRange(field);
  const m = Math.max(Math.abs(r.min), Math.abs(r.max));
  return m > 1e-12 ? m : 1;
}

interface View1DProps {
  dataset: PdeDataset1D;
  sampleIdx: number;
  compact: boolean;
}

function PdeView1D({ dataset, sampleIdx, compact }: View1DProps) {
  const sample = dataset.samples[sampleIdx] ?? dataset.samples[0];
  const [hiddenModels, setHiddenModels] = useState<Set<string>>(() => new Set());
  const [hoverXIdx, setHoverXIdx] = useState<number | null>(null);

  const visibleModels = useMemo(() => {
    const active = dataset.models.filter((m) => !hiddenModels.has(m.id));
    return active.length > 0 ? active : dataset.models.slice(0, 1);
  }, [dataset.models, hiddenModels]);

  const toggleModel = (modelId: string) => {
    setHiddenModels((prev) => {
      const next = new Set(prev);
      if (next.has(modelId)) {
        next.delete(modelId);
      } else if (dataset.models.length - next.size > 1) {
        next.add(modelId);
      }
      return next;
    });
  };

  const inputSeries = useMemo<PlotSeries1D[]>(
    () => [
      {
        id: 'input-u',
        label: sample.inputLabel,
        values: sample.input,
        color: 'var(--accent-primary)',
        strokeWidth: 2,
      },
    ],
    [sample],
  );

  const predSeries = useMemo<PlotSeries1D[]>(() => {
    const list: PlotSeries1D[] = [
      {
        id: 'gt',
        label: 'Ground Truth',
        values: sample.groundTruth,
        color: 'var(--ink-primary)',
        strokeWidth: 2.3,
      },
    ];
    for (const model of visibleModels) {
      const pred = sample.predictions[model.id];
      if (!pred) continue;
      list.push({
        id: `pred-${model.id}`,
        label: `${model.name} (${(pred.relL2 * 100).toFixed(2)}%)`,
        values: pred.pred,
        color: model.color,
        dashed: true,
        strokeWidth: 2.1,
      });
    }
    return list;
  }, [sample, visibleModels]);

  const errorSeries = useMemo<PlotSeries1D[]>(() => {
    return visibleModels
      .map((model) => {
        const pred = sample.predictions[model.id];
        if (!pred) return null;
        return {
          id: `err-${model.id}`,
          label: `|u − û| (${model.name})`,
          values: pred.absError,
          color: model.color,
          strokeWidth: 1.8,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
  }, [sample, visibleModels]);

  const plotHeight = compact ? 190 : 225;

  return (
    <div data-testid="pde-view-1d" className="space-y-4">
      {/* Model visibility chips */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[13px] font-medium text-ink-muted">
          顯示模型曲線：
        </span>
        {dataset.models.map((model) => {
          const isShown = visibleModels.some((m) => m.id === model.id);
          const pred = sample.predictions[model.id];
          return (
            <button
              key={model.id}
              type="button"
              aria-pressed={isShown}
              onClick={() => toggleModel(model.id)}
              style={
                isShown
                  ? { backgroundColor: 'var(--accent-tint)' }
                  : undefined
              }
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[13px] font-medium transition-colors ${
                isShown
                  ? 'border-accent font-semibold text-ink'
                  : 'border-hairline bg-subtle/60 text-ink-muted line-through'
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: model.color }}
                aria-hidden="true"
              />
              <span>{model.name}</span>
              {pred && (
                <span className="rounded bg-surface px-1.5 py-0.5 text-xs font-semibold text-ink tabular-nums">
                  {(pred.relL2 * 100).toFixed(2)}%
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Synchronized 1D plots */}
      <div className="grid gap-4 lg:grid-cols-2">
        <ScientificPlot1D
          x={dataset.grid.x}
          series={inputSeries}
          xLabel={dataset.grid.xLabel}
          yLabel={sample.inputLabel}
          title="輸入函數 u(x)"
          height={plotHeight}
          highlightXIndex={hoverXIdx}
          onHoverIndex={setHoverXIdx}
          showExport={!compact}
        />
        <ScientificPlot1D
          x={dataset.grid.x}
          series={predSeries}
          xLabel={dataset.grid.xLabel}
          yLabel={sample.outputLabel}
          title="真實解 Ground Truth vs 模型預測"
          height={plotHeight}
          highlightXIndex={hoverXIdx}
          onHoverIndex={setHoverXIdx}
          showExport={!compact}
        />
      </div>

      <ScientificPlot1D
        x={dataset.grid.x}
        series={errorSeries}
        xLabel={dataset.grid.xLabel}
        yLabel="|u(x) − û(x)|"
        title="逐點絕對誤差 |u − û|（與上方曲線同步座標檢視）"
        height={compact ? 175 : 200}
        highlightXIndex={hoverXIdx}
        onHoverIndex={setHoverXIdx}
        showExport={!compact}
      />
    </div>
  );
}

interface View1DSpacetimeProps {
  dataset: PdeDataset1DSpacetime;
  sampleIdx: number;
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  compact: boolean;
}

function PdeView1DSpacetime({
  dataset,
  sampleIdx,
  selectedModelId,
  onSelectModel,
  compact,
}: View1DSpacetimeProps) {
  const sample = dataset.samples[sampleIdx] ?? dataset.samples[0];
  const activeModel =
    dataset.models.find((m) => m.id === selectedModelId) ?? dataset.models[0];
  const activePred = sample.predictions[activeModel.id];

  const nt = dataset.grid.t.length;
  const [timeIdx, setTimeIdx] = useState<number>(() => Math.max(0, nt - 1));
  const [crosshair, setCrosshair] = useState<{ ix: number; iy: number } | null>(
    null,
  );

  const safeTimeIdx = Math.max(0, Math.min(nt - 1, timeIdx));
  const currentT = dataset.grid.t[safeTimeIdx] ?? 0;

  const sharedScale = useMemo(() => {
    if (!activePred) return computeFieldRange(sample.groundTruth);
    return computeJointRange(sample.groundTruth, activePred.pred);
  }, [sample.groundTruth, activePred]);

  const errorRange = useMemo(() => {
    if (!activePred) return { min: 0, max: 1 };
    const r = computeFieldRange(activePred.absError);
    return { min: 0, max: Math.max(r.max, 1e-6) };
  }, [activePred]);

  // 1D slice series at time t* across ALL models
  const sliceSeries = useMemo<PlotSeries1D[]>(() => {
    const gtRow = sample.groundTruth[safeTimeIdx] ?? [];
    const list: PlotSeries1D[] = [
      {
        id: 'slice-gt',
        label: `Ground Truth u(x, t=${formatScientificValue(currentT, 3)})`,
        values: gtRow,
        color: 'var(--ink-primary)',
        strokeWidth: 2.3,
      },
    ];
    for (const model of dataset.models) {
      const predObj = sample.predictions[model.id];
      const predRow = predObj?.pred[safeTimeIdx];
      if (!predRow) continue;
      list.push({
        id: `slice-${model.id}`,
        label: model.name,
        values: predRow,
        color: model.color,
        dashed: model.id !== activeModel.id,
        strokeWidth: model.id === activeModel.id ? 2.4 : 1.7,
        opacity: model.id === activeModel.id ? 1 : 0.78,
      });
    }
    return list;
  }, [sample, dataset.models, safeTimeIdx, currentT, activeModel.id]);

  return (
    <div data-testid="pde-view-1d-spacetime" className="space-y-4">
      {/* Model selector */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[13px] font-medium text-ink-muted">
          2D 時空場檢視模型：
        </span>
        {dataset.models.map((model) => {
          const isActive = model.id === activeModel.id;
          const pred = sample.predictions[model.id];
          return (
            <button
              key={model.id}
              type="button"
              disabled={!pred}
              aria-pressed={isActive}
              title={!pred ? '此樣本未包含該模型預測' : undefined}
              onClick={() => onSelectModel(model.id)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                isActive
                  ? 'border-accent bg-accent font-semibold text-on-accent shadow-xs'
                  : 'border-hairline bg-surface font-medium text-ink hover:border-border-strong hover:bg-subtle/70'
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{
                  backgroundColor: isActive ? 'currentColor' : model.color,
                }}
                aria-hidden="true"
              />
              <span>{model.name}</span>
              {pred ? (
                <span
                  className={`rounded px-1.5 py-0.5 text-xs font-semibold tabular-nums ${
                    isActive
                      ? 'bg-black/20 text-white dark:bg-white/30 dark:text-slate-950'
                      : 'bg-subtle text-ink-secondary'
                  }`}
                >
                  {(pred.relL2 * 100).toFixed(2)}%
                </span>
              ) : (
                <span className="rounded bg-subtle px-1.5 py-0.5 text-xs text-ink-muted">
                  無此樣本預測
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Synchronized 3-panel spatiotemporal heatmaps */}
      {activePred ? (
        <div className="grid gap-4 md:grid-cols-3">
          <ScientificCanvas2D
            data={sample.groundTruth}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.t}
            colormap="viridis"
            min={sharedScale.min}
            max={sharedScale.max}
            title="Ground Truth u(x, t)"
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.tLabel}
            unitLabel="Shared Viridis Scale"
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
            aspectSquare={false}
          />
          <ScientificCanvas2D
            data={activePred.pred}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.t}
            colormap="viridis"
            min={sharedScale.min}
            max={sharedScale.max}
            title={`${activeModel.name} 預測 û(x, t)`}
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.tLabel}
            unitLabel={`Rel L² = ${(activePred.relL2 * 100).toFixed(2)}%`}
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
            aspectSquare={false}
          />
          <ScientificCanvas2D
            data={activePred.absError}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.t}
            colormap="inferno"
            min={errorRange.min}
            max={errorRange.max}
            title="逐點誤差 |u(x, t) − û(x, t)|"
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.tLabel}
            unitLabel="Inferno Error Scale"
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
            aspectSquare={false}
          />
        </div>
      ) : (
        <div
          role="status"
          data-testid="missing-prediction-notice"
          className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 p-4 text-[13px] text-amber-800 dark:text-amber-200"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            目前樣本未提供模型 <strong>{activeModel.name}</strong> 的時空預測場，請切換其他具預測資料之模型。
          </span>
        </div>
      )}

      {/* Interactive Time-Slice Scrubber t* */}
      <div className="space-y-3 border-t border-hairline pt-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label
            htmlFor={`time-slice-${dataset.id}`}
            className="inline-flex items-center gap-2 text-[13px] font-semibold text-ink"
          >
            <Clock className="h-4 w-4 text-accent" aria-hidden="true" />
            <span>時間切片檢視器 Time-Slice Scrubber t*</span>
          </label>
          <span
            data-testid="time-slice-value"
            className="rounded-md bg-accent/10 px-2.5 py-0.5 text-[13px] font-semibold text-accent tabular-nums"
          >
            t* = {formatScientificValue(currentT, 3)}（步驟 {safeTimeIdx + 1}/
            {nt}）
          </span>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs text-ink-muted tabular-nums">
            t={formatScientificValue(dataset.grid.t[0] ?? 0, 2)}
          </span>
          <input
            id={`time-slice-${dataset.id}`}
            data-testid="time-slice-scrubber"
            type="range"
            min={0}
            max={Math.max(0, nt - 1)}
            step={1}
            value={safeTimeIdx}
            onChange={(e) => setTimeIdx(Number(e.target.value))}
            aria-label="時間切片 t*"
            className="h-2 flex-1 cursor-pointer accent-accent"
          />
          <span className="text-xs text-ink-muted tabular-nums">
            t={formatScientificValue(dataset.grid.t[nt - 1] ?? 1, 2)}
          </span>
        </div>

        <ScientificPlot1D
          x={dataset.grid.x}
          series={sliceSeries}
          xLabel={dataset.grid.xLabel}
          yLabel={`u(x, t*=${formatScientificValue(currentT, 3)})`}
          title={`時間切片對比 u(x, t*)：全模型同步比較`}
          height={compact ? 185 : 220}
          showExport={!compact}
          className="p-0"
        />
      </div>
    </div>
  );
}

interface View2DProps {
  dataset: PdeDataset2D;
  sampleIdx: number;
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  compact: boolean;
}

function PdeView2D({
  dataset,
  sampleIdx,
  selectedModelId,
  onSelectModel,
  compact,
}: View2DProps) {
  const sample = dataset.samples[sampleIdx] ?? dataset.samples[0];
  const activeModel =
    dataset.models.find((m) => m.id === selectedModelId) ?? dataset.models[0];
  const activePred = sample.predictions[activeModel.id];

  const [crosshair, setCrosshair] = useState<{ ix: number; iy: number } | null>(
    null,
  );
  const [showModesGallery, setShowModesGallery] = useState(false);

  const sharedModeEntries = useMemo(
    () => Object.entries(dataset.sharedBasisModes ?? {}),
    [dataset.sharedBasisModes],
  );
  const [activeModesKey, setActiveModesKey] = useState<string>(
    () => sharedModeEntries[0]?.[0] ?? '',
  );

  // Visual C: models supporting 2D rank-p reconstruction (have both basisDecomposition & sharedBasisModes)
  const rankCapableModels = useMemo(() => {
    if (!sample.basisDecomposition || !dataset.sharedBasisModes) return [];
    return dataset.models.filter(
      (m) =>
        Boolean(sample.basisDecomposition?.[m.id]) &&
        Boolean(dataset.sharedBasisModes?.[m.id]?.modes.length),
    );
  }, [dataset.models, dataset.sharedBasisModes, sample.basisDecomposition]);

  const [rankModelId, setRankModelId] = useState<string>(() => {
    if (dataset.models.some((m) => m.id === 'pod_deeponet')) {
      return 'pod_deeponet';
    }
    return dataset.models[0]?.id ?? '';
  });
  const [rankP2D, setRankP2D] = useState<number>(4);

  const activeRankModel = useMemo(() => {
    if (rankCapableModels.length === 0) return null;
    return (
      rankCapableModels.find((m) => m.id === rankModelId) ??
      rankCapableModels.find((m) => m.id === 'pod_deeponet') ??
      rankCapableModels[0]
    );
  }, [rankCapableModels, rankModelId]);

  const activeRankDecomp = activeRankModel
    ? sample.basisDecomposition?.[activeRankModel.id]
    : undefined;
  const activeRankModes = activeRankModel
    ? (dataset.sharedBasisModes?.[activeRankModel.id]?.modes ?? [])
    : [];

  const maxRank2D = useMemo(() => {
    if (!activeRankDecomp || activeRankModes.length === 0) return 1;
    return Math.max(
      1,
      Math.min(activeRankDecomp.branchCoeffs.length, activeRankModes.length),
    );
  }, [activeRankDecomp, activeRankModes]);

  const effectiveRankP2D = Math.max(1, Math.min(maxRank2D, rankP2D));

  const recon2D = useMemo(() => {
    if (!activeRankDecomp || activeRankModes.length === 0) return null;
    const predField = synthesize2DBasisPartialSum(
      activeRankDecomp.branchCoeffs,
      activeRankModes,
      activeRankDecomp.bias,
      effectiveRankP2D,
    );
    const errField = computeAbsError2D(predField, sample.groundTruth);
    const liveRelL2 = computeRelativeL22D(predField, sample.groundTruth);
    const reconScale = computeJointRange(sample.groundTruth, predField);
    const errRange = computeFieldRange(errField);
    return {
      predField,
      errField,
      liveRelL2,
      reconScale,
      errMax: Math.max(errRange.max, 1e-6),
    };
  }, [activeRankDecomp, activeRankModes, effectiveRankP2D, sample.groundTruth]);

  const rankAxis2D = useMemo(
    () => Array.from({ length: maxRank2D }, (_, idx) => idx + 1),
    [maxRank2D],
  );

  const rankConvergenceSeries2D = useMemo<PlotSeries1D[]>(() => {
    if (!sample.basisDecomposition || rankCapableModels.length === 0) return [];
    return rankCapableModels
      .map((model) => {
        const decomp = sample.basisDecomposition?.[model.id];
        if (!decomp) return null;
        return {
          id: `darcy-conv-${model.id}`,
          label: model.name,
          values: decomp.relL2ByRank.slice(0, maxRank2D).map((v) => v * 100),
          color: model.color,
          strokeWidth: model.id === activeRankModel?.id ? 2.6 : 1.7,
          opacity: model.id === activeRankModel?.id ? 1 : 0.72,
        };
      })
      .filter((s): s is NonNullable<typeof s> => s !== null);
  }, [sample.basisDecomposition, rankCapableModels, maxRank2D, activeRankModel]);

  const resolvedModesEntry = useMemo(() => {
    if (sharedModeEntries.length === 0) return null;
    return (
      sharedModeEntries.find(([k]) => k === activeModesKey) ??
      sharedModeEntries[0]
    );
  }, [sharedModeEntries, activeModesKey]);

  const sharedScale = useMemo(() => {
    if (!activePred) return computeFieldRange(sample.groundTruth);
    return computeJointRange(sample.groundTruth, activePred.pred);
  }, [sample.groundTruth, activePred]);

  const errorRange = useMemo(() => {
    if (!activePred) return { min: 0, max: 1 };
    const r = computeFieldRange(activePred.absError);
    return { min: 0, max: Math.max(r.max, 1e-6) };
  }, [activePred]);

  const syncReadout = useMemo(() => {
    if (!crosshair || !activePred) return null;
    const { ix, iy } = crosshair;
    return {
      x: formatScientificValue(dataset.grid.x[ix] ?? ix, 3),
      y: formatScientificValue(dataset.grid.y[iy] ?? iy, 3),
      a: formatScientificValue(sample.input[iy]?.[ix] ?? Number.NaN, 4),
      gt: formatScientificValue(sample.groundTruth[iy]?.[ix] ?? Number.NaN, 4),
      pred: formatScientificValue(activePred.pred[iy]?.[ix] ?? Number.NaN, 4),
      err: formatScientificValue(
        activePred.absError[iy]?.[ix] ?? Number.NaN,
        4,
      ),
    };
  }, [crosshair, activePred, dataset.grid, sample]);

  const inputReadoutLabel =
    dataset.id === 'elliptic_interface_2d' ? 'Input α:' : 'Input a:';
  const inputUnitLabel =
    dataset.id === 'darcy_2d'
      ? 'Permeability Field'
      : 'Discontinuous Coefficient Field';

  return (
    <div data-testid="pde-view-2d" className="space-y-4">
      {/* Model selector */}
      <div
        data-testid="darcy-model-selector"
        className="flex flex-wrap items-center gap-2"
      >
        <span className="text-[13px] font-medium text-ink-muted">
          2D 場域預測模型：
        </span>
        {dataset.models.map((model) => {
          const isActive = model.id === activeModel.id;
          const pred = sample.predictions[model.id];
          return (
            <button
              key={model.id}
              type="button"
              disabled={!pred}
              aria-pressed={isActive}
              title={!pred ? '此樣本未包含該模型預測' : undefined}
              onClick={() => onSelectModel(model.id)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                isActive
                  ? 'border-accent bg-accent font-semibold text-on-accent shadow-xs'
                  : 'border-hairline bg-surface font-medium text-ink hover:border-border-strong hover:bg-subtle/70'
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{
                  backgroundColor: isActive ? 'currentColor' : model.color,
                }}
                aria-hidden="true"
              />
              <span>{model.name}</span>
              {pred ? (
                <span
                  className={`rounded px-1.5 py-0.5 text-xs font-semibold tabular-nums ${
                    isActive
                      ? 'bg-black/20 text-white dark:bg-white/30 dark:text-slate-950'
                      : 'bg-subtle text-ink-secondary'
                  }`}
                >
                  {(pred.relL2 * 100).toFixed(2)}%
                </span>
              ) : (
                <span className="rounded bg-subtle px-1.5 py-0.5 text-xs text-ink-muted">
                  無此樣本預測
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Synchronized Crosshair Summary Readout Bar */}
      <div
        data-testid="darcy-sync-readout"
        className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-subtle/60 px-3.5 py-2 text-[13px] tabular-nums"
      >
        {syncReadout ? (
          <>
            <span className="font-semibold text-accent">
              同步準星 ({syncReadout.x}, {syncReadout.y})
            </span>
            <div className="flex flex-wrap items-center gap-4 text-[13px] text-ink">
              <span>
                <span className="text-ink-muted">{inputReadoutLabel}</span>{' '}
                {syncReadout.a}
              </span>
              <span>
                <span className="text-ink-muted">GT u:</span> {syncReadout.gt}
              </span>
              <span>
                <span className="text-ink-muted">Pred û:</span>{' '}
                {syncReadout.pred}
              </span>
              <span>
                <span className="text-ink-muted">|u − û|:</span>{' '}
                <strong className="text-ink">{syncReadout.err}</strong>
              </span>
            </div>
          </>
        ) : (
          <span className="text-[13px] text-ink-muted">
            滑鼠移入任一 2D 熱圖即可於四幅圖同步顯示準星與精確數值讀數（GT 與 Prediction 共用同一 Viridis 色階）。
          </span>
        )}
      </div>

      {/* Synchronized 4-Panel 2D Heatmaps */}
      {activePred ? (
        <div
          data-testid="darcy-main-grid"
          className={`grid gap-4 ${
            compact ? 'sm:grid-cols-2' : 'sm:grid-cols-2 xl:grid-cols-4'
          }`}
        >
          <ScientificCanvas2D
            data={sample.input}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.y}
            colormap="viridis"
            title={`Input ${sample.inputLabel}`}
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.yLabel}
            unitLabel={inputUnitLabel}
            contourField={sample.interfaceLevelSet}
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
          />
          <ScientificCanvas2D
            data={sample.groundTruth}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.y}
            colormap="viridis"
            min={sharedScale.min}
            max={sharedScale.max}
            title="Ground Truth u(x, y)"
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.yLabel}
            unitLabel="Shared Viridis Scale"
            contourField={sample.interfaceLevelSet}
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
          />
          <ScientificCanvas2D
            data={activePred.pred}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.y}
            colormap="viridis"
            min={sharedScale.min}
            max={sharedScale.max}
            title={`${activeModel.name} û(x, y)`}
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.yLabel}
            unitLabel={`Rel L² = ${(activePred.relL2 * 100).toFixed(2)}%`}
            contourField={sample.interfaceLevelSet}
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
          />
          <ScientificCanvas2D
            data={activePred.absError}
            xAxis={dataset.grid.x}
            yAxis={dataset.grid.y}
            colormap="inferno"
            min={errorRange.min}
            max={errorRange.max}
            title="Pointwise Error |u − û|"
            xLabel={dataset.grid.xLabel}
            yLabel={dataset.grid.yLabel}
            unitLabel="Inferno Error Scale"
            contourField={sample.interfaceLevelSet}
            crosshair={crosshair}
            onHover={setCrosshair}
            showExport={!compact}
            compact={compact}
          />
        </div>
      ) : (
        <div
          role="status"
          data-testid="missing-prediction-notice"
          className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 p-4 text-[13px] text-amber-800 dark:text-amber-200"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            目前樣本未提供模型 <strong>{activeModel.name}</strong> 的 2D 預測場，請切換其他具預測資料之模型。
          </span>
        </div>
      )}

      {/* Visual C: Interactive 2D Basis Truncation Reconstruction (Rank p in [1, 8]) */}
      {!compact && activeRankModel && recon2D && (
        <div
          data-testid="darcy-rank-panel"
          className="space-y-4 border-t border-hairline pt-5"
        >
          <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <h4 className="font-editorial text-base font-semibold text-ink">
                2D 基底截斷重建（Rank p ∈ [1, {maxRank2D}]）
              </h4>
              <p className="mt-0.5 text-[13px] text-ink-secondary">
                即時拖動秩數 p 觀察 2D 壓力場重建 ûₚ(x, y) = b₀ + Σ bₖ(u)·τₖ(x, y) 與誤差熱圖，對比正交 POD 與神經 Trunk 模態收斂速度
              </p>
            </div>

            {/* POD-DeepONet vs Vanilla DeepONet toggle */}
            <div className="flex flex-wrap items-center gap-2">
              {rankCapableModels.map((model) => {
                const isSelected = model.id === activeRankModel.id;
                return (
                  <button
                    key={model.id}
                    type="button"
                    data-testid={`darcy-rank-model-${model.id}`}
                    aria-pressed={isSelected}
                    onClick={() => setRankModelId(model.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1 text-[13px] font-medium transition-colors ${
                      isSelected
                        ? 'border-accent bg-accent text-white dark:text-slate-950'
                        : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/70'
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{
                        backgroundColor: isSelected
                          ? 'currentColor'
                          : model.color,
                      }}
                      aria-hidden="true"
                    />
                    <span>{model.name}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Rank p slider strip + live Rank-p Relative L² badge */}
          <div className="flex flex-col gap-3 rounded-lg bg-subtle/60 px-4 py-3 md:flex-row md:items-center md:justify-between">
            <div className="flex flex-1 flex-wrap items-center gap-3">
              <label
                htmlFor={`darcy-rank-slider-${dataset.id}`}
                className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-ink"
              >
                <Sliders className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                <span>截斷秩數 Rank p</span>
              </label>
              <input
                id={`darcy-rank-slider-${dataset.id}`}
                data-testid="darcy-rank-slider"
                type="range"
                min={1}
                max={maxRank2D}
                step={1}
                value={effectiveRankP2D}
                onChange={(e) => setRankP2D(Number(e.target.value))}
                aria-label="2D Darcy 基底截斷秩數 Rank p"
                className="h-2 min-w-36 flex-1 cursor-pointer accent-accent"
              />
              <span className="min-w-14 text-right font-mono text-[13px] font-semibold text-ink tabular-nums">
                p = {effectiveRankP2D}/{maxRank2D}
              </span>
              <div className="flex items-center gap-1">
                {[1, 2, 4, 6, maxRank2D]
                  .filter(
                    (v, idx, arr) => v <= maxRank2D && arr.indexOf(v) === idx,
                  )
                  .map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setRankP2D(preset)}
                      className={`rounded border px-2 py-0.5 text-xs tabular-nums transition-colors ${
                        effectiveRankP2D === preset
                          ? 'border-accent bg-accent text-white dark:text-slate-950'
                          : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
                      }`}
                    >
                      p={preset}
                    </button>
                  ))}
              </div>
            </div>

            <span
              data-testid="darcy-rank-rel-l2"
              className="inline-flex shrink-0 items-center rounded-md bg-accent/12 px-2.5 py-1 font-mono text-[13px] font-semibold text-accent tabular-nums"
            >
              Rank-{effectiveRankP2D} Rel L² ={' '}
              {(recon2D.liveRelL2 * 100).toFixed(2)}% (
              {formatRelL2Scientific(recon2D.liveRelL2)})
            </span>
          </div>

          {/* 2D Reconstructed Field + 2D Error Heatmap + Log Rel L² vs Rank p Curve */}
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="grid gap-4 sm:grid-cols-2 lg:col-span-6">
              <ScientificCanvas2D
                data={recon2D.predField}
                xAxis={dataset.grid.x}
                yAxis={dataset.grid.y}
                colormap="viridis"
                min={recon2D.reconScale.min}
                max={recon2D.reconScale.max}
                title={`${activeRankModel.name} 重建場 û${toUnicodeSubscript(effectiveRankP2D)}(x, y)`}
                xLabel={dataset.grid.xLabel}
                yLabel={dataset.grid.yLabel}
                unitLabel={`Rank p=${effectiveRankP2D} · Viridis`}
                compact
              />
              <ScientificCanvas2D
                data={recon2D.errField}
                xAxis={dataset.grid.x}
                yAxis={dataset.grid.y}
                colormap="inferno"
                min={0}
                max={recon2D.errMax}
                title={`2D 重建誤差 |u − û${toUnicodeSubscript(effectiveRankP2D)}|`}
                xLabel={dataset.grid.xLabel}
                yLabel={dataset.grid.yLabel}
                unitLabel={`Rel L² = ${(recon2D.liveRelL2 * 100).toFixed(2)}%`}
                compact
              />
            </div>

            <div className="lg:col-span-6">
              <ScientificPlot1D
                x={rankAxis2D}
                series={rankConvergenceSeries2D}
                xLabel="2D 截斷秩數 Rank p"
                yLabel="Relative L² Error (%) [log]"
                title="2D Darcy 基底截斷對數收斂曲線（POD vs. Vanilla Trunk）"
                height={230}
                yScale="log"
                highlightXIndex={effectiveRankP2D - 1}
                showExport
                integerXTicks
                directLabels
              />
            </div>
          </div>
        </div>
      )}

      {/* Expandable Top-8 2D Spatial Basis Modes Gallery */}
      {resolvedModesEntry && (
        <div className="border-t border-hairline pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Grid2x2 className="h-4 w-4 text-accent" aria-hidden="true" />
              <div>
                <h4 className="font-editorial text-base font-semibold text-ink">
                  Top-8 2D 空間基底模態圖庫（Trunk / POD Spatial Modes）
                </h4>
                <p className="text-[13px] text-ink-muted">
                  採用零值對稱紅藍發散色階（[−max|φ|, +max|φ|]），對比精確 SVD POD 模態與神經 Trunk 學得模態
                </p>
              </div>
            </div>

            <button
              type="button"
              data-testid="toggle-modes-gallery"
              aria-expanded={showModesGallery}
              onClick={() => setShowModesGallery((prev) => !prev)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-accent hover:text-accent"
            >
              <span>
                {showModesGallery
                  ? '收合 2D 空間模態圖庫'
                  : '展開 Top-8 2D 空間模態圖庫'}
              </span>
              {showModesGallery ? (
                <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          </div>

          {showModesGallery && (
            <div
              data-testid="darcy-modes-gallery"
              className="mt-4 space-y-3 border-t border-hairline pt-4"
            >
              {sharedModeEntries.length > 1 && (
                <div className="flex flex-wrap items-center gap-2">
                  {sharedModeEntries.map(([key, modeGroup]) => {
                    const isSelected = key === resolvedModesEntry[0];
                    return (
                      <button
                        key={key}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => setActiveModesKey(key)}
                        className={`rounded-lg border px-3 py-1 text-[13px] font-medium transition-colors ${
                          isSelected
                            ? 'border-accent bg-accent text-white dark:text-slate-950'
                            : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/60'
                        }`}
                      >
                        {modeGroup.label}
                      </button>
                    );
                  })}
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {resolvedModesEntry[1].modes.slice(0, 8).map((modeField, idx) => {
                  const maxAbs = computeSymmetricAbsMax(modeField);
                  return (
                    <ScientificCanvas2D
                      key={`${resolvedModesEntry[0]}-mode-${idx}`}
                      data={modeField}
                      xAxis={dataset.grid.x}
                      yAxis={dataset.grid.y}
                      colormap="rdbu_r"
                      min={-maxAbs}
                      max={maxAbs}
                      title={`Mode φ${toUnicodeSubscript(idx + 1)}(x, y)`}
                      xLabel="x"
                      yLabel="y"
                      unitLabel={`±${formatScientificValue(maxAbs, 2)}`}
                      compact
                    />
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function PdeBenchmarkExplorer({
  initialProblemId,
  allowedProblemIds,
  compact = false,
  preloadedManifest,
  preloadedDatasets,
  onActiveProblemChange,
}: PdeBenchmarkExplorerProps) {
  const { paperById } = useCorpus();

  const [fetchedManifest, setFetchedManifest] = useState<PdeManifest | null>(
    null,
  );
  const [manifestError, setManifestError] = useState<string | null>(null);
  const [manifestLoading, setManifestLoading] = useState<boolean>(
    () => !preloadedManifest,
  );

  const [fetchedDatasets, setFetchedDatasets] = useState<
    Record<string, PdeDataset>
  >({});
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [datasetLoadingId, setDatasetLoadingId] = useState<string | null>(null);

  const [localPreviews, setLocalPreviews] = useState<LocalPreviewEntry[]>([]);

  const manifest = preloadedManifest ?? fetchedManifest;

  // Fetch manifest.json when not preloaded
  useEffect(() => {
    if (preloadedManifest) {
      setManifestLoading(false);
      setManifestError(null);
      return;
    }

    let cancelled = false;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    setManifestLoading(true);
    setManifestError(null);

    const manifestUrl = `${import.meta.env.BASE_URL}data/pde/manifest.json`;
    fetch(manifestUrl, controller ? { signal: controller.signal } : undefined)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} (${manifestUrl})`);
        }
        return res.json();
      })
      .then((raw) => {
        if (cancelled) return;
        const parsed = PdeManifestSchema.safeParse(raw);
        if (!parsed.success) {
          throw new Error(
            parsed.error.issues[0]?.message ?? 'PDE Manifest 驗證失敗',
          );
        }
        setFetchedManifest(parsed.data);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setManifestError(
          err instanceof Error ? err.message : '無法載入 PDE Manifest',
        );
      })
      .finally(() => {
        if (!cancelled) {
          setManifestLoading(false);
        }
      });

    return () => {
      cancelled = true;
      controller?.abort();
    };
  }, [preloadedManifest]);

  const allowedSet = useMemo(() => {
    if (!allowedProblemIds || allowedProblemIds.length === 0) return null;
    return new Set(allowedProblemIds);
  }, [allowedProblemIds]);

  const manifestEntries = useMemo<PdeManifestEntry[]>(() => {
    if (!manifest) return [];
    if (!allowedSet) return manifest.problems;
    return manifest.problems.filter((entry) => allowedSet.has(entry.id));
  }, [manifest, allowedSet]);

  const [selectedTabId, setSelectedTabId] = useState<string>(
    () => initialProblemId ?? manifestEntries[0]?.id ?? '',
  );

  // Sync external initialProblemId changes
  useEffect(() => {
    if (initialProblemId) {
      setSelectedTabId(initialProblemId);
    }
  }, [initialProblemId]);

  const activeTabId = useMemo(() => {
    const localMatch = localPreviews.find((lp) => lp.tabId === selectedTabId);
    if (localMatch) return localMatch.tabId;
    const manifestMatch = manifestEntries.find((e) => e.id === selectedTabId);
    if (manifestMatch) return manifestMatch.id;
    return manifestEntries[0]?.id ?? localPreviews[0]?.tabId ?? '';
  }, [selectedTabId, localPreviews, manifestEntries]);

  const activeLocalPreview = useMemo(
    () => localPreviews.find((lp) => lp.tabId === activeTabId) ?? null,
    [localPreviews, activeTabId],
  );

  const activeManifestEntry = useMemo(
    () =>
      activeLocalPreview
        ? null
        : (manifestEntries.find((e) => e.id === activeTabId) ?? null),
    [activeLocalPreview, manifestEntries, activeTabId],
  );

  const activeDataset: PdeDataset | null = useMemo(() => {
    if (activeLocalPreview) return activeLocalPreview.dataset;
    if (!activeManifestEntry) return null;
    return (
      preloadedDatasets?.[activeManifestEntry.id] ??
      fetchedDatasets[activeManifestEntry.id] ??
      null
    );
  }, [
    activeLocalPreview,
    activeManifestEntry,
    preloadedDatasets,
    fetchedDatasets,
  ]);

  // Lazy-load selected built-in PDE dataset JSON
  useEffect(() => {
    if (!activeManifestEntry || activeDataset) {
      setDatasetError(null);
      return;
    }

    let cancelled = false;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;
    const targetId = activeManifestEntry.id;
    const fileUrl = `${import.meta.env.BASE_URL}data/pde/${activeManifestEntry.file}`;

    setDatasetLoadingId(targetId);
    setDatasetError(null);

    fetch(fileUrl, controller ? { signal: controller.signal } : undefined)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} (${fileUrl})`);
        }
        return res.json();
      })
      .then((raw) => {
        if (cancelled) return;
        const parsed = PdeDatasetSchema.safeParse(raw);
        if (!parsed.success) {
          throw new Error(
            parsed.error.issues[0]?.message ?? 'PDE 資料集格式驗證失敗',
          );
        }
        setFetchedDatasets((prev) => ({
          ...prev,
          [targetId]: parsed.data,
        }));
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setDatasetError(
          err instanceof Error ? err.message : '無法載入 PDE 資料集',
        );
      })
      .finally(() => {
        if (!cancelled) {
          setDatasetLoadingId((prev) => (prev === targetId ? null : prev));
        }
      });

    return () => {
      cancelled = true;
      controller?.abort();
    };
  }, [activeManifestEntry, activeDataset]);

  // Background-fetch remaining manifest datasets in full mode so the Cross-PDE Relative L²
  // Summary Table and Pareto Scatter immediately display all 4 implemented benchmarks.
  useEffect(() => {
    if (compact || manifestEntries.length === 0) return;

    const missing = manifestEntries.filter(
      (entry) =>
        !preloadedDatasets?.[entry.id] && !fetchedDatasets[entry.id],
    );
    if (missing.length === 0) return;

    let cancelled = false;
    const controller =
      typeof AbortController !== 'undefined' ? new AbortController() : null;

    Promise.all(
      missing.map(async (entry) => {
        const fileUrl = `${import.meta.env.BASE_URL}data/pde/${entry.file}`;
        try {
          const res = await fetch(
            fileUrl,
            controller ? { signal: controller.signal } : undefined,
          );
          if (!res.ok) return null;
          const raw = await res.json();
          const parsed = PdeDatasetSchema.safeParse(raw);
          return parsed.success ? ([entry.id, parsed.data] as const) : null;
        } catch {
          return null;
        }
      }),
    ).then((results) => {
      if (cancelled) return;
      const updates: Record<string, PdeDataset> = {};
      let added = 0;
      for (const item of results) {
        if (item) {
          updates[item[0]] = item[1];
          added++;
        }
      }
      if (added > 0) {
        setFetchedDatasets((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const [k, ds] of Object.entries(updates)) {
            if (!next[k]) {
              next[k] = ds;
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      }
    });

    return () => {
      cancelled = true;
      controller?.abort();
    };
  }, [compact, manifestEntries, preloadedDatasets, fetchedDatasets]);

  const allDatasetsById = useMemo<Record<string, PdeDataset>>(() => {
    const map: Record<string, PdeDataset> = { ...fetchedDatasets };
    if (preloadedDatasets) {
      for (const [k, ds] of Object.entries(preloadedDatasets)) {
        map[k] = ds;
      }
    }
    return map;
  }, [preloadedDatasets, fetchedDatasets]);

  const PROBLEM_DISPLAY_SHORT: Record<string, string> = {
    antiderivative_1d: '1D Antiderivative',
    advection_1d: '1D Linear Advection',
    burgers_1d: '1D Viscous Burgers',
    darcy_2d: '2D Darcy Flow',
    elliptic_interface_2d: '2D Elliptic Interface',
  };

  const PARETO_SHORT_TAG: Record<string, string> = {
    antiderivative_1d: 'Antideriv.',
    advection_1d: 'Advection',
    burgers_1d: 'Burgers',
    darcy_2d: 'Darcy',
    elliptic_interface_2d: 'Interface 2D',
  };

  const summaryGroups = useMemo(() => {
    return manifestEntries.map((entry) => {
      const ds = allDatasetsById[entry.id];
      const displayName = PROBLEM_DISPLAY_SHORT[entry.id] ?? entry.title;
      if (!ds) {
        return {
          entry,
          displayName,
          models: [] as Array<{
            id: string;
            name: string;
            color: string;
            meanRelL2: number;
            params: number;
            multiplier: number | null;
            isBest: boolean;
            isBaseline: boolean;
          }>,
        };
      }
      const vanilla = ds.models.find((m) => m.id === 'vanilla_deeponet');
      const bestMean = ds.models.reduce(
        (acc, m) => Math.min(acc, m.meanRelL2),
        Number.POSITIVE_INFINITY,
      );
      const models = ds.models.map((m) => {
        const isBaseline = m.id === 'vanilla_deeponet';
        const multiplier =
          vanilla && !isBaseline && m.meanRelL2 > 1e-12
            ? vanilla.meanRelL2 / m.meanRelL2
            : null;
        return {
          id: m.id,
          name: m.name,
          color: m.color,
          meanRelL2: m.meanRelL2,
          params: m.params,
          multiplier,
          isBest: Math.abs(m.meanRelL2 - bestMean) < 1e-12,
          isBaseline,
        };
      });
      return { entry, displayName, models };
    });
  }, [manifestEntries, allDatasetsById]);

  const paretoPoints = useMemo<ParetoPoint[]>(() => {
    const pts: ParetoPoint[] = [];
    for (const entry of manifestEntries) {
      const ds = allDatasetsById[entry.id];
      if (!ds) continue;
      const problemShort = PARETO_SHORT_TAG[entry.id] ?? entry.title;
      for (const m of ds.models) {
        pts.push({
          id: `${entry.id}::${m.id}`,
          problemId: entry.id,
          problemShort,
          modelId: m.id,
          modelName: m.name,
          params: m.params,
          meanRelL2: m.meanRelL2,
          color: m.color,
        });
      }
    }
    return pts;
  }, [manifestEntries, allDatasetsById]);

  const [sampleIdxByTab, setSampleIdxByTab] = useState<Record<string, number>>(
    {},
  );
  const [modelIdByTab, setModelIdByTab] = useState<Record<string, string>>({});

  const activeSampleIdx = useMemo(() => {
    if (!activeDataset) return 0;
    const raw = sampleIdxByTab[activeTabId] ?? 0;
    return Math.max(0, Math.min(activeDataset.samples.length - 1, raw));
  }, [activeDataset, sampleIdxByTab, activeTabId]);

  const activeModelId = useMemo(() => {
    if (!activeDataset) return '';
    const activeSample =
      activeDataset.samples[activeSampleIdx] ?? activeDataset.samples[0];
    const samplePredictions = activeSample?.predictions ?? {};
    const modelsWithPrediction = activeDataset.models.filter((m) =>
      Boolean(samplePredictions[m.id]),
    );
    const candidateModels =
      modelsWithPrediction.length > 0
        ? modelsWithPrediction
        : activeDataset.models;

    const stored = modelIdByTab[activeTabId];
    if (stored && candidateModels.some((m) => m.id === stored)) {
      return stored;
    }
    // Prefer a strong physics/POD/FNO model with available prediction by default
    const preferred =
      candidateModels.find(
        (m) =>
          m.id === 'pi_deeponet' ||
          m.id === 'pod_deeponet' ||
          m.id === 'shift_deeponet',
      ) ?? candidateModels[0];
    return preferred?.id ?? '';
  }, [activeDataset, activeSampleIdx, modelIdByTab, activeTabId]);

  const handleSelectTab = (tabId: string, isLocal: boolean) => {
    setSelectedTabId(tabId);
    if (!isLocal) {
      onActiveProblemChange?.(tabId);
    }
  };

  const handleMountLocalDataset = (dataset: PdeDataset) => {
    const tabId = `local:${dataset.id}`;
    setLocalPreviews((prev) => {
      const existingIdx = prev.findIndex((item) => item.tabId === tabId);
      if (existingIdx >= 0) {
        const next = [...prev];
        next[existingIdx] = { tabId, dataset };
        return next;
      }
      return [...prev, { tabId, dataset }];
    });
    setSelectedTabId(tabId);
  };

  const handleRemoveLocalDataset = (tabId: string) => {
    setLocalPreviews((prev) => prev.filter((item) => item.tabId !== tabId));
    if (selectedTabId === tabId) {
      setSelectedTabId(manifestEntries[0]?.id ?? '');
    }
  };

  return (
    <section
      data-testid="pde-benchmark-explorer"
      aria-label="PDE 數值基準探索器"
      className={compact ? 'space-y-4' : 'space-y-6'}
    >
      {/* Header (full mode only) */}
      {!compact && (
        <div className="border-t border-hairline pt-6">
          <h2 className="font-editorial text-xl font-semibold text-ink sm:text-2xl">
            {manifestEntries.length || 5} 大偏微分方程基準與本地 JSON 實證探索器
          </h2>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-ink-secondary">
            依序探索 1D Antiderivative、1D Advection、1D Viscous Burgers（時空熱圖與時間切片）、2D Darcy Flow（同步四聯熱圖、2D 基底截斷重建與 Top-8 空間基底模態）與 2D Elliptic Interface（可變半徑跳躍解與 φ=0 零水平集輪廓），亦可拖曳上傳本地求解器 JSON 進行即時對照。
          </p>
        </div>
      )}

      {/* Part 3: Prominent Publication-Grade Cross-PDE Relative L² Summary Booktabs Table */}
      {!compact && summaryGroups.length > 0 && (
        <div className="space-y-5">
          <div className="space-y-2">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-editorial text-lg font-semibold text-ink">
                實作基準結果總覽：Relative L² Error 量化比較
              </h3>
              <span className="text-xs text-ink-muted">
                點選任一列即時切換至對應 PDE 基準實驗分頁 · 誤差愈低愈佳
              </span>
            </div>

            <div className="overflow-x-auto">
              <table
                data-testid="rel-l2-summary-table"
                className="w-full min-w-[640px] border-collapse border-y-2 border-border-strong text-left text-[13px]"
              >
                <thead>
                  <tr className="border-b border-border-strong text-xs font-semibold text-ink-muted">
                    <th scope="col" className="py-2 pr-3 pl-2">
                      PDE 基準問題
                    </th>
                    <th scope="col" className="px-3 py-2">
                      模型架構
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Mean Test Rel L² (%)
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      科學記號
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      參數量
                    </th>
                    <th scope="col" className="py-2 pr-2 pl-3 text-right">
                      相對 Vanilla 降幅
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {summaryGroups.map(({ entry, displayName, models }, gIdx) => {
                    const isActiveGroup = activeTabId === entry.id;
                    if (models.length === 0) {
                      return (
                        <tr
                          key={entry.id}
                          onClick={() => handleSelectTab(entry.id, false)}
                          className={`cursor-pointer transition-colors hover:bg-subtle/70 ${
                            gIdx > 0 ? 'border-t border-hairline' : ''
                          } ${isActiveGroup ? 'bg-subtle/60' : ''}`}
                        >
                          <td className="py-2 pr-3 pl-2 font-medium text-ink">
                            {displayName}
                          </td>
                          <td
                            colSpan={5}
                            className="px-3 py-2 text-xs text-ink-muted"
                          >
                            載入基準數據中…
                          </td>
                        </tr>
                      );
                    }

                    return models.map((m, mIdx) => {
                      const isFirstInGroup = mIdx === 0;
                      return (
                        <tr
                          key={`${entry.id}-${m.id}`}
                          data-testid={`summary-row-${entry.id}-${m.id}`}
                          data-active-problem={isActiveGroup ? 'true' : 'false'}
                          onClick={() => handleSelectTab(entry.id, false)}
                          className={`cursor-pointer transition-colors hover:bg-subtle/80 ${
                            isFirstInGroup && gIdx > 0
                              ? 'border-t border-border-strong/60'
                              : !isFirstInGroup
                                ? 'border-t border-hairline/50'
                                : ''
                          } ${isActiveGroup ? 'bg-subtle/50' : ''}`}
                        >
                          <td className="py-2 pr-3 pl-2 align-middle">
                            {isFirstInGroup ? (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleSelectTab(entry.id, false);
                                }}
                                className="inline-flex items-center gap-1.5 text-left font-medium text-ink hover:text-accent"
                              >
                                {isActiveGroup && (
                                  <span
                                    aria-hidden="true"
                                    className="inline-block h-1.5 w-1.5 rounded-full bg-accent"
                                  />
                                )}
                                <span>{displayName}</span>
                                <span className="rounded bg-subtle px-1 py-0.5 font-mono text-[10px] font-semibold text-ink-muted">
                                  {DIMENSION_BADGE[entry.dimension]}
                                </span>
                              </button>
                            ) : (
                              <span className="sr-only">{displayName}</span>
                            )}
                          </td>
                          <td className="px-3 py-2 align-middle">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-2 w-2 shrink-0 rounded-full"
                                style={{ backgroundColor: m.color }}
                                aria-hidden="true"
                              />
                              <span
                                className={
                                  m.isBest
                                    ? 'font-semibold text-ink'
                                    : 'text-ink-secondary'
                                }
                              >
                                {m.name}
                              </span>
                            </span>
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono tabular-nums ${
                              m.isBest
                                ? 'font-bold text-ink'
                                : 'text-ink-secondary'
                            }`}
                          >
                            {(m.meanRelL2 * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-xs text-ink-secondary tabular-nums">
                            {formatRelL2Scientific(m.meanRelL2)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono text-xs text-ink-secondary tabular-nums">
                            {formatParamCount(m.params)}
                          </td>
                          <td className="py-2 pr-2 pl-3 text-right font-mono text-xs tabular-nums">
                            {m.isBaseline ? (
                              <span className="text-ink-muted">Baseline</span>
                            ) : m.multiplier !== null ? (
                              <span
                                className={
                                  m.isBest
                                    ? 'rounded bg-emerald-500/12 px-1.5 py-0.5 font-semibold text-emerald-700 dark:text-emerald-400'
                                    : 'font-medium text-ink'
                                }
                              >
                                {m.multiplier.toFixed(1)}×
                              </span>
                            ) : (
                              <span className="text-ink-muted">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    });
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Visual D: Accuracy (Mean Relative L² Error) vs Parameters Log-Log Pareto Scatter */}
          {paretoPoints.length > 0 && (
            <ParetoScatterPlot
              points={paretoPoints}
              activeProblemId={activeLocalPreview ? undefined : activeTabId}
              onSelectProblem={(pid) => handleSelectTab(pid, false)}
            />
          )}
        </div>
      )}

      {/* Manifest loading / error state */}
      {manifestLoading && !manifest && (
        <div className="rounded-lg bg-subtle/60 p-6 text-center text-sm text-ink-secondary">
          正在載入 PDE 基準清單…
        </div>
      )}

      {manifestError && !manifest && (
        <div
          role="status"
          className="rounded-lg bg-subtle/60 p-4 text-[13px] text-ink-secondary"
        >
          <span className="inline-flex items-center gap-1.5">
            <AlertCircle className="h-4 w-4 text-ink-muted" aria-hidden="true" />
            目前無法自動載入內建 PDE 基準清單（{manifestError}）。
          </span>
        </div>
      )}

      {/* Dynamic PDE Tabs (Manifest + Ephemeral Local Previews) */}
      {(manifestEntries.length > 0 || localPreviews.length > 0) && (
        <div
          role="tablist"
          aria-label="PDE 基準實驗分頁"
          className="flex flex-wrap items-center gap-2"
        >
          {manifestEntries.map((entry) => {
            const isActive = activeTabId === entry.id;
            return (
              <button
                key={entry.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => handleSelectTab(entry.id, false)}
                className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-[13px] transition-colors ${
                  isActive
                    ? 'border-accent bg-accent font-semibold text-on-accent'
                    : 'border-hairline bg-surface font-medium text-ink hover:border-border-strong hover:bg-subtle/70'
                }`}
              >
                <span>{entry.title}</span>
                <span
                  className={`rounded px-1.5 py-0.5 text-xs font-semibold tabular-nums ${
                    isActive
                      ? 'bg-black/20 text-white dark:bg-white/30 dark:text-slate-950'
                      : 'bg-subtle text-ink-muted'
                  }`}
                >
                  {DIMENSION_BADGE[entry.dimension]}
                </span>
              </button>
            );
          })}

          {localPreviews.map(({ tabId, dataset }) => {
            const isActive = activeTabId === tabId;
            return (
              <div
                key={tabId}
                className={`inline-flex items-center rounded-lg border transition-colors ${
                  isActive
                    ? 'border-accent bg-accent font-semibold text-on-accent'
                    : 'border-emerald-600/40 bg-emerald-500/10 text-ink'
                }`}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => handleSelectTab(tabId, true)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-[13px] font-medium"
                >
                  <span>{dataset.titleZh || dataset.title}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-xs font-semibold ${
                      isActive
                        ? 'bg-black/20 text-white dark:bg-white/30 dark:text-slate-950'
                        : 'bg-emerald-600/20 text-emerald-800 dark:text-emerald-300'
                    }`}
                  >
                    本地預覽
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => handleRemoveLocalDataset(tabId)}
                  aria-label={`移除本地預覽 ${dataset.titleZh || dataset.title}`}
                  className={`mr-1.5 rounded p-1 transition-colors ${
                    isActive
                      ? 'hover:bg-black/15'
                      : 'text-ink-muted hover:bg-subtle hover:text-ink'
                  }`}
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Dataset Loading / Error */}
      {!activeDataset && datasetLoadingId && (
        <div className="rounded-lg bg-subtle/60 p-8 text-center text-sm text-ink-secondary">
          正在載入 {activeManifestEntry?.title ?? datasetLoadingId} 數值場資料…
        </div>
      )}

      {!activeDataset && datasetError && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-lg border border-rose-500/35 bg-rose-500/5 p-4 text-[13px] text-rose-700 dark:text-rose-300"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>載入數值資料集失敗：{datasetError}</span>
        </div>
      )}

      {/* Active Dataset Explorer Body */}
      {activeDataset && (
        <div className="space-y-4">
          {/* Flat Problem Summary + Equation + Sample & Related Paper Strip */}
          <div className="space-y-3 rounded-lg bg-subtle/50 p-4">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <h3
                    className={`font-editorial font-semibold text-ink ${
                      compact ? 'text-base' : 'text-lg'
                    }`}
                  >
                    {activeDataset.titleZh}
                  </h3>
                  <span className="text-[13px] text-ink-muted">
                    · {activeDataset.title}
                  </span>
                  {activeLocalPreview && (
                    <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-xs font-medium text-emerald-700 dark:text-emerald-300">
                      本地預覽
                    </span>
                  )}
                </div>
                <p className="max-w-3xl text-sm leading-relaxed text-ink-secondary">
                  {activeDataset.description}
                </p>
              </div>

              {/* Sample Selector */}
              <div className="shrink-0">
                <label
                  htmlFor={`pde-sample-select-${activeTabId}`}
                  className="mb-1 block text-[13px] font-medium text-ink-muted tabular-nums"
                >
                  測試樣本 ({activeDataset.samples.length})
                </label>
                <select
                  id={`pde-sample-select-${activeTabId}`}
                  value={activeSampleIdx}
                  onChange={(e) =>
                    setSampleIdxByTab((prev) => ({
                      ...prev,
                      [activeTabId]: Number(e.target.value),
                    }))
                  }
                  className="w-full min-w-44 rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-[13px] font-medium text-ink focus:border-accent focus-visible:ring-2 focus-visible:ring-accent/40 focus-visible:outline-none"
                >
                  {activeDataset.samples.map((s, idx) => (
                    <option key={s.id} value={idx}>
                      #{idx + 1} · {s.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Governing Equation */}
            <div className="rounded-lg bg-surface px-3 py-2">
              <KaTeXBlock math={activeDataset.equation} />
            </div>

            {/* Model Metrics & Related Paper Links */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-hairline pt-3">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[13px]">
                {activeDataset.models.map((m) => (
                  <span
                    key={m.id}
                    className="inline-flex items-center gap-1.5 text-ink"
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: m.color }}
                      aria-hidden="true"
                    />
                    <span className="font-medium">{m.name}</span>
                    <span className="text-ink-secondary tabular-nums">
                      Mean L² {(m.meanRelL2 * 100).toFixed(2)}% (
                      {formatRelL2Scientific(m.meanRelL2)}) ·{' '}
                      {formatParamCount(m.params)}
                    </span>
                    {m.paperId && (
                      <Link
                        to={`/paper/${m.paperId}`}
                        className="ml-0.5 inline-flex items-center text-accent no-underline hover:underline"
                        title={`檢視論文 ${m.paperId}`}
                      >
                        <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="sr-only">
                          {paperById.get(m.paperId)?.shortName ?? m.paperId}
                        </span>
                      </Link>
                    )}
                  </span>
                ))}
              </div>

              {activeDataset.relatedPaperIds.length > 0 && !compact && (
                <div className="flex flex-wrap items-center gap-1.5 text-[13px]">
                  <span className="inline-flex items-center gap-1 text-ink-muted">
                    <Sparkles className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                    關聯文獻：
                  </span>
                  {activeDataset.relatedPaperIds.map((pid) => {
                    const paper = paperById.get(pid);
                    return (
                      <Link
                        key={pid}
                        to={`/paper/${pid}`}
                        className="rounded-full border border-hairline bg-surface px-2.5 py-0.5 text-[13px] font-medium text-ink-secondary no-underline transition-colors hover:border-accent hover:text-accent"
                      >
                        {paper ? paper.shortName : pid}
                      </Link>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* Part 3: Per-Tab & Local-JSON Relative L² Error Horizontal Bar Comparison */}
          <RelL2ComparisonBar
            dataset={activeDataset}
            sampleIdx={activeSampleIdx}
            selectedModelId={
              activeDataset.dimension === '1d' ? undefined : activeModelId
            }
            onSelectModel={
              activeDataset.dimension === '1d'
                ? undefined
                : (mid) =>
                    setModelIdByTab((prev) => ({ ...prev, [activeTabId]: mid }))
            }
            compact={compact}
          />

          {/* Tailored Dimension View */}
          {activeDataset.dimension === '1d' && (
            <PdeView1D
              key={`${activeTabId}-1d`}
              dataset={activeDataset}
              sampleIdx={activeSampleIdx}
              compact={compact}
            />
          )}

          {activeDataset.dimension === '1d_spacetime' && (
            <PdeView1DSpacetime
              key={`${activeTabId}-1d-spacetime`}
              dataset={activeDataset}
              sampleIdx={activeSampleIdx}
              selectedModelId={activeModelId}
              onSelectModel={(mid) =>
                setModelIdByTab((prev) => ({ ...prev, [activeTabId]: mid }))
              }
              compact={compact}
            />
          )}

          {activeDataset.dimension === '2d' && (
            <PdeView2D
              key={`${activeTabId}-2d`}
              dataset={activeDataset}
              sampleIdx={activeSampleIdx}
              selectedModelId={activeModelId}
              onSelectModel={(mid) =>
                setModelIdByTab((prev) => ({ ...prev, [activeTabId]: mid }))
              }
              compact={compact}
            />
          )}
        </div>
      )}

      {/* Client-Side Local JSON Previewer (Full mode only) */}
      {!compact && (
        <LocalDatasetDropzone onLoadDataset={handleMountLocalDataset} />
      )}
    </section>
  );
}

export default PdeBenchmarkExplorer;
