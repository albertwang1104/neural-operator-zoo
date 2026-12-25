import { useMemo } from 'react';
import type { PdeDataset } from '../../types/pde';
import { formatRelL2Scientific } from './colormaps';

export interface RelL2ComparisonBarProps {
  dataset: PdeDataset;
  sampleIdx: number;
  selectedModelId?: string;
  onSelectModel?: (modelId: string) => void;
  compact?: boolean;
}

function formatParams(params: number): string {
  if (params >= 1_000_000) return `${(params / 1_000_000).toFixed(2)}M`;
  if (params >= 1_000) return `${(params / 1_000).toFixed(1)}k`;
  return String(params);
}

/**
 * Horizontal comparison chart displaying Current Sample Relative L² Error vs
 * Test-Set Mean Relative L² Error for every model in the active PDE dataset
 * (built-in or user-dropped local JSON), sorted lowest error first with direct
 * end-of-bar numeric labels (`tabular-nums`).
 */
export function RelL2ComparisonBar({
  dataset,
  sampleIdx,
  selectedModelId,
  onSelectModel,
  compact = false,
}: RelL2ComparisonBarProps) {
  const sample = dataset.samples[sampleIdx] ?? dataset.samples[0];

  const { rows, maxErr, vanillaMean } = useMemo(() => {
    const rawRows = dataset.models.map((model) => {
      const pred = sample?.predictions[model.id];
      const sampleRelL2 =
        pred && Number.isFinite(pred.relL2) ? pred.relL2 : null;
      return {
        model,
        sampleRelL2,
        meanRelL2: model.meanRelL2,
      };
    });

    // Sort lowest error first (by sampleRelL2 when present, else meanRelL2)
    rawRows.sort((a, b) => {
      const va = a.sampleRelL2 ?? a.meanRelL2;
      const vb = b.sampleRelL2 ?? b.meanRelL2;
      return va - vb;
    });

    let maxVal = 0;
    for (const r of rawRows) {
      if (r.sampleRelL2 !== null && r.sampleRelL2 > maxVal) {
        maxVal = r.sampleRelL2;
      }
      if (r.meanRelL2 > maxVal) {
        maxVal = r.meanRelL2;
      }
    }

    const vanilla = dataset.models.find((m) => m.id === 'vanilla_deeponet');
    const baselineMean =
      vanilla?.meanRelL2 ??
      rawRows.reduce((acc, r) => Math.max(acc, r.meanRelL2), 0);

    return {
      rows: rawRows,
      maxErr: maxVal > 1e-9 ? maxVal : 1,
      vanillaMean: baselineMean,
    };
  }, [dataset.models, sample]);

  if (rows.length === 0) return null;

  const interactive = Boolean(onSelectModel);

  return (
    <div
      data-testid="rel-l2-bar-comparison"
      role="group"
      aria-label={`${dataset.title} Relative L² Error 橫向對比條圖`}
      className={`border-y border-hairline ${compact ? 'py-3' : 'py-3.5'}`}
    >
      <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <h4 className="text-[13px] font-semibold text-ink">
            Relative L² Error 橫向對比（最低誤差優先）
          </h4>
          <span className="text-xs text-ink-muted">
            實心條：當前樣本 Sample Rel L² · 淡色條：測試集平均 Mean Rel L²
          </span>
        </div>
        <span className="text-xs text-ink-muted tabular-nums">
          樣本 #{sampleIdx + 1} · {sample?.label}
        </span>
      </div>

      <div className="space-y-2">
        {rows.map(({ model, sampleRelL2, meanRelL2 }, idx) => {
          const sampleRatio =
            sampleRelL2 !== null
              ? Math.max(0.015, Math.min(1, sampleRelL2 / maxErr))
              : 0;
          const meanRatio = Math.max(0.015, Math.min(1, meanRelL2 / maxErr));
          const isBest = idx === 0;
          const isSelected = selectedModelId === model.id;
          const canSelect = interactive && sampleRelL2 !== null;
          const gain =
            vanillaMean > 1e-9 && meanRelL2 > 1e-9 && model.id !== 'vanilla_deeponet'
              ? vanillaMean / meanRelL2
              : null;

          const rowContent = (
            <div className="grid w-full grid-cols-1 items-center gap-2 sm:grid-cols-12">
              {/* Model label + params */}
              <div className="flex min-w-0 items-center justify-between gap-2 sm:col-span-4 sm:justify-start">
                <span className="inline-flex min-w-0 items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: model.color }}
                    aria-hidden="true"
                  />
                  <span
                    className={`truncate text-[13px] ${
                      isBest || isSelected
                        ? 'font-semibold text-ink'
                        : 'font-medium text-ink-secondary'
                    }`}
                  >
                    {model.name}
                  </span>
                </span>
                <span className="shrink-0 text-xs text-ink-muted tabular-nums">
                  {formatParams(model.params)}
                </span>
              </div>

              {/* Dual aligned horizontal bars: Sample Rel L2 & Mean Rel L2 */}
              <div className="space-y-1 sm:col-span-8">
                {/* Bar 1: Sample Rel L2 */}
                <div className="flex items-center gap-2.5">
                  <span className="w-11 shrink-0 text-[11px] font-medium text-ink-muted">
                    樣本
                  </span>
                  {sampleRelL2 !== null ? (
                    <>
                      <div className="relative h-2.5 flex-1 overflow-hidden rounded-sm bg-subtle">
                        <div
                          data-testid={`rel-l2-sample-bar-${model.id}`}
                          className="h-full w-full origin-left rounded-sm transition-[transform,opacity] duration-150"
                          style={{
                            transform: `scaleX(${sampleRatio.toFixed(4)})`,
                            backgroundColor: model.color,
                            opacity: 0.92,
                          }}
                        />
                      </div>
                      <span
                        data-testid={`rel-l2-sample-val-${model.id}`}
                        className="w-36 shrink-0 text-right font-mono text-xs font-semibold text-ink tabular-nums"
                      >
                        {(sampleRelL2 * 100).toFixed(2)}%{' '}
                        <span className="font-normal text-ink-muted">
                          ({formatRelL2Scientific(sampleRelL2)})
                        </span>
                      </span>
                    </>
                  ) : (
                    <span className="text-xs text-ink-muted">無此樣本預測</span>
                  )}
                </div>

                {/* Bar 2: Test-set Mean Rel L2 */}
                <div className="flex items-center gap-2.5">
                  <span className="w-11 shrink-0 text-[11px] text-ink-muted">
                    平均
                  </span>
                  <div className="relative h-2 flex-1 overflow-hidden rounded-sm bg-subtle">
                    <div
                      data-testid={`rel-l2-mean-bar-${model.id}`}
                      className="h-full w-full origin-left rounded-sm transition-[transform,opacity] duration-150"
                      style={{
                        transform: `scaleX(${meanRatio.toFixed(4)})`,
                        backgroundColor: model.color,
                        opacity: 0.38,
                      }}
                    />
                  </div>
                  <span
                    data-testid={`rel-l2-mean-val-${model.id}`}
                    className="w-36 shrink-0 text-right font-mono text-xs text-ink-secondary tabular-nums"
                  >
                    {(meanRelL2 * 100).toFixed(2)}%{' '}
                    <span className="text-ink-muted">
                      {gain && gain >= 1.05
                        ? `${gain.toFixed(1)}×`
                        : `(${formatRelL2Scientific(meanRelL2)})`}
                    </span>
                  </span>
                </div>
              </div>
            </div>
          );

          if (canSelect && onSelectModel) {
            return (
              <button
                key={model.id}
                type="button"
                onClick={() => onSelectModel(model.id)}
                data-testid={`rel-l2-row-${model.id}`}
                className={`block w-full rounded-md px-2 py-1.5 text-left transition-colors ${
                  isSelected
                    ? 'bg-subtle/90 ring-1 ring-inset ring-accent/40'
                    : 'hover:bg-subtle/60'
                }`}
              >
                {rowContent}
              </button>
            );
          }

          return (
            <div
              key={model.id}
              data-testid={`rel-l2-row-${model.id}`}
              className="rounded-md px-2 py-1"
            >
              {rowContent}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default RelL2ComparisonBar;
