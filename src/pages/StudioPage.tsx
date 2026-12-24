import { useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';
import { FlaskConical, Layers } from 'lucide-react';
import { ArchitectureDiffStudio } from '../components/studio/ArchitectureDiffStudio';
import {
  BranchTrunkLab,
  type BranchTrunkProblemId,
} from '../components/studio/BranchTrunkLab';
import { PdeBenchmarkExplorer } from '../components/pde/PdeBenchmarkExplorer';

type StudioTab = 'diff' | 'lab';

function resolveLabProblemId(
  pdeParam: string | undefined,
): BranchTrunkProblemId | undefined {
  if (pdeParam === 'advection_1d' || pdeParam === 'antiderivative_1d') {
    return pdeParam;
  }
  return undefined;
}

export function StudioPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const tabParam = searchParams.get('tab');
  const paperId = searchParams.get('paper') ?? undefined;
  const compareId = searchParams.get('compare') ?? undefined;
  const pdeParam = searchParams.get('pde') ?? undefined;

  const activeTab: StudioTab =
    tabParam === 'lab' || (!tabParam && Boolean(pdeParam)) ? 'lab' : 'diff';

  const handleSelectTab = useCallback(
    (nextTab: StudioTab) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set('tab', nextTab);
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const handlePdeChange = useCallback(
    (nextPdeId: string) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set('tab', 'lab');
          next.set('pde', nextPdeId);
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  return (
    <div className="space-y-6">
      {/* Unified Studio Header & Prominent Studio A / Studio B Switcher */}
      <header className="editorial-card rounded-xl p-5 sm:p-6">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
              {activeTab === 'diff'
                ? 'Studio A · Architecture Diff & Side-by-Side Comparison'
                : 'Studio B · Branch–Trunk Synthesis Lab & 4-PDE Benchmarks'}
            </p>
            <h1 className="font-editorial mt-1.5 text-2xl font-semibold text-ink sm:text-3xl">
              {activeTab === 'diff'
                ? '神經算子架構拆解實驗室'
                : 'Branch–Trunk 基底合成與 PDE 實證實驗室'}
            </h1>
            <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-ink-secondary">
              {activeTab === 'diff'
                ? '以 Vanilla DeepONet 六大語意模組為基準高亮每篇變體之精準改動，並提供 FNO、GNO、CNO、Transformer 與 Foundation Operators 專屬互動式藍圖與雙篇並排對比。'
                : '透過即時 60fps 秩數滑桿拆解 Branch–Trunk 基底合成與 Kolmogorov n-width 瓶頸，並檢視 4 大真實 PyTorch / SciPy 偏微分方程數值基準或載入本地 JSON 預覽。'}
            </p>
          </div>

          {/* Prominent Studio A / Studio B Switcher */}
          <div
            role="tablist"
            aria-label="實驗室模式切換"
            className="grid shrink-0 grid-cols-1 gap-2 sm:grid-cols-2"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'diff'}
              onClick={() => handleSelectTab('diff')}
              className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 text-left transition-colors ${
                activeTab === 'diff'
                  ? 'border-accent bg-accent text-white dark:text-slate-950'
                  : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/70'
              }`}
            >
              <Layers
                className="mt-0.5 h-4 w-4 shrink-0"
                aria-hidden="true"
              />
              <div>
                <span className="block text-xs font-semibold">
                  架構差異拆解 Studio A
                </span>
                <span
                  className={`mt-0.5 block text-[11px] ${
                    activeTab === 'diff'
                      ? 'text-white/85 dark:text-slate-900/80'
                      : 'text-ink-muted'
                  }`}
                >
                  6-Block Diff · 多範式並排
                </span>
              </div>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'lab'}
              onClick={() => handleSelectTab('lab')}
              className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 text-left transition-colors ${
                activeTab === 'lab'
                  ? 'border-accent bg-accent text-white dark:text-slate-950'
                  : 'border-hairline bg-surface text-ink hover:border-border-strong hover:bg-subtle/70'
              }`}
            >
              <FlaskConical
                className="mt-0.5 h-4 w-4 shrink-0"
                aria-hidden="true"
              />
              <div>
                <span className="block text-xs font-semibold">
                  Branch–Trunk 與 PDE 實證實驗室 Studio B
                </span>
                <span
                  className={`mt-0.5 block text-[11px] ${
                    activeTab === 'lab'
                      ? 'text-white/85 dark:text-slate-900/80'
                      : 'text-ink-muted'
                  }`}
                >
                  基底合成滑桿 · 4 大 PDE · JSON 預覽
                </span>
              </div>
            </button>
          </div>
        </div>
      </header>

      {/* Active Studio Panel */}
      {activeTab === 'diff' ? (
        <ArchitectureDiffStudio
          initialPaperId={paperId}
          initialCompareId={compareId}
        />
      ) : (
        <div className="space-y-10">
          <BranchTrunkLab
            initialProblemId={resolveLabProblemId(pdeParam)}
            onProblemChange={handlePdeChange}
          />
          <PdeBenchmarkExplorer
            initialProblemId={pdeParam}
            onActiveProblemChange={handlePdeChange}
          />
        </div>
      )}
    </div>
  );
}

export default StudioPage;
