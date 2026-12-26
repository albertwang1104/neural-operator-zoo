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
    <div className="space-y-5">
      {/* Compact Flat Studio Header & Connected Segmented Tab Bar */}
      <div className="border-b border-hairline pb-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0">
            <h1 className="font-editorial text-2xl font-semibold tracking-tight text-ink">
              {activeTab === 'diff'
                ? '神經算子架構拆解實驗室'
                : 'Branch–Trunk 基底合成與 PDE 實證實驗室'}
            </h1>
            <p className="mt-1 max-w-3xl text-sm leading-relaxed text-ink-secondary">
              {activeTab === 'diff'
                ? '以 Vanilla DeepONet 六大語意模組為基準高亮變體改動，並提供 FNO、GNO、CNO、Transformer、基礎模型與介面求解器前驅互動藍圖與雙篇並排對比。'
                : '即時 60fps 秩數滑桿拆解 Branch–Trunk 基底合成與 Kolmogorov n-width 瓶頸，並檢視 5 大 PyTorch / SciPy 數值基準與本地 JSON 預覽。'}
            </p>
          </div>

          {/* Connected Segmented Tab Bar for Studio A / Studio B */}
          <div
            role="tablist"
            aria-label="實驗室模式切換"
            className="inline-flex shrink-0 flex-wrap items-center rounded-lg border border-hairline bg-subtle p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'diff'}
              onClick={() => handleSelectTab('diff')}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors sm:text-sm ${
                activeTab === 'diff'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              <Layers className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>架構差異拆解 Studio A</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'lab'}
              onClick={() => handleSelectTab('lab')}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors sm:text-sm ${
                activeTab === 'lab'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              <FlaskConical className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>基底合成與 PDE 實證 Studio B</span>
            </button>
          </div>
        </div>
      </div>

      {/* Active Studio Panel */}
      {activeTab === 'diff' ? (
        <ArchitectureDiffStudio
          initialPaperId={paperId}
          initialCompareId={compareId}
        />
      ) : (
        <div className="space-y-8">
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
