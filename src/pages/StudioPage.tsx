import { useSearchParams } from 'react-router-dom';
import { ArchitectureDiffStudio } from '../components/studio/ArchitectureDiffStudio';

export function StudioPage() {
  const [searchParams] = useSearchParams();
  const paperId = searchParams.get('paper') ?? undefined;
  const compareId = searchParams.get('compare') ?? undefined;

  return (
    <div className="space-y-6">
      <header className="editorial-card rounded-xl p-5 sm:p-6">
        <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
          Studio A · Architecture Diff &amp; Side-by-Side Comparison
        </p>
        <h1 className="font-editorial mt-1.5 text-2xl font-semibold text-ink sm:text-3xl">
          神經算子架構拆解實驗室
        </h1>
        <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-ink-secondary">
          以 Vanilla DeepONet 六大語意模組為基準高亮每篇變體之精準改動，並提供 FNO、GNO、CNO、Transformer 與 Foundation Operators 專屬互動式藍圖與雙篇並排對比。
        </p>
      </header>

      <ArchitectureDiffStudio
        initialPaperId={paperId}
        initialCompareId={compareId}
      />
    </div>
  );
}

export default StudioPage;
