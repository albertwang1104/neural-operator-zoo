import { useSearchParams } from 'react-router-dom';
import { useCorpus } from '../context/CorpusContext';
import { KaTeXBlock } from '../components/math/KaTeXMath';

export function OverviewPage() {
  const { corpus } = useCorpus();
  const [searchParams] = useSearchParams();
  const view = searchParams.get('view') ?? 'dag';

  return (
    <section className="space-y-6">
      <div className="editorial-card rounded-xl p-6 sm:p-8">
        <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
          Overview · {view}
        </p>
        <h1 className="font-editorial mt-2 text-3xl font-semibold text-ink sm:text-4xl">
          全景演化與文獻圖譜
        </h1>
        <p className="editorial-prose mt-3 text-sm text-ink-secondary sm:text-base">
          已載入 {corpus.papers.length} 篇核實文獻、{corpus.tracks.length}{' '}
          條演化主線與 {corpus.edges.length} 條系譜關聯。
        </p>
        <div className="mt-4 rounded-lg border border-hairline bg-subtle/60 px-4 py-2">
          <KaTeXBlock math="\mathcal{G}(u)(y) = \sum_{k=1}^{p} b_k(u)\,\tau_k(y) + b_0" />
        </div>
      </div>
    </section>
  );
}

export default OverviewPage;
