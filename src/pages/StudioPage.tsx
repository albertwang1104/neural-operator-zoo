import { useSearchParams } from 'react-router-dom';

export function StudioPage() {
  const [searchParams] = useSearchParams();
  const paperId = searchParams.get('paper');

  return (
    <section className="editorial-card rounded-xl p-6 sm:p-8">
      <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
        Architecture Diff &amp; PDE Lab
      </p>
      <h1 className="font-editorial mt-2 text-3xl font-semibold text-ink">
        架構拆解與實驗室
      </h1>
      <p className="mt-2 text-sm text-ink-secondary">
        {paperId
          ? `選取架構：${paperId}`
          : '互動式 DeepONet 6-Block Diff 引擎與 Branch–Trunk 內積合成實驗室。'}
      </p>
    </section>
  );
}

export default StudioPage;
