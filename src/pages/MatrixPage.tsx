import { useCorpus } from '../context/CorpusContext';

export function MatrixPage() {
  const { corpus } = useCorpus();

  return (
    <section className="editorial-card rounded-xl p-6 sm:p-8">
      <p className="font-mono text-xs tracking-wider text-ink-muted uppercase">
        Comparative Matrix
      </p>
      <h1 className="font-editorial mt-2 text-3xl font-semibold text-ink">
        橫向比較矩陣
      </h1>
      <p className="mt-2 text-sm text-ink-secondary">
        涵蓋 {corpus.papers.length} 篇算子學習文獻之結構化屬性對照表。
      </p>
    </section>
  );
}

export default MatrixPage;
