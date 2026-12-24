import { useParams } from 'react-router-dom';
import { useCorpus } from '../context/CorpusContext';
import { KaTeXBlock, MathText } from '../components/math/KaTeXMath';

export function PaperDetailPage() {
  const { id } = useParams<{ id: string }>();
  const { paperById } = useCorpus();
  const paper = id ? paperById.get(id) : undefined;

  if (!paper) {
    return (
      <section className="editorial-card rounded-xl p-8">
        <h1 className="font-editorial text-2xl font-semibold text-ink">
          找不到文獻：{id ?? '(unknown)'}
        </h1>
      </section>
    );
  }

  return (
    <article className="editorial-card space-y-4 rounded-xl p-6 sm:p-8">
      <p className="font-mono text-xs text-ink-muted">{paper.id}</p>
      <h1 className="font-editorial text-3xl font-semibold text-ink">
        {paper.shortName} ({paper.year})
      </h1>
      <p className="text-base text-ink-secondary">{paper.title}</p>
      <p className="editorial-prose text-sm text-ink">
        <MathText text={paper.summary} />
      </p>
      <div className="rounded-lg border border-hairline bg-subtle/60 px-4 py-2">
        <KaTeXBlock math={paper.mathFormulation.equation} />
      </div>
    </article>
  );
}

export default PaperDetailPage;
