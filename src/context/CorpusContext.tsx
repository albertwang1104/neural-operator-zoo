import {
  createContext,
  useContext,
  useMemo,
  type ReactNode,
} from 'react';
import rawCorpus from '../generated/corpus.json';
import type { Corpus, LineageEdge, Paper, Track } from '../types/corpus';

export interface CorpusContextValue {
  corpus: Corpus;
  paperById: Map<string, Paper>;
  trackById: Map<string, Track>;
  incomingEdges: Map<string, LineageEdge[]>;
  outgoingEdges: Map<string, LineageEdge[]>;
}

const CorpusContext = createContext<CorpusContextValue | null>(null);

const defaultCorpus = rawCorpus as unknown as Corpus;

export function buildCorpusIndex(corpus: Corpus): CorpusContextValue {
  const paperById = new Map<string, Paper>();
  const trackById = new Map<string, Track>();
  const incomingEdges = new Map<string, LineageEdge[]>();
  const outgoingEdges = new Map<string, LineageEdge[]>();

  for (const track of corpus.tracks) {
    trackById.set(track.id, track);
  }

  for (const paper of corpus.papers) {
    paperById.set(paper.id, paper);
    incomingEdges.set(paper.id, corpus.adjacency.incoming[paper.id] ?? []);
    outgoingEdges.set(paper.id, corpus.adjacency.outgoing[paper.id] ?? []);
  }

  // Also include any adjacency keys not yet populated
  for (const [id, edges] of Object.entries(corpus.adjacency.incoming)) {
    if (!incomingEdges.has(id)) {
      incomingEdges.set(id, edges);
    }
  }
  for (const [id, edges] of Object.entries(corpus.adjacency.outgoing)) {
    if (!outgoingEdges.has(id)) {
      outgoingEdges.set(id, edges);
    }
  }

  return {
    corpus,
    paperById,
    trackById,
    incomingEdges,
    outgoingEdges,
  };
}

export function CorpusProvider({
  children,
  initialCorpus = defaultCorpus,
}: {
  children: ReactNode;
  initialCorpus?: Corpus;
}) {
  const value = useMemo(() => buildCorpusIndex(initialCorpus), [initialCorpus]);

  return (
    <CorpusContext.Provider value={value}>{children}</CorpusContext.Provider>
  );
}

export function useCorpus(): CorpusContextValue {
  const ctx = useContext(CorpusContext);
  if (!ctx) {
    throw new Error('useCorpus must be used within a CorpusProvider');
  }
  return ctx;
}
