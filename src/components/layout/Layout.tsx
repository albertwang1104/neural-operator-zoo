import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Header } from './Header';
import { CommandSearchModal } from './CommandSearchModal';
import { useCorpus } from '../../context/CorpusContext';

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true;
  }
  return target.isContentEditable;
}

export interface LayoutProps {
  children: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const [searchOpen, setSearchOpen] = useState(false);
  const { corpus } = useCorpus();

  const openSearch = useCallback(() => setSearchOpen(true), []);
  const closeSearch = useCallback(() => setSearchOpen(false), []);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setSearchOpen((prev) => !prev);
        return;
      }

      if (event.isComposing) {
        return;
      }

      if (
        event.key === '/' &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        !isEditableElement(event.target)
      ) {
        event.preventDefault();
        setSearchOpen(true);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  return (
    <div className="flex min-h-screen min-w-0 flex-col overflow-x-clip bg-canvas text-ink">
      <Header onOpenSearch={openSearch} />

      <main className="mx-auto w-full min-w-0 max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8">
        {children}
      </main>

      <footer className="mt-16 border-t border-hairline bg-surface/60">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-2 px-4 py-6 text-xs text-ink-secondary sm:flex-row sm:items-center sm:px-6 lg:px-8">
          <p className="font-editorial text-sm text-ink">
            Neural Operator Zoo{' '}
            <span className="font-sans text-xs text-ink-muted">
              — DeepONet 與算子學習互動知識庫
            </span>
          </p>
          <p className="font-mono text-[11px] text-ink-muted">
            {corpus.papers.length} papers · {corpus.tracks.length} tracks ·{' '}
            {corpus.edges.length} lineage edges
          </p>
        </div>
      </footer>

      <CommandSearchModal isOpen={searchOpen} onClose={closeSearch} />
    </div>
  );
}
