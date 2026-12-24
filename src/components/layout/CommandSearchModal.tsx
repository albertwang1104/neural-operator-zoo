import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, BookOpen, Search, X } from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import type { Paper } from '../../types/corpus';

interface ScoredPaper {
  paper: Paper;
  score: number;
}

function scoreTermAgainstPaper(paper: Paper, term: string): number {
  let score = 0;

  const id = paper.id.toLowerCase();
  const shortName = paper.shortName.toLowerCase();
  const title = paper.title.toLowerCase();
  const summary = paper.summary.toLowerCase();
  const venue = paper.venue.toLowerCase();
  const track = paper.track.toLowerCase();
  const yearStr = String(paper.year);

  if (shortName === term || id === term) {
    score += 120;
  } else if (shortName.startsWith(term) || id.startsWith(term)) {
    score += 75;
  } else if (shortName.includes(term) || id.includes(term)) {
    score += 50;
  }

  if (title.includes(term)) {
    score += 38;
  }

  if (paper.authors.some((author) => author.toLowerCase().includes(term))) {
    score += 30;
  }

  if (
    paper.matrixAttributes.primaryPdes.some((pde) =>
      pde.toLowerCase().includes(term),
    )
  ) {
    score += 28;
  }

  if (paper.tags.some((tag) => tag.toLowerCase().includes(term))) {
    score += 26;
  }

  if (summary.includes(term)) {
    score += 22;
  }

  if (
    paper.benchmarks.some((benchmark) =>
      benchmark.pde.toLowerCase().includes(term),
    )
  ) {
    score += 16;
  }

  if (venue.includes(term) || yearStr === term || track.includes(term)) {
    score += 14;
  }

  return score;
}

/**
 * Pure ranked search helper matching papers across shortName, id, English title,
 * authors, Chinese summary, tags, PDE benchmarks/tags, venue, year, and track.
 */
export function searchPapers(papers: Paper[], query: string): Paper[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) {
    return [...papers];
  }

  const terms = normalized.split(/\s+/).filter(Boolean);
  const scored: ScoredPaper[] = [];

  for (const paper of papers) {
    let totalScore = 0;
    let allTermsMatched = true;

    for (const term of terms) {
      const termScore = scoreTermAgainstPaper(paper, term);
      if (termScore === 0) {
        allTermsMatched = false;
        break;
      }
      totalScore += termScore;
    }

    if (!allTermsMatched) {
      continue;
    }

    // Bonus for exact full-phrase match on shortName, title, or summary
    const shortLower = paper.shortName.toLowerCase();
    if (shortLower === normalized) {
      totalScore += 150;
    } else if (shortLower.startsWith(normalized)) {
      totalScore += 60;
    } else if (paper.title.toLowerCase().includes(normalized)) {
      totalScore += 35;
    } else if (paper.summary.toLowerCase().includes(normalized)) {
      totalScore += 20;
    }

    scored.push({ paper, score: totalScore });
  }

  scored.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score;
    }
    if (b.paper.year !== a.paper.year) {
      return b.paper.year - a.paper.year;
    }
    return a.paper.shortName.localeCompare(b.paper.shortName);
  });

  return scored.map((item) => item.paper);
}

export interface CommandSearchModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export function CommandSearchModal({
  isOpen,
  onClose,
}: CommandSearchModalProps) {
  const { corpus, trackById } = useCorpus();
  const { theme } = useTheme();
  const navigate = useNavigate();

  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const { results, totalMatches } = useMemo(() => {
    const matched = searchPapers(corpus.papers, query);
    const limit = query.trim() ? 20 : 12;
    return {
      results: matched.slice(0, limit),
      totalMatches: matched.length,
    };
  }, [corpus.papers, query]);

  useEffect(() => {
    if (isOpen) {
      setQuery('');
      setActiveIndex(0);
      // Focus on next frame so dialog mounts cleanly
      const frame = window.requestAnimationFrame(() => {
        inputRef.current?.focus();
      });
      return () => window.cancelAnimationFrame(frame);
    }
  }, [isOpen]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (!isOpen) {
      return;
    }
    const activeNode = itemRefs.current[activeIndex];
    if (activeNode && typeof activeNode.scrollIntoView === 'function') {
      activeNode.scrollIntoView({ block: 'nearest' });
    }
  }, [activeIndex, isOpen]);

  useEffect(() => {
    if (!isOpen) {
      return;
    }
    const handleGlobalEsc = (event: globalThis.KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleGlobalEsc);
    return () => window.removeEventListener('keydown', handleGlobalEsc);
  }, [isOpen, onClose]);

  if (!isOpen) {
    return null;
  }

  const selectPaper = (paper: Paper) => {
    onClose();
    navigate(`/paper/${paper.id}`);
  };

  const handleInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing || event.keyCode === 229) {
      return;
    }
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (results.length > 0) {
        setActiveIndex((prev) => (prev + 1) % results.length);
      }
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      if (results.length > 0) {
        setActiveIndex((prev) => (prev - 1 + results.length) % results.length);
      }
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const target = results[activeIndex];
      if (target) {
        selectPaper(target);
      }
    } else if (event.key === 'Escape') {
      event.preventDefault();
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/45 px-4 pt-[10vh] backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="快速搜尋文獻"
        className="w-full max-w-2xl overflow-hidden rounded-xl border border-hairline bg-surface text-ink"
        style={{ boxShadow: 'var(--shadow-modal)' }}
        onClick={(event) => event.stopPropagation()}
      >
        {/* Search Input Header */}
        <div className="flex items-center gap-3 border-b border-hairline px-4 py-3.5">
          <Search
            className="h-4 w-4 shrink-0 text-ink-secondary"
            aria-hidden="true"
          />
          <input
            ref={inputRef}
            type="search"
            role="searchbox"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={handleInputKeyDown}
            placeholder="搜尋論文簡稱、英文標題、作者、中文摘要或 PDE（例如：POD、Darcy、Karniadakis）..."
            aria-label="搜尋文獻關鍵字"
            className="w-full bg-transparent text-sm text-ink placeholder:text-ink-muted focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => {
                setQuery('');
                inputRef.current?.focus();
              }}
              aria-label="清除搜尋文字"
              className="rounded p-1 text-ink-muted transition-colors hover:bg-subtle hover:text-ink"
            >
              <X className="h-4 w-4" />
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉搜尋視窗"
            className="kbd-cap cursor-pointer hover:text-ink"
          >
            Esc
          </button>
        </div>

        {/* Result List */}
        <div className="max-h-[58vh] overflow-y-auto p-2">
          {results.length === 0 ? (
            <div className="px-4 py-10 text-center">
              <p className="font-editorial text-base text-ink">
                找不到符合「{query}」的文獻
              </p>
              <p className="mt-1 text-xs text-ink-secondary">
                可嘗試搜尋方法名稱（如 DeepONet、FNO、NOMAD）、PDE（Darcy、Burgers）或作者姓氏。
              </p>
            </div>
          ) : (
            <ul role="listbox" aria-label="搜尋結果" className="space-y-1">
              {results.map((paper, index) => {
                const isActive = index === activeIndex;
                const track = trackById.get(paper.track);
                const trackColor =
                  theme === 'dark'
                    ? (track?.darkColor ?? track?.color ?? 'var(--accent-primary)')
                    : (track?.color ?? 'var(--accent-primary)');

                return (
                  <li key={paper.id} role="option" aria-selected={isActive}>
                    <button
                      ref={(el) => {
                        itemRefs.current[index] = el;
                      }}
                      type="button"
                      onMouseEnter={() => setActiveIndex(index)}
                      onClick={() => selectPaper(paper)}
                      className={`group flex w-full items-start justify-between gap-3 rounded-lg px-3 py-2.5 text-left transition-colors ${
                        isActive
                          ? 'bg-subtle text-ink'
                          : 'text-ink hover:bg-subtle/70'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="inline-block h-2 w-2 shrink-0 rounded-full"
                            style={{ backgroundColor: trackColor }}
                            aria-hidden="true"
                          />
                          <span className="font-editorial text-sm font-semibold text-ink">
                            {paper.shortName}
                          </span>
                          <span className="font-mono text-xs text-ink-muted">
                            {paper.year}
                          </span>
                          {track && (
                            <span
                              className="rounded-full border px-2 py-0.5 text-[11px] font-medium"
                              style={{
                                borderColor: `color-mix(in srgb, ${trackColor} 30%, transparent)`,
                                color: trackColor,
                              }}
                            >
                              {track.titleZh}
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 truncate text-xs font-medium text-ink-secondary">
                          {paper.title}
                        </p>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-ink-muted">
                          <span className="truncate">
                            {paper.authors.slice(0, 3).join(', ')}
                            {paper.authors.length > 3 ? ' et al.' : ''}
                          </span>
                          {paper.matrixAttributes.primaryPdes
                            .slice(0, 2)
                            .map((pde) => (
                              <span
                                key={pde}
                                className="rounded bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary border border-hairline"
                              >
                                {pde}
                              </span>
                            ))}
                        </div>
                      </div>
                      <ArrowRight
                        className={`mt-1 h-4 w-4 shrink-0 transition-opacity ${
                          isActive
                            ? 'text-accent opacity-100'
                            : 'text-ink-muted opacity-0 group-hover:opacity-70'
                        }`}
                        aria-hidden="true"
                      />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Footer Hints */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline bg-subtle/60 px-4 py-2 text-[11px] text-ink-secondary">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <kbd className="kbd-cap">↑</kbd>
              <kbd className="kbd-cap">↓</kbd>
              選擇
            </span>
            <span className="inline-flex items-center gap-1">
              <kbd className="kbd-cap">Enter</kbd>
              開啟詳情
            </span>
            <span className="inline-flex items-center gap-1">
              <kbd className="kbd-cap">Esc</kbd>
              關閉
            </span>
          </div>
          <span className="inline-flex items-center gap-1 font-mono text-ink-muted">
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            {query.trim()
              ? totalMatches > results.length
                ? `顯示 ${results.length} / ${totalMatches} 筆`
                : `${totalMatches} 筆匹配`
              : `共 ${corpus.papers.length} 篇文獻`}
          </span>
        </div>
      </div>
    </div>
  );
}
