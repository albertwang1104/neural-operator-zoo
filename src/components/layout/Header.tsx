import { useEffect, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Menu, Moon, Search, Sun, X } from 'lucide-react';
import { useTheme } from '../../context/ThemeContext';

const GITHUB_REPO_URL = 'https://github.com/albertwang1104/neural-operator-zoo';

export interface HeaderProps {
  onOpenSearch: () => void;
}

interface NavItem {
  label: string;
  to: string;
  isActive: (pathname: string, search: string) => boolean;
}

const NAV_ITEMS: NavItem[] = [
  {
    label: '全景演化',
    to: '/',
    isActive: (pathname, search) => {
      const params = new URLSearchParams(search);
      return pathname === '/' && params.get('view') !== 'directory';
    },
  },
  {
    label: '架構拆解與實驗室',
    to: '/studio',
    isActive: (pathname) => pathname.startsWith('/studio'),
  },
  {
    label: '比較矩陣',
    to: '/matrix',
    isActive: (pathname) => pathname.startsWith('/matrix'),
  },
  {
    label: '文獻目錄',
    to: '/?view=directory',
    isActive: (pathname, search) => {
      const params = new URLSearchParams(search);
      return pathname === '/' && params.get('view') === 'directory';
    },
  },
];

function GitHubIcon({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      className={className}
      aria-hidden="true"
    >
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
      />
    </svg>
  );
}

export function Header({ onOpenSearch }: HeaderProps) {
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname, location.search]);

  return (
    <header
      className="sticky top-0 z-40 border-b border-hairline backdrop-blur-md"
      style={{ backgroundColor: 'var(--bg-header)' }}
    >
      <div className="mx-auto flex h-15 max-w-7xl items-center justify-between gap-2 px-4 sm:gap-4 sm:px-6 lg:px-8">
        {/* Academic Wordmark */}
        <Link
          to="/"
          onClick={() => setMobileMenuOpen(false)}
          className="group flex min-w-0 shrink-0 items-center gap-2 text-ink no-underline sm:gap-2.5"
        >
          <span
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-hairline bg-surface font-editorial text-sm font-semibold text-accent shadow-xs transition-colors group-hover:border-accent"
            aria-hidden="true"
          >
            𝒢
          </span>
          <span className="whitespace-nowrap font-editorial text-[1.15rem] leading-none font-semibold tracking-tight text-ink">
            Neural Operator Zoo
          </span>
        </Link>

        {/* Primary Desktop Navigation */}
        <nav
          aria-label="主導覽列"
          className="hidden h-full items-center gap-1 md:flex"
        >
          {NAV_ITEMS.map((item) => {
            const active = item.isActive(location.pathname, location.search);
            return (
              <Link
                key={item.label}
                to={item.to}
                aria-current={active ? 'page' : undefined}
                className={`relative inline-flex h-full items-center px-3 text-sm font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'text-ink'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                <span
                  className={`rounded-md px-2.5 py-1 transition-colors ${
                    active ? 'bg-subtle' : 'hover:bg-subtle/60'
                  }`}
                >
                  {item.label}
                </span>
                {active && (
                  <span
                    data-testid="nav-active-indicator"
                    className="absolute inset-x-3 bottom-0 h-[2px] rounded-full bg-accent"
                    aria-hidden="true"
                  />
                )}
              </Link>
            );
          })}
        </nav>

        {/* Action Controls */}
        <div className="flex items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={onOpenSearch}
            aria-label="搜尋文獻"
            className="inline-flex h-8.5 items-center gap-2 rounded-lg border border-hairline bg-surface px-2.5 text-[13px] text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">搜尋文獻</span>
            <kbd className="kbd-cap">⌘K</kbd>
          </button>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? '切換淺色模式' : '切換深色模式'}
            title={theme === 'dark' ? '切換淺色模式' : '切換深色模式'}
            className="inline-flex h-8.5 w-8.5 items-center justify-center rounded-lg border border-hairline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Moon className="h-4 w-4" aria-hidden="true" />
            )}
          </button>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="GitHub Repository"
            title="GitHub Repository"
            className="inline-flex h-8.5 w-8.5 items-center justify-center rounded-lg border border-hairline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <GitHubIcon className="h-4 w-4" />
          </a>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            aria-label={mobileMenuOpen ? '關閉導覽選單' : '開啟導覽選單'}
            aria-expanded={mobileMenuOpen}
            className="inline-flex h-8.5 w-8.5 items-center justify-center rounded-lg border border-hairline bg-surface text-ink-secondary transition-colors hover:border-border-strong hover:text-ink md:hidden"
          >
            {mobileMenuOpen ? (
              <X className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Menu className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Mobile Nav Drawer */}
      {mobileMenuOpen && (
        <nav
          aria-label="行動版導覽列"
          className="border-t border-hairline bg-surface px-4 py-3 md:hidden"
        >
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => {
              const active = item.isActive(location.pathname, location.search);
              return (
                <Link
                  key={item.label}
                  to={item.to}
                  onClick={() => setMobileMenuOpen(false)}
                  aria-current={active ? 'page' : undefined}
                  className={`rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                    active
                      ? 'bg-subtle text-ink'
                      : 'text-ink-secondary hover:bg-subtle/60 hover:text-ink'
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </div>
        </nav>
      )}
    </header>
  );
}
