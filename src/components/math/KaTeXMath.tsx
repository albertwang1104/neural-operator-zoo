import { Fragment, memo, useMemo } from 'react';
import katex from 'katex';

export interface KaTeXBlockProps {
  math: string;
  className?: string;
}

export interface KaTeXInlineProps {
  math: string;
  className?: string;
}

export interface MathTextProps {
  text: string;
  className?: string;
}

interface KaTeXRenderResult {
  html: string | null;
  error: string | null;
}

export interface MathTextToken {
  type: 'text' | 'math';
  value: string;
}

function renderKaTeX(math: string, displayMode: boolean): KaTeXRenderResult {
  try {
    const html = katex.renderToString(math, {
      displayMode,
      throwOnError: true,
      strict: 'ignore',
    });
    return { html, error: null };
  } catch (err) {
    return {
      html: null,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function isEscaped(text: string, index: number): boolean {
  let backslashes = 0;
  let cursor = index - 1;
  while (cursor >= 0 && text[cursor] === '\\') {
    backslashes += 1;
    cursor -= 1;
  }
  return backslashes % 2 === 1;
}

function unescapeDollar(segment: string): string {
  return segment.replace(/\\\$/g, '$');
}

/**
 * Splits prose containing `$...$` inline LaTeX tokens into alternating plain text
 * and inline math tokens. Preserves escaped `\$` as literal `$` and safely treats
 * empty `$$` or unbalanced trailing `$` as plain text.
 */
export function parseMathText(text: string): MathTextToken[] {
  const tokens: MathTextToken[] = [];
  let textBuffer = '';
  let i = 0;

  const flushText = () => {
    if (textBuffer.length > 0) {
      tokens.push({ type: 'text', value: textBuffer });
      textBuffer = '';
    }
  };

  while (i < text.length) {
    if (text[i] === '\\' && text[i + 1] === '$') {
      textBuffer += '$';
      i += 2;
      continue;
    }

    if (text[i] === '$') {
      let closingIndex = -1;
      for (let j = i + 1; j < text.length; j += 1) {
        if (text[j] === '$' && !isEscaped(text, j)) {
          closingIndex = j;
          break;
        }
      }

      if (closingIndex === -1) {
        // Unbalanced $: keep the rest of the text safely as plain text
        textBuffer += unescapeDollar(text.slice(i));
        break;
      }

      const expr = text.slice(i + 1, closingIndex);
      if (expr.trim().length > 0) {
        flushText();
        tokens.push({ type: 'math', value: expr });
      } else {
        textBuffer += text.slice(i, closingIndex + 1);
      }
      i = closingIndex + 1;
      continue;
    }

    textBuffer += text[i];
    i += 1;
  }

  flushText();
  return tokens;
}

export const KaTeXBlock = memo(function KaTeXBlock({
  math,
  className = '',
}: KaTeXBlockProps) {
  const rendered = useMemo(() => renderKaTeX(math, true), [math]);

  if (rendered.html === null) {
    return (
      <div
        className={`katex-block-wrapper katex-fallback min-w-0 max-w-full overflow-x-auto px-3 py-2 ${className}`.trim()}
        data-katex-error="true"
        title={rendered.error ?? 'LaTeX render error'}
      >
        <code className="whitespace-pre font-mono text-sm">{math}</code>
      </div>
    );
  }

  return (
    <div
      className={`katex-block-wrapper min-w-0 max-w-full overflow-x-auto ${className}`.trim()}
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
});

export const KaTeXInline = memo(function KaTeXInline({
  math,
  className = '',
}: KaTeXInlineProps) {
  const rendered = useMemo(() => renderKaTeX(math, false), [math]);

  if (rendered.html === null) {
    return (
      <code
        className={`katex-fallback px-1 py-0.5 text-[0.9em] ${className}`.trim()}
        data-katex-error="true"
        title={rendered.error ?? 'LaTeX render error'}
      >
        {math}
      </code>
    );
  }

  return (
    <span
      className={`katex-inline ${className}`.trim()}
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
});

export const MathText = memo(function MathText({
  text,
  className,
}: MathTextProps) {
  const tokens = useMemo(() => parseMathText(text), [text]);

  return (
    <span className={className}>
      {tokens.map((token, idx) =>
        token.type === 'math' ? (
          <KaTeXInline key={`m-${idx}`} math={token.value} />
        ) : (
          <Fragment key={`t-${idx}`}>{token.value}</Fragment>
        ),
      )}
    </span>
  );
});
