import type { ReactNode } from 'react';

export const SVG_TEXT_HALO_PROPS = {
  stroke: 'var(--bg-canvas)',
  strokeWidth: 4.5,
  strokeLinejoin: 'round' as const,
  style: { paintOrder: 'stroke' as const },
};

/**
 * Renders lightweight `_{sub}` and `^{sup}` markup inside SVG `<text>` as real
 * typographic `<tspan baselineShift="sub|super" fontSize="75%">` nodes so zero
 * raw ASCII underscore/caret literals appear in technical schematics.
 */
export function renderSvgMathSpans(text: string): ReactNode {
  if (!text.includes('_{') && !text.includes('^{')) {
    return text;
  }

  const nodes: ReactNode[] = [];
  const tokenRe = /([_^])\{([^}]+)\}/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null = null;
  let keyIdx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }
    const kind = match[1] === '_' ? 'sub' : 'super';
    const inner = match[2];
    nodes.push(
      <tspan
        key={`m-${keyIdx++}`}
        baselineShift={kind}
        fontSize="75%"
      >
        {inner}
      </tspan>,
    );
    lastIdx = match.index + match[0].length;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }

  return nodes;
}

/**
 * Renders lightweight `_{sub}` and `^{sup}` markup in HTML contexts using
 * semantic `<sub>` and `<sup>` elements so zero raw underscore/caret literals render.
 */
export function renderHtmlMathSpans(text: string): ReactNode {
  if (!text.includes('_{') && !text.includes('^{')) {
    return text;
  }

  const nodes: ReactNode[] = [];
  const tokenRe = /([_^])\{([^}]+)\}/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null = null;
  let keyIdx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }
    const inner = match[2];
    if (match[1] === '_') {
      nodes.push(<sub key={`h-${keyIdx++}`}>{inner}</sub>);
    } else {
      nodes.push(<sup key={`h-${keyIdx++}`}>{inner}</sup>);
    }
    lastIdx = match.index + match[0].length;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }

  return nodes;
}
