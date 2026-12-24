import type { Paper, Track } from '../../types/corpus';

export const MATRIX_EXPORT_HEADERS = [
  '方法與年份',
  '主線',
  '輸入表示',
  '解析度無關性',
  '複雜幾何',
  '物理約束',
  '多輸入',
  'UQ',
  '資料需求',
  '複雜度 / 主要 PDEs',
] as const;

function buildPaperRow(paper: Paper, tracks: Map<string, Track>): string[] {
  const trackLabel = tracks.get(paper.track)?.titleZh ?? paper.track;
  const attrs = paper.matrixAttributes;
  const pdeSuffix =
    attrs.primaryPdes.length > 0 ? ` — ${attrs.primaryPdes.join('; ')}` : '';

  return [
    `${paper.shortName} (${paper.year})`,
    trackLabel,
    attrs.inputRepresentation,
    attrs.discretizationInvariant,
    attrs.complexGeometry,
    attrs.physicsInformed ? 'Yes' : 'No',
    attrs.multiInput ? 'Yes' : 'No',
    attrs.uqSupport ? 'Yes' : 'No',
    attrs.dataRequirement,
    `${attrs.complexity}${pdeSuffix}`,
  ];
}

/**
 * Escapes a single cell value according to RFC 4180 CSV rules.
 */
export function escapeCsvCell(value: string): string {
  if (/[",\r\n]/.test(value)) {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return value;
}

/**
 * Escapes a single cell value for GitHub Flavored Markdown (GFM) tables.
 */
export function escapeMarkdownCell(value: string): string {
  return value
    .replace(/\r\n|\r|\n/g, ' ')
    .replace(/\|/g, '\\|')
    .trim();
}

/**
 * Exports a list of papers into an RFC 4180 compliant CSV string across all 10
 * comparison matrix attributes.
 */
export function exportPapersToCsv(
  papers: Paper[],
  tracks: Map<string, Track>,
): string {
  const headerLine = MATRIX_EXPORT_HEADERS.map(escapeCsvCell).join(',');
  const dataLines = papers.map((paper) =>
    buildPaperRow(paper, tracks).map(escapeCsvCell).join(','),
  );
  return [headerLine, ...dataLines].join('\r\n');
}

/**
 * Exports a list of papers into a GitHub Flavored Markdown (GFM) table string
 * across all 10 comparison matrix attributes.
 */
export function exportPapersToMarkdown(
  papers: Paper[],
  tracks: Map<string, Track>,
): string {
  const headerLine = `| ${MATRIX_EXPORT_HEADERS.map(escapeMarkdownCell).join(' | ')} |`;
  const separatorLine = `| ${MATRIX_EXPORT_HEADERS.map(() => '---').join(' | ')} |`;
  const dataLines = papers.map(
    (paper) =>
      `| ${buildPaperRow(paper, tracks).map(escapeMarkdownCell).join(' | ')} |`,
  );
  return [headerLine, separatorLine, ...dataLines].join('\n');
}

/**
 * Triggers a browser file download for generated text content (CSV / Markdown).
 */
export function downloadTextFile(
  filename: string,
  content: string,
  mimeType: string,
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
