// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { compileCorpus } from '../scripts/build-corpus';
import type { Paper } from '../src/types/corpus';

const DATA_DIR = path.resolve(process.cwd(), 'data');

const EXPECTED_TRACKS = [
  { id: 'foundation-theory', color: '#2B5B84', darkColor: '#7CB4E8' },
  { id: 'physics-weak', color: '#2E6F5E', darkColor: '#6AD0B4' },
  { id: 'basis-nwidth', color: '#9C4A2D', darkColor: '#F09673' },
  { id: 'multi-uq', color: '#6D4C91', darkColor: '#B99CE0' },
  { id: 'geometry-hybrid', color: '#9E6B1E', darkColor: '#EAB866' },
  { id: 'operator-baselines', color: '#4A5568', darkColor: '#A0AEC0' },
  { id: 'interface-problems', color: '#A22C58', darkColor: '#F08AB0' },
] as const;

const VALID_PDE_DEMO_IDS = new Set([
  'antiderivative_1d',
  'advection_1d',
  'burgers_1d',
  'darcy_2d',
  'elliptic_interface_2d',
]);

function collectProseFields(paper: Paper): Array<[string, string]> {
  const fields: Array<[string, string]> = [
    ['summary', paper.summary],
    ['problemBackground', paper.problemBackground],
    ['mathFormulation.explanation', paper.mathFormulation.explanation],
    ['theoryGuarantees', paper.theoryGuarantees],
  ];

  for (const [blockKey, annotation] of Object.entries(
    paper.architectureDiff.blockAnnotations,
  )) {
    fields.push([`blockAnnotations.${blockKey}.title`, annotation.title]);
    fields.push([`blockAnnotations.${blockKey}.delta`, annotation.delta]);
  }

  const contrast = paper.architectureDiff.deeponetContrast;
  if (contrast) {
    fields.push(['deeponetContrast.paradigm', contrast.paradigm]);
    fields.push(['deeponetContrast.inputHandling', contrast.inputHandling]);
    fields.push(['deeponetContrast.discretization', contrast.discretization]);
    contrast.strengthsVsDeepONet.forEach((entry, idx) => {
      fields.push([`deeponetContrast.strengthsVsDeepONet[${idx}]`, entry]);
    });
    contrast.tradeoffsVsDeepONet.forEach((entry, idx) => {
      fields.push([`deeponetContrast.tradeoffsVsDeepONet[${idx}]`, entry]);
    });
  }

  paper.limitations.forEach((entry, idx) => {
    fields.push([`limitations[${idx}]`, entry]);
  });
  paper.extensions.forEach((entry, idx) => {
    fields.push([`extensions[${idx}]`, entry]);
  });

  return fields;
}

describe('Verified Neural Operator Zoo Corpus', () => {
  const corpus = compileCorpus(DATA_DIR);

  it('compiles cleanly with >= 57 papers (exact 57) spanning all 7 thematic tracks', () => {
    expect(corpus.tracks).toHaveLength(7);
    expect(corpus.papers.length).toBeGreaterThanOrEqual(57);
    expect(corpus.papers).toHaveLength(57);

    const trackById = new Map(corpus.tracks.map((t) => [t.id, t]));
    for (const expected of EXPECTED_TRACKS) {
      const track = trackById.get(expected.id);
      expect(track, `Missing track ${expected.id}`).toBeDefined();
      expect(track?.color).toBe(expected.color);
      expect(track?.darkColor).toBe(expected.darkColor);
      expect(
        track?.description,
        `Raw $ delimiter in tracks.yaml description for ${expected.id}`,
      ).not.toContain('$');

      const count = corpus.papers.filter((p) => p.track === expected.id).length;
      expect(
        count,
        `Track ${expected.id} should have at least 5 papers`,
      ).toBeGreaterThanOrEqual(5);
    }
  });

  it('has zero orphan papers outside edges.yaml, zero duplicate edges, chronological direction, and a valid rooted DAG', () => {
    expect(corpus.edges.length).toBeGreaterThanOrEqual(corpus.papers.length - 2);

    const paperById = new Map(corpus.papers.map((p) => [p.id, p]));
    const seenPairs = new Set<string>();
    for (const edge of corpus.edges) {
      const pairKey = `${edge.source}->${edge.target}`;
      expect(seenPairs.has(pairKey), `Duplicate edge: ${pairKey}`).toBe(false);
      seenPairs.add(pairKey);

      const src = paperById.get(edge.source)!;
      const dst = paperById.get(edge.target)!;
      expect(
        src.year,
        `Non-chronological edge ${pairKey} (${src.year} > ${dst.year})`,
      ).toBeLessThanOrEqual(dst.year);
    }

    for (const paper of corpus.papers) {
      const inCount = corpus.adjacency.incoming[paper.id]?.length ?? 0;
      const outCount = corpus.adjacency.outgoing[paper.id]?.length ?? 0;
      expect(
        inCount + outCount,
        `Orphan paper detected with no lineage edges: ${paper.id}`,
      ).toBeGreaterThanOrEqual(1);
    }

    const roots = corpus.papers
      .filter((p) => (corpus.adjacency.incoming[p.id]?.length ?? 0) === 0)
      .map((p) => p.id)
      .sort();
    expect(roots).toEqual(['chen1995universal', 'li2020gno']);
  });

  it('contains verified primary links (arxiv or doi), non-empty BibTeX, benchmark source provenance, and zero TODO placeholders', () => {
    for (const paper of corpus.papers) {
      const hasPrimaryLink = Boolean(paper.links.arxiv || paper.links.doi);
      expect(
        hasPrimaryLink,
        `Paper ${paper.id} must have a verified primary link (arxiv or doi)`,
      ).toBe(true);

      expect(
        paper.bibtex.trim().length,
        `Paper ${paper.id} has empty BibTeX`,
      ).toBeGreaterThan(0);
      expect(
        paper.bibtex.trim().startsWith('@'),
        `Paper ${paper.id} BibTeX should start with @`,
      ).toBe(true);

      expect(
        paper.benchmarks.length,
        `Paper ${paper.id} should include at least one benchmark entry`,
      ).toBeGreaterThanOrEqual(1);
      for (const entry of paper.benchmarks) {
        expect(
          entry.source.trim().length,
          `Paper ${paper.id} benchmark "${entry.pde}" is missing source provenance`,
        ).toBeGreaterThan(0);
      }
    }

    const yamlFiles = [
      path.join(DATA_DIR, 'tracks.yaml'),
      path.join(DATA_DIR, 'edges.yaml'),
      ...fs
        .readdirSync(path.join(DATA_DIR, 'papers'))
        .filter((f) => f.endsWith('.yaml') || f.endsWith('.yml'))
        .map((f) => path.join(DATA_DIR, 'papers', f)),
    ];

    for (const filePath of yamlFiles) {
      const raw = fs.readFileSync(filePath, 'utf-8');
      expect(
        /\bTODO\b/i.test(raw),
        `Found TODO placeholder in ${path.relative(DATA_DIR, filePath)}`,
      ).toBe(false);
    }
  });

  it('has balanced $ delimiters, zero unwrapped TeX commands, and valid KaTeX inline math across all prose fields', () => {
    let inlineMathCount = 0;

    for (const paper of corpus.papers) {
      for (const [fieldPath, text] of collectProseFields(paper)) {
        const withoutEscapedDollar = text.replace(/\\\$/g, '');
        const segments = withoutEscapedDollar.split('$');

        expect(
          segments.length % 2,
          `Unbalanced $ delimiter in ${paper.id}.${fieldPath}`,
        ).toBe(1);

        for (let i = 0; i < segments.length; i += 1) {
          if (i % 2 === 0) {
            const bareCommands = segments[i].match(/\\[a-zA-Z]{2,}/g);
            expect(
              bareCommands,
              `Unwrapped LaTeX command(s) outside $...$ in ${paper.id}.${fieldPath}: ${bareCommands?.join(', ')}`,
            ).toBeNull();

            const bareBraceScript = segments[i].match(
              /[A-Za-z0-9\])][_^]\{[^}]+\}/g,
            );
            expect(
              bareBraceScript,
              `Unwrapped TeX subscript/superscript outside $...$ in ${paper.id}.${fieldPath}: ${bareBraceScript?.join(', ')}`,
            ).toBeNull();
          } else {
            const expr = segments[i];
            expect(
              expr.trim().length,
              `Empty inline math $$ in ${paper.id}.${fieldPath}`,
            ).toBeGreaterThan(0);
            expect(
              () =>
                katex.renderToString(expr, {
                  throwOnError: true,
                  displayMode: false,
                }),
              `Invalid inline KaTeX in ${paper.id}.${fieldPath}: $${expr}$`,
            ).not.toThrow();
            inlineMathCount += 1;
          }
        }
      }
    }

    expect(inlineMathCount).toBeGreaterThan(500);

    // Also verify all display equations parse cleanly with KaTeX and matrixAttributes have zero raw $ delimiters
    for (const paper of corpus.papers) {
      for (const [label, expr] of [
        ['mathFormulation.equation', paper.mathFormulation.equation],
        ['architectureDiff.vanillaFormula', paper.architectureDiff.vanillaFormula],
        ['architectureDiff.variantFormula', paper.architectureDiff.variantFormula],
      ] as const) {
        expect(
          () =>
            katex.renderToString(expr, {
              throwOnError: true,
              displayMode: true,
            }),
          `Invalid display KaTeX in ${paper.id}.${label}`,
        ).not.toThrow();
      }

      expect(
        paper.matrixAttributes.inputRepresentation,
        `Raw $ delimiter in ${paper.id}.matrixAttributes.inputRepresentation`,
      ).not.toContain('$');
      expect(
        paper.matrixAttributes.complexity,
        `Raw $ delimiter in ${paper.id}.matrixAttributes.complexity`,
      ).not.toContain('$');
    }

    const frontierIds = [
      'abueidda2025deepokan',
      'bahmani2025rino',
      'moya2025conformalized',
      'nayak2025tideeponet',
      'azizzadenesheli2024survey',
      'mccabe2024mpp',
      'alkin2024upt',
      'huang2024diffusionpde',
      'luo2025transolverpp',
      'mccabe2026walrus',
    ];
    const idSet = new Set(corpus.papers.map((p) => p.id));
    for (const id of frontierIds) {
      expect(idSet.has(id), `Missing Wave 4 frontier paper: ${id}`).toBe(true);
    }
    const interfaceIds = [
      'hu2022dcsnn',
      'tseng2023stokesdccpinn',
      'sarma2024ipinns',
      'chang2024stokesmac',
      'wu2024ionet',
      'bi2024xideeponet',
      'du2024pitfponet',
      'cavallazzi2025whno',
      'li2026elmionet',
      'roy2026phideeponet',
    ];
    for (const id of interfaceIds) {
      expect(idSet.has(id), `Missing interface-problems paper: ${id}`).toBe(
        true,
      );
    }
  });

  it('has consistent architectureDiff metadata and valid PDE demo cross-links', () => {
    const demoCoverage = new Map<string, number>();
    for (const demoId of VALID_PDE_DEMO_IDS) {
      demoCoverage.set(demoId, 0);
    }

    const allowedInterfaceDiagrams = new Set([
      'deeponet',
      'fno',
      'interface_solver',
    ]);

    for (const paper of corpus.papers) {
      if (paper.track === 'operator-baselines') {
        expect(
          paper.architectureDiff.baseDiagram,
          `Operator baseline ${paper.id} should use its non-deeponet baseDiagram`,
        ).not.toBe('deeponet');
        expect(
          paper.architectureDiff.deeponetContrast,
          `Operator baseline ${paper.id} must define deeponetContrast`,
        ).not.toBeNull();
      } else if (paper.track === 'interface-problems') {
        expect(
          allowedInterfaceDiagrams.has(paper.architectureDiff.baseDiagram),
          `Interface track paper ${paper.id} has unexpected baseDiagram "${paper.architectureDiff.baseDiagram}"`,
        ).toBe(true);
        if (paper.architectureDiff.baseDiagram !== 'deeponet') {
          expect(
            paper.architectureDiff.deeponetContrast,
            `Non-DeepONet interface paper ${paper.id} must define deeponetContrast`,
          ).not.toBeNull();
        }
      } else {
        expect(
          paper.architectureDiff.baseDiagram,
          `DeepONet track paper ${paper.id} should use deeponet baseDiagram`,
        ).toBe('deeponet');
      }

      for (const demoId of paper.pdeDemoIds) {
        expect(
          VALID_PDE_DEMO_IDS.has(demoId),
          `Paper ${paper.id} references unknown pdeDemoId "${demoId}"`,
        ).toBe(true);
        demoCoverage.set(demoId, (demoCoverage.get(demoId) ?? 0) + 1);
      }
    }

    for (const [demoId, count] of demoCoverage.entries()) {
      expect(
        count,
        `PDE demo "${demoId}" should be linked by at least one paper`,
      ).toBeGreaterThanOrEqual(1);
    }
  });
});
