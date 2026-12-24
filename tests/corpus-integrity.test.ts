// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { compileCorpus } from '../scripts/build-corpus';

const DATA_DIR = path.resolve(process.cwd(), 'data');

const EXPECTED_TRACKS = [
  { id: 'foundation-theory', color: '#2B5B84', darkColor: '#7CB4E8' },
  { id: 'physics-weak', color: '#2E6F5E', darkColor: '#6AD0B4' },
  { id: 'basis-nwidth', color: '#9C4A2D', darkColor: '#F09673' },
  { id: 'multi-uq', color: '#6D4C91', darkColor: '#B99CE0' },
  { id: 'geometry-hybrid', color: '#9E6B1E', darkColor: '#EAB866' },
  { id: 'operator-baselines', color: '#4A5568', darkColor: '#A0AEC0' },
] as const;

const VALID_PDE_DEMO_IDS = new Set([
  'antiderivative_1d',
  'advection_1d',
  'burgers_1d',
  'darcy_2d',
]);

describe('Verified Neural Operator Zoo Corpus', () => {
  const corpus = compileCorpus(DATA_DIR);

  it('compiles cleanly with >= 32 papers (exact 37) spanning all 6 thematic tracks', () => {
    expect(corpus.tracks).toHaveLength(6);
    expect(corpus.papers.length).toBeGreaterThanOrEqual(32);
    expect(corpus.papers).toHaveLength(37);

    const trackById = new Map(corpus.tracks.map((t) => [t.id, t]));
    for (const expected of EXPECTED_TRACKS) {
      const track = trackById.get(expected.id);
      expect(track, `Missing track ${expected.id}`).toBeDefined();
      expect(track?.color).toBe(expected.color);
      expect(track?.darkColor).toBe(expected.darkColor);

      const count = corpus.papers.filter((p) => p.track === expected.id).length;
      expect(
        count,
        `Track ${expected.id} should have at least 5 papers`,
      ).toBeGreaterThanOrEqual(5);
    }
  });

  it('has zero orphan papers outside edges.yaml, zero duplicate edges, and a valid rooted DAG', () => {
    expect(corpus.edges.length).toBeGreaterThanOrEqual(corpus.papers.length - 2);

    const seenPairs = new Set<string>();
    for (const edge of corpus.edges) {
      const pairKey = `${edge.source}->${edge.target}`;
      expect(seenPairs.has(pairKey), `Duplicate edge: ${pairKey}`).toBe(false);
      seenPairs.add(pairKey);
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

  it('contains verified primary links, non-empty BibTeX, benchmark source provenance, and zero TODO placeholders', () => {
    for (const paper of corpus.papers) {
      const hasPrimaryLink = Boolean(
        paper.links.arxiv || paper.links.doi || paper.links.project,
      );
      expect(
        hasPrimaryLink,
        `Paper ${paper.id} must have at least one verified link (arxiv, doi, or project)`,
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

  it('has consistent architectureDiff metadata and valid PDE demo cross-links', () => {
    const demoCoverage = new Map<string, number>();
    for (const demoId of VALID_PDE_DEMO_IDS) {
      demoCoverage.set(demoId, 0);
    }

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
