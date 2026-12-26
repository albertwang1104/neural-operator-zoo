import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import yaml from 'js-yaml';
import katex from 'katex';
import { ZodError } from 'zod';
import {
  CorpusSchema,
  EdgesFileSchema,
  PaperSchema,
  TracksFileSchema,
  type Corpus,
  type LineageEdge,
  type Paper,
  type Track,
} from '../src/types/corpus.ts';

function formatZodError(context: string, err: ZodError): string {
  const details = err.issues
    .map((issue) => {
      const loc = issue.path.length > 0 ? issue.path.join('.') : '<root>';
      return `  - ${loc}: ${issue.message}`;
    })
    .join('\n');
  return `Schema validation failed in ${context}:\n${details}`;
}

function loadYamlFile(filePath: string): unknown {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Required YAML file not found: ${filePath}`);
  }
  const raw = fs.readFileSync(filePath, 'utf-8');
  return yaml.load(raw);
}

function validateLatexExpression(
  paperId: string,
  fieldPath: string,
  expr: string,
): void {
  try {
    katex.renderToString(expr, {
      throwOnError: true,
      displayMode: true,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Invalid KaTeX syntax in ${paperId}.${fieldPath}: ${message}`,
    );
  }
}

function assertAcyclicDag(paperIds: string[], edges: LineageEdge[]): void {
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();

  for (const id of paperIds) {
    inDegree.set(id, 0);
    adj.set(id, []);
  }

  for (const edge of edges) {
    adj.get(edge.source)!.push(edge.target);
    inDegree.set(edge.target, (inDegree.get(edge.target) ?? 0) + 1);
  }

  const queue: string[] = [];
  for (const [id, deg] of inDegree.entries()) {
    if (deg === 0) {
      queue.push(id);
    }
  }

  let visited = 0;
  while (queue.length > 0) {
    const current = queue.shift()!;
    visited += 1;
    for (const next of adj.get(current) ?? []) {
      const nextDeg = (inDegree.get(next) ?? 0) - 1;
      inDegree.set(next, nextDeg);
      if (nextDeg === 0) {
        queue.push(next);
      }
    }
  }

  if (visited !== paperIds.length) {
    const cyclicNodes = Array.from(inDegree.entries())
      .filter(([, deg]) => deg > 0)
      .map(([id]) => id)
      .sort();
    throw new Error(
      `Cycle detected in lineage DAG (edges.yaml). Cyclic/blocked paper IDs: ${cyclicNodes.join(', ')}`,
    );
  }
}

export function compileCorpus(dataDir: string): Corpus {
  const resolvedDir = path.resolve(dataDir);

  // 1. Load & validate tracks.yaml
  const tracksPath = path.join(resolvedDir, 'tracks.yaml');
  const rawTracks = loadYamlFile(tracksPath);
  const normalizedTracksInput = Array.isArray(rawTracks)
    ? { tracks: rawTracks }
    : rawTracks;

  let tracks: Track[];
  try {
    tracks = TracksFileSchema.parse(normalizedTracksInput).tracks;
  } catch (err) {
    if (err instanceof ZodError) {
      throw new Error(formatZodError(tracksPath, err));
    }
    throw err;
  }

  const trackIds = new Set<string>();
  for (const track of tracks) {
    if (trackIds.has(track.id)) {
      throw new Error(`Duplicate track id "${track.id}" in ${tracksPath}`);
    }
    trackIds.add(track.id);
  }

  // 2. Load & validate papers/*.yaml
  const papersDir = path.join(resolvedDir, 'papers');
  if (!fs.existsSync(papersDir)) {
    throw new Error(`Papers directory not found: ${papersDir}`);
  }

  const paperFiles = fs
    .readdirSync(papersDir)
    .filter((file) => file.endsWith('.yaml') || file.endsWith('.yml'))
    .sort();

  const papers: Paper[] = [];
  const paperIds = new Set<string>();

  for (const file of paperFiles) {
    const filePath = path.join(papersDir, file);
    const stem = path.basename(file, path.extname(file));
    const rawPaper = loadYamlFile(filePath);

    let paper: Paper;
    try {
      paper = PaperSchema.parse(rawPaper);
    } catch (err) {
      if (err instanceof ZodError) {
        throw new Error(formatZodError(filePath, err));
      }
      throw err;
    }

    if (paper.id !== stem) {
      throw new Error(
        `Paper id "${paper.id}" does not match filename stem "${stem}" (${filePath})`,
      );
    }

    if (paperIds.has(paper.id)) {
      throw new Error(`Duplicate paper id "${paper.id}"`);
    }

    if (!trackIds.has(paper.track)) {
      throw new Error(
        `Paper "${paper.id}" references unknown track "${paper.track}". Valid tracks: ${Array.from(trackIds).join(', ')}`,
      );
    }

    // 5. Validate KaTeX syntax for all equations
    validateLatexExpression(
      paper.id,
      'mathFormulation.equation',
      paper.mathFormulation.equation,
    );
    validateLatexExpression(
      paper.id,
      'architectureDiff.vanillaFormula',
      paper.architectureDiff.vanillaFormula,
    );
    validateLatexExpression(
      paper.id,
      'architectureDiff.variantFormula',
      paper.architectureDiff.variantFormula,
    );

    paperIds.add(paper.id);
    papers.push(paper);
  }

  // 3. Load & validate edges.yaml
  const edgesPath = path.join(resolvedDir, 'edges.yaml');
  const rawEdges = loadYamlFile(edgesPath);
  const normalizedEdgesInput = Array.isArray(rawEdges)
    ? { edges: rawEdges }
    : rawEdges;

  let edges: LineageEdge[];
  try {
    edges = EdgesFileSchema.parse(normalizedEdgesInput).edges;
  } catch (err) {
    if (err instanceof ZodError) {
      throw new Error(formatZodError(edgesPath, err));
    }
    throw err;
  }

  for (const edge of edges) {
    if (!paperIds.has(edge.source)) {
      throw new Error(
        `Edge in ${edgesPath} references missing source paper id "${edge.source}"`,
      );
    }
    if (!paperIds.has(edge.target)) {
      throw new Error(
        `Edge in ${edgesPath} references missing target paper id "${edge.target}"`,
      );
    }
  }

  // 4. Assert strict DAG acyclicity via Kahn's topological sort
  assertAcyclicDag(Array.from(paperIds), edges);

  // 6. Sort papers chronologically (year asc, then id asc) & build adjacency maps
  papers.sort((a, b) => a.year - b.year || a.id.localeCompare(b.id));

  const incoming: Record<string, LineageEdge[]> = {};
  const outgoing: Record<string, LineageEdge[]> = {};
  for (const paper of papers) {
    incoming[paper.id] = [];
    outgoing[paper.id] = [];
  }
  for (const edge of edges) {
    outgoing[edge.source].push(edge);
    incoming[edge.target].push(edge);
  }

  return CorpusSchema.parse({
    generatedAt: new Date().toISOString(),
    tracks,
    papers,
    edges,
    adjacency: {
      incoming,
      outgoing,
    },
  });
}

export function buildPdeDatasetJsonSchema(): Record<string, unknown> {
  const numberArray1D = {
    type: 'array',
    minItems: 1,
    items: { type: 'number' },
  };
  const numberArray2D = {
    type: 'array',
    minItems: 1,
    items: numberArray1D,
  };
  const numberArray3D = {
    type: 'array',
    minItems: 1,
    items: numberArray2D,
  };

  const baseDatasetProperties = {
    id: { type: 'string', minLength: 1 },
    title: { type: 'string', minLength: 1 },
    titleZh: { type: 'string', minLength: 1 },
    equation: { type: 'string', minLength: 1, description: 'KaTeX PDE formula' },
    description: { type: 'string', minLength: 1 },
    relatedPaperIds: {
      type: 'array',
      items: { type: 'string', minLength: 1 },
    },
    models: {
      type: 'array',
      minItems: 1,
      items: { $ref: '#/$defs/PdeModelMeta' },
    },
  };

  const baseDatasetRequired = [
    'id',
    'dimension',
    'title',
    'titleZh',
    'equation',
    'description',
    'grid',
    'models',
    'samples',
  ];

  const baseSampleProperties = {
    id: { type: 'string', minLength: 1 },
    label: { type: 'string', minLength: 1 },
    inputLabel: { type: 'string', minLength: 1 },
    outputLabel: { type: 'string', minLength: 1 },
    basisDecomposition: {
      type: 'object',
      additionalProperties: { $ref: '#/$defs/BasisDecomposition' },
    },
  };

  const baseSampleRequired = [
    'id',
    'label',
    'inputLabel',
    'outputLabel',
    'input',
    'groundTruth',
    'predictions',
  ];

  return {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    $id: 'https://albertwang1104.github.io/neural-operator-zoo/schemas/pde-dataset.schema.json',
    title: 'NeuralOperatorZooPdeDataset',
    description:
      'Model-agnostic PDE benchmark dataset contract for Neural Operator Zoo (supports 1d, 1d_spacetime, and 2d datasets).',
    oneOf: [
      {
        title: 'PdeDataset1D',
        type: 'object',
        required: baseDatasetRequired,
        properties: {
          ...baseDatasetProperties,
          dimension: { const: '1d' },
          grid: {
            type: 'object',
            required: ['x', 'xLabel'],
            properties: {
              x: numberArray1D,
              xLabel: { type: 'string', minLength: 1 },
            },
          },
          samples: {
            type: 'array',
            minItems: 1,
            items: {
              type: 'object',
              required: baseSampleRequired,
              properties: {
                ...baseSampleProperties,
                input: {
                  ...numberArray1D,
                  description: '1D input function values of length grid.x.length',
                },
                groundTruth: {
                  ...numberArray1D,
                  description: '1D ground truth values of length grid.x.length',
                },
                predictions: {
                  type: 'object',
                  additionalProperties: { $ref: '#/$defs/Prediction1D' },
                },
              },
            },
          },
          sharedBasisModes: {
            type: 'object',
            additionalProperties: {
              type: 'object',
              required: ['label', 'modes'],
              properties: {
                label: { type: 'string', minLength: 1 },
                modes: numberArray2D,
              },
            },
          },
        },
      },
      {
        title: 'PdeDataset1DSpacetime',
        type: 'object',
        required: baseDatasetRequired,
        properties: {
          ...baseDatasetProperties,
          dimension: { const: '1d_spacetime' },
          grid: {
            type: 'object',
            required: ['x', 't', 'xLabel', 'tLabel'],
            properties: {
              x: numberArray1D,
              t: numberArray1D,
              xLabel: { type: 'string', minLength: 1 },
              tLabel: { type: 'string', minLength: 1 },
            },
          },
          samples: {
            type: 'array',
            minItems: 1,
            items: {
              type: 'object',
              required: baseSampleRequired,
              properties: {
                ...baseSampleProperties,
                input: {
                  ...numberArray1D,
                  description: '1D initial condition of length grid.x.length',
                },
                groundTruth: {
                  ...numberArray2D,
                  description:
                    '2D spacetime field of shape [grid.t.length][grid.x.length]',
                },
                predictions: {
                  type: 'object',
                  additionalProperties: { $ref: '#/$defs/Prediction2D' },
                },
              },
            },
          },
          sharedBasisModes: {
            type: 'object',
            additionalProperties: {
              type: 'object',
              required: ['label', 'modes'],
              properties: {
                label: { type: 'string', minLength: 1 },
                modes: numberArray3D,
              },
            },
          },
        },
      },
      {
        title: 'PdeDataset2D',
        type: 'object',
        required: baseDatasetRequired,
        properties: {
          ...baseDatasetProperties,
          dimension: { const: '2d' },
          grid: {
            type: 'object',
            required: ['x', 'y', 'xLabel', 'yLabel'],
            properties: {
              x: numberArray1D,
              y: numberArray1D,
              xLabel: { type: 'string', minLength: 1 },
              yLabel: { type: 'string', minLength: 1 },
            },
          },
          samples: {
            type: 'array',
            minItems: 1,
            items: {
              type: 'object',
              required: baseSampleRequired,
              properties: {
                ...baseSampleProperties,
                input: {
                  ...numberArray2D,
                  description: '2D input field of shape [grid.y.length][grid.x.length]',
                },
                groundTruth: {
                  ...numberArray2D,
                  description:
                    '2D ground truth field of shape [grid.y.length][grid.x.length]',
                },
                interfaceLevelSet: {
                  ...numberArray2D,
                  description:
                    'Optional 2D signed level-set field phi(x, y) of shape [grid.y.length][grid.x.length] whose zero contour phi = 0 marks an embedded interface',
                },
                predictions: {
                  type: 'object',
                  additionalProperties: { $ref: '#/$defs/Prediction2D' },
                },
              },
            },
          },
          sharedBasisModes: {
            type: 'object',
            additionalProperties: {
              type: 'object',
              required: ['label', 'modes'],
              properties: {
                label: { type: 'string', minLength: 1 },
                modes: numberArray3D,
              },
            },
          },
        },
      },
    ],
    $defs: {
      PdeModelMeta: {
        type: 'object',
        required: ['id', 'name', 'meanRelL2', 'params', 'color'],
        properties: {
          id: { type: 'string', minLength: 1 },
          name: { type: 'string', minLength: 1 },
          paperId: { type: ['string', 'null'] },
          meanRelL2: { type: 'number', minimum: 0 },
          params: { type: 'integer', minimum: 0 },
          color: { type: 'string', minLength: 1 },
        },
      },
      Prediction1D: {
        type: 'object',
        required: ['pred', 'absError', 'relL2'],
        properties: {
          pred: numberArray1D,
          absError: numberArray1D,
          relL2: { type: 'number', minimum: 0 },
        },
      },
      Prediction2D: {
        type: 'object',
        required: ['pred', 'absError', 'relL2'],
        properties: {
          pred: numberArray2D,
          absError: numberArray2D,
          relL2: { type: 'number', minimum: 0 },
        },
      },
      BasisDecomposition: {
        type: 'object',
        required: ['bias', 'branchCoeffs', 'relL2ByRank'],
        properties: {
          bias: { type: 'number' },
          branchCoeffs: numberArray1D,
          relL2ByRank: {
            type: 'array',
            minItems: 1,
            items: { type: 'number', minimum: 0 },
          },
          trunkModes: numberArray2D,
        },
      },
    },
  };
}

export function writePdeDatasetJsonSchema(outputPath: string): void {
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  const schema = buildPdeDatasetJsonSchema();
  fs.writeFileSync(outputPath, `${JSON.stringify(schema, null, 2)}\n`, 'utf-8');
}

function runCli(): void {
  const repoRoot = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    '..',
  );
  const schemaPath = path.join(
    repoRoot,
    'public',
    'schemas',
    'pde-dataset.schema.json',
  );
  writePdeDatasetJsonSchema(schemaPath);
  console.log(`Generated PDE JSON Schema -> ${path.relative(repoRoot, schemaPath)}`);

  if (process.argv.includes('--schema-only')) {
    return;
  }

  const dataDir = path.join(repoRoot, 'data');
  const outputPath = path.join(repoRoot, 'src', 'generated', 'corpus.json');
  const corpus = compileCorpus(dataDir);

  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, `${JSON.stringify(corpus, null, 2)}\n`, 'utf-8');
  console.log(
    `Compiled corpus (${corpus.tracks.length} tracks, ${corpus.papers.length} papers, ${corpus.edges.length} edges) -> ${path.relative(repoRoot, outputPath)}`,
  );
}

const isMainModule =
  process.argv[1] !== undefined &&
  path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1]);

if (isMainModule) {
  runCli();
}
