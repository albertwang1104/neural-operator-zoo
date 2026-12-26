// @vitest-environment node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import yaml from 'js-yaml';
import {
  buildPdeDatasetJsonSchema,
  compileCorpus,
} from '../scripts/build-corpus';
import { PdeDatasetSchema, PdeManifestSchema } from '../src/types/pde';
import { BLUEPRINT_FAMILIES, BlueprintFamilySchema } from '../src/types/corpus';

const tempDirs: string[] = [];

function createTempDataDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'noz-corpus-test-'));
  fs.mkdirSync(path.join(dir, 'papers'), { recursive: true });
  tempDirs.push(dir);
  return dir;
}

function writeYaml(filePath: string, data: unknown): void {
  fs.writeFileSync(filePath, yaml.dump(data), 'utf-8');
}

function makeBaseTracks() {
  return {
    tracks: [
      {
        id: 'foundation-theory',
        titleZh: '理論與基礎架構',
        titleEn: 'Theory & Foundations',
        color: '#2B5B84',
        darkColor: '#7CB4E8',
        description: 'Universal approximation theorems and canonical DeepONet foundations.',
      },
      {
        id: 'physics-weak',
        titleZh: '物理資訊與弱形式',
        titleEn: 'Physics-Informed & Weak Form',
        color: '#2E6F5E',
        darkColor: '#6AD0B4',
        description: 'PDE residuals and weak/variational operator learning.',
      },
      {
        id: 'operator-baselines',
        titleZh: '算子學習對照與基礎模型',
        titleEn: 'Operator Baselines & Foundation Models',
        color: '#4A5568',
        darkColor: '#A0AEC0',
        description: 'FNO, GNO, CNO, Transformer, and foundation operator models.',
      },
    ],
  };
}

function makePaper(overrides: Record<string, unknown> = {}) {
  return {
    id: 'wang2021pideeponet',
    shortName: 'PI-DeepONet',
    title:
      'Learning the solution operator of parametric partial differential equations with physics-informed DeepONets',
    authors: ['Sifan Wang', 'Hanwen Wang', 'Paris Perdikaris'],
    year: 2021,
    venue: 'Science Advances',
    track: 'physics-weak',
    tags: ['physics-informed', 'autodiff'],
    links: {
      arxiv: 'https://arxiv.org/abs/2103.10974',
      doi: 'https://doi.org/10.1126/sciadv.abi8605',
      code: 'https://github.com/PredictiveIntelligenceLab/Physics-informed-DeepONets',
      project: null,
    },
    bibtex:
      '@article{wang2021learning,\n  title={Learning the solution operator},\n  author={Wang, Sifan},\n  year={2021}\n}',
    summary: '將 PINN 物理殘差引入 DeepONet。',
    problemBackground: 'Vanilla DeepONet 需要大量成對模擬資料。',
    mathFormulation: {
      equation:
        '\\mathcal{L}(\\theta) = \\mathcal{L}_{\\text{operator}}(\\theta) + \\lambda \\mathcal{L}_{\\text{physics}}(\\theta)',
      explanation: '對 Trunk 座標 y 進行自動微分以計算 PDE 殘差。',
    },
    architectureDiff: {
      family: 'deeponet',
      baseDiagram: 'deeponet',
      isBaselineOrTheory: false,
      modifiedBlocks: ['trunk', 'loss'],
      vanillaFormula:
        '\\mathcal{L}(\\theta) = \\frac{1}{NP}\\sum_{i,j} \\|\\mathcal{G}_\\theta(u^{(i)})(y_j) - \\mathcal{G}(u^{(i)})(y_j)\\|^2',
      variantFormula:
        '\\mathcal{L}(\\theta) = \\mathcal{L}_{\\text{IC/BC}}(\\theta) + \\lambda \\|\\mathcal{N}_y[\\sum_k b_k(u)\\tau_k(y)]\\|^2',
      blockAnnotations: {
        trunk: {
          changeType: 'modified',
          title: 'Trunk 自動微分支援',
          delta: '採用光滑激活函數計算高階導數。',
        },
        loss: {
          changeType: 'added',
          title: '物理殘差損失項',
          delta: '於配點上計算 PDE 殘差。',
        },
      },
      deeponetContrast: null,
    },
    theoryGuarantees: '沿用 DeepONet 通用逼近性質。',
    benchmarks: [
      {
        pde: "1D Burgers' Equation",
        metric: 'Relative L2 Error',
        result: '1.38%',
        source: 'Table 2, arXiv:2103.10974',
        notes: '僅以 IC/BC 與 PDE 殘差訓練',
      },
    ],
    limitations: ['自動微分增加訓練記憶體與時間開銷。'],
    extensions: ['Modified DeepONet', 'Separable DeepONet'],
    matrixAttributes: {
      inputRepresentation: 'Fixed sensors',
      discretizationInvariant: 'Query-only',
      complexGeometry: 'Moderate',
      physicsInformed: true,
      multiInput: false,
      uqSupport: false,
      dataRequirement: 'Low / Zero interior',
      complexity: 'O(N_c * AD_cost)',
      primaryPdes: ['Burgers', 'Advection'],
    },
    pdeDemoIds: ['burgers_1d'],
    ...overrides,
  };
}

function makeVanillaPaper() {
  return makePaper({
    id: 'lu2021deeponet',
    shortName: 'DeepONet',
    title: 'Learning nonlinear operators via DeepONet',
    authors: ['Lu Lu', 'Pengzhan Jin', 'Guofei Pang', 'Zhongqiang Zhang', 'George Em Karniadakis'],
    year: 2021,
    venue: 'Nature Machine Intelligence',
    track: 'foundation-theory',
    architectureDiff: {
      family: 'deeponet',
      baseDiagram: 'deeponet',
      isBaselineOrTheory: true,
      modifiedBlocks: [],
      vanillaFormula: '\\mathcal{G}(u)(y) = \\sum_{k=1}^{p} b_k(u)\\tau_k(y) + b_0',
      variantFormula: '\\mathcal{G}(u)(y) = \\sum_{k=1}^{p} b_k(u)\\tau_k(y) + b_0',
      blockAnnotations: {},
      deeponetContrast: null,
    },
    pdeDemoIds: ['antiderivative_1d', 'darcy_2d'],
  });
}

function makeFnoPaper() {
  return makePaper({
    id: 'li2021fno',
    shortName: 'FNO',
    title: 'Fourier Neural Operator for Parametric Partial Differential Equations',
    authors: ['Zongyi Li', 'Nikola Kovachki', 'Kamyar Azizzadenesheli'],
    year: 2021,
    venue: 'ICLR',
    track: 'operator-baselines',
    architectureDiff: {
      family: 'fno',
      baseDiagram: 'fno',
      isBaselineOrTheory: false,
      modifiedBlocks: [],
      vanillaFormula: '\\mathcal{G}(u)(y) = \\sum_{k=1}^{p} b_k(u)\\tau_k(y) + b_0',
      variantFormula:
        'v_{t+1}(x) = \\sigma\\left(W v_t(x) + \\mathcal{F}^{-1}(R_\\phi \\cdot \\mathcal{F}(v_t))(x)\\right)',
      blockAnnotations: {
        spectral_conv: {
          changeType: 'replaced',
          title: '頻域卷積層',
          delta: '在傅立葉空間以低頻模態線性權重取代核積分。',
        },
      },
      deeponetContrast: {
        paradigm: '頻域全域核積分層堆疊 vs Branch–Trunk 內積基底展開',
        inputHandling: '要求規則網格輸入以執行 FFT，DeepONet 可於任意感測點輸入。',
        discretization: '零樣本解析度不變（規則網格超解析度）；DeepONet 為查詢座標無關。',
        strengthsVsDeepONet: ['在規則週期網格上精度高且推論極快'],
        tradeoffsVsDeepONet: ['原生 FFT 難以直接處理非結構化複雜幾何'],
      },
    },
    matrixAttributes: {
      inputRepresentation: 'Regular grid',
      discretizationInvariant: 'Yes',
      complexGeometry: 'Limited',
      physicsInformed: false,
      multiInput: false,
      uqSupport: false,
      dataRequirement: 'Medium',
      complexity: 'O(N log N)',
      primaryPdes: ['Burgers', 'Darcy', 'Navier-Stokes'],
    },
    pdeDemoIds: ['burgers_1d', 'darcy_2d'],
  });
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe('compileCorpus', () => {
  it('compiles valid tracks, papers, and edges into a normalized Corpus with adjacency maps', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());

    const vanilla = makeVanillaPaper();
    const pi = makePaper();
    const fno = makeFnoPaper();
    const earlyTheory = makePaper({
      id: 'chen1995universal',
      shortName: 'Chen & Chen (1995)',
      title: 'Universal Approximation to Nonlinear Operators by Neural Networks',
      authors: ['Tianping Chen', 'Hong Chen'],
      year: 1995,
      venue: 'IEEE Transactions on Neural Networks',
      track: 'foundation-theory',
      architectureDiff: {
        family: 'deeponet',
        baseDiagram: 'deeponet',
        isBaselineOrTheory: true,
        modifiedBlocks: [],
        vanillaFormula: 'G(u)(y) \\approx \\sum_{k=1}^{N} c_k(u)\\sigma(w_k \\cdot y + \\zeta_k)',
        variantFormula: 'G(u)(y) \\approx \\sum_{k=1}^{N} c_k(u)\\sigma(w_k \\cdot y + \\zeta_k)',
        blockAnnotations: {},
        deeponetContrast: null,
      },
    });

    writeYaml(path.join(dir, 'papers', 'wang2021pideeponet.yaml'), pi);
    writeYaml(path.join(dir, 'papers', 'lu2021deeponet.yaml'), vanilla);
    writeYaml(path.join(dir, 'papers', 'li2021fno.yaml'), fno);
    writeYaml(path.join(dir, 'papers', 'chen1995universal.yaml'), earlyTheory);

    writeYaml(path.join(dir, 'edges.yaml'), {
      edges: [
        {
          source: 'chen1995universal',
          target: 'lu2021deeponet',
          relation: 'extends',
          label: '從淺層 UAT 推廣至深度 Branch–Trunk 架構',
        },
        {
          source: 'lu2021deeponet',
          target: 'wang2021pideeponet',
          relation: 'adds_physics',
          label: '加入自動微分 PDE 殘差損失',
        },
        {
          source: 'lu2021deeponet',
          target: 'li2021fno',
          relation: 'contrasts_with',
          label: 'Branch–Trunk 與頻域核積分兩大典範對照',
        },
      ],
    });

    const corpus = compileCorpus(dir);

    expect(corpus.tracks).toHaveLength(3);
    expect(corpus.papers.map((p) => p.id)).toEqual([
      'chen1995universal',
      'li2021fno',
      'lu2021deeponet',
      'wang2021pideeponet',
    ]);
    expect(corpus.edges).toHaveLength(3);
    expect(corpus.adjacency.outgoing.lu2021deeponet).toHaveLength(2);
    expect(corpus.adjacency.incoming.lu2021deeponet).toHaveLength(1);
    expect(corpus.adjacency.incoming.chen1995universal).toEqual([]);
    expect(corpus.adjacency.outgoing.wang2021pideeponet).toEqual([]);
  });

  it('throws descriptive error when edges.yaml contains a cycle', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(path.join(dir, 'papers', 'lu2021deeponet.yaml'), makeVanillaPaper());
    writeYaml(path.join(dir, 'papers', 'wang2021pideeponet.yaml'), makePaper());
    writeYaml(path.join(dir, 'edges.yaml'), {
      edges: [
        {
          source: 'lu2021deeponet',
          target: 'wang2021pideeponet',
          relation: 'adds_physics',
          label: 'A -> B',
        },
        {
          source: 'wang2021pideeponet',
          target: 'lu2021deeponet',
          relation: 'extends',
          label: 'B -> A',
        },
      ],
    });

    expect(() => compileCorpus(dir)).toThrow(/cycle/i);
    expect(() => compileCorpus(dir)).toThrow(/lu2021deeponet/);
  });

  it('throws descriptive error when an edge references a missing paper id', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(path.join(dir, 'papers', 'lu2021deeponet.yaml'), makeVanillaPaper());
    writeYaml(path.join(dir, 'edges.yaml'), {
      edges: [
        {
          source: 'lu2021deeponet',
          target: 'nonexistent2099ghost',
          relation: 'extends',
          label: 'Dangling target',
        },
      ],
    });

    expect(() => compileCorpus(dir)).toThrow(/nonexistent2099ghost/);
  });

  it('throws descriptive error when a paper contains invalid KaTeX syntax', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir, 'papers', 'wang2021pideeponet.yaml'),
      makePaper({
        mathFormulation: {
          equation: '\\frac{1}{',
          explanation: 'Broken LaTeX',
        },
      }),
    );
    writeYaml(path.join(dir, 'edges.yaml'), { edges: [] });

    expect(() => compileCorpus(dir)).toThrow(/wang2021pideeponet/);
    expect(() => compileCorpus(dir)).toThrow(/KaTeX|ParseError/i);
  });

  it('requires non-empty modifiedBlocks when architectureDiff.baseDiagram is "deeponet" unless isBaselineOrTheory is true', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir, 'papers', 'wang2021pideeponet.yaml'),
      makePaper({
        architectureDiff: {
          family: 'deeponet',
          baseDiagram: 'deeponet',
          isBaselineOrTheory: false,
          modifiedBlocks: [],
          vanillaFormula: 'G(u)(y) = \\sum_k b_k(u)\\tau_k(y)',
          variantFormula: 'G(u)(y) = \\sum_k b_k(u)\\tau_k(y)',
          blockAnnotations: {},
          deeponetContrast: null,
        },
      }),
    );
    writeYaml(path.join(dir, 'edges.yaml'), { edges: [] });

    expect(() => compileCorpus(dir)).toThrow(/modifiedBlocks/);
  });

  it('throws when paper id mismatches filename or references unknown track', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir, 'papers', 'wrong_filename.yaml'),
      makePaper({ id: 'wang2021pideeponet' }),
    );
    writeYaml(path.join(dir, 'edges.yaml'), { edges: [] });

    expect(() => compileCorpus(dir)).toThrow(/wrong_filename|wang2021pideeponet/);

    const dir2 = createTempDataDir();
    writeYaml(path.join(dir2, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir2, 'papers', 'wang2021pideeponet.yaml'),
      makePaper({ track: 'unknown-track' }),
    );
    writeYaml(path.join(dir2, 'edges.yaml'), { edges: [] });

    expect(() => compileCorpus(dir2)).toThrow(/unknown-track/);
  });

  it('throws on malformed URLs and invalid KaTeX in variantFormula', () => {
    const dir = createTempDataDir();
    writeYaml(path.join(dir, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir, 'papers', 'wang2021pideeponet.yaml'),
      makePaper({
        links: {
          arxiv: 'not-a-valid-url',
          doi: null,
          code: null,
          project: null,
        },
      }),
    );
    writeYaml(path.join(dir, 'edges.yaml'), { edges: [] });
    expect(() => compileCorpus(dir)).toThrow(/links\.arxiv/i);

    const dir2 = createTempDataDir();
    writeYaml(path.join(dir2, 'tracks.yaml'), makeBaseTracks());
    writeYaml(
      path.join(dir2, 'papers', 'wang2021pideeponet.yaml'),
      makePaper({
        architectureDiff: {
          ...makePaper().architectureDiff,
          variantFormula: '\\sqrt{1 + ',
        },
      }),
    );
    writeYaml(path.join(dir2, 'edges.yaml'), { edges: [] });
    expect(() => compileCorpus(dir2)).toThrow(/wang2021pideeponet\.architectureDiff\.variantFormula/);
  });

  it('builds a valid JSON Schema object for the PDE dataset contract', () => {
    const schema = buildPdeDatasetJsonSchema();
    expect(schema.$schema).toMatch(/json-schema\.org/);
    expect(schema.title).toBe('NeuralOperatorZooPdeDataset');
    expect(Array.isArray(schema.oneOf)).toBe(true);
    expect((schema.oneOf as unknown[]).length).toBe(3);
  });
});

describe('PdeDatasetSchema & PdeManifestSchema', () => {
  const valid1d = {
    id: 'antiderivative_1d',
    dimension: '1d' as const,
    title: '1D Antiderivative',
    titleZh: '一維反導數算子',
    equation: 's\'(x) = u(x), \\; s(0)=0',
    description: '1D antiderivative benchmark',
    relatedPaperIds: ['lu2021deeponet'],
    grid: {
      x: [0, 0.5, 1.0],
      xLabel: 'x',
    },
    models: [
      {
        id: 'vanilla_deeponet',
        name: 'Vanilla DeepONet',
        paperId: 'lu2021deeponet',
        meanRelL2: 0.021,
        params: 12000,
        color: '#2B5B84',
      },
    ],
    samples: [
      {
        id: 'sample_0',
        label: 'GRF #1',
        inputLabel: 'u(x)',
        outputLabel: 's(x)',
        input: [0.1, 0.2, 0.3],
        groundTruth: [0.0, 0.075, 0.2],
        predictions: {
          vanilla_deeponet: {
            pred: [0.0, 0.074, 0.198],
            absError: [0.0, 0.001, 0.002],
            relL2: 0.011,
          },
        },
        basisDecomposition: {
          vanilla_deeponet: {
            bias: 0.01,
            branchCoeffs: [0.5, -0.2],
            relL2ByRank: [0.15, 0.011],
            trunkModes: [
              [0.0, 0.2, 0.4],
              [0.0, 0.1, 0.05],
            ],
          },
        },
      },
    ],
  };

  const valid1dSpacetime = {
    id: 'burgers_1d',
    dimension: '1d_spacetime' as const,
    title: "1D Viscous Burgers' Equation",
    titleZh: '一維黏性 Burgers 方程',
    equation: 'u_t + u u_x = \\nu u_{xx}',
    description: '1D spacetime Burgers benchmark',
    relatedPaperIds: ['wang2021pideeponet', 'li2021fno'],
    grid: {
      x: [0, 0.5, 1.0],
      t: [0, 1.0],
      xLabel: 'x',
      tLabel: 't',
    },
    models: [
      {
        id: 'pi_deeponet',
        name: 'PI-DeepONet',
        paperId: 'wang2021pideeponet',
        meanRelL2: 0.015,
        params: 24000,
        color: '#2E6F5E',
      },
    ],
    samples: [
      {
        id: 'sample_0',
        label: 'Sinusoidal IC #1',
        inputLabel: 'u(x, 0)',
        outputLabel: 'u(x, t)',
        input: [0.0, 1.0, 0.0],
        groundTruth: [
          [0.0, 1.0, 0.0],
          [0.0, 0.7, 0.0],
        ],
        predictions: {
          pi_deeponet: {
            pred: [
              [0.0, 0.99, 0.0],
              [0.0, 0.69, 0.0],
            ],
            absError: [
              [0.0, 0.01, 0.0],
              [0.0, 0.01, 0.0],
            ],
            relL2: 0.012,
          },
        },
      },
    ],
  };

  const valid2d = {
    id: 'darcy_2d',
    dimension: '2d' as const,
    title: '2D Darcy Flow',
    titleZh: '二維達西流',
    equation: '-\\nabla \\cdot (a \\nabla u) = f',
    description: '2D Darcy flow benchmark',
    relatedPaperIds: ['lu2021deeponet', 'li2021fno'],
    grid: {
      x: [0, 0.5, 1.0],
      y: [0, 1.0],
      xLabel: 'x',
      yLabel: 'y',
    },
    models: [
      {
        id: 'pod_deeponet',
        name: 'POD-DeepONet',
        paperId: 'lu2022comprehensive',
        meanRelL2: 0.025,
        params: 30000,
        color: '#9C4A2D',
      },
    ],
    samples: [
      {
        id: 'sample_0',
        label: 'Permeability #1',
        inputLabel: 'a(x,y)',
        outputLabel: 'u(x,y)',
        input: [
          [1.0, 1.2, 1.0],
          [1.1, 1.3, 1.1],
        ],
        groundTruth: [
          [0.0, 0.1, 0.0],
          [0.0, 0.1, 0.0],
        ],
        predictions: {
          pod_deeponet: {
            pred: [
              [0.0, 0.098, 0.0],
              [0.0, 0.099, 0.0],
            ],
            absError: [
              [0.0, 0.002, 0.0],
              [0.0, 0.001, 0.0],
            ],
            relL2: 0.022,
          },
        },
        basisDecomposition: {
          pod_deeponet: {
            bias: 0.0,
            branchCoeffs: [0.4, -0.1],
            relL2ByRank: [0.12, 0.022],
          },
        },
      },
    ],
    sharedBasisModes: {
      pod_deeponet: {
        label: 'POD Spatial Modes τ_k(x,y)',
        modes: [
          [
            [0.1, 0.2, 0.1],
            [0.1, 0.2, 0.1],
          ],
          [
            [-0.1, 0.0, 0.1],
            [-0.1, 0.0, 0.1],
          ],
        ],
      },
    },
  };

  it('accepts valid 1d, 1d_spacetime, and 2d datasets and rejects mismatched prediction array lengths', () => {
    expect(PdeDatasetSchema.safeParse(valid1d).success).toBe(true);
    expect(PdeDatasetSchema.safeParse(valid1dSpacetime).success).toBe(true);
    expect(PdeDatasetSchema.safeParse(valid2d).success).toBe(true);

    // 1D mismatched prediction length (2 instead of grid.x.length = 3)
    const bad1d = structuredClone(valid1d);
    bad1d.samples[0].predictions.vanilla_deeponet.pred = [0.0, 0.1];
    expect(PdeDatasetSchema.safeParse(bad1d).success).toBe(false);

    // 1D mismatched trunkMode grid length
    const badTrunk = structuredClone(valid1d);
    badTrunk.samples[0].basisDecomposition!.vanilla_deeponet.trunkModes = [
      [0.0, 0.2],
      [0.0, 0.1],
    ];
    expect(PdeDatasetSchema.safeParse(badTrunk).success).toBe(false);

    // 1D spacetime mismatched time rows (1 instead of grid.t.length = 2)
    const badSpacetime = structuredClone(valid1dSpacetime);
    badSpacetime.samples[0].predictions.pi_deeponet.pred = [[0.0, 0.99, 0.0]];
    expect(PdeDatasetSchema.safeParse(badSpacetime).success).toBe(false);

    // 2D mismatched x columns (2 instead of grid.x.length = 3)
    const bad2d = structuredClone(valid2d);
    bad2d.samples[0].predictions.pod_deeponet.absError = [
      [0.0, 0.002],
      [0.0, 0.001],
    ];
    expect(PdeDatasetSchema.safeParse(bad2d).success).toBe(false);

    // Non-finite NaN value rejected
    const nan1d = structuredClone(valid1d);
    nan1d.samples[0].predictions.vanilla_deeponet.pred = [0.0, Number.NaN, 0.2];
    expect(PdeDatasetSchema.safeParse(nan1d).success).toBe(false);
  });

  it('rejects unknown model IDs and mismatched flattened trunkModes inside basisDecomposition on 2d and 1d_spacetime datasets', () => {
    const unknownModel2d = {
      ...structuredClone(valid2d),
      samples: [
        {
          ...structuredClone(valid2d.samples[0]),
          basisDecomposition: {
            unknown_model: {
              bias: 0.0,
              branchCoeffs: [0.4, -0.1],
              relL2ByRank: [0.12, 0.022],
            },
          },
        },
      ],
    };
    const res2d = PdeDatasetSchema.safeParse(unknownModel2d);
    expect(res2d.success).toBe(false);
    if (!res2d.success) {
      expect(res2d.error.issues[0].message).toMatch(/unknown_model/);
    }

    const badFlatTrunk2d = {
      ...structuredClone(valid2d),
      samples: [
        {
          ...structuredClone(valid2d.samples[0]),
          basisDecomposition: {
            pod_deeponet: {
              ...structuredClone(valid2d.samples[0].basisDecomposition.pod_deeponet),
              trunkModes: [
                [0.1, 0.2, 0.3], // expected ny * nx = 2 * 3 = 6
                [0.1, 0.2, 0.3],
              ],
            },
          },
        },
      ],
    };
    expect(PdeDatasetSchema.safeParse(badFlatTrunk2d).success).toBe(false);

    const unknownModelSpacetime = {
      ...structuredClone(valid1dSpacetime),
      samples: [
        {
          ...structuredClone(valid1dSpacetime.samples[0]),
          basisDecomposition: {
            ghost_model: {
              bias: 0.0,
              branchCoeffs: [0.5],
              relL2ByRank: [0.1],
            },
          },
        },
      ],
    };
    const resSt = PdeDatasetSchema.safeParse(unknownModelSpacetime);
    expect(resSt.success).toBe(false);
    if (!resSt.success) {
      expect(resSt.error.issues[0].message).toMatch(/ghost_model/);
    }
  });

  it('validates PdeManifestSchema cleanly', () => {
    const manifest = {
      generatedAt: '2026-12-24T00:00:00Z',
      problems: [
        {
          id: 'antiderivative_1d',
          file: 'antiderivative_1d.json',
          dimension: '1d',
          title: '1D Antiderivative',
          titleZh: '一維反導數算子',
          equation: "s'(x) = u(x)",
          description: 'Antiderivative operator',
          relatedPaperIds: ['lu2021deeponet'],
          modelCount: 3,
          sampleCount: 5,
        },
      ],
    };
    expect(PdeManifestSchema.safeParse(manifest).success).toBe(true);
  });
});

describe('vite.config.ts base path defaults', () => {
  it('defaults base to /neural-operator-zoo/ on build, / on serve, and respects VITE_BASE_PATH', async () => {
    const { default: viteConfig } = await import('../vite.config');
    const prev = process.env.VITE_BASE_PATH;
    try {
      delete process.env.VITE_BASE_PATH;
      expect(typeof viteConfig).toBe('function');
      if (typeof viteConfig === 'function') {
        const buildCfg = await viteConfig({ command: 'build', mode: 'production' });
        const serveCfg = await viteConfig({ command: 'serve', mode: 'development' });
        expect(buildCfg.base).toBe('/neural-operator-zoo/');
        expect(serveCfg.base).toBe('/');

        process.env.VITE_BASE_PATH = '/custom-subpath/';
        const overrideCfg = await viteConfig({ command: 'build', mode: 'production' });
        expect(overrideCfg.base).toBe('/custom-subpath/');
      }
    } finally {
      if (prev === undefined) {
        delete process.env.VITE_BASE_PATH;
      } else {
        process.env.VITE_BASE_PATH = prev;
      }
    }
  });
});

describe('BlueprintFamilySchema', () => {
  it('accepts interface_solver as a valid blueprint family', () => {
    expect(BLUEPRINT_FAMILIES).toContain('interface_solver');
    expect(BlueprintFamilySchema.parse('interface_solver')).toBe('interface_solver');
  });
});

