import type { Paper } from '../../types/corpus';

export type GeometryChoice = 'regular' | 'irregular' | 'any';
export type DataRegimeChoice = 'physics' | 'paired' | 'pretrain' | 'any';
export type ExtraNeedChoice =
  | 'uq'
  | 'multi'
  | 'nwidth'
  | 'interface'
  | 'standard';
export type InferenceScaleChoice = 'invariant' | 'fixed_fast' | 'any';

export interface WizardAnswers {
  geometry: GeometryChoice;
  dataRegime: DataRegimeChoice;
  extraNeed: ExtraNeedChoice;
  inferenceScale: InferenceScaleChoice;
}

export const DEFAULT_WIZARD_ANSWERS: WizardAnswers = {
  geometry: 'any',
  dataRegime: 'any',
  extraNeed: 'standard',
  inferenceScale: 'any',
};

export interface WizardOption<T extends string> {
  value: T;
  label: string;
}

export interface WizardQuestionSpec<K extends keyof WizardAnswers> {
  key: K;
  title: string;
  options: readonly WizardOption<WizardAnswers[K]>[];
}

export const WIZARD_QUESTIONS = [
  {
    key: 'geometry',
    title: '1. 幾何形狀',
    options: [
      { value: 'regular', label: '規則矩形網格' },
      { value: 'irregular', label: '不規則點雲或複雜 3D 幾何' },
      { value: 'any', label: '不限' },
    ],
  } satisfies WizardQuestionSpec<'geometry'>,
  {
    key: 'dataRegime',
    title: '2. 訓練資料與已知方程',
    options: [
      { value: 'physics', label: '資料稀缺但已知 PDE（物理約束）' },
      { value: 'paired', label: '充足成對模擬資料' },
      { value: 'pretrain', label: '需跨 PDE 預訓練少樣本遷移' },
      { value: 'any', label: '不限' },
    ],
  } satisfies WizardQuestionSpec<'dataRegime'>,
  {
    key: 'extraNeed',
    title: '3. 額外需求',
    options: [
      { value: 'uq', label: '需要不確定度量化（UQ）' },
      { value: 'multi', label: '需要多輸入函數' },
      { value: 'nwidth', label: '需突破遷移波 $n$-width 或長時域外推' },
      { value: 'interface', label: '含介面跳躍、高對比係數或不連續解' },
      { value: 'standard', label: '一般單輸入預測' },
    ],
  } satisfies WizardQuestionSpec<'extraNeed'>,
  {
    key: 'inferenceScale',
    title: '4. 推論網格與尺度',
    options: [
      { value: 'invariant', label: '需任意座標查詢或解析度無關' },
      { value: 'fixed_fast', label: '固定網格追求最高推論速度' },
      { value: 'any', label: '不限' },
    ],
  } satisfies WizardQuestionSpec<'inferenceScale'>,
] as const;

export interface WizardRecommendation {
  paper: Paper;
  score: number;
  matchReasons: string[];
}

const THEORY_OR_SURVEY_IDS = new Set([
  'chen1995universal',
  'lanthaler2022error',
  'deng2022approximation',
  'kovachki2023neural',
  'azizzadenesheli2024survey',
]);

const NWIDTH_OR_EXTRAPOLATION_CORE_IDS = new Set([
  'hadorn2022shift',
  'seidman2022nomad',
  'kontolati2024latent',
  'nayak2025tideeponet',
]);

const FAST_GRID_CORE_IDS = new Set([
  'li2021fno',
  'raonic2023cno',
  'lu2022comprehensive',
  'lee2024twostep',
  'diab2024udeeponet',
  'mandl2025separable',
  'luo2025transolverpp',
]);

function hasTagMatching(paper: Paper, pattern: RegExp): boolean {
  return paper.tags.some((tag) => pattern.test(tag));
}

/**
 * Deterministic transparent scorer over all corpus papers using verified
 * `matrixAttributes`, `track`, and `tags` metadata.
 */
export function recommendOperators(
  papers: Paper[],
  answers: WizardAnswers,
  topK = 3,
): WizardRecommendation[] {
  const scored: WizardRecommendation[] = papers.map((paper) => {
    const attrs = paper.matrixAttributes;
    let score = 0;
    const matchReasons: string[] = [];

    // Prefer concrete trainable architectures over pure theory/survey papers
    if (
      THEORY_OR_SURVEY_IDS.has(paper.id) ||
      hasTagMatching(paper, /^(survey|error-bounds|universal-approximation)$/i)
    ) {
      score -= 4.5;
    }

    // Penalize single-instance interface solver precursors so trainable neural
    // operators remain prioritized in Top 3 recommendations
    if (paper.architectureDiff.family === 'interface_solver') {
      score -= 3.5;
    }

    // Q1: Geometry
    if (answers.geometry === 'irregular') {
      if (attrs.complexGeometry === 'Native') {
        score += 4.5;
        matchReasons.push('原生支援不規則點雲／複雜幾何');
      } else if (attrs.complexGeometry === 'Moderate') {
        score += 1;
      } else {
        score -= 2.5;
      }

      if (
        paper.track === 'geometry-hybrid' ||
        hasTagMatching(
          paper,
          /3d|point cloud|mesh|graph|unstructured|sdf|physics-attention|supernode|dictionary/i,
        )
      ) {
        score += 1;
      }
    } else if (answers.geometry === 'regular') {
      const gridOriented =
        attrs.complexGeometry === 'Limited' ||
        /FFT|Fourier|規則網格|均勻|2D 網格|U-Net|Spectral|Swin|AViT|Patch/i.test(
          `${attrs.inputRepresentation} ${attrs.complexity} ${paper.tags.join(' ')}`,
        );
      if (gridOriented) {
        score += 3.5;
        matchReasons.push('針對規則網格具備高效頻域／卷積／視窗歸納偏置');
      } else if (attrs.complexGeometry === 'Moderate') {
        score += 1.5;
        matchReasons.push('相容規則網格與參數化場');
      } else {
        score += 0.5;
      }
    }

    // Q2: Data regime & known PDE
    if (answers.dataRegime === 'physics') {
      if (attrs.physicsInformed) {
        score += 5.5;
        matchReasons.push('內建物理殘差／變分約束，適合資料稀缺情境');
      } else {
        score -= 1.5;
      }
      if (attrs.dataRequirement === 'Low / Zero interior') {
        score += 2;
        matchReasons.push('極低或零內部標註資料需求');
      }
      if (paper.track === 'physics-weak') {
        score += 1.5;
      }
    } else if (answers.dataRegime === 'pretrain') {
      if (attrs.dataRequirement === 'Pretrain + Few-shot') {
        score += 6;
        matchReasons.push('支援跨 PDE 預訓練與少樣本快速遷移');
      } else if (
        hasTagMatching(
          paper,
          /foundation-model|transfer-learning|in-context-learning|multi-physics-pretraining/i,
        )
      ) {
        score += 4.5;
        matchReasons.push('具備預訓練遷移或跨任務泛化能力');
      } else {
        score -= 1.5;
      }
    } else if (answers.dataRegime === 'paired') {
      if (
        attrs.dataRequirement === 'Medium' ||
        attrs.dataRequirement === 'High'
      ) {
        score += 2.5;
        matchReasons.push('適合以成對模擬資料端對端訓練');
      }
      if (
        !attrs.physicsInformed &&
        attrs.dataRequirement !== 'Pretrain + Few-shot'
      ) {
        score += 1;
      }
    }

    // Q3: Extra requirement
    if (answers.extraNeed === 'uq') {
      if (attrs.uqSupport) {
        score += 6.5;
        matchReasons.push('原生支援不確定度量化（UQ）與信賴區間／後驗估計');
      } else {
        score -= 2.5;
      }
      if (paper.track === 'multi-uq') {
        score += 1;
      }
      if (
        hasTagMatching(
          paper,
          /uncertainty-quantification|conformal-prediction|bayesian-deeponet|deep-ensemble/i,
        )
      ) {
        score += 0.5;
      }
    } else if (answers.extraNeed === 'multi') {
      if (attrs.multiInput) {
        score += 5.5;
        matchReasons.push('原生支援多輸入函數、邊界條件或異質場耦合');
      } else {
        score -= 2;
      }
    } else if (answers.extraNeed === 'nwidth') {
      if (NWIDTH_OR_EXTRAPOLATION_CORE_IDS.has(paper.id)) {
        score += 6.5;
        matchReasons.push(
          paper.id === 'nayak2025tideeponet'
            ? '內嵌 RK4 顯式時間積分算子，專攻長時域外推穩定性'
            : '以非線性流形／座標變換突破線性 Kolmogorov $n$-width 瓶頸',
        );
      } else if (
        paper.track === 'basis-nwidth' ||
        hasTagMatching(
          paper,
          /kolmogorov|n-width|nonlinear|time-integration|long-term-extrapolation|shift/i,
        )
      ) {
        score += 3.5;
        matchReasons.push('強化基底表達力並緩解線性截斷與外推誤差');
      } else {
        score -= 1;
      }
    } else if (answers.extraNeed === 'interface') {
      if (
        paper.track === 'interface-problems' &&
        paper.architectureDiff.family !== 'interface_solver'
      ) {
        score += 6.5;
        matchReasons.push('專為介面跳躍、高對比係數與不連續解設計之算子架構');
      } else if (
        hasTagMatching(paper, /interface|discontinu|jump|level-set/i)
      ) {
        score += 2.0;
      } else {
        score -= 1.5;
      }
    } else if (answers.extraNeed === 'standard') {
      if (!attrs.uqSupport && !attrs.multiInput) {
        score += 0.5;
      }
    }

    // Q4: Inference grid & scale
    if (answers.inferenceScale === 'invariant') {
      if (attrs.discretizationInvariant === 'Yes') {
        score += 4.5;
        matchReasons.push('完全解析度無關（支援零樣本超解析度與任意離散化）');
      } else if (attrs.discretizationInvariant === 'Query-only') {
        score += 3;
        matchReasons.push('支援連續任意座標點查詢輸出');
      } else if (attrs.discretizationInvariant === 'Token-based') {
        score += 2;
        matchReasons.push('支援彈性網格點數 Token／切片推論');
      } else {
        score -= 1.5;
      }
    } else if (answers.inferenceScale === 'fixed_fast') {
      const isFastGrid =
        FAST_GRID_CORE_IDS.has(paper.id) ||
        /N log N|FFT|POD|QR|Separable|U-Net|RBF-KAN|毫秒/i.test(
          `${attrs.complexity} ${paper.tags.join(' ')}`,
        );
      if (isFastGrid) {
        score += 4;
        matchReasons.push('具備低延遲推論或準線性計算複雜度');
      } else if (attrs.complexGeometry === 'Limited') {
        score += 1.5;
      }
    }

    // Ensure at least one transparent attribute summary reason if all choices are "any/standard"
    if (matchReasons.length === 0) {
      if (attrs.discretizationInvariant === 'Yes') {
        matchReasons.push('完全解析度無關算子架構');
      } else if (attrs.complexGeometry === 'Native') {
        matchReasons.push('原生支援複雜幾何與非結構化網格');
      } else if (attrs.physicsInformed) {
        matchReasons.push('支援物理殘差約束訓練');
      } else {
        matchReasons.push('通用算子學習代表基準架構');
      }
    }

    return {
      paper,
      score,
      matchReasons: matchReasons.slice(0, 3),
    };
  });

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (b.matchReasons.length !== a.matchReasons.length) {
      return b.matchReasons.length - a.matchReasons.length;
    }
    const aCode = a.paper.links.code ? 1 : 0;
    const bCode = b.paper.links.code ? 1 : 0;
    if (bCode !== aCode) return bCode - aCode;
    if (b.paper.year !== a.paper.year) return b.paper.year - a.paper.year;
    return a.paper.id.localeCompare(b.paper.id, 'en');
  });

  return scored.slice(0, topK);
}
