export interface GuidedReadingPath {
  id: string;
  labelZh: string;
  ariaLabel: string;
  descriptionZh: string;
  paperIds: readonly string[];
}

export const GUIDED_READING_PATHS: readonly GuidedReadingPath[] = [
  {
    id: 'starter',
    labelZh: '入門精選（5 篇）',
    ariaLabel: '入門精選（5 篇）',
    descriptionZh:
      '從通用逼近定理到 DeepONet、FNO、公平基準比較與 Nature Reviews Physics 全景綜述。',
    paperIds: [
      'chen1995universal',
      'lu2021deeponet',
      'li2021fno',
      'lu2022comprehensive',
      'azizzadenesheli2024survey',
    ],
  },
  {
    id: 'physics-nwidth',
    labelZh: '物理與 $n$-width 突破（6 篇）',
    ariaLabel: '物理與 n-width 突破（6 篇）',
    descriptionZh:
      '聚焦物理殘差、座標平移與非線性流形解碼、兩階段 QR 正交化、可分離前向微分與 RK4 時間積分。',
    paperIds: [
      'wang2021pideeponet',
      'hadorn2022shift',
      'seidman2022nomad',
      'lee2024twostep',
      'mandl2025separable',
      'nayak2025tideeponet',
    ],
  },
  {
    id: 'frontier-foundation',
    labelZh: '2024–2026 前沿基礎模型（6 篇）',
    ariaLabel: '2024–2026 前沿基礎模型（6 篇）',
    descriptionZh:
      '涵蓋多物理預訓練（MPP）、通用物理轉換器（UPT）、生成擴散 PDE、Poseidon、Transolver++ 與 Walrus。',
    paperIds: [
      'mccabe2024mpp',
      'alkin2024upt',
      'huang2024diffusionpde',
      'herde2024poseidon',
      'luo2025transolverpp',
      'mccabe2026walrus',
    ],
  },
  {
    id: 'interface-stokes',
    labelZh: '介面與 Stokes 算子專題（7 篇）',
    ariaLabel: '介面與 Stokes 算子專題（7 篇）',
    descriptionZh:
      '從 (d+1) 維擴增前驅（DCSNN、Stokes DCC-PINN）出發，貫穿子域分解（IONet）、可變介面（XI-DeepONet）、正交 ELM（ELM-IONet）、非平滑譜基底（WHNO）與潛在介面嵌入（φ-DeepONet）。',
    paperIds: [
      'hu2022dcsnn',
      'tseng2023stokesdccpinn',
      'wu2024ionet',
      'bi2024xideeponet',
      'cavallazzi2025whno',
      'li2026elmionet',
      'roy2026phideeponet',
    ],
  },
] as const;
