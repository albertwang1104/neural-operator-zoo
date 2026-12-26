import { useId, type KeyboardEvent } from 'react';
import {
  ArrowLeftRight,
  CheckCircle2,
  Cpu,
  Scale,
  AlertTriangle,
} from 'lucide-react';
import { KaTeXBlock, MathText } from '../math/KaTeXMath';
import type {
  BlueprintFamily,
  DeeponetContrast,
  Paper,
} from '../../types/corpus';
import {
  SVG_TEXT_HALO_PROPS,
  renderHtmlMathSpans,
  renderSvgMathSpans,
} from './svgMathText';

export type NonDeepONetFamily = Exclude<BlueprintFamily, 'deeponet'>;

export interface NonDeepONetBlueprintProps {
  family: NonDeepONetFamily;
  paper: Paper;
  trackColor: string;
  selectedModule: string | null;
  onSelectModule: (moduleId: string) => void;
  hoveredModule?: string | null;
  onHoverModule?: (moduleId: string | null) => void;
  compact?: boolean;
}

export interface BlueprintModuleSpec {
  id: string;
  enTitle: string;
  zhTitle: string;
  subLabel: string;
  roleBadge: string;
  explanation: string;
  equation: string;
  box: { x: number; y: number; w: number; h: number };
}

export interface NonDeepONetSchematicSpec {
  family: NonDeepONetFamily;
  title: string;
  subtitle: string;
  viewBox: string;
  modules: BlueprintModuleSpec[];
}

export const NON_DEEPONET_SCHEMATICS: Record<
  NonDeepONetFamily,
  NonDeepONetSchematicSpec
> = {
  fno: {
    family: 'fno',
    title: 'Fourier Neural Operator (FNO)',
    subtitle: '頻域譜卷積積分算子 · Spectral Kernel Integral Architecture',
    viewBox: '0 0 820 310',
    modules: [
      {
        id: 'lifting',
        enTitle: 'Lifting P',
        zhTitle: '升維投影層',
        subLabel: 'v₀(x) = P(a(x))',
        roleBadge: 'Channel Lifting',
        explanation:
          '逐點線性或淺層 MLP 映射 $P$ 將輸入場 $a(x)$ 與座標 $x$ 升維至高維隱空間通道 $v_0(x) \\in \\mathbb{R}^{d_v}$，為後續多層頻域濾波提供表徵寬度。',
        equation: 'v_0(x) = P\\big(a(x), x\\big) \\in \\mathbb{R}^{d_v}',
        box: { x: 16, y: 108, w: 124, h: 86 },
      },
      {
        id: 'fft',
        enTitle: 'FFT ℱ',
        zhTitle: '正向快速傅立葉變換',
        subLabel: 'ℱ(vₜ)(k)',
        roleBadge: 'Frequency Transform',
        explanation:
          '在均勻週期網格上以 $O(N \\log N)$ 複雜度將隱空間場 $v_t(x)$ 映射至頻域，並僅保留低頻截斷模態 $|k| \\le k_{\\max}$。',
        equation:
          '(\\mathcal{F} v_t)(k) = \\int_{\\mathbb{T}^d} v_t(x)\\, e^{-2\\pi i \\langle x, k \\rangle}\\, \\mathrm{d}x, \\quad |k| \\le k_{\\max}',
        box: { x: 182, y: 54, w: 116, h: 76 },
      },
      {
        id: 'spectral_conv',
        enTitle: 'Spectral Conv R_{φ}',
        zhTitle: '頻域譜卷積濾波',
        subLabel: 'R_{φ} · (ℱvₜ)',
        roleBadge: 'Global Kernel',
        explanation:
          '於截斷頻域模態上直接以複數權重張量 $R_\\phi \\in \\mathbb{C}^{k_{\\max} \\times d_v \\times d_v}$ 進行逐頻率線性乘積，等價於全域卷積積分核，且參數量與網格解析度無關。',
        equation:
          '\\big(R_\\phi \\cdot (\\mathcal{F} v_t)\\big)_k = \\sum_{j=1}^{d_v} R_{\\phi, k, i, j}\\, (\\mathcal{F} v_t)_{k, j}',
        box: { x: 326, y: 54, w: 142, h: 76 },
      },
      {
        id: 'ifft',
        enTitle: 'IFFT ℱ⁻¹',
        zhTitle: '逆向傅立葉變換',
        subLabel: 'ℱ⁻¹(R_{φ} · ℱvₜ)',
        roleBadge: 'Spatial Reconstruction',
        explanation:
          '將頻域濾波結果透過逆向快速傅立葉變換 $\\mathcal{F}^{-1}$ 映射回物理空間，與局部殘差路徑相加後套用非線性激活函數 $\\sigma$。',
        equation:
          '(\\mathcal{K}_\\phi v_t)(x) = \\mathcal{F}^{-1}\\!\\big(R_\\phi \\cdot (\\mathcal{F} v_t)\\big)(x)',
        box: { x: 496, y: 54, w: 116, h: 76 },
      },
      {
        id: 'local_skip',
        enTitle: 'Local Skip W',
        zhTitle: '局部線性殘差分支',
        subLabel: 'W vₜ(x) (Pointwise 1×1)',
        roleBadge: 'High-Freq Bypass',
        explanation:
          '物理空間逐點線性變換 $W v_t(x)$（相當於 $1\\times 1$ 卷積），補償頻域截斷 $k > k_{\\max}$ 遺失的高頻細節與非週期邊界成分。',
        equation:
          'v_{t+1}(x) = \\sigma\\!\\Big(W v_t(x) + \\mathcal{F}^{-1}\\!\\big(R_\\phi \\cdot (\\mathcal{F} v_t)\\big)(x)\\Big)',
        box: { x: 286, y: 184, w: 234, h: 74 },
      },
      {
        id: 'projection',
        enTitle: 'Projection Q',
        zhTitle: '降維解場投影',
        subLabel: 'u(x) = Q(v_{T}(x))',
        roleBadge: 'Readout Head',
        explanation:
          '將經過 $T$ 層傅立葉層迭代的最終隱場 $v_T(x)$ 透過逐點 MLP $Q$ 投影回目標物理場 $u(x)$。',
        equation: 'u(x) = Q\\big(v_T(x)\\big)',
        box: { x: 694, y: 108, w: 110, h: 86 },
      },
    ],
  },
  gno: {
    family: 'gno',
    title: 'Graph Neural Operator (GNO / GKN)',
    subtitle: '物理空間圖訊息傳遞積分核 · Spatial Kernel Integral Architecture',
    viewBox: '0 0 820 295',
    modules: [
      {
        id: 'graph_build',
        enTitle: 'Spatial Graph',
        zhTitle: '空間鄰域圖建構',
        subLabel: 'Nᵣ(x) = {y : ‖x−y‖ ≤ r}',
        roleBadge: 'Mesh / Point Cloud',
        explanation:
          '於任意非結構網格或點雲上依截斷半徑 $r$（或 $k$-NN）建構空間圖 $G=(V, E)$，原生支援複雜幾何與變動採樣點數，無需規則網格假設。',
        equation:
          'E_r = \\big\\{(x, y) \\in V \\times V : \\|x - y\\|_2 \\le r\\big\\}, \\quad N_r(x) = \\{y : (x,y) \\in E_r\\}',
        box: { x: 18, y: 94, w: 168, h: 104 },
      },
      {
        id: 'edge_kernel',
        enTitle: 'Edge Kernel κ_{φ}',
        zhTitle: '邊核函數網路',
        subLabel: 'κ_{φ}(x, y, a(x), a(y))',
        roleBadge: 'Learned Green Kernel',
        explanation:
          '以共享參數的核網路 $\\kappa_\\phi$ 將成對座標與輸入係數 $(x, y, a(x), a(y))$ 映射為矩陣值積分核權重，近似與輸入場相依的非局部格林函數。',
        equation:
          '\\kappa_\\phi(x, y) = \\operatorname{MLP}_\\phi\\big(x,\\, y,\\, a(x),\\, a(y)\\big) \\in \\mathbb{R}^{d_v \\times d_v}',
        box: { x: 234, y: 94, w: 170, h: 104 },
      },
      {
        id: 'message_passing',
        enTitle: 'Integral Aggregation',
        zhTitle: '訊息傳遞積分聚合',
        subLabel: '1/|Nᵣ(x)| ∑ κ_{φ} vₜ(y)',
        roleBadge: 'Nyström Quadrature',
        explanation:
          '透過 Nyström 離散求積對鄰居節點訊息加權平均，將連續域上的積分算子 $\\int_{B_r(x)} \\kappa_\\phi(x,y) v_t(y)\\,\\mathrm{d}y$ 近似為圖訊息傳遞聚合。',
        equation:
          '(\\mathcal{K}_\\phi v_t)(x) \\approx \\frac{1}{|N_r(x)|}\\sum_{y \\in N_r(x)} \\kappa_\\phi\\big(x, y, a(x), a(y)\\big)\\, v_t(y)',
        box: { x: 432, y: 94, w: 178, h: 104 },
      },
      {
        id: 'node_update',
        enTitle: 'Node Update & Q',
        zhTitle: '節點狀態更新與輸出',
        subLabel: 'σ(W vₜ + Agg) → Q',
        roleBadge: 'Residual Update',
        explanation:
          '結合局部線性殘差 $W v_t(x)$ 與非局部積分聚合結果並施加激活函數 $\\sigma$，經 $T$ 層迭代後以投影網路 $Q$ 輸出節點解場 $u(x)$。',
        equation:
          'v_{t+1}(x) = \\sigma\\!\\left(W v_t(x) + (\\mathcal{K}_\\phi v_t)(x)\\right), \\quad u(x) = Q v_T(x) + q',
        box: { x: 638, y: 94, w: 150, h: 104 },
      },
    ],
  },
  cno: {
    family: 'cno',
    title: 'Convolutional Neural Operator (CNO)',
    subtitle: '帶限函數空間防混疊多尺度 U-Net · Bandlimited ReNO Architecture',
    viewBox: '0 0 820 315',
    modules: [
      {
        id: 'cno_lifting',
        enTitle: 'Lifting P',
        zhTitle: '帶限升維層',
        subLabel: 'P: B_{w} → B_{w}^{dᵥ}',
        roleBadge: 'Bandlimited Input',
        explanation:
          '將滿足 Nyquist 採樣條件的帶限輸入函數 $u \\in \\mathcal{B}_w$ 透過局部卷積投影至多通道帶限隱空間，天然保有空間平移等變性。',
        equation: 'v_0 = P(u) \\in \\mathcal{B}_w(D; \\mathbb{R}^{d_v})',
        box: { x: 16, y: 116, w: 122, h: 90 },
      },
      {
        id: 'cno_skip',
        enTitle: 'Skip Invariants ℐ_{l}',
        zhTitle: '多尺度不變跳躍連接',
        subLabel: 'Bandlimited Skip Residual',
        roleBadge: 'Multi-Scale Bridge',
        explanation:
          '在編碼器與解碼器的對應尺度間傳遞帶限不變特徵，保留高解析度局部梯度、邊界條件與間斷面細節。',
        equation:
          'v^{\\text{dec}}_l = \\operatorname{Concat}\\!\\big(\\mathcal{I}_l(v^{\\text{enc}}_l),\\, \\mathcal{U}_l(v^{\\text{dec}}_{l+1})\\big)',
        box: { x: 214, y: 28, w: 392, h: 58 },
      },
      {
        id: 'cno_encoder_decoder',
        enTitle: 'Up/Down ResNet',
        zhTitle: '帶限多尺度編碼－解碼',
        subLabel: '𝒟 / 𝒰 + Conv 𝒦_{w}',
        roleBadge: 'U-Net Hierarchy',
        explanation:
          '透過帶限降採樣 $\\mathcal{D}$ 與升採樣 $\\mathcal{U}$ 結合多尺度 ResNet 卷積核 $\\mathcal{K}_w$，在物理空間同時捕捉大尺度流場與局部尖銳梯度。',
        equation:
          'v_{l+1} = \\mathcal{P}_l \\circ \\mathcal{D}_{\\overline{w}_l, w_l} \\circ \\sigma \\circ \\mathcal{U}_{w_l, \\overline{w}_l} \\circ \\mathcal{K}_{w_l}(v_l)',
        box: { x: 174, y: 116, w: 224, h: 90 },
      },
      {
        id: 'cno_antialias',
        enTitle: 'Anti-Aliased σ',
        zhTitle: '防混疊濾波激活層',
        subLabel: '𝒟(w̄→w) ∘ σ ∘ 𝒰(w→w̄)',
        roleBadge: 'ReNO Equivalence',
        explanation:
          '先上採樣至高帶寬 $\\overline{w}$ 再執行非線性激活 $\\sigma$，隨後以低通濾波（如 Kaiser 視窗）降回原帶寬 $w$，嚴格避免高頻混疊並維持連續－離散等價性（ReNO）。',
        equation:
          '\\widetilde{\\sigma}_w(v) = \\mathcal{D}_{\\overline{w}, w}\\!\\left(\\sigma\\big(\\mathcal{U}_{w, \\overline{w}}(v)\\big)\\right)',
        box: { x: 432, y: 116, w: 218, h: 90 },
      },
      {
        id: 'cno_projection',
        enTitle: 'Projection Q',
        zhTitle: '帶限輸出投影',
        subLabel: 'u = Q(v_{L})',
        roleBadge: 'Field Readout',
        explanation:
          '將解碼器輸出的多通道帶限張量投影為目標物理場，確保整體算子在連續函數空間與離散張量間具有一對一無混疊對應。',
        equation:
          '\\mathcal{G} = Q \\circ \\mathcal{L}_L \\circ \\dots \\circ \\mathcal{L}_1 \\circ P',
        box: { x: 686, y: 116, w: 118, h: 90 },
      },
    ],
  },
  transformer: {
    family: 'transformer',
    title: 'Transformer Neural Operators (OFormer / GNOT / Transolver)',
    subtitle: '線性／交叉／物理切片注意力算子 · Token & Slice Attention Architecture',
    viewBox: '0 0 820 300',
    modules: [
      {
        id: 'tokenization',
        enTitle: 'Tokenization',
        zhTitle: '輸入與幾何 Token 化',
        subLabel: 'x ∈ ℝᴺˣᶜ · Mesh / Cloud',
        roleBadge: 'Geometry Agnostic',
        explanation:
          '將不規則網格、點雲座標、局部物理場與多模態邊界條件編碼為置換等變的 Token 序列 $\\mathbf{x} \\in \\mathbb{R}^{N\\times C}$，無需固定感測點索引或規則網格。',
        equation:
          '\\mathbf{x}^0 = \\operatorname{Embed}\\big(\\{(p_i, a(p_i))\\}_{i=1}^{N}\\big) \\in \\mathbb{R}^{N \\times C}',
        box: { x: 16, y: 102, w: 168, h: 98 },
      },
      {
        id: 'physics_attention',
        enTitle: 'Operator Attention',
        zhTitle: '線性／交叉／物理切片注意力',
        subLabel: 'N → M Slices → Attn → N',
        roleBadge: 'O(NMC) / Linear Kernel',
        explanation:
          '透過線性 Galerkin 注意力、異質交叉注意力（GNOT）或物理狀態軟切片（Transolver：$N$ 網格點聚合成 $M \\ll N$ 物理 Token），將二次注意力降至線性複雜度並等價於積分核逼近。',
        equation:
          '\\mathbf{z}_j = \\frac{\\sum_{i=1}^{N} w_{ij}\\,\\mathbf{x}_i}{\\sum_{i=1}^{N} w_{ij}}, \\quad \\mathbf{z}^{\\prime} = \\operatorname{Attn}(\\mathbf{z}), \\quad \\hat{\\mathbf{x}}_i = \\sum_{j=1}^{M} w_{ij}\\,\\mathbf{z}^{\\prime}_j',
        box: { x: 232, y: 92, w: 184, h: 116 },
      },
      {
        id: 'ffn_operator',
        enTitle: 'FFN Operator Block',
        zhTitle: '前饋算子與殘差更新',
        subLabel: 'LN + MLP / MoE Gating',
        roleBadge: 'Nonlinear Mixing',
        explanation:
          '於每個注意力子層後結合 LayerNorm、殘差連接與前饋網路（或 GNOT 之幾何專家混合 MoE），逐層深化非線性算子表徵能力。',
        equation:
          '\\mathbf{x}^{l} = \\operatorname{FFN}\\!\\big(\\operatorname{LN}(\\hat{\\mathbf{x}}^{l})\\big) + \\hat{\\mathbf{x}}^{l}',
        box: { x: 446, y: 92, w: 158, h: 116 },
      },
      {
        id: 'coord_decoding',
        enTitle: 'Coordinate Decode',
        zhTitle: '查詢座標解碼／反切片',
        subLabel: 'CrossAttn(y) / De-Slice',
        roleBadge: 'Continuous Readout',
        explanation:
          '以查詢座標 $y$ 執行交叉注意力（OFormer/GNOT）或將物理切片反投影回網格節點（Transolver），輸出任意目標座標之連續解場預測。',
        equation:
          '\\hat{u}(y) = \\operatorname{Dec}\\!\\big(y,\\, \\mathbf{x}^{L}\\big)',
        box: { x: 642, y: 102, w: 162, h: 98 },
      },
    ],
  },
  foundation: {
    family: 'foundation',
    title: 'Foundation Neural Operators (ICON / DPOT / Poseidon / PROSE)',
    subtitle: '多 PDE 預訓練與情境式通用算子基礎模型 · Multi-PDE Foundation Paradigm',
    viewBox: '0 0 820 295',
    modules: [
      {
        id: 'task_prompts',
        enTitle: 'Multi-PDE Prompts',
        zhTitle: '多 PDE 任務提示與預訓練 Token',
        subLabel: '{(cⱼ, vⱼ)} / Equation / Frames',
        roleBadge: 'In-Context & Multimodal',
        explanation:
          '將多類 PDE 的範例條件－解對 $\\{(c_j, v_j)\\}_{j=1}^K$（ICON）、符號方程樹（PROSE）或多時刻流場快照（DPOT / Poseidon）統一編碼為通用 Token 序列。',
        equation:
          '\\mathcal{P} = \\operatorname{Tokenize}\\!\\big(\\{(c_j, v_j)\\}_{j=1}^{K} \\cup \\{c_q,\\, \\text{PDE spec}\\}\\big)',
        box: { x: 20, y: 90, w: 212, h: 114 },
      },
      {
        id: 'unified_backbone',
        enTitle: 'Unified Operator Backbone',
        zhTitle: '統一基礎算子骨幹',
        subLabel: 'Autoregressive / Multimodal / Semigroup',
        roleBadge: 'Pretrained Backbone',
        explanation:
          '跨大量 PDE 家族預訓練的統一骨幹（如自迴歸去噪傅立葉注意力 DPOT、時間條件半群多尺度 Swin Transformer scOT，或雙模態 Transformer），習得可遷移的通用物理動力學先驗。',
        equation:
          '\\mathbf{H} = \\operatorname{Backbone}_\\Theta\\!\\big(\\mathcal{P};\\, \\Delta t\\big), \\quad \\Theta \\text{ pretrained across PDE families}',
        box: { x: 274, y: 66, w: 272, h: 158 },
      },
      {
        id: 'readout',
        enTitle: 'Target PDE Readout',
        zhTitle: '零樣本／少樣本目標 PDE 推論',
        subLabel: 'Zero-Shot / Few-Shot Transfer',
        roleBadge: 'Meta-Operator Transfer',
        explanation:
          '面對未見過的新 PDE 或新邊界條件，透過情境推論（零梯度更新）或極少樣本微調快速輸出目標查詢解 $\\hat{v}_q(y)$，突破單一方程單一模型的訓練範式。',
        equation:
          '\\hat{v}_q(y) = \\operatorname{Readout}_\\Theta\\!\\big(y,\\, \\mathbf{H}\\big)',
        box: { x: 588, y: 90, w: 212, h: 114 },
      },
    ],
  },
  interface_solver: {
    family: 'interface_solver',
    title: 'Interface Neural Solvers (DCSNN / Stokes DCC-PINN / I-PINNs / Hybrid NN-MAC)',
    subtitle: '單實例介面不連續與尖點求解前驅 · Single-Instance Interface Solver Precursor',
    viewBox: '0 0 820 310',
    modules: [
      {
        id: 'coord_interface',
        enTitle: 'Coords & Interface',
        zhTitle: '空間座標與介面幾何',
        subLabel: 'x ∈ Ω±, ϕ(x) = 0',
        roleBadge: 'Domain & Interface',
        explanation:
          '給定單一偏微分方程實例之空間配點 $\\mathbf{x} \\in \\Omega^+ \\cup \\Omega^-$ 與內部介面 $\\Gamma = \\{\\phi(\\mathbf{x})=0\\}$，係數 $\\alpha(\\mathbf{x})$ 或黏度 $\\mu(\\mathbf{x})$ 在跨過 $\\Gamma$ 時出現強間斷。',
        equation:
          '\\Omega = \\Omega^+ \\cup \\Omega^- \\cup \\Gamma, \\quad \\Gamma = \\{\\mathbf{x} \\in \\Omega : \\phi(\\mathbf{x}) = 0\\}',
        box: { x: 16, y: 108, w: 146, h: 88 },
      },
      {
        id: 'augmentation',
        enTitle: 'Discontinuity Lift z',
        zhTitle: '不連續與尖點特徵擴增',
        subLabel: 'z(x) ∈ {I_{Ω}, |ϕ|, σ_{m}}',
        roleBadge: 'Feature Augmentation',
        explanation:
          '將座標升維至 $(d+1)$ 維擴增空間：以指示函數 $I_{\\Omega^+}(\\mathbf{x})$ 捕捉強跳躍（如 $[u]_\\Gamma$ 或壓強 $[p]_\\Gamma$），以尖點特徵 $|\\phi(\\mathbf{x})|$ 捕捉連續但導數間斷之速度尖點，或於 I-PINNs 依子域切換激活函數 $\\sigma_m$。',
        equation:
          'z(\\mathbf{x}) \\in \\big\\{ I_{\\Omega^+}(\\mathbf{x}),\\; |\\phi(\\mathbf{x})|,\\; \\sigma_m(\\mathbf{x}) \\big\\}, \\quad \\tilde{\\mathbf{x}} = \\big(\\mathbf{x},\\, z(\\mathbf{x})\\big) \\in \\mathbb{R}^{d+1}',
        box: { x: 198, y: 58, w: 192, h: 82 },
      },
      {
        id: 'subnetworks',
        enTitle: 'Augmented Sub-Nets',
        zhTitle: '單域擴增或雙場子網路',
        subLabel: '𝒩_{u}(x,|ϕ|), 𝒩_{p}(x,I_{Ω})',
        roleBadge: 'Instance Network',
        explanation:
          '透過單一擴增網路（DCSNN）或針對速度與壓強分離擴增之雙場子網路（Stokes DCC-PINN），在單一架構中同時表徵跨介面解值跳躍與導數尖點，克服平滑 MLP 之 Gibbs 震盪。',
        equation:
          'u_\\theta(\\mathbf{x}) = \\mathcal{N}_u\\big(\\mathbf{x}, |\\phi(\\mathbf{x})|\\big), \\quad p_\\theta(\\mathbf{x}) = \\mathcal{N}_p\\big(\\mathbf{x}, I_{\\Omega^+}(\\mathbf{x})\\big)',
        box: { x: 422, y: 58, w: 188, h: 82 },
      },
      {
        id: 'jump_coupling',
        enTitle: 'Jump & Traction',
        zhTitle: '介面跳躍與應力平衡',
        subLabel: '[u]_{Γ}, [α∂ₙu]_{Γ}, [σ·n]_{Γ}',
        roleBadge: 'Interface Conditions',
        explanation:
          '於介面配點 $\\Gamma$ 上以殘差懲罰或奇異分解精確耦合解值跳躍 $[u]_\\Gamma$、通量跳躍 $[\\alpha\\partial_n u]_\\Gamma$，以及 Stokes 介面之表面張力應力跳躍 $[\\boldsymbol{\\sigma}\\cdot\\mathbf{n}]_\\Gamma = -\\mathbf{f}_\\Gamma$。',
        equation:
          '\\mathcal{L}_{\\Gamma} = \\big\\|[u]_\\Gamma - w\\big\\|_{L^2(\\Gamma)}^2 + \\big\\|[\\alpha \\partial_n u]_\\Gamma - q\\big\\|_{L^2(\\Gamma)}^2 + \\big\\|[\\boldsymbol{\\sigma}\\cdot\\mathbf{n}]_\\Gamma + \\mathbf{f}_\\Gamma\\big\\|_{L^2(\\Gamma)}^2',
        box: { x: 198, y: 176, w: 192, h: 82 },
      },
      {
        id: 'pde_solver',
        enTitle: 'PDE Loss / MAC',
        zhTitle: '子域殘差或混合正則求解',
        subLabel: 'ℒ_{PDE}(Ω±) / Hybrid MAC',
        roleBadge: 'Physics / Hybrid Solve',
        explanation:
          '在子域 $\\Omega^\\pm$ 內極小化強形式 PDE 殘差與邊界損失，或如 Hybrid NN-MAC 將奇異跳躍交由神經網路學習，再以交錯網格 MAC／Uzawa 求解正則 Stokes 系統以嚴格滿足 $\\nabla\\cdot\\mathbf{u}=0$。',
        equation:
          '\\mathcal{L}_{\\text{total}}(\\theta) = \\mathcal{L}_{\\text{PDE}}(\\Omega^\\pm) + \\lambda_\\Gamma \\mathcal{L}_\\Gamma + \\lambda_{\\text{BC}} \\mathcal{L}_{\\text{BC}}, \\quad \\mathbf{u} = \\mathbf{u}_{\\text{NN}}^{\\text{sing}} + \\mathbf{u}_{\\text{MAC}}^{\\text{reg}}',
        box: { x: 422, y: 176, w: 188, h: 82 },
      },
      {
        id: 'operator_bridge',
        enTitle: 'Operator Bridge 𝒢',
        zhTitle: '算子化延伸介面',
        subLabel: '𝒢:(ϕ,f) ↦ (u,p)',
        roleBadge: 'Path to Operators',
        explanation:
          '單實例前驅每次更換源項 $f$、係數 $\\alpha$ 或介面 $\\phi$ 皆須重新訓練權重 $\\theta$；將擴增特徵 $z(\\mathbf{x})$ 接入 Trunk 並引入 Branch 函數編碼器，即演化為 IONet、XI-DeepONet 與 ELM-IONet 等介面神經算子。',
        equation:
          '\\mathcal{G}_\\theta\\big(\\phi, f, \\alpha\\big)(\\mathbf{x}) = \\sum_{k=1}^{p} b_k\\big(\\phi, f, \\alpha\\big)\\, \\tau_k\\big(\\mathbf{x}, z(\\mathbf{x})\\big)',
        box: { x: 654, y: 108, w: 150, h: 88 },
      },
    ],
  },
};

export function DeeponetContrastPanel({
  paper,
  contrast,
  trackColor,
  compact = false,
}: {
  paper: Paper;
  contrast: DeeponetContrast;
  trackColor: string;
  compact?: boolean;
}) {
  return (
    <div
      data-testid="deeponet-contrast-panel"
      className="border-t border-hairline pt-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <div className="flex items-center gap-2">
          <ArrowLeftRight
            className="h-4 w-4 shrink-0"
            style={{ color: trackColor }}
            aria-hidden="true"
          />
          <h4 className="font-editorial text-base font-semibold text-ink">
            與 DeepONet Branch–Trunk 範式結構化對照
          </h4>
        </div>
        <span className="text-[13px] text-ink-muted">
          {paper.shortName} vs. DeepONet
        </span>
      </div>

      {/* Core 3 Paradigm Dimensions */}
      <dl
        className={`grid gap-3 ${
          compact ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-3'
        }`}
      >
        <div className="rounded-lg bg-subtle/60 p-3.5">
          <dt className="text-[13px] font-semibold text-ink-muted">
            範式差異 · Paradigm
          </dt>
          <dd className="mt-1.5 text-sm leading-relaxed text-ink-secondary">
            <MathText text={contrast.paradigm} />
          </dd>
        </div>

        <div className="rounded-lg bg-subtle/60 p-3.5">
          <dt className="text-[13px] font-semibold text-ink-muted">
            輸入表示 · Input Handling
          </dt>
          <dd className="mt-1.5 text-sm leading-relaxed text-ink-secondary">
            <MathText text={contrast.inputHandling} />
          </dd>
        </div>

        <div className="rounded-lg bg-subtle/60 p-3.5">
          <dt className="text-[13px] font-semibold text-ink-muted">
            離散無關性 · Discretization
          </dt>
          <dd className="mt-1.5 text-sm leading-relaxed text-ink-secondary">
            <MathText text={contrast.discretization} />
          </dd>
        </div>
      </dl>

      {/* Strengths vs Tradeoffs */}
      <div
        className={`mt-3 grid gap-3 ${
          compact ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'
        }`}
      >
        <div className="rounded-lg bg-emerald-500/6 p-3.5">
          <div className="flex items-center gap-1.5 text-[13px] font-semibold text-emerald-800 dark:text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            相較 DeepONet 的優勢
          </div>
          <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-ink-secondary">
            {contrast.strengthsVsDeepONet.map((item, idx) => (
              <li key={idx} className="flex gap-2">
                <span
                  className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-600 dark:bg-emerald-400"
                  aria-hidden="true"
                />
                <span>
                  <MathText text={item} />
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-lg bg-amber-500/6 p-3.5">
          <div className="flex items-center gap-1.5 text-[13px] font-semibold text-amber-800 dark:text-amber-300">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            權衡與限制（Trade-offs）
          </div>
          <ul className="mt-2 space-y-1.5 text-sm leading-relaxed text-ink-secondary">
            {contrast.tradeoffsVsDeepONet.map((item, idx) => (
              <li key={idx} className="flex gap-2">
                <span
                  className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600 dark:bg-amber-400"
                  aria-hidden="true"
                />
                <span>
                  <MathText text={item} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

function renderFamilyDecorations(
  family: NonDeepONetFamily,
  trackColor: string,
  arrowAccentId: string,
  arrowNeutralId: string,
) {
  switch (family) {
    case 'fno':
      return (
        <>
          {/* Fourier Layer x T frame */}
          <rect
            x="164"
            y="26"
            width="512"
            height="252"
            rx="12"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.45"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x="178"
            y="44"
            fill={trackColor}
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            FOURIER INTEGRAL LAYER × T (vₜ → vₜ₊₁)
          </text>

          {/* Paths: lifting -> fft & local_skip */}
          <path
            d="M 140 151 L 156 151 L 156 92 L 176 92"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 156 151 L 156 221 L 280 221"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.6"
            markerEnd={`url(#${arrowNeutralId})`}
          />

          {/* Spectral chain: fft -> spectral_conv -> ifft */}
          <path
            d="M 298 92 L 320 92"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 298 92 L 320 92"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />
          <path
            d="M 468 92 L 490 92"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 468 92 L 490 92"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />

          {/* Combine into + / σ circle */}
          <path
            d="M 612 92 L 646 92 L 646 128"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 520 221 L 646 221 L 646 176"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.6"
            markerEnd={`url(#${arrowNeutralId})`}
          />
          <circle
            cx="646"
            cy="152"
            r="18"
            fill="var(--bg-surface)"
            stroke={trackColor}
            strokeWidth="1.8"
          />
          <text
            x="646"
            y="156"
            textAnchor="middle"
            fill="var(--ink-primary)"
            fontSize="12"
            fontWeight="700"
            fontFamily="var(--font-mono)"
          >
            ⊕ σ
          </text>

          {/* Combiner -> projection */}
          <path
            d="M 664 152 L 688 152"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
        </>
      );

    case 'gno':
      return (
        <>
          <rect
            x="214"
            y="34"
            width="590"
            height="236"
            rx="12"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.45"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x="228"
            y="54"
            fill={trackColor}
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            ITERATIVE KERNEL MESSAGE PASSING × T
          </text>

          {/* Forward arrows */}
          <path
            d="M 186 146 L 228 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 404 146 L 426 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 404 146 L 426 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />
          <path
            d="M 610 146 L 632 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />

          {/* Local residual W v_t(x) bypass */}
          <path
            d="M 200 146 L 200 242 L 713 242 L 713 204"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.5"
            strokeDasharray="4 4"
            markerEnd={`url(#${arrowNeutralId})`}
          />
          <text
            x="456"
            y="246"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            Local Residual Skip: W vₜ(x)
          </text>
        </>
      );

    case 'cno':
      return (
        <>
          {/* Main forward flow */}
          <path
            d="M 138 161 L 168 161"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 398 161 L 426 161"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 398 161 L 426 161"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />
          <path
            d="M 650 161 L 680 161"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />

          {/* Skip invariant bridge */}
          <path
            d="M 152 161 L 152 57 L 208 57"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerEnd={`url(#${arrowNeutralId})`}
          />
          <path
            d="M 606 57 L 668 57 L 668 161"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />

          {/* Multi-scale U-Net bandwidth ladder */}
          <rect
            x="174"
            y="230"
            width="476"
            height="58"
            rx="10"
            fill="var(--bg-subtle)"
            stroke="var(--border-hairline)"
            strokeWidth="1.2"
          />
          <text
            x="412"
            y="251"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="10"
            fontWeight="600"
            fontFamily="var(--font-mono)"
          >
            BANDLIMITED MULTI-SCALE PYRAMID (NYQUIST-SAFE RE-NO)
          </text>
          <text
            x="412"
            y="273"
            textAnchor="middle"
            fill={trackColor}
            fontSize="11.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
          >
            w₀ (s×s) ──𝒟──▶ w₁ (s/2) ──𝒟──▶ w₂ (s/4) ──𝒰──▶ w₁ (s/2) ──𝒰──▶ w₀ (s×s)
          </text>
        </>
      );

    case 'transformer':
      return (
        <>
          <rect
            x="214"
            y="34"
            width="408"
            height="236"
            rx="12"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.45"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x="228"
            y="54"
            fill={trackColor}
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            OPERATOR TRANSFORMER BLOCK × L
          </text>

          {/* Residual skip arches */}
          <path
            d="M 224 150 C 224 68, 424 68, 424 148"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.3"
            strokeDasharray="3 3"
          />
          <text
            x="324"
            y="81"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="9.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            + Residual
          </text>
          <path
            d="M 434 150 C 434 68, 614 68, 614 148"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.3"
            strokeDasharray="3 3"
          />
          <text
            x="524"
            y="81"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="9.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            + Residual
          </text>

          {/* Main arrows */}
          <path
            d="M 184 150 L 226 150"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 416 150 L 440 150"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 416 150 L 440 150"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />
          <path
            d="M 604 150 L 636 150"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />

          {/* Bottom complexity badge */}
          <text
            x="418"
            y="252"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            Linear / Cross / Physics-Slice Complexity: O(N·M·C), M ≪ N
          </text>
        </>
      );

    case 'foundation':
      return (
        <>
          <text
            x="24"
            y="42"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            letterSpacing="0.05em"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            PRETRAINING CORPUS: ODE · DARCY · BURGERS · NAVIER–STOKES · EULER
          </text>

          {/* Forward arrows */}
          <path
            d="M 232 146 L 268 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 232 146 L 268 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />
          <path
            d="M 546 146 L 582 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 546 146 L 582 146"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />

          {/* Semigroup / Autoregressive rollout loop under backbone */}
          <path
            d="M 480 224 C 480 264, 340 264, 340 230"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.7"
            strokeWidth="1.6"
            strokeDasharray="4 3"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <text
            x="410"
            y="272"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            Autoregressive Rollout / Time-Conditioned Semigroup Composition
          </text>
        </>
      );

    case 'interface_solver':
      return (
        <>
          {/* Single-instance solver loop frame */}
          <rect
            x="182"
            y="24"
            width="444"
            height="252"
            rx="12"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.45"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x="196"
            y="42"
            fill={trackColor}
            fontSize="10"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            SINGLE-INSTANCE INTERFACE SOLVER (FIXED Γ, f → OPTIMIZE θ)
          </text>

          {/* coord_interface -> augmentation (top) & jump_coupling (bottom Γ collocation) */}
          <path
            d="M 162 152 L 176 152 L 176 99 L 192 99"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 176 152 L 176 217 L 192 217"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.6"
            strokeDasharray="4 3"
            markerEnd={`url(#${arrowNeutralId})`}
          />

          {/* augmentation -> subnetworks */}
          <path
            d="M 390 99 L 416 99"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 390 99 L 416 99"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />

          {/* subnetworks -> pde_solver (subdomain residual / singular field) */}
          <path
            d="M 516 140 L 516 170"
            fill="none"
            stroke={trackColor}
            strokeWidth="1.8"
            markerEnd={`url(#${arrowAccentId})`}
          />

          {/* subnetworks -> jump_coupling (interface jump & traction evaluation on Γ) */}
          <path
            d="M 476 140 L 476 158 L 294 158 L 294 170"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1.5"
            markerEnd={`url(#${arrowNeutralId})`}
          />

          {/* jump_coupling -> pde_solver (coupled interface loss / MAC correction) */}
          <path
            d="M 390 217 L 416 217"
            fill="none"
            stroke={trackColor}
            strokeWidth="2"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 390 217 L 416 217"
            fill="none"
            stroke={trackColor}
            strokeWidth="2.2"
            className="studio-signal-flow"
          />

          {/* Solver frame -> operator_bridge (dashed upgrade path to neural operators) */}
          <path
            d="M 610 99 L 634 99 L 634 152 L 648 152"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.85"
            strokeWidth="1.8"
            strokeDasharray="5 3"
            markerEnd={`url(#${arrowAccentId})`}
          />
          <path
            d="M 610 217 L 634 217 L 634 152"
            fill="none"
            stroke={trackColor}
            strokeOpacity="0.85"
            strokeWidth="1.6"
            strokeDasharray="5 3"
          />

          {/* Bottom operatorization bridge caption */}
          <text
            x="410"
            y="295"
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="10"
            fontFamily="var(--font-mono)"
            data-svg-halo="true"
            {...SVG_TEXT_HALO_PROPS}
          >
            PRECURSOR BRIDGE: + Branch(ϕ, f) + Augmented Trunk(x, z) → IONet / XI-DeepONet / ELM-IONet
          </text>
        </>
      );
  }
}

export function NonDeepONetBlueprint({
  family,
  paper,
  trackColor,
  selectedModule,
  onSelectModule,
  hoveredModule = null,
  onHoverModule,
  compact = false,
}: NonDeepONetBlueprintProps) {
  const rawUid = useId();
  const uid = rawUid.replace(/[^a-zA-Z0-9_-]/g, '');
  const arrowNeutralId = `ndn-arrow-neutral-${uid}`;
  const arrowAccentId = `ndn-arrow-accent-${uid}`;
  const dotGridId = `ndn-grid-${uid}`;

  const spec = NON_DEEPONET_SCHEMATICS[family];
  const activeModule =
    spec.modules.find((m) => m.id === selectedModule) ?? spec.modules[0];

  const handleKeyDown = (
    event: KeyboardEvent<SVGGElement>,
    moduleId: string,
  ) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onSelectModule(moduleId);
    }
  };

  const viewBoxParts = spec.viewBox.split(' ').map(Number);
  const vbW = viewBoxParts[2] ?? 820;
  const vbH = viewBoxParts[3] ?? 300;

  return (
    <div className="space-y-3">
      {/* Header strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium text-ink-secondary">
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            {spec.title}
          </span>
        </div>
        <span className="text-[13px] text-ink-muted">點擊模組檢視數學角色</span>
      </div>

      {/* Dedicated Clickable SVG Blueprint (horizontally scrollable on 390px mobile) */}
      <div
        data-testid="blueprint-scroll-container"
        className="overflow-x-auto rounded-xl border border-hairline bg-subtle/60 p-2 sm:p-3"
      >
        <svg
          viewBox={spec.viewBox}
          className="h-auto w-full min-w-[640px] select-none"
          role="group"
          aria-label={`${paper.shortName} ${spec.title} interactive reference blueprint`}
          data-blueprint={family}
        >
          <defs>
            <pattern
              id={dotGridId}
              width="20"
              height="20"
              patternUnits="userSpaceOnUse"
            >
              <circle
                cx="1.5"
                cy="1.5"
                r="0.9"
                fill="var(--border-strong)"
                fillOpacity="0.45"
              />
            </pattern>
            <marker
              id={arrowNeutralId}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="var(--ink-muted)" />
            </marker>
            <marker
              id={arrowAccentId}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={trackColor} />
            </marker>
          </defs>

          <rect
            x="4"
            y="4"
            width={vbW - 8}
            height={vbH - 8}
            rx="12"
            fill="var(--bg-canvas)"
            stroke="var(--border-hairline)"
            strokeWidth="1"
          />
          <rect
            x="4"
            y="4"
            width={vbW - 8}
            height={vbH - 8}
            rx="12"
            fill={`url(#${dotGridId})`}
          />

          {renderFamilyDecorations(
            family,
            trackColor,
            arrowAccentId,
            arrowNeutralId,
          )}

          {/* Clickable Module Nodes */}
          {spec.modules.map((mod) => {
            const { x, y, w, h } = mod.box;
            const isSelected = activeModule.id === mod.id;
            const isHovered = hoveredModule === mod.id;
            const isHighlighted = isSelected || isHovered;
            const cleanAriaTitle = mod.enTitle.replace(/[_^]\{([^}]+)\}/g, '$1');

            return (
              <g
                key={mod.id}
                role="button"
                tabIndex={0}
                aria-pressed={isSelected}
                aria-label={`${cleanAriaTitle} (${mod.zhTitle})`}
                data-testid={`blueprint-module-${mod.id}`}
                data-module-id={mod.id}
                data-highlighted={isHighlighted ? 'true' : 'false'}
                onClick={() => onSelectModule(mod.id)}
                onMouseEnter={() => onHoverModule?.(mod.id)}
                onMouseLeave={() => onHoverModule?.(null)}
                onKeyDown={(e) => handleKeyDown(e, mod.id)}
                className="studio-svg-hit"
              >
                {isHighlighted && (
                  <rect
                    x={x - 4}
                    y={y - 4}
                    width={w + 8}
                    height={h + 8}
                    rx="13"
                    fill="none"
                    stroke={trackColor}
                    strokeWidth={isSelected ? '2.2' : '1.8'}
                    strokeDasharray={isSelected ? undefined : '4 3'}
                    strokeOpacity={isSelected ? '0.62' : '0.72'}
                  />
                )}

                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  rx="10"
                  fill="var(--bg-surface)"
                  stroke={isHighlighted ? trackColor : 'var(--border-strong)'}
                  strokeWidth={isSelected ? 2.2 : isHovered ? 1.8 : 1.4}
                />

                <rect
                  x={x + 1}
                  y={y + 1}
                  width={w - 2}
                  height={h - 2}
                  rx="9"
                  fill={trackColor}
                  fillOpacity={isHighlighted ? 0.14 : 0.05}
                />

                {/* Top accent bar */}
                <rect
                  x={x + 10}
                  y={y}
                  width={w - 20}
                  height="3.5"
                  rx="2"
                  fill={trackColor}
                  fillOpacity={isHighlighted ? 1 : 0.45}
                />

                <text
                  x={x + w / 2}
                  y={y + (h <= 64 ? 20 : 26)}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                >
                  {renderSvgMathSpans(mod.enTitle)}
                </text>

                <text
                  x={x + w / 2}
                  y={y + (h <= 64 ? 38 : h >= 130 ? 64 : 49)}
                  textAnchor="middle"
                  fill="var(--ink-primary)"
                  fontSize={w < 130 ? '11.5' : '13'}
                  fontWeight="600"
                >
                  {mod.zhTitle}
                </text>

                <text
                  x={x + w / 2}
                  y={y + h - (h <= 64 ? 8 : 15)}
                  textAnchor="middle"
                  fill={isHighlighted ? trackColor : 'var(--ink-secondary)'}
                  fontSize={w < 130 ? '9.5' : '10.5'}
                  fontFamily="var(--font-mono)"
                >
                  {renderSvgMathSpans(mod.subLabel)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Quick module pills */}
      <div
        className="flex flex-wrap items-center gap-1.5"
        role="group"
        aria-label={`${spec.title} 模組快速切換`}
      >
        {spec.modules.map((mod) => {
          const isSelected = activeModule.id === mod.id;
          const isHovered = hoveredModule === mod.id;
          return (
            <button
              key={mod.id}
              type="button"
              onClick={() => onSelectModule(mod.id)}
              onMouseEnter={() => onHoverModule?.(mod.id)}
              onMouseLeave={() => onHoverModule?.(null)}
              aria-pressed={isSelected}
              className={`rounded-md border px-2.5 py-1 text-[13px] transition-colors ${
                isSelected
                  ? 'border-accent bg-accent font-medium text-white dark:text-slate-950'
                  : isHovered
                    ? 'border-accent bg-subtle text-ink'
                    : 'border-hairline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              {renderHtmlMathSpans(mod.enTitle)} · {mod.zhTitle}
            </button>
          );
        })}
      </div>

      {/* Selected Module Mathematical Inspector */}
      <div
        data-testid="non-deeponet-module-inspector"
        className={`rounded-lg bg-subtle/60 ${
          compact ? 'p-3.5' : 'p-4 sm:p-5'
        }`}
        style={{ borderLeftWidth: '3px', borderLeftColor: trackColor }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[13px] font-medium text-ink-muted">
              {renderHtmlMathSpans(activeModule.enTitle)}
            </span>
            <h4 className="text-base font-semibold text-ink">
              {activeModule.zhTitle}
            </h4>
          </div>
          <span
            className="inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[13px] font-medium"
            style={{
              backgroundColor: `${trackColor}1a`,
              color: trackColor,
              border: `1px solid ${trackColor}44`,
            }}
          >
            <Scale className="h-3.5 w-3.5" aria-hidden="true" />
            {activeModule.roleBadge}
          </span>
        </div>

        <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
          <MathText text={activeModule.explanation} />
        </p>

        <div className="mt-3 rounded-lg bg-surface px-3 py-1.5">
          <KaTeXBlock math={activeModule.equation} />
        </div>
      </div>

      {/* Structured DeepONet Contrast Panel */}
      {paper.architectureDiff.deeponetContrast && (
        <DeeponetContrastPanel
          paper={paper}
          contrast={paper.architectureDiff.deeponetContrast}
          trackColor={trackColor}
          compact={compact}
        />
      )}
    </div>
  );
}
