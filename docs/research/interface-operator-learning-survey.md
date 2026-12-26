# 介面問題神經算子學習深度調研：從橢圓介面算子邁向 Stokes 介面算子

> **文件範圍**：`neural-operator-zoo` 介面算子學習專題綜述與實證基準報告（對應 Track 7 `interface-problems`：10 篇已查證核心文獻、57 篇總語料、89 條演化有向邊與第 5 組可重現 CPU PDE 基準 `elliptic_interface_2d`）  
> **目標讀者**：科學計算機器學習（SciML）、偏微分方程數值方法與兩相流體介面問題研究者  
> **互動導覽**：搭配本專案之譜系圖譜（Guided Path #4「介面與 Stokes 算子專題（7 篇）」）、Studio A 互動藍圖（含 `interface_solver` 前驅藍圖與 `IONet vs XI-DeepONet` 快速對比）、Studio B 第 5 組 `2D Elliptic Interface` 基準（支援 $\phi(x, y) = 0$ 零水平集輪廓疊圖）及 Matrix 選型精靈（`'interface'` 決策維度）閱讀。

---

## 目錄

1. [問題表述與數學結構（Mathematical Formulations）](#1-問題表述與數學結構mathematical-formulations)
2. [為何標準神經算子在介面問題失效（Failure Modes of Vanilla Operators）](#2-為何標準神經算子在介面問題失效failure-modes-of-vanilla-operators)
3. [介面算子學習四大範式系統對照（Taxonomy & Comparison Matrix）](#3-介面算子學習四大範式系統對照taxonomy--comparison-matrix)
4. [三篇核心精讀深析：IONet vs. XI-DeepONet vs. ELM-IONet](#4-三篇核心精讀深析ionet-vs-xi-deeponet-vs-elm-ionet)
5. [從 Elliptic Interface Operator 邁向 Stokes Interface Operator 的設計藍圖與開放問題](#5-從-elliptic-interface-operator-邁向-stokes-interface-operator-的設計藍圖與開放問題)
6. [Wave 2 實證基準：`elliptic_interface_2d` 實驗設計與量測彙整](#6-wave-2-實證基準elliptic_interface_2d-實驗設計與量測彙整)
7. [參考文獻（References）](#7-參考文獻references)

---

## 1. 問題表述與數學結構（Mathematical Formulations）

內部介面偏微分方程（Interface PDEs）廣泛出現於多相流體動力學、複合材料熱傳導、多孔介質滲流與生物分子靜電（Poisson–Boltzmann）等科學計算領域。設計算域 $\Omega \subset \mathbb{R}^d$（$d \in \{1, 2, 3\}$）由一條或多條內嵌閉合光滑超曲面（介面）$\Gamma = \{\mathbf{x} \in \Omega : \phi(\mathbf{x}) = 0\}$ 分割為不相交之子域 $\Omega^- = \{\mathbf{x} \in \Omega : \phi(\mathbf{x}) < 0\}$ 與 $\Omega^+ = \{\mathbf{x} \in \Omega : \phi(\mathbf{x}) > 0\}$，其中 $\phi(\mathbf{x})$ 為平滑水平集函數（level-set function），介面單位法向量定義為 $\mathbf{n} = \nabla\phi / |\nabla\phi|$（由 $\Omega^-$ 指向 $\Omega^+$）。對任意分段光滑函數 $v$，定義跨介面跳躍算子（jump operator）為

$$[\![v]\!]_\Gamma(\mathbf{x}) := \lim_{\epsilon \to 0^+} v(\mathbf{x} + \epsilon\mathbf{n}) - \lim_{\epsilon \to 0^+} v(\mathbf{x} - \epsilon\mathbf{n}) = v^+(\mathbf{x}) - v^-(\mathbf{x}), \qquad \mathbf{x} \in \Gamma.$$

### 1.1 參數化橢圓介面問題（Parametric Elliptic Interface Problem）

考慮具分段不連續擴散係數 $\alpha(\mathbf{x})$ 與反應係數 $b(\mathbf{x})$ 之二階橢圓介面問題：

$$\begin{cases}
-\nabla \cdot \big(\alpha(\mathbf{x})\nabla u(\mathbf{x})\big) + b(\mathbf{x}) u(\mathbf{x}) = f(\mathbf{x}), & \mathbf{x} \in \Omega^- \cup \Omega^+, \\
[\![u]\!]_\Gamma(\mathbf{x}) = w(\mathbf{x}), & \mathbf{x} \in \Gamma, \\
[\![\alpha \partial_n u]\!]_\Gamma(\mathbf{x}) = [\![\alpha \nabla u \cdot \mathbf{n}]\!]_\Gamma(\mathbf{x}) = q(\mathbf{x}), & \mathbf{x} \in \Gamma, \\
u(\mathbf{x}) = h(\mathbf{x}), & \mathbf{x} \in \partial\Omega,
\end{cases}$$

其中 $\alpha(\mathbf{x}) = \alpha^\pm(\mathbf{x}) > 0$ 在介面 $\Gamma$ 兩側常存在數個數量級的高對比落差（例如 $\alpha^+/\alpha^- \in [10^{-3}, 10^3]$），且源項 $f$ 亦可能跨介面不連續。根據跳躍條件的性質，介面解呈現兩類核心非光滑結構：

- **強不連續（Strong Discontinuity / Jump）**：當 $w(\mathbf{x}) \neq 0$ 時，解 $u$ 本身在 $\Gamma$ 處斷裂（$u \notin C^0(\Omega)$），如 Poisson–Boltzmann 雙電層電位跳躍。
- **弱不連續（Weak Discontinuity / Derivative Cusp）**：當 $w(\mathbf{x}) = 0$ 但 $\alpha^- \neq \alpha^+$ 或 $q(\mathbf{x}) \neq 0$ 時，解 $u \in C^0(\Omega)$ 保持連續，但其法向導數 $\partial_n u$ 在 $\Gamma$ 處產生尖銳折點（kink / cusp）。

從**算子學習（Operator Learning）**的視角，我們的目標並非針對單一固定組態重新求解，而是學習從輸入參數／函數空間至分段 Sobolev 解空間的參數化映射：

$$\mathcal{G}_{\text{elliptic}} : \big(\alpha, b, f, w, q, h, \phi\big) \longmapsto u \in X(\Omega) := H^2(\Omega^-) \cap H^2(\Omega^+) \cap H^0(\Omega),$$

其中分段範數 $\|u\|_{X(\Omega)} = \|u\|_{H^2(\Omega^-)} + \|u\|_{H^2(\Omega^+)}$（對應 IONet Theorem 1 之函數空間定義；多子域情境下為 $X(\Omega) = \bigcap_{i=1}^I H^2(\Omega_i) \cap H^0(\Omega)$）。

### 1.2 參數化兩相不可壓縮 Stokes 介面問題（Parametric Stokes Interface Problem）

在低雷諾數兩相流（如液滴弛豫、氣泡運動與細胞囊泡流體力學）中，速度場 $\mathbf{u}(\mathbf{x}) \in \mathbb{R}^d$ 與壓力場 $p(\mathbf{x}) \in \mathbb{R}$ 由含分段常數（或分段光滑）黏滯係數 $\mu^\pm > 0$ 與介面奇異力 $\mathbf{f}_\Gamma$（例如毛細表面張力 $\mathbf{f}_\Gamma = -\gamma \kappa \mathbf{n} + \nabla_s \gamma$，其中 $\kappa = \nabla\cdot\mathbf{n}$ 為曲率）的不可壓縮 Stokes 介面方程支配：

$$\begin{cases}
-\nabla \cdot \Big(\mu^\pm \big(\nabla\mathbf{u} + \nabla\mathbf{u}^\top\big)\Big) + \nabla p = \mathbf{g}, & \mathbf{x} \in \Omega^- \cup \Omega^+, \\
\nabla \cdot \mathbf{u} = 0, & \mathbf{x} \in \Omega^- \cup \Omega^+, \\
[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}, & \mathbf{x} \in \Gamma, \\
\big[\!\big[\boldsymbol{\sigma}\cdot\mathbf{n}\big]\!\big]_\Gamma = \Big[\!\Big[\big(-p\mathbf{I} + \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^\top)\big)\mathbf{n}\Big]\!\Big]_\Gamma = -\mathbf{f}_\Gamma, & \mathbf{x} \in \Gamma, \\
\mathbf{u} = \mathbf{u}_b, & \mathbf{x} \in \partial\Omega,
\end{cases}$$

其中柯西應力張量為 $\boldsymbol{\sigma} = -p\mathbf{I} + \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^\top)$。與標量橢圓介面問題相比，Stokes 介面系統展現更嚴峻的**混合正則性鞍點耦合（Mixed-Regularity Saddle-Point Coupling）**：

1. **速度連續＋導數尖點（Velocity Continuity & Cusp）**：跨流體介面無滑移條件強制 $[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}$，但因 $\mu^- \neq \mu^+$ 或存在切向奇異力 $\mathbf{f}_{\Gamma,\tau}$，速度梯度呈現弱不連續 $[\![\nabla\mathbf{u}]\!]_\Gamma \neq \mathbf{0}$。
2. **壓力強跳躍（Pressure Strong Jump）**：法向表面張力與黏性法向應力差在介面上誘發非零壓力斷裂 $[\![p]\!]_\Gamma \neq 0$（當內外域黏度相同 $\mu^- = \mu^+ = \mu$ 時，應力平衡可顯式解耦為 $[\![p]\!]_\Gamma = f_{\Gamma,n}$ 與 $\mu[\![\partial_n \mathbf{u}]\!]_\Gamma = -\mathbf{f}_{\Gamma,\tau}$，此即 Hybrid NN-MAC 之設定；當 $\mu^- \neq \mu^+$ 時，壓力跳躍與雙側黏性應力張量完全耦合，此即 Stokes DCC-PINN 之一般設定）。
3. **全域無散度約束與壓力唯一性**：速度須全域滿足 $\nabla\cdot\mathbf{u} = 0$，且在全 Dirichlet 速度邊界條件下壓力僅定義至一加性常數（$p \in L^2_0(\Omega)$），速度與壓力近似空間之間更須滿足離散 inf-sup（LBB）穩定性相容條件。

因此，**Stokes 介面解算子**定義為映射至混合正則性無散度鞍點空間的雙場算子：

$$\mathcal{G}_{\text{Stokes}} : \big(\mu^\pm, \mathbf{g}, \mathbf{f}_\Gamma, \phi, \mathbf{u}_b\big) \longmapsto (\mathbf{u}, p) \in \Big(H^1_{\text{div}}(\Omega)^d \cap \prod_{s \in \{\pm\}} H^2(\Omega^s)^d\Big) \times \Big(L^2_0(\Omega) \cap \prod_{s \in \{\pm\}} H^1(\Omega^s)\Big).$$

### 1.3 Elliptic → Stokes 數學與結構複雜度對照

| 數學維度 | 參數化橢圓介面問題（Elliptic Interface） | 參數化兩相 Stokes 介面問題（Stokes Interface） |
| --- | --- | --- |
| 未知場與系統性質 | 單一標量場 $u$；對稱正定（SPD）橢圓算子 | 向量速度 $\mathbf{u} \in \mathbb{R}^d$＋標量壓力 $p$；不定鞍點系統（Indefinite Saddle-Point） |
| 跨介面正則性 | 強跳躍 $[\![u]\!]_\Gamma \neq 0$ 或弱尖點 $[\![\alpha\partial_n u]\!]_\Gamma \neq 0$（單一場型態） | **同時共存**：壓力強跳躍 $[\![p]\!]_\Gamma \neq 0$ ＋ 速度連續但導數尖點 $[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}, [\![\nabla\mathbf{u}]\!]_\Gamma \neq \mathbf{0}$ |
| 介面耦合條件 | 2 條純量條件（解值跳躍＋法向通量跳躍） | $d$ 條向量速度連續條件 ＋ $d$ 條應力張量平衡方程（耦合 $p$ 與 $\nabla\mathbf{u}$） |
| 全域守恆約束 | 無額外微分約束 | 嚴格不可壓縮約束 $\nabla \cdot \mathbf{u} = 0$（失守即產生寄生流與液滴體積漂移） |
| 高對比係數病態 | 擴散比 $\alpha^+/\alpha^- \in [10^{-3}, 10^3]$ | 黏度比 $\mu^+/\mu^- \in [10^{-3}, 10^3]$ 疊加表面張力曲率奇異性 $\kappa = \nabla\cdot(\nabla\phi/|\nabla\phi|)$ |
| 算子學習研究現況 | 2024–2026 已分化出四大成熟算子範式 | **高度開放前沿**：既有神經方法多停留在單實例求解器（DCC-PINN、Hybrid NN-MAC） |

---

## 2. 為何標準神經算子在介面問題失效（Failure Modes of Vanilla Operators）

以 **Vanilla DeepONet**（Lu et al., 2021）與 **FNO**（Li et al., 2021）為代表的主流神經算子在光滑係數與週期性流場表現出色，但直接應用於介面 PDE 時會遭遇五重結構性失效：

### 2.1 Smooth MLP Trunk 的 $C^\infty$ 平滑先驗與頻譜偏置（Spectral Bias）

標準 DeepONet 以有限維內積重建解場：

$$\mathcal{G}_\theta(a)(\mathbf{x}) = \sum_{k=1}^{p} b_k\!\big(a(\mathbf{y}_1), \dots, a(\mathbf{y}_m)\big)\, t_k(\mathbf{x}) + b_0.$$

當 Trunk 網路採用全域光滑激活函數（如 $\tanh$、$\mathrm{GELU}$ 或 $\sin$）時，每一個基底函數 $t_k(\mathbf{x}) \in C^\infty(\Omega)$，其任意有限線性組合亦必然屬於 $C^\infty(\Omega)$。欲以有限個 $C^\infty$ 函數逼近強跳躍 $[\![u]\!]_\Gamma \neq 0$ 或導數尖點 $[\![\partial_n u]\!]_\Gamma \neq 0$，網路被迫將局部權重推向無窮大，引發梯度爆炸與介面兩側劇烈過衝（overshoot）；同時受限於神經網路的頻譜偏置，梯度下降傾向過度平滑跳躍。此失效在本語料實證中反覆出現：

- 在 `wu2024ionet`（Table 1, 1D 強跳躍 $[\![u]\!] = 1$、等參數量 172K）中，資料驅動 `DD-DeepONet` 相對 $L^2$ 誤差停滯於 `9.82e-2`，物理資訊 `PI-DeepONet` 更崩潰至 `4.70e-1`（較 `PI-IONet` 的 `8.30e-3` 惡化逾 50 倍）。
- 在 `li2026elmionet`（Table 10, 2D 五瓣花形介面）中，標準 `DeepONet` 相對 $L^2$ 誤差高達 `9.57e-1`，幾乎完全失效。
- 在 `roy2026phideeponet`（Table 2, 1D 4 介面 5 子域）中，`PI-DeepONet` 直接發散至 `2.29e+0`。

### 2.2 全域固定感測點的跨介面混合（Fixed-Sensor Subdomain Mixing）

標準 DeepONet 的 Branch 網路將全域感測點向量 $[a(\mathbf{y}_1), \dots, a(\mathbf{y}_m)]$ 視為單一連續函數之離散取樣（依賴 $a \in C(\overline{\Omega})$ 的理論前提）。一旦係數 $\alpha(\mathbf{x})$ 或源項 $f(\mathbf{x})$ 跨介面 $\Gamma$ 發生劇烈斷裂，單一感測向量缺乏子域相界資訊，全連接 Branch 權重將不同物理相的讀數線性混合，不僅抹平輸入不連續性，亦破壞算子對輸入場的連續性假設。

### 2.3 FNO 傅立葉基底截斷的吉布斯振盪（Gibbs Phenomenon）

傅立葉神經算子（FNO）在頻域截斷高頻三角模態 $\mathcal{F}^{-1}(R_\phi \cdot \mathcal{F} v)$。對於含階躍不連續係數或跳躍解的場，其傅立葉係數僅以慢速 $O(1/k)$ 衰減，有限頻寬截斷必然在介面附近誘發約 9% 振幅的吉布斯過衝與振盪。即便全域 $L^2$ 誤差看似可接受，介面處之局部誤差與梯度物理量（如熱通量 $-k\nabla T$ 或黏性應力 $\mu\nabla\mathbf{u}$ 的 $H^1$ 誤差）仍嚴重劣化（詳見 `cavallazzi2025whno` Tables 1–4）。

### 2.4 可變介面下的 Kolmogorov $n$-Width 惡化（Moving-Interface Barrier）

對於固定介面幾何，子域拆分（如 IONet）尚可在各固定子域內以低維基底線性展開。然而一旦介面幾何 $\Gamma(\mu)$ 隨參數樣本平移、縮放或變形（如移動液滴、可變半徑圓形夾雜），不連續與尖點的位置隨輸入 $\mu$ 改變。如同線性遷移波中移動激波對線性子空間造成的瓶頸，解流形 $\mathcal{M} = \{u(\cdot; \mu)\}$ 的 Kolmogorov $n$-width 呈現緩慢代數衰減（一維階躍函數平移族即受限於 $d_p(\mathcal{M}) \sim O(p^{-1/2})$，高維彎曲介面更甚）。任何**輸入無關的固定 Trunk 基底**（包含 Vanilla DeepONet、POD-DeepONet 與固定切分之 IONet）皆無法以緊緻秩 $p$ 精準追蹤移動跳躍，必須引入幾何條件化基底（例如將水平集 $\phi(\mathbf{x})$ 注入 Trunk 與 Branch）。

### 2.5 物理資訊殘差於高對比與奇異攝動下的 NTK 病態

即使在架構層面已解決不連續表徵（例如 `PI-IONet`），直接以自動微分施加二階 PDE 殘差損失在極小擴散係數（奇異攝動 $a = \varepsilon \ll 1$，形成極薄邊界層／內層）或千倍係數對比下仍會因神經切核（NTK）特徵值跨度過大與多目標權重衝突而收斂失敗。在 `du2024pitfponet`（Table 1）中，`PI-IONet` 於 1D 奇異攝動（$a=0.001$）與 1000:1 高對比介面之相對 $L^2$ 誤差分別惡化至 `7.99e-1` 與 `4.88e-1`，凸顯僅靠軟殘差最佳化遠不足以應對剛性介面問題。

---

## 3. 介面算子學習四大範式系統對照（Taxonomy & Comparison Matrix）

為系統化梳理 2022–2026 年間從單實例介面求解器演化至參數化介面神經算子的脈絡，本語料庫（Track 7 `interface-problems`）精選 **10 篇已查證文獻**——包含 **4 篇關鍵單實例介面／Stokes 前驅求解器**（在系統中以 `interface_solver` 藍圖與 `前驅` 徽章明確區隔，避免與可跨實例推論之神經算子混淆）與 **6 篇參數化介面神經算子**——歸納為四大設計範式：

### 範式 I：顯式子域分解（Explicit Subdomain Decomposition）

將計算域沿內部介面 $\Gamma$ 明確切割為互斥子域 $\Omega_1, \dots, \Omega_I$，為各子域賦予獨立函數分支，並於介面上施加雙邊解值與通量跳躍耦合：

- **前驅 — `I-PINNs`**（Sarma et al., CMAME 2024, `sarma2024ipinns`）：為避免 XPINNs 獨立子網的參數膨脹，在所有子域間**完全共享權重與偏置 $\boldsymbol{\theta}$**，僅依子域切換不同光滑激活函數 $\sigma_m$（如相鄰子域交替使用 $\tanh$ 與 $\mathrm{swish}$），RMSE 較標準 PINNs 與 XPINNs 降低逾兩個數量級，計算成本僅為 PINNs 之 ~1/10、XPINNs 之 ~1/2。
- **算子 — `IONet`**（Wu et al., JCP 2024, `wu2024ionet`）：首個專為參數化橢圓介面設計的 DeepONet 擴展，依固定介面劃分子域感測點與多 Branch（採 MIONet Hadamard 積耦合）並配置獨立多 Trunk $N_t^1, \dots, N_t^I$，搭配無內部資料之物理資訊介面跳躍損失，建立分段 $H^2(\Omega_i)$ 通用逼近定理。

### 範式 II：隱式座標、水平集與潛在介面擴增（Implicit Coordinate / Level-Set / Latent Augmentation）

不複製多個子域網路，而是將 $d$ 維不連續／含尖點解提升（lift）至 $(d+D)$ 維光滑函數流形 $U(\mathbf{x}, \mathbf{z}(\mathbf{x}))$，以單一共享主幹網路同時解析跨介面行為：

- **前驅 — `DCSNN`**（Hu, Lin & Lai, JCP 2022, `hu2022dcsnn`）：引入子域標籤擴增座標 $z(\mathbf{x}) \in \{-1, +1\}$，證明任意 $d$ 維分段連續解皆可在 $\mathbb{R}^{d+1}$ 以單隱層淺層網路（僅 $N_p = (d+3)N+1$ 參數）搭配 Levenberg–Marquardt（LM）達 $10^{-6}$–$10^{-7}$ 精度，並成功推展至 3D 橢球與 6D 超球介面。
- **前驅 — `Stokes DCC-PINN`**（Tseng & Lai, Ann. Appl. Math. 2023, `tseng2023stokesdccpinn`）：將座標擴增推展至不可壓縮兩相 Stokes 介面，創新設計**雙軌擴增特徵**——壓力子網路輸入指示函數 $I(\mathbf{x}) \in \{-1, +1\}$ 捕捉強跳躍，速度子網路輸入尖點水平集 $|\varphi(\mathbf{x})|$ 自動保證 $[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}$ 並以僅 $d$ 條應力平衡方程精準捕捉高達 $10^3$ 黏度對比下之速度導數尖點。
- **算子 — `XI-DeepONet`**（Bi, Chen & Deng, arXiv 2024 / JCP 2025, `bi2024xideeponet`）：將水平集特徵 $\Phi(\mathbf{x}) = |\phi(\mathbf{x})|$（或奇點規避變體 $\operatorname{ReLU}(\phi(\mathbf{x}))$）同時作為獨立幾何 Branch 輸入與單一 Trunk 擴增座標，一次訓練即能零樣本泛化至**可變半徑、移動位置與變形花瓣介面**。
- **算子 — `φ-DeepONet`**（Roy et al., arXiv 2026, `roy2026phideeponet`）：承襲 I-PINNs 權重共享哲學，保留多子域 Branch 乘積處理不連續輸入，但於輸出端僅用**單一 Trunk** 接收由獨熱子域編碼經可學習非線性映射而成的潛在嵌入 $\boldsymbol{\phi}(\mathbf{y}) = \sigma(\mathbf{E}\mathbf{1}(\mathbf{y}))$，搭配硬外邊界與 SOAP 二階最佳化器，在 5 子域多介面問題上將訓練成本降至 IONet 的約 42%。

### 範式 III：客製化局部解析基底與快速隨機正交／混合求解（Tailored Analytic Basis & Fast Orthogonal/Hybrid Solvers）

透過數值分析局部解析試探空間、線性代數正交預條件或奇異–正則混合分解，根本性地繞開非凸梯度下降瓶頸與殘差病態：

- **前驅 — `Hybrid NN-MAC (Stokes)`**（Chang et al., EAJAM 2024, `chang2024stokesmac`）：將常黏度 Stokes 介面解顯式拆分為奇異部 $(p_s, \mathbf{u}_s)$ 與正則部 $(p_r, \mathbf{u}_r)$；淺層網路僅於介面 $\Gamma$ 上數秒內擬合奇異跳躍（$<10^{-10}$ 損失），再交由交錯網格 MAC＋Uzawa／FFT 求解正則流場，獲得嚴格二階速度收斂與 $10^{-7}$ 級離散無散度誤差。
- **算子 — `PI-TFPONet`**（Du et al., arXiv 2024, `du2024pitfponet`）：以 Tailored Finite Point Method（TFPM）局部解析基函數（1D Airy／指數函數與局部格林特解、2D 單元指數基底）完全取代神經 Trunk，使損失函數**徹底刪除 PDE 殘差項**（僅留單元銜接、邊界與介面跳躍），嚴格證明對奇異攝動參數 $\varepsilon$ 之一致收斂性（$\varepsilon$-uniform convergence）與 8 倍粗至細超解析度。
- **算子 — `ELM-IONet`**（Li, Deng, Liu & Ying, IJCM 2026, `li2026elmionet`）：結合 $(d+1)$ 維延拓投影、隨機固定隱層之極限學習機（ELM）與雙側 QR／Gram–Schmidt 正交預條件，將資料驅動算子擬合化為一步閉式投影 $\tilde{\beta} = Q_t^\top U Q_b$（0.16–1.21 秒訓練、達 $10^{-5}$–$10^{-7}$ 誤差），並以兩階段線性最小二乘提供免標註之 PIELM-IONet。

### 範式 IV：非平滑分段常數譜基底（Discontinuity-Friendly Spectral Bases）

從傅立葉譜算子的基底本質出發，將光滑三角函數替換為天然匹配階躍介質的分段常數正交基底：

- **算子 — `WHNO`**（Cavallazzi, Pérez-Cuadrado & Pinelli, arXiv 2025 / JCP 2026, `cavallazzi2025whno`）：以純實數、自逆、$O(N\log N)$ 複雜度之快速沃爾什–阿達馬轉換（FWHT）取代 FNO 中的 FFT，結合膨脹卷積解碼器消除介面吉布斯振盪；進一步提出五折交叉驗證單一純量權重 `WHNO + FNO` 集成，在全部 7 種軸對齊與非軸對齊幾何／初值組態下嚴格同時超越單獨 WHNO 與單獨 FNO。

### 3.1 全語料 10 篇介面方法系統對照矩陣

| 模型（角色） | 所屬範式 | 可變介面幾何 | 強跳躍 $[\![u]\!]$ / 弱尖點 $[\![\partial_n u]\!]$ | 訓練資料需求 | 多介面擴展性 | 訓練成本與求解機制 | 代表性已查證基準指標 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **DCSNN** (`前驅`) | II. 座標擴增 | 單實例固定 | 強跳躍＋弱尖點 | 零內部資料（PI） | 需擴增標籤維度 | 極低參（101–501）＋ LM 二階 | 2D 橢圓（$10^3$ 對比）$L_2 = 7.285\times 10^{-7}$；3D 橢球 $L_2 = 5.809\times 10^{-7}$ |
| **Stokes DCC-PINN** (`前驅`) | II. 雙軌擴增 | 單實例固定 | 壓力強跳躍＋速度尖點 | 零內部資料（PI） | 雙相為主（單水平集） | 510–2175 參數 ＋ LM 二階（~1–4 分鐘） | 2D Stokes（$10^3$ 黏度比）$E_{\infty,p}=1.10\times 10^{-6}, E_{\infty,u}=1.44\times 10^{-7}$ |
| **I-PINNs** (`前驅`) | I. 域分解 | 單實例固定 | 強跳躍＋弱尖點 | 零內部資料（PI） | 權重共享（不隨 $M$ 增參） | Adam（~0.1× PINN / 0.5× XPINN） | 1D/2D/3D RMSE 低 PINNs/XPINNs $\ge 2$ 數量級；2D 5 子域達 $O(10^{-6})$ |
| **Hybrid NN-MAC** (`前驅`) | III. 奇異–正則混合 | 單實例固定 | 壓力強跳躍＋速度尖點 | 僅介面點（無域內點） | 支援多介面奇異部 | CPU 介面 LM（$<8$ s）＋ MAC/Uzawa | 2D 圓 $N=1024$: 速度二階收斂（$2.1\times 10^{-5}$）、$e_\infty(\nabla\cdot\mathbf{u}) = 5.90\times 10^{-7}$ |
| **IONet** (`算子`) | I. 域分解 | 固定介面（須重訓） | 強跳躍＋弱尖點（原生） | 低／零內部資料（DD/PI） | 隨 $I$ 線性膨脹（$I$ 個 Trunk） | 172K–213K 參數，Adam（0.17–0.76 h） | 1D $[\![u]\!]=1$: DD `3.95e-3`, PI `8.30e-3`（vs. PI-DeepONet `4.70e-1`） |
| **XI-DeepONet** (`算子`) | II. 水平集擴增 | **原生支援可變介面** | 弱尖點原生；強跳躍須減法延拓 | 零內部資料（PI）或配對 | 單水平集雙相為主 | ~134K–142K 參數，一次訓練泛化全族 | 1D 9 介面 `5.2e-3`（耗時僅 IONet 42%）；2D $10^3$ 對比可變圓 `1.30e-3`–`5.08e-3` |
| **PI-TFPONet** (`算子`) | III. 局部解析基底 | 固定貼合單元網格 | 強跳躍＋弱尖點＋薄內層 | 零內部資料（免 PDE 殘差） | 單元原生支援多介面 | 粗網格（32 / $16^2$）訓推 8× 細網格 | 1D 奇異攝動 $a=10^{-3}$: `9.61e-3`（vs. PI-IONet `7.99e-1`）；2D 奇異 `1.07e-2` |
| **WHNO** (`算子`) | IV. 非平滑譜基底 | **原生支援任意多夾雜** | 階躍係數弱尖點與激波 | 高（6.4K–18K 配對場） | **無需追蹤，原生多夾雜** | 1.555M 參數，2D FWHT $O(N\log N)$ | 2D 不連續熱傳導 MAE `0.01531`（FNO `0.01663`）；CV 集成 MSE 較 FNO 降 35% |
| **ELM-IONet** (`算子`) | III. 隨機正交＋擴增 | 支援參數化可變半徑 | 強跳躍＋弱尖點（原生） | DD 配對 或 PI 零內部資料 | 擴增座標易推廣 | 28.8K 參數，DDELM 閉式解 **0.16–1.21 s** | 1D $[\![u]\!]=1$: `4.62e-7`（0.17 s）；2D 五瓣花 `7.91e-5`（1.21 s）；3D 球 `4.28e-4` |
| **$\phi$-DeepONet** (`算子`) | II. 潛在類別嵌入 | 固定多介面拓撲 | 強跳躍＋弱尖點（原生） | 零內部資料（PI + SOAP） | **單一 Trunk 高效多介面** | 5 子域耗時僅 IONet 之 42%（Cost 1.14 vs 2.71） | 1D 單介面 `3.45e-3`；1D 4 介面 5 子域 `1.18e-2`（vs. PI-DeepONet `2.29e+0`） |

---

## 4. 三篇核心精讀深析：IONet vs. XI-DeepONet vs. ELM-IONet

針對橢圓介面算子學習最核心的三篇代表作——**IONet**（Wu et al., 2024）、**XI-DeepONet**（Bi et al., 2024/2025）與 **ELM-IONet**（Li et al., 2026）——以下從數學公式、預條件機制、實證數據與架構瓶頸進行逐項深析。

### 4.1 數學表徵與訓練機制並排推導

#### (1) IONet（顯式域分解：Multi-Branch × Multi-Trunk）

針對由固定介面 $\Gamma$ 分割為 $I$ 個子域 $\Omega_1, \dots, \Omega_I$ 之區域，IONet 將輸入函數 $a$ 的感測點依子域拆分至 $\{y_j^i\}_{j=1}^{m_i} \subset \Omega_i$，並為每個子域配置專屬 Branch $N_{b_i}$ 與專屬 Trunk $N_t^i$：

$$\mathcal{G}_\theta^i(a)(x) = \sum_{k=1}^{K} t_k^i(x)\, \prod_{j=1}^{I} b_k^j\!\big(a|_{\Omega_j}\big) + b_0^i, \qquad x \in \Omega_i \; (i = 1, \dots, I).$$

- **理論基礎（Theorem 1）**：在分段 Sobolev 空間 $X(\Omega) = \bigcap_{i=1}^I H^2(\Omega_i) \cap H^0(\Omega)$ 上證明 $\sup_{a \in T} \|\mathcal{G}(a) - \mathcal{G}_\theta^i(a)\|_{H^2(\Omega_i)} \le \varepsilon$，從數學上嚴格突破了標準 DeepONet 僅能逼近連續函數空間之限制。
- **物理資訊損失（PI-IONet）**：免去任何有限差分跳躍近似，直接以相鄰兩側子算子於介面配點求差：
  $$\mathcal{L}_{\text{physics}}(\theta) = \lambda_1 \mathcal{L}_{r1} + \lambda_2 \mathcal{L}_{r2} + \lambda_3\big(\mathcal{L}_{\Gamma_D} + \mathcal{L}_{\Gamma_N}\big) + \lambda_4 \mathcal{L}_b,$$
  其中 $\mathcal{L}_{\Gamma_D}$ 懲罰 $(\mathcal{G}_\theta^2 - \mathcal{G}_\theta^1) - g_D$，$\mathcal{L}_{\Gamma_N}$ 懲罰 $(a_2\nabla\mathcal{G}_\theta^2 - a_1\nabla\mathcal{G}_\theta^1)\cdot\mathbf{n} - g_N$。

#### (2) XI-DeepONet（水平集雙端注入：Level-Set Branch + Augmented Single Trunk）

針對隨樣本變動的可變介面 $\Gamma = \{x \in \Omega : \phi(x) = 0\}$，XI-DeepONet 定義連續水平集特徵函數 $\Phi(x) := |\phi(x)|$（當極座標水平集在子域內部出現梯度奇點時，依 Remark 2 改採 $\Phi(x) := \operatorname{ReLU}(\phi(x))$），將分段光滑解表示為 $(d+1)$ 維連續函數之限制 $u(x) = U(x, \Phi(x))$，並由雙分支 MIONet 結合單一擴增 Trunk 學習算子：

$$\mathcal{G}_\theta(f, \Phi)(x) := G_\theta(f, \Phi)\big(x, \Phi(x)\big) = \sum_{i=1}^{m} b_1^{(i)}(f)\, b_2^{(i)}(\Phi)\, t^{(i)}\!\big(x, \Phi(x)\big) + b_0.$$

- **導數尖點生成機制**：由於 $\nabla\Phi = \pm\nabla\phi$ 在 $\Omega^\pm$ 異號，透過連鎖律 $\nabla u(x) = \nabla_x U + \partial_z U \nabla\Phi$，單一平滑 Trunk 網路即能在任意可變介面處原生生成精確法向導數跳躍；面對非齊次強跳躍 $[\![u]\!]_\Gamma = g_D \neq 0$ 時，則須依 Remark 1 構造輔助延拓函數 $v$ 執行減法歸約 $w = u - v$。
- **物理資訊損失（PI-XI-DeepONet）**：於零內部配對資料下極小化 $L_{\text{physics}}(\theta) = \beta_\Omega L_\Omega + \beta_{\partial\Omega} L_{\partial\Omega} + \beta_\Gamma L_\Gamma$（基準權重 $\beta_\Omega = \beta_\Gamma = 1, \beta_{\partial\Omega} = 100$），利用擴增座標連鎖律計算二階微分殘差與法向通量跳躍。

#### (3) ELM-IONet（延拓投影＋雙側 QR 正交預條件極限學習機）

ELM-IONet（Li et al., IJCM 2026）同時直擊梯度訓練耗時長、誤差停滯與隨機特徵矩陣病態三大痛點：

- **$(d+1)$ 維延拓投影（Eq. 6）**：承襲 DCSNN 思想，引入分段常數輔助座標 $z(x) = -1$（$x \in \Omega_1$）與 $z(x) = +1$（$x \in \Omega_2$），將不連續解嵌入至 $\tilde{\Omega} = \Omega \times \mathbb{R}$ 上之光滑函數 $u(x) = \tilde{u}(x, z(x))$，以單一擴增 ELM 同時原生捕捉強跳躍 $[\![u]\!]_\Gamma \neq 0$ 與通量跳躍。
- **隨機特徵雙線性收斂與 DDELM-IONet 閉式解（Eqs. 9–12, Alg. 1）**：固定隨機初始化之 Trunk 隱層 $H_t(x, z(x))$ 與 Branch 隱層 $H_b(\mu)$，將輸出權重合併為單一矩陣 $\beta = \beta_t \beta_b^\top$，訓練目標化為矩陣最小二乘：
  $$\min_{\beta} \big\|U - H_t \beta H_b^\top\big\|_F.$$
  直接求解此方程會因隨機特徵高度共線而極度病態。ELM-IONet 對兩側特徵矩陣同時執行 Gram–Schmidt／QR 分解 $H_t = Q_t R_t$、$H_b = Q_b R_b$，定義雙側預條件子 $T_t = R_t^{-1}$ 與 $T_b = (R_b^\top)^{-1}$，即可一步求得無迭代解析閉式解：
  $$\tilde{\beta} = Q_t^\top U Q_b, \qquad \beta = R_t^{-1} \tilde{\beta} (R_b^\top)^{-1}, \qquad \tilde{u}(\mu)(x, z(x)) = H_b(\mu)\,\beta^\top H_t\big(x, z(x)\big)^\top,$$
  總求解複雜度僅 $O(p \cdot m_y \cdot K)$。
- **免內部標註之 PIELM-IONet（Eqs. 13–21, Alg. 2）**：在無監督解資料時，針對每個訓練參數實例 $\mu_j$，直接利用隨機 Trunk 特徵及其解析導數組裝涵蓋橢圓 PDE、介面跳躍與邊界條件的線性最小二乘系統 $\tilde{H}\beta = \tilde{T}$ 求得該實例之 Trunk 輸出權重；接著收集所有實例的權重為目標矩陣 $\tilde{T}_b$，以 QR 預條件 Branch ELM 一步求得 $\tilde{\theta} = Q_b^\top \tilde{T}_b$（回推 $\theta = R_b^{-1}\tilde{\theta}$），最終以 $\tilde{u} = \tilde{H}_b \theta H_t^\top$ 實現跨參數快速推論。

### 4.2 核心架構與工程維度對照表

| 比較維度 | IONet (Wu et al., 2024) | XI-DeepONet (Bi et al., 2024/2025) | ELM-IONet (Li et al., 2026) |
| --- | --- | --- | --- |
| 不連續表徵機制 | 顯式多子域拆分（$I$ 組獨立 Branch & Trunk） | 連續水平集特徵 $\Phi(x) \in \{|\phi|, \operatorname{ReLU}(\phi)\}$ 雙端注入 | $(d+1)$ 維分段常數延拓投影 $z(x) \in \{-1, +1\}$ |
| 強跳躍 $[\![u]\!]_\Gamma \neq 0$ | **原生支援**（獨立子域 Trunk 直接求差） | 須經 Remark 1 人工延拓函數減法歸約 | **原生支援**（$z=\pm 1$ 切片直接求差） |
| 可變介面幾何泛化 | 不支援（感測點與子網綁定於固定 $\Gamma$） | **核心優勢**（單次訓練零樣本推論新半徑／形狀） | 支援有限維參數化介面（如 Ex. 4.7 可變半徑 $r \in [0.4, 0.6]$） |
| 輸入函數空間規模 | 任意無限維不連續 GRF 函數空間（多輸入） | 無限維源項 GRF $f$ ＋ 無限維水平集 $\Phi$ | 目前主要驗證於有限維標量／常數參數向量（Sec. 5 明確限制） |
| 最佳化與數值條件數 | Adam 一階梯度下降；受損失權重 $\lambda_i$ 敏感 | Adam＋二階連鎖律自動微分；計算圖較重 | **雙側 QR／Gram–Schmidt 正交預條件閉式解**（徹底消弭病態） |
| 典型訓練耗時 | 0.17–0.76 小時（V100 GPU）；多幾何須線性重訓 | ~1.35 小時（4856 s, RTX 4090，一次涵蓋多幾何） | **DDELM: 0.16–1.21 秒**；**PIELM: 32–148 秒**（RTX 4070 Laptop） |
| 典型相對 $L^2$ 精度 | $10^{-3}$ 級（1D 單／多輸入、三子域） | $10^{-3}$–$10^{-2}$ 級（1D/2D 高對比可變介面） | **$10^{-4}$–$10^{-7}$ 級**（1D/2D 五瓣花 / 3D 球面） |
| 主要結構瓶頸 | 固定介面限制；子域數 $I$ 增加時多 Trunk 膨脹 | 強跳躍需前處理；需預先提供平滑 $\phi(x)$；自動微分負擔高 | 尚待擴展至無限維 GRF 輸入；PIELM 逐樣本組裝線性系統且限線性 PDE |

### 4.3 三篇核心論文實證基準數據彙整（100% 源自原文表格）

#### A. IONet 與 XI-DeepONet（無限維 GRF 輸入與可變介面泛化）

| 論文來源 | 基準問題設定 | 對照組表現（Relative $L^2$） | 核心方法表現（Relative $L^2$ / 耗時） |
| --- | --- | --- | --- |
| `wu2024ionet` Table 1 | 1D 強跳躍 $[\![u]\!]=1$，變係數 $a(x)$，172K 參數 | DD-DeepONet: `9.82e-2` (0.10 h)<br>PI-DeepONet: `4.70e-1` (0.36 h) | **DD-IONet**: `3.95e-3 ± 1.43e-3` (0.17 h)<br>**PI-IONet**: `8.30e-3 ± 7.92e-3` (0.44 h) |
| `wu2024ionet` Table 2 | 1D 多輸入 $\mathcal{G}:(f,h,a,b)\to u$（8 Branch, 213K 參） | PI-DeepONet: $u$=`2.96e-1`, $\nabla u$=`3.06e-1` | **PI-IONet**: $u$=`3.48e-3 ± 3.05e-3`, $\nabla u$=`8.84e-3 ± 4.51e-3` (0.76 h) |
| `bi2024xideeponet` Table 2 | 1D 固定介面 $x_\Gamma=0.5$ 等參校準（~141K 參） | DeepONet: `3.5e-1`；IONet: `2.7e-3` | **XI-DeepONet**: `3.3e-3`（與 IONet 同數量級） |
| `bi2024xideeponet` Table 3 | 1D **9 個可變介面位置** $x_\Gamma \in [0.3, 0.7]$ | IONet（須訓練 9 次）: `3.9e-3`（**11,457 s**） | **XI-DeepONet**（僅訓練 1 次）: `5.2e-3`（**4,856 s**，省時逾 57%） |
| `bi2024xideeponet` Table 4 | 2D **千倍高對比**（$a^+/a^-=1000$）可變圓半徑 $r_0 \in [0.4, 0.8]$ | —（零內部資料訓練，133,801 參數） | **PI-XI-DeepONet**: $r_0=0.5$: `5.08e-3`；$r_0=0.6$: `1.48e-3`；$r_0=0.7$: `1.30e-3` |

#### B. ELM-IONet（QR 預條件消融、極速閉式訓練與 2D/3D 複雜幾何，Li et al., IJCM 2026）

| 原文表格與算例 | 問題設定 | DeepONet 基線 | 無 QR 之 DDELM-IONet-1 | DDELM-IONet（閉式解） | PIELM-IONet（零內部資料） |
| --- | --- | --- | --- | --- | --- |
| **Table 3** (Ex. 4.1) | 1D 變擴散係數 $\alpha_2 \in [50, 140]$（$p=320$） | `4.13e-3` (262 s) | `5.96e-3` | **`2.93e-5` (0.16 s)** | `6.06e-5` (88 s) |
| **Table 4** (Ex. 4.2) | 1D 強跳躍 $[\![u]\!]=1$，變源項 $f \in [0, 50]$ | `1.04e-2` (261 s) | `8.07e-2` | **`4.62e-7` (0.17 s)** | **`3.89e-7` (89 s)** |
| **Table 6** (Ex. 4.4) | 2D 圓形介面 $r=0.5$，$\alpha_2 \in [70, 80]$（28.8K 參） | `6.14e-3` (257 s) | — | **`7.94e-4` (0.27 s)** | `8.47e-4` (32 s) |
| **Table 9** (Ex. 4.7) | 2D **可變圓形介面半徑** $r \in [0.4, 0.6]$ | — | — | — | **`3.38e-4` (148 s)** |
| **Table 10** (Ex. 4.8) | 2D **五瓣花形介面**（非凸高曲率） | `9.57e-1` (263 s) | — | **`7.91e-5` (1.21 s)** | `1.85e-3` (116 s) |
| **Table 13** (Ex. 4.11) | 3D **球面強跳躍** $[\![u]\!]=1$，聯合變參 $(f, \alpha_2)$ | `2.53e-2` (263 s) | — | **`4.28e-4` (0.32 s)** | `7.01e-4` (37 s) |

### 4.4 實務選型準則（When Each Wins）

- **選用 `IONet`（或多子域 $P \ge 3$ 時升級為 `φ-DeepONet`）**：當介面幾何固定、輸入係數或源項為任意無限維不連續函數空間（如 GRF）、且存在強解值跳躍與無配對資料需求時；若介面達 $P \ge 3$ 層，`φ-DeepONet` 可在相近精度下免除多 Trunk 參數量與計算成本倍增。
- **選用 `XI-DeepONet`**：當介面位置、半徑或形狀在測試階段連續變化（如液滴形變、微結構設計最佳化），需要單一模型零樣本跨幾何推論且不依賴配對解資料時（遇強跳躍則配合 Remark 1 延拓減法或結合指示函數擴增）。
- **選用 `ELM-IONet`**：當輸入參數屬有限維參數族（或可先經低維 PCA/KL 截斷壓縮）、PDE 為線性橢圓系統且追求秒級訓練與 $10^{-4}$–$10^{-7}$ 高精度時；其雙側 QR 預條件對比（Table 3/4 帶來 2–5 個數量級精度躍升）亦為所有基於隨機特徵或兩階段訓練的介面算子提供必備數值線性代數準則。

---

## 5. 從 Elliptic Interface Operator 邁向 Stokes Interface Operator 的設計藍圖與開放問題

截至 2026 年，橢圓介面算子學習已發展出相當完整的架構譜系，然而**針對兩相不可壓縮 Stokes 介面問題的純神經算子學習仍處於高度開放的研究前沿**——現有具代表性的神經方法（如 `Stokes DCC-PINN` 與 `Hybrid NN-MAC`）皆仍屬於單實例求解器。以下結合本語料庫 10 篇文獻的結構洞見，提出四項具體、可直接著手實作與發表的 **Stokes 介面神經算子設計藍圖與開放問題**。

### 5.1 挑戰一：混合正則性耦合（壓力強跳躍＋速度導數尖點）→ 雙擴增 Trunk 算子藍圖

在 Stokes 介面問題中，單一類型的介面擴增無法同時服務速度與壓力兩場：
- 若對速度場使用分段常數指示函數 $I_\phi \in \{-1, +1\}$（如 DCSNN / ELM-IONet 單一標籤），會容許非物理的速度斷裂 $[\![\mathbf{u}]\!]_\Gamma \neq \mathbf{0}$，破壞流體跨介面連續性並誘發質量洩漏；
- 若對壓力場僅使用連續尖點特徵 $|\phi(\mathbf{x})|$（如標準 XI-DeepONet），則無法表達由表面張力主導的壓力強跳躍 $[\![p]\!]_\Gamma \neq 0$。

#### 藍圖 A：可變單液滴架構 `Stokes-XI-DeepONet`（融合 `Stokes DCC-PINN` ＋ `XI-DeepONet`）

令輸入物理與幾何參數集合為 $\boldsymbol{\eta} = (\phi, \kappa, \mu^-, \mu^+, \mathbf{g}, \mathbf{f}_\Gamma)$，以多分支 MIONet 骨幹編碼幾何與外力資訊，並為速度與壓力分別配置具專屬正則性先驗的**雙擴增 Trunk（Dual-Augmented Trunk）**：

$$\mathbf{u}_\theta(\boldsymbol{\eta})(\mathbf{x}) = \sum_{k=1}^{m_u} \mathbf{b}_k^{(u)}(\boldsymbol{\eta}) \odot \mathbf{t}_k^{(u)}\!\big(\mathbf{x}, \Phi_{\text{cusp}}(\mathbf{x})\big) + \mathbf{b}_0^{(u)}, \qquad \Phi_{\text{cusp}}(\mathbf{x}) \in \big\{|\phi(\mathbf{x})|,\; \operatorname{ReLU}(\phi(\mathbf{x}))\big\},$$

$$p_\theta(\boldsymbol{\eta})(\mathbf{x}) = \sum_{k=1}^{m_p} b_k^{(p)}(\boldsymbol{\eta})\, t_k^{(p)}\!\big(\mathbf{x}, I_\phi(\mathbf{x})\big) + b_0^{(p)}, \qquad I_\phi(\mathbf{x}) = \begin{cases} -1, & \phi(\mathbf{x}) < 0, \\ +1, & \phi(\mathbf{x}) > 0. \end{cases}$$

其中共用幾何–物理 Branch 表徵可採分解式乘積（或獨立投影頭以確保速度與壓力基底維度符合 LBB 相容性 $m_u > m_p$）：

$$\mathbf{b}^{(u)}(\boldsymbol{\eta}) = \mathbf{W}_u\Big(\mathbf{b}_{\text{geom}}(\phi, \kappa) \odot \mathbf{b}_{\text{force}}(\mathbf{g}, \mathbf{f}_\Gamma) \odot \mathbf{b}_{\text{visc}}(\mu^-, \mu^+)\Big), \qquad \mathbf{b}^{(p)}(\boldsymbol{\eta}) = \mathbf{W}_p\Big(\mathbf{b}_{\text{geom}}(\phi, \kappa) \odot \mathbf{b}_{\text{force}}(\mathbf{g}, \mathbf{f}_\Gamma) \odot \mathbf{b}_{\text{visc}}(\mu^-, \mu^+)\Big).$$

此設計具備兩大結構性優勢：
1. **速度連續性硬保證**：由於 $\Phi_{\text{cusp}}(\mathbf{x})$ 於 $\Gamma$ 上連續為零，$[\![\mathbf{u}_\theta]\!]_\Gamma \equiv \mathbf{0}$ 恆成立，無需額外速度跳躍懲罰項；
2. **極簡解析應力跳躍計算**：承襲 `Stokes DCC-PINN`（Tseng & Lai, Eqs. 3.4–3.7），壓力跳躍與黏性梯度跳躍（以 $\Phi_{\text{cusp}} = |\phi|$ 為例）可直接由 Trunk 閉式表達：
   $$[\![p_\theta]\!]_\Gamma(\mathbf{x}_\Gamma) = \sum_{k=1}^{m_p} b_k^{(p)}(\boldsymbol{\eta})\Big(t_k^{(p)}(\mathbf{x}_\Gamma, +1) - t_k^{(p)}(\mathbf{x}_\Gamma, -1)\Big),$$
   $$[\![\mu \nabla u_{\theta,j}]\!]_\Gamma(\mathbf{x}_\Gamma) = [\![\mu]\!]\nabla_{\mathbf{x}} U_{\theta,j}(\mathbf{x}_\Gamma, 0) + (\mu^+ + \mu^-)\,\partial_z U_{\theta,j}(\mathbf{x}_\Gamma, 0)\,\nabla\phi(\mathbf{x}_\Gamma),$$
   僅需對每個訓練實例施加 $d$ 條耦合應力平衡殘差 $\big[\!\big[(-p_\theta\mathbf{I} + \mu(\nabla\mathbf{u}_\theta + \nabla\mathbf{u}_\theta^\top))\mathbf{n}\big]\!\big]_\Gamma + \mathbf{f}_\Gamma = \mathbf{0}$，徹底省去傳統增廣 IIM 在 2D/3D 的 6 至 9 條手工局部跳躍推導。

#### 藍圖 B：多液滴／多相架構 `Stokes-φ-DeepONet`（融合 `φ-DeepONet` ＋ 雙軌擴增）

當流場包含 $P \ge 3$ 個獨立液滴、氣泡或異質流體相時，壓力端可將二值指示函數 $I_\phi$ 升級為 `φ-DeepONet` 之可學習非線性類別嵌入 $\boldsymbol{\phi}_{\text{cat}}(\mathbf{x}) = \sigma(\mathbf{E}\mathbf{1}(\mathbf{x})) \in \mathbb{R}^D$，讓單一壓力 Trunk 在不複製 $P$ 個子網路的前提下捕捉所有相界壓力跳躍；速度端則持續輸入全域連續的最小有號距離尖點特徵 $|\phi_{\min}(\mathbf{x})|$（或多液滴距離特徵向量），兼顧多相擴展性與跨介面速度連續性。

### 5.2 挑戰二：不可壓縮約束（$\nabla \cdot \mathbf{u} = 0$）三條路線的權衡分析

不可壓縮條件是區分 Stokes 介面算子與純橢圓介面算子的最關鍵物理約束。我們系統比較三條可行路線的數學性質與工程代價：

#### 路線 A：軟物理殘差懲罰（Soft Residual Enforcement）
- **作法**：直接輸出原始變數 $(\mathbf{u}_\theta, p_\theta)$，於損失中加入 $\lambda_{\text{div}} \|\nabla\cdot\mathbf{u}_\theta\|_{L^2(\Omega^\pm)}^2$（同 `Stokes DCC-PINN`）。
- **優劣**：天然相容 2D/3D、任意不規則域與高黏度對比 $\mu^- \neq \mu^+$，且維持二階微分計算圖；缺點是無法精確滿足 $\nabla\cdot\mathbf{u} = 0$，用於動態液滴追蹤時殘餘散度可能導致累積體積漂移與介面寄生流（spurious currents）。

#### 路線 B：2D 流函數／3D 向量位勢硬約束（Hard Divergence-Free Streamfunction $\mathbf{u} = \nabla^\perp \psi$）
- **作法**：在 2D 中令 $\mathbf{u}_\theta = (\partial_y \psi_\theta, -\partial_x \psi_\theta) = \nabla^\perp \psi_\theta$（3D 採向量位勢 $\mathbf{u}_\theta = \nabla\times\boldsymbol{\psi}_\theta$），使 $\nabla\cdot\mathbf{u}_\theta \equiv 0$ 結構性恆成立。
- **跨介面高階正則性陷阱（關鍵數學洞見）**：由於物理速度 $\mathbf{u} = \nabla^\perp \psi$ 必須在介面 $\Gamma$ 處保持連續且具一階導數尖點（$[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}, [\![\nabla\mathbf{u}]\!]_\Gamma \neq \mathbf{0}$），對應的流函數 $\psi$ 必須具備**高一階的正則性躍遷**：
  $$[\![\psi]\!]_\Gamma = 0, \qquad [\![\nabla\psi]\!]_\Gamma = \mathbf{0} \quad (\psi \in C^1(\Omega)), \qquad [\![\nabla^2 \psi]\!]_\Gamma \neq \mathbf{0}, \qquad [\![\nabla\Delta\psi]\!]_\Gamma \neq \mathbf{0}.$$
  **直接後果**：若對流函數 Trunk 套用一階尖點特徵 $|\phi(\mathbf{x})|$，其一階導數在 $\Gamma$ 跳躍，將導致速度 $\mathbf{u} = \nabla^\perp\psi$ 不連續而違背物理！因此流函數 Trunk 必須改採 **$C^1$ 光滑、$C^2$ 尖點** 的二階水平集擴增特徵，例如：
  $$\Phi_2(\mathbf{x}) := \phi(\mathbf{x})|\phi(\mathbf{x})| \qquad \text{或} \qquad \Phi_2(\mathbf{x}) := \big(\operatorname{ReLU}(\phi(\mathbf{x}))\big)^2,$$
  （對 $\Phi_2 = \phi|\phi|$ 而言）其梯度 $\nabla\Phi_2 = 2|\phi|\nabla\phi$ 在 $\Gamma$ 處平滑歸零（嚴格保證 $[\![\mathbf{u}]\!]_\Gamma = \mathbf{0}$），而 Hessian $\nabla^2\Phi_2$ 跨介面產生非零跳躍 $4\nabla\phi\nabla\phi^\top$（原生捕捉黏性速度導數尖點）。
- **代價**：雖達機器精度無散度，但將動量方程中的黏性項 $\mu\Delta\mathbf{u} = \mu\nabla^\perp\Delta\psi$ 推升至**三階空間微分**（自動微分計算圖規模與梯度病態暴增），且 3D 向量位勢須額外施加規範條件（如 Coulomb gauge $\nabla\cdot\boldsymbol{\psi} = 0$）。

#### 路線 C：算子化奇異–正則混合分解（Operatorized `Hybrid NN-MAC`）
- **作法**：將 `chang2024stokesmac`（`Hybrid NN-MAC`）升級為算子學習架構：訓練一個輕量級的**介面奇異部神經算子**
  $$\mathcal{G}_{\text{sing}} : \big(\phi, \mathbf{f}_\Gamma, [\![\mathbf{g}]\!]_\Gamma\big) \longmapsto \big(p_s, \mathbf{u}_s\big)\big|_{\Omega^-},$$
  僅需沿介面 $\Gamma$ 施加跳躍與相容性條件（免除整個計算域的 PDE 體積殘差訓練！）；推論階段將 $\mathcal{G}_{\text{sing}}$ 毫秒級輸出的奇異部源項 $(\nabla p_s - \mu\Delta\mathbf{u}_s, -\nabla\cdot\mathbf{u}_s)$ 注入快速正則交錯網格 MAC／Uzawa（或 Leray 投影）求解器求得光滑部分 $(p_r, \mathbf{u}_r)$ 並疊加。
- **優劣**：同時獲得 $10^{-7}$ 級嚴格離散無散度、清晰網格收斂階與極簡介面監督訓練；目前限制在於常黏度快速 FFT 求解器假設 $\mu^- = \mu^+$ 與規則外域，欲推廣至 $\mu^- \neq \mu^+$ 兩相流，須以預條件變係數 Stokes 求解器（如 AMG-Uzawa）或搭配正則部無散度神經算子（如投影式 FNO / CNO）承接。

| 不可壓縮路線 | 質量守恆精度 | 最高微分階數 | 支援 $\mu^- \neq \mu^+$ | 3D 與不規則外域 | 建議適用場景 |
| --- | --- | --- | --- | --- | --- |
| **A. 軟散度殘差**（`Stokes-XI-DeepONet`） | 近似（視 $\lambda_{\text{div}}$） | 2 階 | **原生支援**（可達 $10^3$ 對比） | **原生支援** | 一般高黏度比、不規則域、3D 端到端算子學習 |
| **B. 2D 流函數硬約束**（$\Phi_2 = \phi|\phi|$） | **機器精度**（$\sim 10^{-15}$） | 3 階（$\nabla^\perp\Delta\psi$） | 支援（應力項含 2 階導數） | 2D 佳；3D 需規範固定 | 2D 長時程液滴演化、嚴格體積守恆需求 |
| **C. 算子化 Hybrid NN-MAC** | **離散精確**（$\sim 10^{-7}$） | 2 階（僅介面評估） | 常黏度最速；變黏度需 AMG | 需規則交錯網格 | 規則流道高精度基準、對收斂階與無散度有硬要求者 |

### 5.3 挑戰三：可變／移動液滴幾何、表面張力曲率耦合與高黏度對比病態

1. **顯式幾何與曲率 Branch 條件化**：毛細表面張力 $\mathbf{f}_\Gamma = -\gamma\kappa\mathbf{n}$ 取決於水平集之二階空間導數 $\kappa = \nabla\cdot(\nabla\phi/|\nabla\phi|)$。若僅將離散 $\phi(\mathbf{y}_j)$ 送入 Branch，網路必須在粗疏感測點上隱式近似二階曲率微分，極易放大雜訊並低估高曲率尖端（如花瓣液滴瓣尖）的拉普拉斯壓力跳躍。建議在幾何 Branch 明確提供多通道輸入 $\big[\phi(\mathbf{y}), \mathbf{n}(\mathbf{y}), \kappa(\mathbf{y})\big]$（或於介面採樣點上直接以點雲／圖神經網路編碼 $(\mathbf{X}_\Gamma, \mathbf{n}_\Gamma, \kappa_\Gamma)$），顯著穩定壓力跳躍預測。
2. **高黏度比 $\mu^+/\mu^- \gg 1$ 之無因次殘差平衡與 LBB 維度配置**：當 $\mu^+/\mu^- = 10^3$ 時，動量方程 $-\mu^\pm\Delta\mathbf{u} + \nabla p = \mathbf{g}$ 在兩相子域間的梯度量級相差三個數量級。建議：(a) 依子域黏度對動量殘差施加歸一化權重 $w_{\text{mom}}^\pm \propto (\mu^\pm + \bar{\mu})^{-1}$ 或以黏度幾何平均 $\sqrt{\mu^-\mu^+}$ 無因次化壓力與應力；(b) 參照有限元素 Taylor–Hood 思想與 `Stokes DCC-PINN` 經驗（$(N_p, N_u) = (40, 120)$），設計速度 Trunk 基底秩嚴格高於壓力 Trunk（$m_u \ge 2 m_p$）以維持數值 inf-sup 穩定性；(c) 以二階曲率預條件最佳化器（如 `roy2026phideeponet` 驗證勝過 Adam 的 **SOAP**，或小規模參數下的 **LM**）取代單純 Adam。

### 5.4 挑戰四：訓練效率躍升（`Stokes-ELM-IONet`）與社群開放基準建設

#### 1. 線性鞍點結構與 `Stokes-ELM-IONet` 加速構想

關鍵觀察在於：**給定任意介面幾何 $\phi$ 與黏滯係數 $\mu^\pm$ 後，不可壓縮 Stokes 介面系統對未知場 $(\mathbf{u}, p)$ 是完全線性的**！這使得 `ELM-IONet`（Li et al., 2026）的隨機特徵＋QR 正交預條件範式得以自然推廣至 Stokes 介面算子：

- 建構**雙隨機特徵 Trunk 矩陣**：速度端 $H_{t,u}(\mathbf{x}, |\phi(\mathbf{x})|) = Q_{t,u} R_{t,u}$ 與壓力端 $H_{t,p}(\mathbf{x}, I_\phi(\mathbf{x})) = Q_{t,p} R_{t,p}$。
- **資料驅動版 `DDELM-Stokes-IONet`**：給定配對速度與壓力快照矩陣 $(U, P)$ 與 QR 正交化 Branch 特徵 $H_b(\boldsymbol{\eta}) = Q_b R_b$，一步閉式投影即可同時求得雙場算子權重：
  $$\tilde{\beta}_u = Q_{t,u}^\top U Q_b, \qquad \tilde{\beta}_p = Q_{t,p}^\top P Q_b,$$
  訓練耗時可由數小時壓縮至秒級，並可在推論後附加輕量離散無散度投影修正。
- **物理資訊版 `PIELM-Stokes-IONet`**：免除內部標註資料，對每個訓練樣本組裝單一耦合線性最小二乘鞍點矩陣（整合動量殘差、散度殘差、外邊界與 $d$ 條介面應力跳躍行），經 QR/SVD 精確求解該樣本之速度／壓力係數後，再由 QR 預條件 Branch ELM 擬合參數至係數之映射，完全規避非凸 PINN 權重調校與緩慢收斂。

#### 2. 倡議建立四層級標準化開放 Stokes 介面算子基準集

目前文獻缺乏統一的 Stokes 介面神經算子公開基準（既有算例分散於 `Stokes DCC-PINN`、`Hybrid NN-MAC` 與傳統 IIM 論文中）。為加速社群公平比較，建議建立以下四層級開放基準套件：

1. **Tier 1（可變圓形液滴・常黏度解析解）**：$\Omega = [-2, 2]^2$，$r_0 \in [0.35, 0.65]$，參數化法向／切向奇異力 $\mathbf{f}_\Gamma$；同時評測速度 $L^2 / L^\infty$、壓力 $L^2 / L^\infty$ 與全域散度 $\|\nabla\cdot\mathbf{u}\|_\infty$。
2. **Tier 2（高黏度對比可變液滴）**：$\mu^-/\mu^+ \in [10^{-3}, 10^3]$ 搭配可變圓／橢圓液滴（承襲 `tseng2023stokesdccpinn` Table 2 設定），專門檢驗高黏度比下的 LBB 穩定性與應力張量跳躍殘差。
3. **Tier 3（毛細表面張力驅動變形花瓣液滴）**：參數化極座標液滴 $r(\theta) = r_0 + \sum_{k=2}^{K} (a_k \cos k\theta + b_k \sin k\theta)$ 配合曲率力 $\mathbf{f}_\Gamma = -\gamma\kappa\mathbf{n}$（承襲 `tseng2023stokesdccpinn` Ex. 5 與 `chang2024stokesmac` Ex. 2），評測高曲率壓力跳躍精度、渦偶極拓撲保真度與無外力下之寄生流抑制能力。
4. **Tier 4（多液滴互動與準靜態時間步推進）**：包含 $P \ge 3$ 液滴之多介面拓撲，或以單一訓練完成之 Stokes 介面算子驅動拉格朗日介面推進 $\frac{d\mathbf{X}_\Gamma}{dt} = \mathbf{u}_\theta(\mathbf{X}_\Gamma)$，量化長時程液滴弛豫之累積面積／體積守恆誤差 $|\Delta V(t)| / V_0$。

---

## 6. Wave 2 實證基準：`elliptic_interface_2d` 實驗設計與量測彙整

為使本綜述的理論分析與 `neural-operator-zoo` Studio B 互動數值實驗室緊密銜接，本專案於 Wave 2 實作並執行第 5 組完全可重現之確定性 CPU PDE 基準——**`elliptic_interface_2d`**（實驗腳本 `experiments/pde_elliptic_interface2d.py`，結果資料集 `public/data/pde/elliptic_interface_2d.json`，總 CPU 執行耗時 `72.8 s`）。

### 6.1 確定性基準實驗協定（`seed=42`, CPU Reproducible）

- **幾何與介面設定**：2D 方形計算域 $\Omega = [-1, 1]^2$，$32 \times 32$ 規則網格（$m_y = 1024$ 空間點），內嵌**可變半徑圓形介面** $\Gamma = \{x^2 + y^2 = r_0^2\}$，其中半徑 $r_0 \sim \mathcal{U}[0.35, 0.65]$ 隨樣本變動，有號水平集函數為 $\phi(x, y) = \sqrt{x^2 + y^2} - r_0$。
- **高對比介質與單通道輸入**：內域擴散係數固定為 $\alpha^- = 1$，外域係數於 $\alpha^+ \sim \mathcal{U}[10, 50]$ 取樣。資料集以分段常數場 $\alpha(x, y) = \alpha^- \mathbf{1}_{\phi < 0} + \alpha^+ \mathbf{1}_{\phi \ge 0}$ 作為單通道輸入（同時唯一決定介面半徑 $r_0$ 與係數對比度 $\alpha^+$）。
- **精確解析強跳躍＋通量跳躍真值**：
  $$u^-(x, y) = \frac{r^2}{\alpha^-} + 0.35\,xy, \qquad u^+(x, y) = \frac{r^2}{\alpha^+} + \left(\frac{1}{\alpha^-} - \frac{1}{\alpha^+}\right) r_0^2 + 0.85 + 0.25\sin(\pi x)\cos(\pi y),$$
  在 $\Gamma$ 上同時具備非零強解值跳躍 $[\![u]\!]_\Gamma \neq 0$ 與通量跳躍 $[\![\alpha\partial_n u]\!]_\Gamma \neq 0$。
- **受控四模型對照與訓練超參數（$N_{\text{train}} = 160$，$N_{\text{test}} = 40$，相同切分 `rng(42 + 400)`）**：
  1. **`vanilla_deeponet`**（`lu2021deeponet`）：`CNNBranch2d` 編碼 $\alpha(x,y)$ ＋ `(64, 64)` `Tanh` 平滑 MLP Trunk $(x,y)$（基底秩 `rank = 24`）。
  2. **`ionet_fixed`**（`wu2024ionet`）：以固定參考圓 $r_{\text{ref}} = 0.5$ 執行顯式子域拆分之雙 Branch／雙 Trunk 架構（參數量為 Vanilla 之 2 倍），用於實證固定介面切分於可變幾何下的退化現象。
  3. **`xi_deeponet`**（`bi2024xideeponet`）：水平集擴增 2 通道 Branch $[\alpha, \phi]$ ＋ 單一擴增 Trunk $(x, y, |\phi|, I_\phi)$（僅較 Vanilla 增加 272 個參數），跨可變半徑泛化。
     *(註：模型 1–3 皆採相同訓練排程：`AdamW(lr=3e-3, weight_decay=1e-4)`＋`CosineAnnealingLR`，`epochs = 260`，`batch_size = 32`。)*
  4. **`elm_ionet`**（`li2026elmionet`）：於 $(x, y, |\phi|, I_\phi)$（Trunk）與僅由可觀測場 $(\alpha, \phi)$ 提取之空間摘要特徵（Branch）上建構 $p = 80$ 維隨機 `Tanh` 特徵，透過雙側 SVD 正則化 QR 預條件（`ridge_trunk = 1e-6`, `ridge_branch = 1e-5`）一步閉式求解 $p \times p = 6{,}400$ 個讀出權重。

### 6.2 四模型整體測試精度、參數量與訓練耗時實測（$N_{\text{test}} = 40$）

| 模型 ID | 模型名稱 | 對應論文 | 測試集平均相對 $L^2$ 誤差 | 參數量 | CPU 訓練耗時 | 相對 Vanilla 改善倍率 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `vanilla_deeponet` | Vanilla DeepONet | `lu2021deeponet` | **0.15617** (`15.62%`) | 54,353 | 12.14 s | 基準（`1.00×`） |
| `ionet_fixed` | IONet (Fixed $r_0 = 0.5$) | `wu2024ionet` | **0.10921** (`10.92%`) | 108,706 | 18.94 s | 誤差降 **`1.43×`**（參數量 `2.00×`） |
| `xi_deeponet` | XI-DeepONet | `bi2024xideeponet` | **0.014892** (`1.49%`) | 54,625 | 39.69 s | 誤差降 **`10.49×`**（vs. IONet Fixed 降 **`7.33×`**） |
| `elm_ionet` | ELM-IONet | `li2026elmionet` | **0.004134** (`0.41%`) | 6,400 | **1.53 s** | 誤差降 **`37.78×`**，較 XI-DeepONet 加速 **`25.9×`** |

上述 `seed=42` 實測結果完整驗證三項核心科學假說：
1. **消除平滑 Trunk 過度平滑效應**：`xi_deeponet` 僅比 `vanilla_deeponet` 增加 272 個輸入層參數（`54,625` vs. `54,353`），即將測試集平均相對 $L^2$ 誤差由 `0.15617` 壓低至 `0.014892`（**降低 `10.49×`**），直接印證水平集與子域指示擴增對捕捉跨介面強跳躍的決定性作用。
2. **揭示固定子域拆分的幾何失配瓶頸**：`ionet_fixed` 雖動用雙倍參數（`108,706`），在可變半徑測試集上的平均相對 $L^2$ 誤差仍高達 `0.10921`（較 `xi_deeponet` 劣化 **`7.33×`**），實證第 2.4 節所述之可變介面 Kolmogorov $n$-width 與固定切分失效機制。
3. **驗證 QR 預條件 ELM 閉式求解的精度與速度雙重優勢**：`elm_ionet` 以 `6,400` 個讀出權重於 CPU 僅耗時 **`1.53 s`** 即達成 **`0.004134`**（`0.41%`）最低相對 $L^2$ 誤差，較 `vanilla_deeponet` 精確 **`37.78×`**、較 `xi_deeponet` 精確 **`3.60×`** 且快 **`25.9×`**，全程無任何數值病態或 NaN/Inf。

### 6.3 跨半徑分層誤差分析與 Studio B 零水平集輪廓診斷

Studio B 互動實驗室匯出 4 組橫跨小半徑、參考半徑、大半徑與高係數對比的代表性測試樣本，並於 2D 熱圖即時疊加 $\phi(x, y) = 0$ 零水平集虛線輪廓。逐樣本實測誤差（Rel $L^2$ / 最大逐點絕對誤差 $\max |e|$）如下表所示：

| 匯出樣本 | 介面半徑 $r_0$ | 外域係數 $\alpha^+$ | 水平集 $\phi$ 範圍 | Vanilla DeepONet | IONet (Fixed $r_{\text{ref}}=0.5$) | XI-DeepONet | ELM-IONet |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sample_1`（小半徑） | `0.371` | `41.99` | `[-0.3253, 1.0433]` | `0.14356` / `0.5468` | `0.10105` / `0.5027` | `0.015675` / `0.0589` | **`0.0032317`** / `0.0089` |
| `sample_2`（參考半徑） | `0.502` | `18.82` | `[-0.4559, 0.9127]` | `0.15030` / `0.6100` | **`0.031458`** / `0.1695` | `0.013696` / `0.0527` | **`0.0011153`** / `0.0051` |
| `sample_3`（大半徑） | `0.628` | `26.12` | `[-0.5828, 0.7858]` | `0.18537` / `0.5877` | `0.15267` / `0.5696` | `0.017644` / `0.1013` | **`0.0028854`** / `0.0093` |
| `sample_4`（高對比） | `0.553` | `47.14` | `[-0.5070, 0.8617]` | `0.16539` / `0.6365` | `0.13625` / `0.6799` | `0.015046` / `0.0643` | **`0.0017616`** / `0.0079` |

從逐半徑分層數據與 Studio B 誤差熱圖上的 $\phi(x, y) = 0$ 輪廓疊加可清晰觀察四項關鍵現象：
- **平滑 Trunk 的全域介面過衝（`vanilla_deeponet`）**：誤差在四組樣本中均維持於 `0.1436`–`0.1854`（峰值誤差 `0.55`–`0.64`），誤差熱圖呈現緊貼 $\phi(x,y) = 0$ 圓周的亮帶，證實全域 `Tanh` 基底無法消除強跳躍過衝。
- **固定切分 IONet 的「甜蜜點脆弱性」（`ionet_fixed`）**：當真實介面半徑恰與固定切分半徑重合時（`sample_2`，$r_0 = 0.502 \approx r_{\text{ref}} = 0.5$），`ionet_fixed` 展現極佳子域解耦效果，誤差驟降至 **`0.031458`**（較 Vanilla 降 `4.78×`）；然而一旦真實半徑偏離 $0.5$（`sample_1` $r_0 = 0.371$、`sample_3` $r_0 = 0.628$ 或 `sample_4` $r_0 = 0.553$），真實跳躍落入單一光滑子域網路內部，誤差立即反彈至 **`0.1011`–`0.1527`**，在誤差圖上於 $r_0$ 與 $r_{\text{ref}} = 0.5$ 兩圓環之間形成明顯的雙環偽影。
- **水平集擴增的跨幾何穩健性（`xi_deeponet`）**：不論介面半徑縮至 `0.371`、擴至 `0.628` 或外域對比度升至 `47.14`，誤差均穩定維持於 **`0.0137`–`0.0176`**（`1.37%`–`1.76%`），誤差熱圖上之介面亮環幾乎完全消失。
- **閉式正交預條件的極致均勻精度（`elm_ionet`）**：在全部 4 組樣本上均保持 **`0.00112`–`0.00323`**（`0.11%`–`0.32%`）相對 $L^2$ 誤差與 **$< 0.01$** 之最大逐點誤差（`0.0051`–`0.0093`），為第 5.4 節提出之 `Stokes-ELM-IONet` 加速藍圖提供了直接的 CPU 數值實證支持。

---

## 7. 參考文獻（References）

### 核心介面算子與前驅文獻（Track 7 `interface-problems`）

1. **Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022).** A discontinuity capturing shallow neural network for elliptic interface problems (*DCSNN*). *Journal of Computational Physics*, 469, 111576. (`arXiv:2106.05587`, `doi:10.1016/j.jcp.2022.111576`)
2. **Tseng, Y.-H., & Lai, M.-C. (2023).** A discontinuity and cusp capturing PINN for Stokes interface problems with discontinuous viscosity and singular forces (*Stokes DCC-PINN*). *Annals of Applied Mathematics*, 39(4), 385–405. (`arXiv:2307.09236`, `doi:10.4208/aam.oa-2023-0028`)
3. **Sarma, A. K., Roy, S., Annavarapu, C., Roy, P., & Jagannathan, S. (2024).** Interface PINNs (I-PINNs): A physics-informed neural networks framework for interface problems. *Computer Methods in Applied Mechanics and Engineering*, 429, 117135. (`doi:10.1016/j.cma.2024.117135`)
4. **Chang, C.-C., Dai, C.-Y., Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2024).** A hybrid neural-network and MAC scheme for Stokes interface problems (*Hybrid NN-MAC*). *East Asian Journal on Applied Mathematics*, 14(3), 490–511. (`arXiv:2306.06333`, `doi:10.4208/eajam.2024-006.060424`)
5. **Wu, S., Zhu, A., Tang, Y., & Lu, B. (2024).** Solving parametric elliptic interface problems via interfaced operator network (*IONet*). *Journal of Computational Physics*, 514, 113217. (`arXiv:2308.14537`, `doi:10.1016/j.jcp.2024.113217`)
6. **Bi, R., Chen, J., & Deng, W. (2024/2025).** XI-DeepONet: An operator learning method for elliptic interface problems. *Journal of Computational Physics*, 538, 114164 (2025). (`arXiv:2407.15043`)
7. **Du, T., Xu, X., Kong, W., Li, Y., & Huang, Z. (2024).** Physics-Informed Tailored Finite Point Operator Network for Parametric Interface Problems (*PI-TFPONet*). `arXiv:2409.10284`.
8. **Cavallazzi, G. M., Pérez-Cuadrado, M., & Pinelli, A. (2025/2026).** Walsh-Hadamard Neural Operators for Solving PDEs with Discontinuous Coefficients (*WHNO*). *Journal of Computational Physics*, 563, 115124 (2026). (`arXiv:2511.07347`)
9. **Li, J., Deng, T., Liu, K., & Ying, J. (2026).** An efficient and accurate operator learning for elliptic interface problems (*ELM-IONet*). *International Journal of Computer Mathematics*. (`doi:10.1080/00207160.2026.2723794`)
10. **Roy, S., Castonguay, S. T., Roy, P., & Shields, M. D. (2026).** $\phi$-DeepONet: A Discontinuity Capturing Neural Operator. `arXiv:2604.08076`.

### 上游基礎算子與相關文獻（Neural Operator Zoo Corpus）

11. **Lu, L., Jin, P., Pang, G., Zhang, Z., & Karniadakis, G. E. (2021).** Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators. *Nature Machine Intelligence*, 3, 218–229. (`lu2021deeponet`)
12. **Wang, S., Wang, H., & Perdikaris, P. (2021).** Learning the solution operator of parametric partial differential equations with physics-informed DeepONets. *Science Advances*, 7(40). (`wang2021pideeponet`)
13. **Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021).** Fourier Neural Operator for Parametric Partial Differential Equations (*FNO*). *ICLR 2021*. (`li2021fno`)
14. **Jin, P., Meng, S., & Lu, L. (2022).** MIONet: Learning multiple-input operators via tensor product. *SIAM Journal on Scientific Computing*, 44(6), A3490–A3514. (`jin2022mionet`)
15. **Lee, S., & Shin, Y. (2024).** On the training and generalization of deep operator networks (*Two-Step DeepONet*). *SIAM Journal on Scientific Computing*, 46(4). (`lee2024twostep`)
16. **He, J., Koric, S., Abueidda, D., Najafi, A., & Jasiuk, I. (2024).** Geom-DeepONet: A point-cloud-based deep operator network for field predictions on 3D parameterized geometries. *CMAME*, 429, 117130. (`he2024geomdeeponet`)
