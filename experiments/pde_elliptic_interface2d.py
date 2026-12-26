"""Benchmark 5: 2D Variable-Radius Elliptic Interface PDE
(-div(alpha(x, y) grad u) = f, [u]_Gamma = g_D, [alpha d_n u]_Gamma = g_N).

Solves a 2D circular elliptic interface problem on [-1, 1]^2 (32 x 32 grid) with
variable interface radius r_0 in [0.35, 0.65] and outer diffusivity alpha^+ in [10, 50]
(alpha^- = 1), using an exact analytical solution exhibiting both strong solution jump
and flux jump across the zero level-set Gamma = {phi(x, y) = 0}.

Compares four operator paradigms on the exact same train/test split (seed=42):
  1. Vanilla DeepONet (Lu et al., 2021): CNN branch on alpha(x, y) + smooth MLP trunk on (x, y).
  2. Fixed-Interface IONet (Wu et al., 2024): Two domain-decomposed Branch+Trunk pairs split
     along a fixed reference circle r_ref = 0.5 (Omega_1^ref: r < 0.5, Omega_2^ref: r >= 0.5).
  3. XI-DeepONet (Bi et al., 2024): 2-channel CNN branch on [alpha_norm, phi] + augmented
     MLP trunk on (x, y, |phi(x, y)|, I_phi(x, y)) with I_phi = sign(phi) in {-1, +1}.
  4. ELM-IONet (Li et al., 2026): Extension-and-projection randomized Tanh features solved
     in closed form via regularized QR / SVD preconditioning (zero NaNs across variable radii;
     params = p * p readout weights matching ELM-IONet Table 2/6).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.common import (
    CNNBranch2d,
    MLP,
    MODEL_COLORS,
    OUTPUT_DIR,
    VanillaDeepONet,
    count_parameters,
    rel_l2,
    round_nested,
    round_sig,
    set_seed,
    write_json,
)

# Editorial academic track palette (consistent with src/styles/editorial.css)
INTERFACE_MODEL_COLORS = {
    "vanilla_deeponet": MODEL_COLORS["vanilla_deeponet"],  # #2B5B84 Foundation blue
    "ionet_fixed": "#9E6B1E",  # Geometry / fixed-domain ochre
    "xi_deeponet": "#A22C58",  # Interface problems crimson (--track-interface-problems)
    "elm_ionet": "#2E6F5E",  # Orthogonal / QR-preconditioned emerald
}


def generate_elliptic_interface_dataset(
    n_samples: int,
    n_grid: int = 32,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Generate deterministic 2D variable-radius elliptic interface fields on [-1, 1]^2.

    For each sample:
      - r_0 ~ U[0.35, 0.65], alpha^+ ~ U[10, 50], alpha^- = 1.0
      - phi(x, y) = sqrt(x^2 + y^2) - r_0
      - alpha(x, y) = alpha^- * 1_{phi < 0} + alpha^+ * 1_{phi >= 0}
      - u^-(x, y) = r^2 / alpha^- + 0.35 * x * y
      - u^+(x, y) = r^2 / alpha^+ + (1/alpha^- - 1/alpha^+) * r_0^2 + 0.85
                    + 0.25 * sin(pi * x) * cos(pi * y)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    x = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    y = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rr = np.sqrt(xx**2 + yy**2)
    r2 = xx**2 + yy**2
    osc = 0.25 * np.sin(np.pi * xx) * np.cos(np.pi * yy)
    cross = 0.35 * xx * yy

    r0 = rng.uniform(0.35, 0.65, size=n_samples)
    alpha_plus = rng.uniform(10.0, 50.0, size=n_samples)
    alpha_minus = 1.0

    alpha_fields = np.empty((n_samples, n_grid, n_grid), dtype=np.float64)
    phi_fields = np.empty((n_samples, n_grid, n_grid), dtype=np.float64)
    u_fields = np.empty((n_samples, n_grid, n_grid), dtype=np.float64)

    for i in range(n_samples):
        r0_i = float(r0[i])
        ap_i = float(alpha_plus[i])
        phi = rr - r0_i
        outside = phi >= 0.0

        alpha_i = np.where(outside, ap_i, alpha_minus)
        u_minus = r2 / alpha_minus + cross
        u_plus = (
            r2 / ap_i
            + (1.0 / alpha_minus - 1.0 / ap_i) * (r0_i**2)
            + 0.85
            + osc
        )
        u_i = np.where(outside, u_plus, u_minus)

        alpha_fields[i] = alpha_i
        phi_fields[i] = phi
        u_fields[i] = u_i

    return {
        "x": x,
        "y": y,
        "xx": xx,
        "yy": yy,
        "rr": rr,
        "r0": r0,
        "alpha_plus": alpha_plus,
        "alpha": alpha_fields,
        "phi": phi_fields,
        "u": u_fields,
    }


class FixedInterfaceIONet(nn.Module):
    """Fixed-interface domain-decomposed DeepONet (Wu et al., 2024 IONet baseline).

    Splits the spatial domain along a fixed reference circle r_ref = 0.5 into
    Omega_1^ref (r < r_ref) and Omega_2^ref (r >= r_ref), equipping each subdomain
    with its own independent Branch + Trunk pair.
    """

    def __init__(
        self,
        mask_in: torch.Tensor,
        rank: int = 24,
        grid_size: int = 32,
        trunk_hidden: tuple[int, ...] = (64, 64),
    ) -> None:
        super().__init__()
        self.register_buffer("mask_in", mask_in.bool())
        self.register_buffer("mask_out", (~mask_in).bool())

        self.branch_in = CNNBranch2d(out_dim=rank, in_channels=1, grid_size=grid_size)
        self.trunk_in = MLP(2, trunk_hidden, rank, activation="tanh")
        self.bias_in = nn.Parameter(torch.zeros(1))

        self.branch_out = CNNBranch2d(out_dim=rank, in_channels=1, grid_size=grid_size)
        self.trunk_out = MLP(2, trunk_hidden, rank, activation="tanh")
        self.bias_out = nn.Parameter(torch.zeros(1))

    def forward(self, alpha_img: torch.Tensor, xy_grid: torch.Tensor) -> torch.Tensor:
        bsz = alpha_img.shape[0]
        n_pts = xy_grid.shape[0]
        out = torch.empty((bsz, n_pts), dtype=alpha_img.dtype, device=alpha_img.device)

        b_in = self.branch_in(alpha_img)  # (B, P)
        t_in = self.trunk_in(xy_grid[self.mask_in])  # (M_in, P)
        out[:, self.mask_in] = b_in @ t_in.T + self.bias_in

        b_out = self.branch_out(alpha_img)  # (B, P)
        t_out = self.trunk_out(xy_grid[self.mask_out])  # (M_out, P)
        out[:, self.mask_out] = b_out @ t_out.T + self.bias_out
        return out


class XIDeepONet2D(nn.Module):
    """Level-set augmented Extended Interface DeepONet (Bi et al., 2024).

    - Branch: 2-channel CNN on [alpha_norm(x, y), phi(x, y)]
    - Trunk:  MLP on augmented coordinates (x, y, |phi(x, y)|, I_phi(x, y))
              where I_phi = sign(phi) in {-1, +1} (with sign(0) = +1).
    """

    def __init__(
        self,
        rank: int = 24,
        grid_size: int = 32,
        trunk_hidden: tuple[int, ...] = (64, 64),
    ) -> None:
        super().__init__()
        self.branch = CNNBranch2d(out_dim=rank, in_channels=2, grid_size=grid_size)
        self.trunk = MLP(4, trunk_hidden, rank, activation="tanh")
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_2ch: torch.Tensor, trunk_coords: torch.Tensor) -> torch.Tensor:
        # branch_2ch: (B, 2, H, W), trunk_coords: (B, M, 4)
        b = self.branch(branch_2ch)  # (B, P)
        tau = self.trunk(trunk_coords)  # (B, M, P)
        return torch.einsum("bp,bmp->bm", b, tau) + self.bias


def _build_augmented_trunk_features(
    xx: np.ndarray,
    yy: np.ndarray,
    phi_batch: np.ndarray,
) -> np.ndarray:
    """Build (N, M, 4) augmented Trunk features [x, y, |phi|, I_phi] with sign(0)=+1."""
    n = phi_batch.shape[0]
    x_flat = xx.reshape(1, -1).repeat(n, axis=0)
    y_flat = yy.reshape(1, -1).repeat(n, axis=0)
    phi_flat = phi_batch.reshape(n, -1)
    abs_phi = np.abs(phi_flat)
    i_phi = np.where(phi_flat >= 0.0, 1.0, -1.0)
    return np.stack([x_flat, y_flat, abs_phi, i_phi], axis=-1)


def _train_vanilla_interface(
    a_train_img: torch.Tensor,
    u_train_norm: torch.Tensor,
    xy_grid: torch.Tensor,
    rank: int = 24,
    epochs: int = 260,
    lr: float = 3e-3,
    batch_size: int = 32,
) -> tuple[VanillaDeepONet, float]:
    t0 = time.perf_counter()
    branch = CNNBranch2d(out_dim=rank, in_channels=1, grid_size=a_train_img.shape[-1])
    model = VanillaDeepONet(
        branch_in=1,
        trunk_in=2,
        p=rank,
        trunk_hidden=(64, 64),
        activation="tanh",
        branch_net=branch,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = a_train_img.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(a_train_img[idx], xy_grid)
            loss = F.mse_loss(pred, u_train_norm[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, time.perf_counter() - t0


def _train_ionet_fixed(
    a_train_img: torch.Tensor,
    u_train_norm: torch.Tensor,
    xy_grid: torch.Tensor,
    mask_in_ref: torch.Tensor,
    rank: int = 24,
    epochs: int = 260,
    lr: float = 3e-3,
    batch_size: int = 32,
) -> tuple[FixedInterfaceIONet, float]:
    t0 = time.perf_counter()
    model = FixedInterfaceIONet(
        mask_in=mask_in_ref,
        rank=rank,
        grid_size=a_train_img.shape[-1],
        trunk_hidden=(64, 64),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = a_train_img.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(a_train_img[idx], xy_grid)
            loss = F.mse_loss(pred, u_train_norm[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, time.perf_counter() - t0


def _train_xi_deeponet(
    branch_2ch_train: torch.Tensor,
    trunk_aug_train: torch.Tensor,
    u_train_norm: torch.Tensor,
    rank: int = 24,
    epochs: int = 260,
    lr: float = 3e-3,
    batch_size: int = 32,
) -> tuple[XIDeepONet2D, float]:
    t0 = time.perf_counter()
    model = XIDeepONet2D(
        rank=rank,
        grid_size=branch_2ch_train.shape[-1],
        trunk_hidden=(64, 64),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = branch_2ch_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(branch_2ch_train[idx], trunk_aug_train[idx])
            loss = F.mse_loss(pred, u_train_norm[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, time.perf_counter() - t0


def _extract_elm_branch_descriptors(
    alpha_fields: np.ndarray,
    phi_fields: np.ndarray,
) -> np.ndarray:
    """Construct observable input descriptors from (alpha(x, y), phi(x, y)) fields only.

    Combines 4x4 block-averaged spatial grids of alpha and phi with global summary
    statistics (mean, std, min, max, inner area fraction, inverse outer diffusivity),
    requiring zero ground-truth labels.
    """
    n, ny, nx = alpha_fields.shape
    # 4 x 4 block pooling (each block is 8 x 8 on a 32 x 32 grid)
    a_pool = alpha_fields.reshape(n, 4, ny // 4, 4, nx // 4).mean(axis=(2, 4)).reshape(n, -1)
    p_pool = phi_fields.reshape(n, 4, ny // 4, 4, nx // 4).mean(axis=(2, 4)).reshape(n, -1)

    a_flat = alpha_fields.reshape(n, -1)
    p_flat = phi_fields.reshape(n, -1)

    a_min = np.min(a_flat, axis=1, keepdims=True)
    a_max = np.max(a_flat, axis=1, keepdims=True)
    a_mean = np.mean(a_flat, axis=1, keepdims=True)
    a_std = np.std(a_flat, axis=1, keepdims=True)
    inv_a_max = 1.0 / (a_max + 1e-8)
    log_a_max = np.log(a_max + 1e-8)

    p_min = np.min(p_flat, axis=1, keepdims=True)
    p_max = np.max(p_flat, axis=1, keepdims=True)
    p_mean = np.mean(p_flat, axis=1, keepdims=True)
    frac_in = np.mean(p_flat < 0.0, axis=1, keepdims=True)

    return np.concatenate(
        [
            a_pool,
            p_pool,
            a_min,
            a_max,
            a_mean,
            a_std,
            inv_a_max,
            log_a_max,
            p_min,
            p_max,
            p_mean,
            frac_in,
        ],
        axis=1,
    )


def _regularized_qr_pinv(r_mat: np.ndarray, ridge: float) -> np.ndarray:
    """Compute regularized inverse T = R^+ via SVD of upper-triangular R from QR.

    Because H = Q R with Q^T Q = I, (H^T H + ridge * I)^(-1) H^T = T Q^T where
    T = V diag(s / (s^2 + ridge)) U^T for R = U diag(s) V^T. Always finite, zero NaNs.
    """
    u_svd, s_vals, vt_svd = np.linalg.svd(r_mat, full_matrices=False)
    s_reg = s_vals / (s_vals**2 + ridge)
    return (vt_svd.T * s_reg[None, :]) @ u_svd.T


def _fit_and_eval_elm_ionet(
    alpha_train: np.ndarray,
    phi_train: np.ndarray,
    trunk_aug_train: np.ndarray,
    u_train_flat: np.ndarray,
    alpha_test: np.ndarray,
    phi_test: np.ndarray,
    trunk_aug_test: np.ndarray,
    p: int = 80,
    ridge_trunk: float = 1e-6,
    ridge_branch: float = 1e-5,
    seed: int = 42,
) -> tuple[np.ndarray, int, float]:
    """Closed-form QR-preconditioned ELM-IONet (Li et al., 2026) for variable radii.

    Step A (Trunk extension-and-projection):
      For each training sample k, form H_t^(k) = tanh(Z_t^(k) W_t + b_t) in R^(m_y x p),
      compute QR H_t^(k) = Q_t^(k) R_t^(k) with regularized T_t^(k) = (R_t^(k))^+_ridge,
      and obtain optimal Trunk coefficients c_k = T_t^(k) (Q_t^(k))^T u_k.

    Step B (Branch ELM + Gram-Schmidt/QR preconditioning):
      Form H_b = tanh(Z_b W_b + b_b) in R^(K x p) from standardized input descriptors,
      compute QR H_b = Q_b R_b with regularized T_b = R_b^+_ridge, solve
      beta_tilde = Q_b^T C and beta = T_b beta_tilde in R^(p x p).

    Prediction:
      u_hat^(test) = H_t^(test) (beta^T h_{b,test}^T).
    """
    t0 = time.perf_counter()
    elm_rng = np.random.default_rng(seed + 901)

    n_train = alpha_train.shape[0]
    n_test = alpha_test.shape[0]

    # Branch input descriptors standardized on training split only
    desc_train = _extract_elm_branch_descriptors(alpha_train, phi_train)
    desc_test = _extract_elm_branch_descriptors(alpha_test, phi_test)
    d_mean = desc_train.mean(axis=0, keepdims=True)
    d_std = desc_train.std(axis=0, keepdims=True) + 1e-6
    zb_train = (desc_train - d_mean) / d_std
    zb_test = (desc_test - d_mean) / d_std
    d_dim = zb_train.shape[1]

    # Fixed randomized Tanh feature weights (ELM paradigm: only p x p readout beta is solved)
    w_t = elm_rng.uniform(-1.8, 1.8, size=(4, p))
    b_t = elm_rng.uniform(-1.5, 1.5, size=(1, p))

    w_b = elm_rng.uniform(-0.35, 0.35, size=(d_dim, p))
    b_b = elm_rng.uniform(-1.0, 1.0, size=(1, p))

    # Step A: per-sample Trunk QR preconditioning -> C in R^(K x p)
    c_mat = np.empty((n_train, p), dtype=np.float64)
    for k in range(n_train):
        h_tk = np.tanh(trunk_aug_train[k] @ w_t + b_t)  # (1024, p)
        q_tk, r_tk = np.linalg.qr(h_tk, mode="reduced")  # (1024, p), (p, p)
        t_tk = _regularized_qr_pinv(r_tk, ridge=ridge_trunk)
        c_mat[k] = t_tk @ (q_tk.T @ u_train_flat[k])

    # Step B: Branch QR preconditioning -> beta in R^(p x p)
    h_b_train = np.tanh(zb_train @ w_b + b_b)  # (K, p)
    q_b, r_b = np.linalg.qr(h_b_train, mode="reduced")  # (K, p), (p, p)
    t_b = _regularized_qr_pinv(r_b, ridge=ridge_branch)
    beta_tilde = q_b.T @ c_mat  # (p, p)
    beta = t_b @ beta_tilde  # (p, p)

    elapsed = time.perf_counter() - t0

    # Evaluate on test split
    h_b_test = np.tanh(zb_test @ w_b + b_b)  # (N_test, p)
    c_pred_test = h_b_test @ beta  # (N_test, p), row j is (beta^T h_{b,j}^T)^T
    u_pred_test = np.empty((n_test, trunk_aug_test.shape[1]), dtype=np.float64)
    for j in range(n_test):
        h_tj = np.tanh(trunk_aug_test[j] @ w_t + b_t)  # (1024, p)
        u_pred_test[j] = h_tj @ c_pred_test[j]

    # Readout parameter count matching ELM-IONet Table 2/6 (p * p)
    readout_params = p * p
    return u_pred_test, readout_params, elapsed


def _select_representative_samples(
    r0_test: np.ndarray,
    alpha_plus_test: np.ndarray,
) -> list[tuple[int, str]]:
    """Pick 4 distinct representative test samples spanning small, reference,
    large, and high-contrast interfaces.
    """
    chosen: list[int] = []

    def _pick_closest(values: np.ndarray, target: float) -> int:
        order = np.argsort(np.abs(values - target))
        for idx in order:
            idx_int = int(idx)
            if idx_int not in chosen:
                chosen.append(idx_int)
                return idx_int
        raise RuntimeError("Failed to select distinct test sample.")

    idx_small = _pick_closest(r0_test, 0.37)
    idx_mid = _pick_closest(r0_test, 0.50)
    idx_large = _pick_closest(r0_test, 0.63)
    idx_high_contrast = _pick_closest(alpha_plus_test, 48.0)

    specs = [
        (
            idx_small,
            f"Sample 1 · Small Radius (r₀={r0_test[idx_small]:.2f}, α⁺={alpha_plus_test[idx_small]:.1f})",
        ),
        (
            idx_mid,
            f"Sample 2 · Reference Radius (r₀={r0_test[idx_mid]:.2f}, α⁺={alpha_plus_test[idx_mid]:.1f})",
        ),
        (
            idx_large,
            f"Sample 3 · Large Radius (r₀={r0_test[idx_large]:.2f}, α⁺={alpha_plus_test[idx_large]:.1f})",
        ),
        (
            idx_high_contrast,
            f"Sample 4 · High Contrast (r₀={r0_test[idx_high_contrast]:.2f}, α⁺={alpha_plus_test[idx_high_contrast]:.1f})",
        ),
    ]
    return specs


def run_elliptic_interface2d_benchmark(
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 2D variable-radius Elliptic Interface benchmark and write elliptic_interface_2d.json."""
    t_total = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed + 400)

    n_grid = 32
    rank = 24
    n_train = 160
    n_test = 40

    raw = generate_elliptic_interface_dataset(n_train + n_test, n_grid=n_grid, rng=rng)
    x = raw["x"]
    y = raw["y"]
    xx = raw["xx"]
    yy = raw["yy"]
    rr = raw["rr"]

    a_train, a_test = raw["alpha"][:n_train], raw["alpha"][n_train:]
    phi_train, phi_test = raw["phi"][:n_train], raw["phi"][n_train:]
    u_train, u_test = raw["u"][:n_train], raw["u"][n_train:]
    r0_test = raw["r0"][n_train:]
    alpha_plus_test = raw["alpha_plus"][n_train:]

    a_mean = float(a_train.mean())
    a_std = float(a_train.std()) + 1e-8
    u_mean = float(u_train.mean())
    u_std = float(u_train.std()) + 1e-8

    a_train_norm = (a_train - a_mean) / a_std
    a_test_norm = (a_test - a_mean) / a_std

    a_train_img = torch.as_tensor(a_train_norm, dtype=torch.float32)[:, None, :, :]
    a_test_img = torch.as_tensor(a_test_norm, dtype=torch.float32)[:, None, :, :]
    u_train_norm = torch.as_tensor(
        ((u_train - u_mean) / u_std).reshape(n_train, -1), dtype=torch.float32
    )

    xy_grid = torch.as_tensor(
        np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1), dtype=torch.float32
    )
    mask_in_ref = torch.as_tensor((rr.reshape(-1) < 0.5), dtype=torch.bool)

    branch_2ch_train = torch.as_tensor(
        np.stack([a_train_norm, phi_train], axis=1), dtype=torch.float32
    )
    branch_2ch_test = torch.as_tensor(
        np.stack([a_test_norm, phi_test], axis=1), dtype=torch.float32
    )

    trunk_aug_train_np = _build_augmented_trunk_features(xx, yy, phi_train)
    trunk_aug_test_np = _build_augmented_trunk_features(xx, yy, phi_test)
    trunk_aug_train = torch.as_tensor(trunk_aug_train_np, dtype=torch.float32)
    trunk_aug_test = torch.as_tensor(trunk_aug_test_np, dtype=torch.float32)

    # Train 3 neural models + 1 closed-form ELM-IONet on identical split
    set_seed(seed + 1)
    vanilla, t_vanilla = _train_vanilla_interface(a_train_img, u_train_norm, xy_grid, rank=rank)

    set_seed(seed + 2)
    ionet, t_ionet = _train_ionet_fixed(
        a_train_img, u_train_norm, xy_grid, mask_in_ref, rank=rank
    )

    set_seed(seed + 3)
    xi_model, t_xi = _train_xi_deeponet(
        branch_2ch_train, trunk_aug_train, u_train_norm, rank=rank
    )

    elm_pred_flat, elm_params, t_elm = _fit_and_eval_elm_ionet(
        alpha_train=a_train,
        phi_train=phi_train,
        trunk_aug_train=trunk_aug_train_np,
        u_train_flat=u_train.reshape(n_train, -1),
        alpha_test=a_test,
        phi_test=phi_test,
        trunk_aug_test=trunk_aug_test_np,
        p=80,
        ridge_trunk=1e-6,
        ridge_branch=1e-5,
        seed=seed,
    )

    with torch.no_grad():
        van_pred = (
            (vanilla(a_test_img, xy_grid).cpu().numpy() * u_std + u_mean)
            .reshape(n_test, n_grid, n_grid)
        )
        ionet_pred = (
            (ionet(a_test_img, xy_grid).cpu().numpy() * u_std + u_mean)
            .reshape(n_test, n_grid, n_grid)
        )
        xi_pred = (
            (xi_model(branch_2ch_test, trunk_aug_test).cpu().numpy() * u_std + u_mean)
            .reshape(n_test, n_grid, n_grid)
        )

    elm_pred = elm_pred_flat.reshape(n_test, n_grid, n_grid)

    van_errs = [rel_l2(van_pred[i], u_test[i]) for i in range(n_test)]
    ionet_errs = [rel_l2(ionet_pred[i], u_test[i]) for i in range(n_test)]
    xi_errs = [rel_l2(xi_pred[i], u_test[i]) for i in range(n_test)]
    elm_errs = [rel_l2(elm_pred[i], u_test[i]) for i in range(n_test)]

    selected_specs = _select_representative_samples(r0_test, alpha_plus_test)

    samples_json: list[dict[str, Any]] = []
    sample_diagnostics: list[dict[str, Any]] = []
    for k_idx, (test_idx, label) in enumerate(selected_specs):
        gt = u_test[test_idx]
        van_p = van_pred[test_idx]
        ionet_p = ionet_pred[test_idx]
        xi_p = xi_pred[test_idx]
        elm_p = elm_pred[test_idx]

        predictions = {
            "vanilla_deeponet": {
                "pred": round_nested(van_p),
                "absError": round_nested(np.abs(van_p - gt)),
                "relL2": round_sig(rel_l2(van_p, gt)),
            },
            "ionet_fixed": {
                "pred": round_nested(ionet_p),
                "absError": round_nested(np.abs(ionet_p - gt)),
                "relL2": round_sig(rel_l2(ionet_p, gt)),
            },
            "xi_deeponet": {
                "pred": round_nested(xi_p),
                "absError": round_nested(np.abs(xi_p - gt)),
                "relL2": round_sig(rel_l2(xi_p, gt)),
            },
            "elm_ionet": {
                "pred": round_nested(elm_p),
                "absError": round_nested(np.abs(elm_p - gt)),
                "relL2": round_sig(rel_l2(elm_p, gt)),
            },
        }

        samples_json.append(
            {
                "id": f"sample_{k_idx + 1}",
                "label": label,
                "inputLabel": "Piecewise Diffusivity α(x, y)",
                "outputLabel": "Jump Solution u(x, y)",
                "input": round_nested(a_test[test_idx]),
                "groundTruth": round_nested(gt),
                "interfaceLevelSet": round_nested(phi_test[test_idx], sig=5),
                "predictions": predictions,
            }
        )
        sample_diagnostics.append(
            {
                "id": f"sample_{k_idx + 1}",
                "test_idx": test_idx,
                "r0": float(r0_test[test_idx]),
                "alpha_plus": float(alpha_plus_test[test_idx]),
                "relL2": {mid: predictions[mid]["relL2"] for mid in predictions},
            }
        )

    models_meta = [
        {
            "id": "vanilla_deeponet",
            "name": "Vanilla DeepONet",
            "paperId": "lu2021deeponet",
            "meanRelL2": round_sig(float(np.mean(van_errs))),
            "params": count_parameters(vanilla),
            "color": INTERFACE_MODEL_COLORS["vanilla_deeponet"],
        },
        {
            "id": "ionet_fixed",
            "name": "IONet (Fixed r₀=0.5)",
            "paperId": "wu2024ionet",
            "meanRelL2": round_sig(float(np.mean(ionet_errs))),
            "params": count_parameters(ionet),
            "color": INTERFACE_MODEL_COLORS["ionet_fixed"],
        },
        {
            "id": "xi_deeponet",
            "name": "XI-DeepONet",
            "paperId": "bi2024xideeponet",
            "meanRelL2": round_sig(float(np.mean(xi_errs))),
            "params": count_parameters(xi_model),
            "color": INTERFACE_MODEL_COLORS["xi_deeponet"],
        },
        {
            "id": "elm_ionet",
            "name": "ELM-IONet",
            "paperId": "li2026elmionet",
            "meanRelL2": round_sig(float(np.mean(elm_errs))),
            "params": elm_params,
            "color": INTERFACE_MODEL_COLORS["elm_ionet"],
        },
    ]

    dataset: dict[str, Any] = {
        "id": "elliptic_interface_2d",
        "dimension": "2d",
        "title": "2D Elliptic Interface PDE (Variable Radius & Jump Discontinuity)",
        "titleZh": "二維橢圓介面偏微分方程（可變半徑與跨介面跳變）",
        "equation": (
            r"-\nabla \cdot \bigl(\alpha(x, y)\,\nabla u\bigr) = f,\quad "
            r"[u]_{\Gamma} = g_D,\quad "
            r"[\alpha\,\partial_n u]_{\Gamma} = g_N,\quad "
            r"\Gamma = \{\phi(x, y) = 0\}"
        ),
        "description": (
            "2D circular elliptic interface problem on [-1, 1]^2 (32 x 32 grid) with variable "
            "interface radius r_0 in [0.35, 0.65], piecewise diffusivity alpha^- = 1 and "
            "alpha^+ in [10, 50], and strong solution and flux jumps across phi(x, y) = 0. "
            "Contrasts smooth Vanilla DeepONet, fixed-interface IONet (r_ref = 0.5), "
            "level-set augmented XI-DeepONet, and closed-form QR-preconditioned ELM-IONet."
        ),
        "relatedPaperIds": [
            "hu2022dcsnn",
            "wu2024ionet",
            "bi2024xideeponet",
            "li2026elmionet",
            "roy2026phideeponet",
        ],
        "grid": {
            "x": round_nested(x),
            "y": round_nested(y),
            "xLabel": "Spatial coordinate x",
            "yLabel": "Spatial coordinate y",
        },
        "models": models_meta,
        "samples": samples_json,
    }

    out_path = output_dir / "elliptic_interface_2d.json"
    size_bytes = write_json(out_path, dataset)
    elapsed = time.perf_counter() - t_total

    timings = {
        "vanilla_deeponet": t_vanilla,
        "ionet_fixed": t_ionet,
        "xi_deeponet": t_xi,
        "elm_ionet": t_elm,
        "total": elapsed,
    }

    print(
        f"[elliptic_interface_2d] done in {elapsed:.1f}s ({size_bytes / 1024:.1f} KB) | "
        f"Vanilla={models_meta[0]['meanRelL2']:.4f} ({t_vanilla:.2f}s), "
        f"IONetFixed={models_meta[1]['meanRelL2']:.4f} ({t_ionet:.2f}s), "
        f"XI-DeepONet={models_meta[2]['meanRelL2']:.4f} ({t_xi:.2f}s), "
        f"ELM-IONet={models_meta[3]['meanRelL2']:.4f} ({t_elm:.2f}s)"
    )
    for diag in sample_diagnostics:
        r = diag["relL2"]
        print(
            f"  {diag['id']} (test#{diag['test_idx']:02d}, r0={diag['r0']:.3f}, a+={diag['alpha_plus']:.2f}): "
            f"Vanilla={r['vanilla_deeponet']:.4f}, IONet={r['ionet_fixed']:.4f}, "
            f"XI={r['xi_deeponet']:.4f}, ELM={r['elm_ionet']:.4f}"
        )

    return {
        "manifest_entry": {
            "id": dataset["id"],
            "file": "elliptic_interface_2d.json",
            "dimension": dataset["dimension"],
            "title": dataset["title"],
            "titleZh": dataset["titleZh"],
            "equation": dataset["equation"],
            "description": dataset["description"],
            "relatedPaperIds": dataset["relatedPaperIds"],
            "modelCount": len(models_meta),
            "sampleCount": len(samples_json),
        },
        "elapsed": elapsed,
        "size_bytes": size_bytes,
        "models": models_meta,
        "timings": timings,
        "sample_diagnostics": sample_diagnostics,
    }


def _update_manifest_with_entry(
    output_dir: Path,
    manifest_entry: dict[str, Any],
) -> None:
    """Append or replace `elliptic_interface_2d` in manifest.json while preserving
    the first 4 benchmark entries in exact order.
    """
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = [p for p in manifest["problems"] if p["id"] != manifest_entry["id"]]
    problems.append(manifest_entry)
    manifest["problems"] = problems
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    result = run_elliptic_interface2d_benchmark()
    _update_manifest_with_entry(OUTPUT_DIR, result["manifest_entry"])
