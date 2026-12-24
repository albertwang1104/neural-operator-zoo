"""Shared utilities, seeding, metrics, PyTorch operator modules, and JSON exporter
for the Neural Operator Zoo reproducible CPU PDE benchmark suite.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "public" / "data" / "pde"

# Editorial academic track palette (consistent with src/styles/editorial.css)
MODEL_COLORS = {
    "vanilla_deeponet": "#2B5B84",   # Foundation blue
    "pod_deeponet": "#9C4A2D",       # Basis / n-width terracotta
    "two_step_qr_deeponet": "#2E6F5E",  # Physics / orthogonal green
    "shift_deeponet": "#9C4A2D",     # Basis / n-width terracotta
    "pi_deeponet": "#2E6F5E",        # Physics-informed green
    "fno_1d": "#6D4C91",             # Spectral operator violet
    "fno_2d": "#6D4C91",             # Spectral operator violet
}


def set_seed(seed: int = 42) -> None:
    """Pin Python, NumPy, and PyTorch CPU seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable real scalar parameters in a PyTorch module."""
    return int(
        sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
    )


def rel_l2(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """Compute relative L2 error ||pred - target||_2 / (||target||_2 + eps)."""
    pred_arr = np.asarray(pred, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)
    num = float(np.linalg.norm(pred_arr - target_arr))
    den = float(np.linalg.norm(target_arr))
    return num / (den + eps)


def round_sig(value: float, sig: int = 5) -> float:
    """Round a finite float to `sig` significant digits; clamp near-zero to 0.0."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float encountered during export: {val}")
    if abs(val) < 1e-12:
        return 0.0
    return float(f"{val:.{sig}g}")


def round_nested(data: Any, sig: int = 5) -> Any:
    """Recursively convert NumPy arrays/scalars/lists to JSON-safe Python lists
    with floats rounded to `sig` significant digits.
    """
    if isinstance(data, np.ndarray):
        data = data.tolist()
    if isinstance(data, (list, tuple)):
        return [round_nested(item, sig=sig) for item in data]
    if isinstance(data, (float, np.floating)):
        return round_sig(float(data), sig=sig)
    if isinstance(data, (int, np.integer)):
        return int(data)
    return data


def write_json(path: Path, payload: dict[str, Any]) -> int:
    """Serialize `payload` as compact strict JSON (no NaN/Inf) and return size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size


def compute_basis_decomposition(
    branch_coeffs: np.ndarray,
    trunk_modes: np.ndarray,
    bias: float,
    ground_truth: np.ndarray,
    include_trunk_modes: bool = True,
    sig: int = 5,
) -> dict[str, Any]:
    """Compute rank-p partial-sum reconstruction errors for DeepONet basis inspection.

    Parameters
    ----------
    branch_coeffs:
        Array of shape (P,) containing branch weights b_k(u).
    trunk_modes:
        Array of shape (P, N) containing flattened trunk basis functions tau_k(y).
    bias:
        Scalar bias b_0.
    ground_truth:
        Target field flattened to shape (N,).
    include_trunk_modes:
        Whether to embed `trunkModes` (P x N) inside the returned object.
    """
    b = np.asarray(branch_coeffs, dtype=np.float64).reshape(-1)
    tau = np.asarray(trunk_modes, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64).reshape(-1)
    rank = b.shape[0]
    if tau.shape != (rank, gt.shape[0]):
        raise ValueError(
            f"trunk_modes shape {tau.shape} incompatible with rank={rank} and N={gt.shape[0]}"
        )

    b0 = float(bias)
    running = np.full_like(gt, b0, dtype=np.float64)
    rel_l2_by_rank: list[float] = []
    for k in range(rank):
        running = running + b[k] * tau[k]
        rel_l2_by_rank.append(round_sig(rel_l2(running, gt), sig=sig))

    result: dict[str, Any] = {
        "bias": round_sig(b0, sig=sig),
        "branchCoeffs": round_nested(b, sig=sig),
        "relL2ByRank": rel_l2_by_rank,
    }
    if include_trunk_modes:
        result["trunkModes"] = round_nested(tau, sig=sig)
    return result


def order_modes_by_energy(
    branch_coeffs: np.ndarray,
    trunk_modes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort basis modes in descending order of RMS contribution ||b_k||_rms * ||tau_k||_2.

    Supports both shared trunk modes (P, M) and per-sample trunk modes (N, P, M).
    Returns (sorted_branch_coeffs, sorted_trunk_modes, perm_indices).
    """
    b = np.asarray(branch_coeffs, dtype=np.float64)  # (N, P)
    tau = np.asarray(trunk_modes, dtype=np.float64)
    if tau.ndim == 2:
        # Shared trunk: (P, M)
        b_rms = np.sqrt(np.mean(b**2, axis=0))
        t_norm = np.linalg.norm(tau, axis=1)
        energy = b_rms * t_norm
        perm = np.argsort(-energy)
        return b[:, perm], tau[perm, :], perm
    elif tau.ndim == 3:
        # Per-sample trunk: (N, P, M)
        # Contribution energy averaged over samples
        contrib = np.abs(b) * np.linalg.norm(tau, axis=2)
        energy = np.mean(contrib, axis=0)
        perm = np.argsort(-energy)
        return b[:, perm], tau[:, perm, :], perm
    raise ValueError(f"Unsupported trunk_modes ndim={tau.ndim}")


# ---------------------------------------------------------------------------
# Neural Operator Building Blocks
# ---------------------------------------------------------------------------


def _make_activation(name: str) -> nn.Module:
    name_l = name.lower()
    if name_l == "tanh":
        return nn.Tanh()
    if name_l == "gelu":
        return nn.GELU()
    if name_l == "silu":
        return nn.SiLU()
    if name_l == "relu":
        return nn.ReLU()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    """Compact fully-connected network with Xavier initialization."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            lin = nn.Linear(prev, h)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(_make_activation(activation))
            prev = h
        out_layer = nn.Linear(prev, out_dim)
        nn.init.xavier_uniform_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNBranch2d(nn.Module):
    """Compact 2D CNN Branch encoder for 2D field inputs (Lu et al., 2022)."""

    def __init__(self, out_dim: int, in_channels: int = 1, grid_size: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        reduced = grid_size // 8
        flat_dim = 32 * reduced * reduced
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class VanillaDeepONet(nn.Module):
    """Standard unstacked DeepONet (Lu et al., 2021):
    G(u)(y) = b_0 + sum_{k=1}^P b_k(u) * tau_k(y).
    """

    def __init__(
        self,
        branch_in: int,
        trunk_in: int,
        p: int = 16,
        branch_hidden: Sequence[int] = (64, 64),
        trunk_hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
        branch_net: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.p = p
        self.branch = (
            branch_net
            if branch_net is not None
            else MLP(branch_in, branch_hidden, p, activation=activation)
        )
        self.trunk = MLP(trunk_in, trunk_hidden, p, activation=activation)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = self.branch(u)  # (B, P)
        t = self.trunk(y)   # (M, P)
        return b @ t.T + self.bias

    @torch.no_grad()
    def decompose(self, u: torch.Tensor, y: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.branch(u).cpu().numpy()       # (B, P)
        t = self.trunk(y).T.cpu().numpy()      # (P, M)
        return b, t, float(self.bias.item())


class PODDeepONet(nn.Module):
    """POD-DeepONet (Lu et al., 2022):
    Exact SVD/POD spatial basis modes tau_k(y) paired with a learned Branch b_k(u).
    G(u)(y) = b_0 + sum_{k=1}^P b_k(u) * phi_k(y).
    """

    def __init__(
        self,
        branch_in: int,
        pod_modes: np.ndarray,
        mean_bias: float = 0.0,
        branch_hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
        branch_net: nn.Module | None = None,
    ) -> None:
        super().__init__()
        modes_t = torch.as_tensor(pod_modes, dtype=torch.float32)  # (P, M)
        self.p = modes_t.shape[0]
        self.register_buffer("pod_modes", modes_t)
        self.register_buffer("bias", torch.tensor([float(mean_bias)], dtype=torch.float32))
        self.branch = (
            branch_net
            if branch_net is not None
            else MLP(branch_in, branch_hidden, self.p, activation=activation)
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b = self.branch(u)  # (B, P)
        return b @ self.pod_modes + self.bias

    @torch.no_grad()
    def decompose(self, u: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.branch(u).cpu().numpy()
        t = self.pod_modes.cpu().numpy()
        return b, t, float(self.bias.item())


class TwoStepQRDeepONet(nn.Module):
    """Two-Step DeepONet with QR-orthogonalized Trunk (Lee & Shin, 2024):
    Step 1: Train neural Trunk with per-sample latent weights A, then QR-orthogonalize
            the trunk matrix T = Q R so Q^T Q = I_P.
    Step 2: Train MLP Branch directly against exact projected coefficients C* = (S - b_0) Q.
    """

    def __init__(
        self,
        branch_in: int,
        trunk_in: int,
        p: int = 16,
        branch_hidden: Sequence[int] = (64, 64),
        trunk_hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.p = p
        self.branch = MLP(branch_in, branch_hidden, p, activation=activation)
        self.trunk = MLP(trunk_in, trunk_hidden, p, activation=activation)
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("q_modes", torch.zeros(p, 1))
        self._qr_ready = False

    def fit_step1_trunk(
        self,
        y_grid: torch.Tensor,
        s_train: torch.Tensor,
        epochs: int = 750,
        lr: float = 5e-3,
    ) -> torch.Tensor:
        """Step 1: Train trunk + latent coefficients, then QR-orthogonalize trunk columns.

        Returns exact projected target branch coefficients C* of shape (N_train, P).
        """
        n_train, _ = s_train.shape
        latent_a = nn.Parameter(torch.randn(n_train, self.p) * 0.05)
        with torch.no_grad():
            self.bias.fill_(float(s_train.mean().item()))

        opt = torch.optim.Adam(
            list(self.trunk.parameters()) + [latent_a, self.bias],
            lr=lr,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        for _ in range(epochs):
            opt.zero_grad()
            t_mat = self.trunk(y_grid)  # (M, P)
            pred = latent_a @ t_mat.T + self.bias
            loss = F.mse_loss(pred, s_train)
            loss.backward()
            opt.step()
            scheduler.step()

        with torch.no_grad():
            t_mat = self.trunk(y_grid).detach()  # (M, P)
            a_rms = torch.sqrt(torch.mean(latent_a.detach() ** 2, dim=0))
            t_norm = torch.linalg.norm(t_mat, dim=0)
            perm = torch.argsort(a_rms * t_norm, descending=True)
            t_sorted = t_mat[:, perm]

            q_mat, _ = torch.linalg.qr(t_sorted, mode="reduced")  # (M, P), Q^T Q = I_P
            c_raw = (s_train - self.bias) @ q_mat  # (N_train, P)
            c_energy = torch.linalg.norm(c_raw, dim=0)
            q_perm = torch.argsort(c_energy, descending=True)
            q_ordered = q_mat[:, q_perm]
            c_star = c_raw[:, q_perm]

            self.q_modes = q_ordered.T.contiguous()  # (P, M)
            self._qr_ready = True

        return c_star.detach()

    def fit_step2_branch(
        self,
        u_train: torch.Tensor,
        c_star: torch.Tensor,
        epochs: int = 1000,
        lr: float = 4e-3,
        batch_size: int = 160,
    ) -> None:
        """Step 2: Train branch MLP against orthogonalized target coefficients C*."""
        if not self._qr_ready:
            raise RuntimeError("Call fit_step1_trunk() before fit_step2_branch().")

        opt = torch.optim.Adam(self.branch.parameters(), lr=lr, weight_decay=1e-6)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
        n = u_train.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                pred_c = self.branch(u_train[idx])
                loss = F.mse_loss(pred_c, c_star[idx])
                loss.backward()
                opt.step()
            scheduler.step()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if not self._qr_ready:
            raise RuntimeError("TwoStepQRDeepONet trunk QR basis has not been initialized.")
        b = self.branch(u)
        return b @ self.q_modes + self.bias

    @torch.no_grad()
    def decompose(self, u: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.branch(u).cpu().numpy()
        t = self.q_modes.cpu().numpy()
        return b, t, float(self.bias.item())


class ShiftDeepONet(nn.Module):
    """Shift-DeepONet (Hadorn, 2022):
    Branch predicts both linear weights b_k(u) and affine coordinate warps
    (alpha(u), beta(u)) feeding trunk modes tau_k(alpha(u) * y + beta(u)) to overcome
    the linear Kolmogorov n-width barrier on transport/advection problems.
    """

    def __init__(
        self,
        branch_in: int,
        p: int = 16,
        n_warps: int = 4,
        branch_hidden: Sequence[int] = (64, 64),
        trunk_hidden: Sequence[int] = (48, 48),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.p = p
        self.n_warps = n_warps
        self.branch_coeff = MLP(branch_in, branch_hidden, p, activation=activation)
        self.branch_warp = MLP(branch_in, branch_hidden, 2 * n_warps, activation=activation)
        with torch.no_grad():
            last_linear = self.branch_warp.net[-1]
            assert isinstance(last_linear, nn.Linear)
            last_linear.weight.mul_(0.05)
            last_linear.bias.zero_()
        self.trunk = MLP(n_warps, trunk_hidden, p, activation=activation)
        self.bias = nn.Parameter(torch.zeros(1))

    def _shifted_trunk(self, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute sample-specific shifted trunk modes of shape (B, P, M)."""
        warp = self.branch_warp(u)  # (B, 2 * n_warps)
        raw_alpha = warp[:, : self.n_warps]
        beta = warp[:, self.n_warps :]
        alpha = F.softplus(raw_alpha + 0.54132485) + 0.05  # (B, n_warps)

        y_tilde = alpha[:, None, :] * y[None, :, :] + beta[:, None, :]
        bsz, n_pts, _ = y_tilde.shape
        tau = self.trunk(y_tilde.reshape(bsz * n_pts, self.n_warps))  # (B*M, P)
        return tau.reshape(bsz, n_pts, self.p).transpose(1, 2).contiguous()  # (B, P, M)

    def forward(self, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = self.branch_coeff(u)        # (B, P)
        tau = self._shifted_trunk(u, y) # (B, P, M)
        return torch.einsum("bp,bpm->bm", b, tau) + self.bias

    @torch.no_grad()
    def decompose(self, u: torch.Tensor, y: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.branch_coeff(u).cpu().numpy()        # (B, P)
        tau = self._shifted_trunk(u, y).cpu().numpy() # (B, P, M)
        return b, tau, float(self.bias.item())


class PeriodicSpaceTimeDeepONet(nn.Module):
    """DeepONet for 1D periodic space-time PDEs (used by Vanilla & PI-DeepONet on Burgers).

    Embeds x via exact periodic Fourier harmonics [sin(2*pi*k*x), cos(2*pi*k*x)] so
    periodic boundary conditions hold identically while allowing exact torch.autograd
    derivatives d/dt, d/dx, d^2/dx^2 through x and t.
    """

    def __init__(
        self,
        branch_in: int,
        p: int = 32,
        n_harmonics: int = 4,
        branch_hidden: Sequence[int] = (64, 64),
        trunk_hidden: Sequence[int] = (64, 64, 64),
    ) -> None:
        super().__init__()
        self.p = p
        self.n_harmonics = n_harmonics
        freqs = torch.arange(1, n_harmonics + 1, dtype=torch.float32) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs)
        trunk_in = 2 * n_harmonics + 1
        self.branch = MLP(branch_in, branch_hidden, p, activation="tanh")
        self.trunk = MLP(trunk_in, trunk_hidden, p, activation="tanh")
        self.bias = nn.Parameter(torch.zeros(1))

    def _encode_coords(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        angles = x * self.freqs  # (..., n_harmonics)
        return torch.cat([torch.sin(angles), torch.cos(angles), t], dim=-1)

    def forward_grid(self, u: torch.Tensor, x_flat: torch.Tensor, t_flat: torch.Tensor) -> torch.Tensor:
        """Evaluate on shared flattened coordinates (M, 1) for a batch of inputs (B, nx)."""
        b = self.branch(u)  # (B, P)
        coords = self._encode_coords(x_flat, t_flat)  # (M, 2K+1)
        tau = self.trunk(coords)  # (M, P)
        return b @ tau.T + self.bias  # (B, M)

    def forward_batched_colloc(
        self,
        u_batch: torch.Tensor,
        x_col: torch.Tensor,
        t_col: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate efficiently for B inputs paired with K collocation points each.

        u_batch: (B, nx), x_col: (B, K, 1), t_col: (B, K, 1) -> returns (B, K, 1).
        """
        b = self.branch(u_batch)  # (B, P)
        coords = self._encode_coords(x_col, t_col)  # (B, K, 2H+1)
        tau = self.trunk(coords)  # (B, K, P)
        return torch.sum(b[:, None, :] * tau, dim=-1, keepdim=True) + self.bias


class SpectralConv1d(nn.Module):
    """1D Fourier spectral convolution layer (Li et al., 2021)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, N)
        bsz, _, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(
            bsz, self.out_channels, n // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        m = min(self.modes, x_ft.shape[-1])
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], self.weights[:, :, :m])
        return torch.fft.irfft(out_ft, n=n, dim=-1)


class FNO1d(nn.Module):
    """Compact 1D Fourier Neural Operator (Li et al., 2021)."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        modes: int = 16,
        width: int = 32,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.lift = nn.Conv1d(in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(n_layers)]
        )
        self.skip_layers = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, N)
        h = self.lift(x)
        for spec, skip in zip(self.spectral_layers, self.skip_layers):
            h = F.gelu(spec(h) + skip(h))
        return self.proj(h)


class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution layer (Li et al., 2021)."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, H, W)
        bsz, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        out_ft = torch.zeros(
            bsz, self.out_channels, h, w // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(h, w), dim=(-2, -1))


class FNO2d(nn.Module):
    """Compact 2D Fourier Neural Operator (Li et al., 2021)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        modes1: int = 10,
        modes2: int = 10,
        width: int = 20,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes1, modes2) for _ in range(n_layers)]
        )
        self.skip_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, H, W)
        h = self.lift(x)
        for spec, skip in zip(self.spectral_layers, self.skip_layers):
            h = F.gelu(spec(h) + skip(h))
        return self.proj(h)
