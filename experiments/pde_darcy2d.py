"""Benchmark 4: 2D Steady-State Darcy Flow (-div(a(x, y) grad u) = 1, u|_{dOmega} = 0).

Solves 2D heterogeneous elliptic Darcy flow on a 32 x 32 grid using a 5-point
finite-volume discretization with harmonic face transmissibilities and exact
scipy.sparse.linalg.spsolve. Compares Vanilla DeepONet vs POD-DeepONet vs 2D FNO,
and exports Top-8 2D POD spatial modes and Top-8 learned Vanilla Trunk spatial modes.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F

from experiments.common import (
    CNNBranch2d,
    FNO2d,
    MODEL_COLORS,
    OUTPUT_DIR,
    PODDeepONet,
    VanillaDeepONet,
    compute_basis_decomposition,
    count_parameters,
    order_modes_by_energy,
    rel_l2,
    round_nested,
    round_sig,
    set_seed,
    write_json,
)


def sample_darcy_permeability(
    n_samples: int,
    n_grid: int = 32,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample 2D smooth two-phase permeability fields a(x, y) in [3, 12] via spectral GRF."""
    if rng is None:
        rng = np.random.default_rng(42)

    kx = np.fft.fftfreq(n_grid) * n_grid
    ky = np.fft.fftfreq(n_grid) * n_grid
    kkx, kky = np.meshgrid(kx, ky, indexing="xy")
    # Spectral covariance operator (-Delta + tau^2 I)^(-alpha)
    tau = 2.5
    alpha = 2.4
    spectrum = (tau**2 + 4.0 * (math.pi**2) * (kkx**2 + kky**2)) ** (-alpha / 2.0)
    spectrum[0, 0] = 0.0

    fields = np.empty((n_samples, n_grid, n_grid), dtype=np.float64)
    for i in range(n_samples):
        xi = rng.standard_normal((n_grid, n_grid)) + 1j * rng.standard_normal((n_grid, n_grid))
        grf = np.fft.ifft2(xi * spectrum).real
        grf = grf / (np.std(grf) + 1e-12)
        fields[i] = 3.0 + 9.0 / (1.0 + np.exp(-3.0 * grf))
    return fields


def solve_darcy_2d_fvm(a_field: np.ndarray, forcing: float = 1.0) -> np.ndarray:
    """Solve -div(a(x, y) grad u) = forcing on [0, 1]^2 with u|_{dOmega} = 0
    via 5-point finite-volume discretization with harmonic face transmissibilities.

    Parameters
    ----------
    a_field:
        Permeability array of shape (ny, nx).

    Returns
    -------
    u:
        Solution array of shape (ny, nx) with exact zero Dirichlet boundary.
    """
    ny, nx = a_field.shape
    h = 1.0 / (nx - 1)
    inv_h2 = 1.0 / (h * h)

    iy_n = ny - 2
    ix_n = nx - 2
    n_int = iy_n * ix_n

    ax_face = 2.0 * a_field[:, :-1] * a_field[:, 1:] / (a_field[:, :-1] + a_field[:, 1:])
    ay_face = 2.0 * a_field[:-1, :] * a_field[1:, :] / (a_field[:-1, :] + a_field[1:, :])

    a_west = ax_face[1:-1, :-1] * inv_h2
    a_east = ax_face[1:-1, 1:] * inv_h2
    a_south = ay_face[:-1, 1:-1] * inv_h2
    a_north = ay_face[1:, 1:-1] * inv_h2
    diag = (a_west + a_east + a_south + a_north).reshape(-1)

    rows: list[np.ndarray] = [np.arange(n_int)]
    cols: list[np.ndarray] = [np.arange(n_int)]
    vals: list[np.ndarray] = [diag]

    idx_grid = np.arange(n_int).reshape(iy_n, ix_n)

    rows.append(idx_grid[:, 1:].reshape(-1))
    cols.append(idx_grid[:, :-1].reshape(-1))
    vals.append(-a_west[:, 1:].reshape(-1))

    rows.append(idx_grid[:, :-1].reshape(-1))
    cols.append(idx_grid[:, 1:].reshape(-1))
    vals.append(-a_east[:, :-1].reshape(-1))

    rows.append(idx_grid[1:, :].reshape(-1))
    cols.append(idx_grid[:-1, :].reshape(-1))
    vals.append(-a_south[1:, :].reshape(-1))

    rows.append(idx_grid[:-1, :].reshape(-1))
    cols.append(idx_grid[1:, :].reshape(-1))
    vals.append(-a_north[:-1, :].reshape(-1))

    mat = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_int, n_int),
    ).tocsc()
    rhs = np.full(n_int, forcing, dtype=np.float64)
    u_int = spla.spsolve(mat, rhs).reshape(iy_n, ix_n)

    u = np.zeros((ny, nx), dtype=np.float64)
    u[1:-1, 1:-1] = u_int
    return u


def _train_vanilla_2d(
    a_train_img: torch.Tensor,
    u_train_flat: torch.Tensor,
    xy_grid: torch.Tensor,
    rank: int = 24,
    epochs: int = 220,
    lr: float = 3e-3,
    batch_size: int = 64,
) -> VanillaDeepONet:
    branch = CNNBranch2d(out_dim=rank, in_channels=1, grid_size=a_train_img.shape[-1])
    model = VanillaDeepONet(
        branch_in=1,
        trunk_in=2,
        p=rank,
        trunk_hidden=(64, 64),
        activation="tanh",
        branch_net=branch,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = a_train_img.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(a_train_img[idx], xy_grid)
            loss = F.mse_loss(pred, u_train_flat[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_pod_2d(
    a_train_img: torch.Tensor,
    u_train_flat: torch.Tensor,
    rank: int = 24,
    epochs: int = 280,
    lr: float = 3e-3,
    batch_size: int = 64,
) -> PODDeepONet:
    u_np = u_train_flat.numpy().astype(np.float64)
    mean_bias = float(u_np.mean())
    u_centered = u_np - mean_bias
    _, _, vt = np.linalg.svd(u_centered, full_matrices=False)
    pod_modes = vt[:rank, :].astype(np.float32)  # (P, 1024)
    c_target = torch.as_tensor(u_centered @ pod_modes.T, dtype=torch.float32)

    branch = CNNBranch2d(out_dim=rank, in_channels=1, grid_size=a_train_img.shape[-1])
    model = PODDeepONet(
        branch_in=1,
        pod_modes=pod_modes,
        mean_bias=mean_bias,
        branch_net=branch,
    )
    opt = torch.optim.Adam(model.branch.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = a_train_img.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred_c = model.branch(a_train_img[idx])
            loss = F.mse_loss(pred_c, c_target[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_fno2d(
    a_train_2d: np.ndarray,
    u_train_2d: np.ndarray,
    a_mean: float,
    a_std: float,
    u_scale: float,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 90,
    lr: float = 4.5e-3,
    batch_size: int = 32,
) -> FNO2d:
    n_train, ny, nx = a_train_2d.shape
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xx_t = torch.as_tensor(xx, dtype=torch.float32)[None, None, :, :]
    yy_t = torch.as_tensor(yy, dtype=torch.float32)[None, None, :, :]
    bc_mask = torch.zeros((1, 1, ny, nx), dtype=torch.float32)
    bc_mask[:, :, 1:-1, 1:-1] = 1.0

    a_norm = torch.as_tensor((a_train_2d - a_mean) / a_std, dtype=torch.float32)[:, None, :, :]
    inputs = torch.cat(
        [a_norm, xx_t.expand(n_train, -1, -1, -1), yy_t.expand(n_train, -1, -1, -1)], dim=1
    )
    targets = torch.as_tensor(u_train_2d / u_scale, dtype=torch.float32)[:, None, :, :]

    model = FNO2d(in_channels=3, out_channels=1, modes1=10, modes2=10, width=20, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(inputs[idx]) * bc_mask
            loss = F.mse_loss(pred, targets[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def _eval_fno2d(
    model: FNO2d,
    a_test_2d: np.ndarray,
    a_mean: float,
    a_std: float,
    u_scale: float,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    n_test, ny, nx = a_test_2d.shape
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xx_t = torch.as_tensor(xx, dtype=torch.float32)[None, None, :, :].expand(n_test, -1, -1, -1)
    yy_t = torch.as_tensor(yy, dtype=torch.float32)[None, None, :, :].expand(n_test, -1, -1, -1)
    bc_mask = torch.zeros((1, 1, ny, nx), dtype=torch.float32)
    bc_mask[:, :, 1:-1, 1:-1] = 1.0
    a_norm = torch.as_tensor((a_test_2d - a_mean) / a_std, dtype=torch.float32)[:, None, :, :]
    inputs = torch.cat([a_norm, xx_t, yy_t], dim=1)
    pred = (model(inputs) * bc_mask)[:, 0, :, :].cpu().numpy() * u_scale
    return pred


def run_darcy2d_benchmark(
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 2D Darcy Flow benchmark and write darcy_2d.json."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed + 300)

    n_grid = 32
    rank = 24
    n_train = 360
    n_test = 60

    x = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    y = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xy_grid = torch.as_tensor(
        np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1), dtype=torch.float32
    )

    a_all = sample_darcy_permeability(n_train + n_test, n_grid=n_grid, rng=rng)
    u_all = np.stack([solve_darcy_2d_fvm(a_all[i], forcing=1.0) for i in range(n_train + n_test)])

    a_train_2d, u_train_2d = a_all[:n_train], u_all[:n_train]
    a_test_2d, u_test_2d = a_all[n_train:], u_all[n_train:]

    a_mean = float(a_train_2d.mean())
    a_std = float(a_train_2d.std()) + 1e-8
    u_scale = float(np.std(u_train_2d)) + 1e-8

    a_train_img = torch.as_tensor((a_train_2d - a_mean) / a_std, dtype=torch.float32)[:, None, :, :]
    a_test_img = torch.as_tensor((a_test_2d - a_mean) / a_std, dtype=torch.float32)[:, None, :, :]
    u_train_flat = torch.as_tensor((u_train_2d / u_scale).reshape(n_train, -1), dtype=torch.float32)

    vanilla = _train_vanilla_2d(a_train_img, u_train_flat, xy_grid, rank=rank)
    pod = _train_pod_2d(a_train_img, u_train_flat, rank=rank)
    fno = _train_fno2d(a_train_2d, u_train_2d, a_mean, a_std, u_scale, x, y)

    with torch.no_grad():
        van_b, van_tau, van_bias = vanilla.decompose(a_test_img, xy_grid)
        van_b = van_b * u_scale
        van_bias = van_bias * u_scale
        van_b, van_tau, _ = order_modes_by_energy(van_b, van_tau)
        van_pred_flat = van_b @ van_tau + van_bias
        van_pred = van_pred_flat.reshape(n_test, n_grid, n_grid)

        pod_b, pod_tau, pod_bias = pod.decompose(a_test_img)
        pod_b = pod_b * u_scale
        pod_bias = pod_bias * u_scale
        pod_pred_flat = pod_b @ pod_tau + pod_bias
        pod_pred = pod_pred_flat.reshape(n_test, n_grid, n_grid)

    fno_pred = _eval_fno2d(fno, a_test_2d, a_mean, a_std, u_scale, x, y)

    van_errs = [rel_l2(van_pred[i], u_test_2d[i]) for i in range(n_test)]
    pod_errs = [rel_l2(pod_pred[i], u_test_2d[i]) for i in range(n_test)]
    fno_errs = [rel_l2(fno_pred[i], u_test_2d[i]) for i in range(n_test)]

    # Select 4 diverse test samples spanning peak pressure u_max quantiles
    u_max = np.max(u_test_2d.reshape(n_test, -1), axis=-1)
    order_idx = np.argsort(u_max)
    selected_indices = [int(order_idx[int(q * (n_test - 1))]) for q in (0.15, 0.40, 0.68, 0.90)]
    sample_labels = [
        "Sample 1 · High-Permeability Channel",
        "Sample 2 · Balanced Two-Phase Field",
        "Sample 3 · Clustered Low-k Barriers",
        "Sample 4 · High-Pressure Constricted Flow",
    ]

    samples_json: list[dict[str, Any]] = []
    for k_idx, test_idx in enumerate(selected_indices):
        gt = u_test_2d[test_idx]
        gt_flat = gt.reshape(-1)
        van_p = van_pred[test_idx]
        pod_p = pod_pred[test_idx]
        fno_p = fno_pred[test_idx]

        predictions = {
            "vanilla_deeponet": {
                "pred": round_nested(van_p),
                "absError": round_nested(np.abs(van_p - gt)),
                "relL2": round_sig(rel_l2(van_p, gt)),
            },
            "pod_deeponet": {
                "pred": round_nested(pod_p),
                "absError": round_nested(np.abs(pod_p - gt)),
                "relL2": round_sig(rel_l2(pod_p, gt)),
            },
            "fno_2d": {
                "pred": round_nested(fno_p),
                "absError": round_nested(np.abs(fno_p - gt)),
                "relL2": round_sig(rel_l2(fno_p, gt)),
            },
        }
        basis_decomp = {
            "vanilla_deeponet": compute_basis_decomposition(
                branch_coeffs=van_b[test_idx],
                trunk_modes=van_tau,
                bias=van_bias,
                ground_truth=gt_flat,
                include_trunk_modes=False,
            ),
            "pod_deeponet": compute_basis_decomposition(
                branch_coeffs=pod_b[test_idx],
                trunk_modes=pod_tau,
                bias=pod_bias,
                ground_truth=gt_flat,
                include_trunk_modes=False,
            ),
        }

        samples_json.append(
            {
                "id": f"sample_{k_idx + 1}",
                "label": sample_labels[k_idx],
                "inputLabel": "Permeability Field a(x, y)",
                "outputLabel": "Pressure Field u(x, y)",
                "input": round_nested(a_test_2d[test_idx]),
                "groundTruth": round_nested(gt),
                "predictions": predictions,
                "basisDecomposition": basis_decomp,
            }
        )

    models_meta = [
        {
            "id": "vanilla_deeponet",
            "name": "Vanilla DeepONet",
            "paperId": "lu2021deeponet",
            "meanRelL2": round_sig(float(np.mean(van_errs))),
            "params": count_parameters(vanilla),
            "color": MODEL_COLORS["vanilla_deeponet"],
        },
        {
            "id": "pod_deeponet",
            "name": "POD-DeepONet",
            "paperId": "lu2022comprehensive",
            "meanRelL2": round_sig(float(np.mean(pod_errs))),
            "params": count_parameters(pod),
            "color": MODEL_COLORS["pod_deeponet"],
        },
        {
            "id": "fno_2d",
            "name": "2D FNO",
            "paperId": "li2021fno",
            "meanRelL2": round_sig(float(np.mean(fno_errs))),
            "params": count_parameters(fno),
            "color": MODEL_COLORS["fno_2d"],
        },
    ]

    # Top-8 2D spatial modes for POD-DeepONet and Vanilla DeepONet Trunk
    pod_modes_8 = pod_tau[:8].reshape(8, n_grid, n_grid)
    van_modes_8 = van_tau[:8].reshape(8, n_grid, n_grid)

    dataset: dict[str, Any] = {
        "id": "darcy_2d",
        "dimension": "2d",
        "title": "2D Darcy Flow (Elliptic PDE & 2D Modes)",
        "titleZh": "二維 Darcy 流（橢圓偏微分方程與 2D 空間模態）",
        "equation": r"-\nabla \cdot \bigl(a(x, y)\,\nabla u(x, y)\bigr) = 1,\quad (x, y) \in (0, 1)^2,\quad u|_{\partial\Omega} = 0",
        "description": (
            "Steady-state 2D elliptic Darcy flow solved on a 32 x 32 grid via 5-point finite-volume "
            "sparse linear solver (scipy.sparse.linalg.spsolve). Compares Vanilla DeepONet, "
            "POD-DeepONet, and 2D FNO, and exports Top-8 2D POD and learned Trunk spatial modes."
        ),
        "relatedPaperIds": [
            "lu2021deeponet",
            "lu2022comprehensive",
            "li2021fno",
            "goswami2022variational",
            "kovachki2023neural",
        ],
        "grid": {
            "x": round_nested(x),
            "y": round_nested(y),
            "xLabel": "Spatial coordinate x",
            "yLabel": "Spatial coordinate y",
        },
        "models": models_meta,
        "samples": samples_json,
        "sharedBasisModes": {
            "pod_deeponet": {
                "label": "Top-8 2D POD Spatial Modes (Exact SVD)",
                "modes": round_nested(pod_modes_8),
            },
            "vanilla_deeponet": {
                "label": "Top-8 Learned 2D Trunk Modes (Vanilla DeepONet)",
                "modes": round_nested(van_modes_8),
            },
        },
    }

    out_path = output_dir / "darcy_2d.json"
    size_bytes = write_json(out_path, dataset)
    elapsed = time.perf_counter() - t0
    print(
        f"[darcy_2d] done in {elapsed:.1f}s ({size_bytes / 1024:.1f} KB) | "
        f"Vanilla={models_meta[0]['meanRelL2']:.4f}, "
        f"POD={models_meta[1]['meanRelL2']:.4f}, "
        f"FNO2d={models_meta[2]['meanRelL2']:.4f}"
    )
    return {
        "manifest_entry": {
            "id": dataset["id"],
            "file": "darcy_2d.json",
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
    }


if __name__ == "__main__":
    run_darcy2d_benchmark()
