"""Benchmark 3: 1D Viscous Burgers' Equation (u_t + u u_x = nu u_xx, nu = 0.05).

Solves periodic 1D Burgers on x in [0, 1), t in [0, 1] (64 x 33 grid) using an exact
2/3-dealiased pseudo-spectral Integrating Factor RK4 (IFRK4) solver.
Compares low-data Vanilla DeepONet (14 labeled trajectories) vs PI-DeepONet
(same 14 trajectories + exact torch.autograd PDE residual on 140 unlabeled ICs)
vs 1D FNO (translation-equivariant spectral rollout on the same 14 trajectories).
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
import torch
import torch.nn.functional as F

from experiments.common import (
    FNO1d,
    MODEL_COLORS,
    OUTPUT_DIR,
    PeriodicSpaceTimeDeepONet,
    count_parameters,
    rel_l2,
    round_nested,
    round_sig,
    set_seed,
    write_json,
)


def solve_burgers_spectral_ifrk4(
    u0: np.ndarray,
    nu: float = 0.05,
    t_final: float = 1.0,
    nt: int = 33,
    substeps: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve u_t + u u_x = nu u_xx on periodic [0, 1) via dealiased pseudo-spectral IFRK4.

    Parameters
    ----------
    u0:
        Initial conditions of shape (N_samples, nx).

    Returns
    -------
    x: (nx,), t: (nt,), u_sol: (N_samples, nt, nx)
    """
    n_samples, nx = u0.shape
    x = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float64)
    t = np.linspace(0.0, t_final, nt, dtype=np.float64)
    dt_frame = t_final / (nt - 1)
    dt = dt_frame / substeps

    k = 2.0 * math.pi * np.fft.rfftfreq(nx, d=1.0 / nx)  # (nx//2 + 1,)
    ik = 1j * k
    lin = -nu * (k**2)
    # 2/3-rule dealiasing mask
    dealias = (np.abs(np.fft.rfftfreq(nx, d=1.0 / nx)) <= (nx / 3.0)).astype(np.float64)

    e_half = np.exp(0.5 * dt * lin)
    e_full = np.exp(dt * lin)

    def nonlinear(u_hat: np.ndarray) -> np.ndarray:
        u_phys = np.fft.irfft(u_hat, n=nx, axis=-1)
        u2_hat = np.fft.rfft(u_phys * u_phys, axis=-1) * dealias
        return -0.5 * ik * u2_hat

    sol = np.zeros((n_samples, nt, nx), dtype=np.float64)
    sol[:, 0, :] = u0
    u_hat = np.fft.rfft(u0, axis=-1)

    for step_idx in range(1, nt):
        for _ in range(substeps):
            a = nonlinear(u_hat)
            b = nonlinear(e_half * (u_hat + 0.5 * dt * a))
            c = nonlinear(e_half * u_hat + 0.5 * dt * b)
            d = nonlinear(e_full * u_hat + dt * e_half * c)
            u_hat = e_full * u_hat + (dt / 6.0) * (e_full * a + 2.0 * e_half * (b + c) + d)
        sol[:, step_idx, :] = np.fft.irfft(u_hat, n=nx, axis=-1)

    return x, t, sol


def sample_burgers_ics(
    n_samples: int,
    nx: int = 64,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample smooth periodic initial conditions from a 3-harmonic random Fourier series."""
    if rng is None:
        rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, nx, endpoint=False, dtype=np.float64)
    u0 = np.zeros((n_samples, nx), dtype=np.float64)
    for m in range(1, 4):
        scale = 0.85 / (m**1.25)
        a_m = rng.normal(0.0, scale, size=(n_samples, 1))
        b_m = rng.normal(0.0, scale, size=(n_samples, 1))
        u0 += a_m * np.sin(2.0 * math.pi * m * x[None, :]) + b_m * np.cos(
            2.0 * math.pi * m * x[None, :]
        )
    return u0


def _make_spacetime_mesh(x: np.ndarray, t: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened (nt*nx, 1) tensors matching row-major [nt, nx] layout."""
    tt, xx = np.meshgrid(t, x, indexing="ij")  # (nt, nx)
    x_flat = torch.as_tensor(xx.reshape(-1, 1), dtype=torch.float32)
    t_flat = torch.as_tensor(tt.reshape(-1, 1), dtype=torch.float32)
    return x_flat, t_flat


def _train_vanilla_low_data(
    u0_sup: torch.Tensor,
    sol_sup: torch.Tensor,
    x_flat: torch.Tensor,
    t_flat: torch.Tensor,
    epochs: int = 900,
    lr: float = 3.5e-3,
) -> PeriodicSpaceTimeDeepONet:
    """Train Vanilla DeepONet strictly on the scarce supervised trajectories."""
    model = PeriodicSpaceTimeDeepONet(
        branch_in=u0_sup.shape[1],
        p=32,
        n_harmonics=4,
        branch_hidden=(64, 64),
        trunk_hidden=(64, 64, 64),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    target_flat = sol_sup.reshape(u0_sup.shape[0], -1)  # (N_sup, nt*nx)

    for _ in range(epochs):
        opt.zero_grad()
        pred = model.forward_grid(u0_sup, x_flat, t_flat)
        loss = F.mse_loss(pred, target_flat)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def _train_pi_deeponet(
    u0_sup: torch.Tensor,
    sol_sup: torch.Tensor,
    u0_unlabeled: torch.Tensor,
    x_grid: torch.Tensor,
    x_flat: torch.Tensor,
    t_flat: torch.Tensor,
    nu: float = 0.05,
    steps: int = 1600,
    colloc_ics: int = 16,
    colloc_pts: int = 24,
    lr: float = 3.5e-3,
) -> PeriodicSpaceTimeDeepONet:
    """Train PI-DeepONet with exact torch.autograd Burgers PDE residual loss."""
    model = PeriodicSpaceTimeDeepONet(
        branch_in=u0_sup.shape[1],
        p=32,
        n_harmonics=4,
        branch_hidden=(64, 64),
        trunk_hidden=(64, 64, 64),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    target_flat = sol_sup.reshape(u0_sup.shape[0], -1)
    n_grid_total = target_flat.shape[1]
    n_unlab = u0_unlabeled.shape[0]
    t_zero = torch.zeros_like(x_grid)

    for step in range(steps):
        opt.zero_grad()

        # 1. Supervised loss on scarce labeled trajectories (subsampled spatial-time coords per step)
        sup_pts = torch.randint(0, n_grid_total, (384,))
        pred_sup = model.forward_grid(u0_sup, x_flat[sup_pts], t_flat[sup_pts])
        loss_sup = F.mse_loss(pred_sup, target_flat[:, sup_pts])

        # 2. Initial condition loss at t = 0 on unlabeled ICs
        ic_idx = torch.randint(0, n_unlab, (24,))
        u0_ic_batch = u0_unlabeled[ic_idx]
        pred_ic = model.forward_grid(u0_ic_batch, x_grid, t_zero)
        loss_ic = F.mse_loss(pred_ic, u0_ic_batch)

        # 3. Exact torch.autograd PDE residual loss on batched random collocation points
        col_idx = torch.randint(0, n_unlab, (colloc_ics,))
        u_col = u0_unlabeled[col_idx]
        x_col = torch.rand(colloc_ics, colloc_pts, 1, requires_grad=True)
        t_col = torch.rand(colloc_ics, colloc_pts, 1, requires_grad=True)

        u_hat = model.forward_batched_colloc(u_col, x_col, t_col)
        ones = torch.ones_like(u_hat)
        u_t = torch.autograd.grad(u_hat, t_col, grad_outputs=ones, create_graph=True)[0]
        u_x = torch.autograd.grad(u_hat, x_col, grad_outputs=ones, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_col, grad_outputs=ones, create_graph=True)[0]

        residual = u_t + u_hat * u_x - nu * u_xx
        loss_pde = torch.mean(residual**2)

        w_pde = 0.05 if step < 150 else 0.2
        loss = loss_sup + 2.5 * loss_ic + w_pde * loss_pde
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def _train_fno1d_rollout(
    sol_sup: torch.Tensor,
    x: np.ndarray,
    epochs: int = 240,
    lr: float = 4.5e-3,
    batch_size: int = 96,
) -> FNO1d:
    """Train a 1-step residual 1D FNO propagator on the same scarce labeled trajectories."""
    _, _, nx = sol_sup.shape
    sin_x = torch.as_tensor(np.sin(2.0 * math.pi * x), dtype=torch.float32)[None, None, :]
    cos_x = torch.as_tensor(np.cos(2.0 * math.pi * x), dtype=torch.float32)[None, None, :]

    u_in_1 = sol_sup[:, :-1, :].reshape(-1, 1, nx)
    u_out_1 = sol_sup[:, 1:, :].reshape(-1, 1, nx)
    n_pairs = u_in_1.shape[0]

    u_in_2 = sol_sup[:, :-2, :].reshape(-1, 1, nx)
    u_mid_2 = sol_sup[:, 1:-1, :].reshape(-1, 1, nx)
    u_out_2 = sol_sup[:, 2:, :].reshape(-1, 1, nx)
    n_pairs_2 = u_in_2.shape[0]

    model = FNO1d(in_channels=3, out_channels=1, modes=16, width=24, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    def step_fn(u_curr: torch.Tensor) -> torch.Tensor:
        b = u_curr.shape[0]
        feats = torch.cat([u_curr, sin_x.expand(b, -1, -1), cos_x.expand(b, -1, -1)], dim=1)
        return u_curr + model(feats)

    for epoch in range(epochs):
        perm = torch.randperm(n_pairs)
        for start in range(0, n_pairs, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred1 = step_fn(u_in_1[idx])
            loss = F.mse_loss(pred1, u_out_1[idx])

            if epoch >= 60:
                idx2 = torch.randint(0, n_pairs_2, (min(48, n_pairs_2),))
                p1 = step_fn(u_in_2[idx2])
                p2 = step_fn(p1)
                loss = loss + 0.5 * (F.mse_loss(p1, u_mid_2[idx2]) + F.mse_loss(p2, u_out_2[idx2]))

            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def _rollout_fno1d(model: FNO1d, u0: torch.Tensor, x: np.ndarray, nt: int) -> np.ndarray:
    """Autoregressively roll out FNO1d from t=0 to nt-1."""
    bsz, _ = u0.shape
    sin_x = torch.as_tensor(np.sin(2.0 * math.pi * x), dtype=torch.float32)[None, None, :].expand(
        bsz, -1, -1
    )
    cos_x = torch.as_tensor(np.cos(2.0 * math.pi * x), dtype=torch.float32)[None, None, :].expand(
        bsz, -1, -1
    )
    traj = [u0]
    curr = u0[:, None, :]
    for _ in range(1, nt):
        feats = torch.cat([curr, sin_x, cos_x], dim=1)
        curr = curr + model(feats)
        traj.append(curr[:, 0, :])
    return torch.stack(traj, dim=1).cpu().numpy()  # (B, nt, nx)


def run_burgers_benchmark(
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 1D Viscous Burgers benchmark and write burgers_1d.json."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed + 200)

    nx = 64
    nt = 33
    nu = 0.05
    n_sup = 14
    n_unlabeled = 140
    n_test = 40

    u0_sup_np = sample_burgers_ics(n_sup, nx=nx, rng=rng)
    u0_unlab_np = sample_burgers_ics(n_unlabeled, nx=nx, rng=rng)
    u0_test_np = sample_burgers_ics(n_test, nx=nx, rng=rng)

    x, t, sol_sup_np = solve_burgers_spectral_ifrk4(u0_sup_np, nu=nu, t_final=1.0, nt=nt, substeps=10)
    _, _, sol_test_np = solve_burgers_spectral_ifrk4(
        u0_test_np, nu=nu, t_final=1.0, nt=nt, substeps=10
    )

    u0_sup = torch.as_tensor(u0_sup_np, dtype=torch.float32)
    sol_sup = torch.as_tensor(sol_sup_np, dtype=torch.float32)
    u0_unlab = torch.as_tensor(u0_unlab_np, dtype=torch.float32)
    u0_test = torch.as_tensor(u0_test_np, dtype=torch.float32)
    x_grid = torch.as_tensor(x[:, None], dtype=torch.float32)
    x_flat, t_flat = _make_spacetime_mesh(x, t)

    vanilla = _train_vanilla_low_data(u0_sup, sol_sup, x_flat, t_flat)
    pi_net = _train_pi_deeponet(u0_sup, sol_sup, u0_unlab, x_grid, x_flat, t_flat, nu=nu)
    fno = _train_fno1d_rollout(sol_sup, x)

    with torch.no_grad():
        van_pred = vanilla.forward_grid(u0_test, x_flat, t_flat).cpu().numpy().reshape(n_test, nt, nx)
        pi_pred = pi_net.forward_grid(u0_test, x_flat, t_flat).cpu().numpy().reshape(n_test, nt, nx)
        fno_pred = _rollout_fno1d(fno, u0_test, x, nt=nt)

    van_errs = [rel_l2(van_pred[i], sol_test_np[i]) for i in range(n_test)]
    pi_errs = [rel_l2(pi_pred[i], sol_test_np[i]) for i in range(n_test)]
    fno_errs = [rel_l2(fno_pred[i], sol_test_np[i]) for i in range(n_test)]

    # Select 4 diverse test trajectories spanning peak steepness quantiles
    max_grad = np.max(np.abs(np.diff(sol_test_np[:, nt // 2, :], axis=-1)), axis=-1)
    order_idx = np.argsort(max_grad)
    selected_indices = [int(order_idx[int(q * (n_test - 1))]) for q in (0.15, 0.40, 0.65, 0.88)]
    sample_labels = [
        "Sample 1 · Gentle Viscous Decay",
        "Sample 2 · Single Steepening Front",
        "Sample 3 · Dual Interacting Waves",
        "Sample 4 · Sharp Nonlinear Shock",
    ]

    model_preds = {
        "vanilla_deeponet": van_pred,
        "pi_deeponet": pi_pred,
        "fno_1d": fno_pred,
    }

    samples_json: list[dict[str, Any]] = []
    for k_idx, test_idx in enumerate(selected_indices):
        gt = sol_test_np[test_idx]  # (nt, nx)
        predictions: dict[str, Any] = {}
        for mid, preds in model_preds.items():
            p_arr = preds[test_idx]
            predictions[mid] = {
                "pred": round_nested(p_arr),
                "absError": round_nested(np.abs(p_arr - gt)),
                "relL2": round_sig(rel_l2(p_arr, gt)),
            }

        samples_json.append(
            {
                "id": f"sample_{k_idx + 1}",
                "label": sample_labels[k_idx],
                "inputLabel": "Initial Velocity u(x, 0)",
                "outputLabel": "Space-Time Field u(x, t)",
                "input": round_nested(u0_test_np[test_idx]),
                "groundTruth": round_nested(gt),
                "predictions": predictions,
            }
        )

    models_meta = [
        {
            "id": "vanilla_deeponet",
            "name": "Vanilla DeepONet (Low-Data)",
            "paperId": "lu2021deeponet",
            "meanRelL2": round_sig(float(np.mean(van_errs))),
            "params": count_parameters(vanilla),
            "color": MODEL_COLORS["vanilla_deeponet"],
        },
        {
            "id": "pi_deeponet",
            "name": "PI-DeepONet (Autograd PDE)",
            "paperId": "wang2021pideeponet",
            "meanRelL2": round_sig(float(np.mean(pi_errs))),
            "params": count_parameters(pi_net),
            "color": MODEL_COLORS["pi_deeponet"],
        },
        {
            "id": "fno_1d",
            "name": "1D FNO (Spectral Rollout)",
            "paperId": "li2021fno",
            "meanRelL2": round_sig(float(np.mean(fno_errs))),
            "params": count_parameters(fno),
            "color": MODEL_COLORS["fno_1d"],
        },
    ]

    dataset: dict[str, Any] = {
        "id": "burgers_1d",
        "dimension": "1d_spacetime",
        "title": "1D Viscous Burgers' Equation (Low-Data Physics)",
        "titleZh": "一維黏性 Burgers 方程（少資料物理殘差對比）",
        "equation": r"\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2},\quad \nu = 0.05,\quad (x, t) \in [0, 1]^2",
        "description": (
            "Periodic nonlinear viscous Burgers' evolution on a 64 x 33 space-time grid solved "
            "via pseudo-spectral IFRK4. With only 14 labeled training trajectories, PI-DeepONet "
            "enforces the exact torch.autograd PDE residual on 140 unlabeled initial conditions, "
            "while 1D FNO leverages translation-equivariant spectral rollout."
        ),
        "relatedPaperIds": [
            "lu2021deeponet",
            "wang2021pideeponet",
            "li2021fno",
            "lanthaler2022error",
            "mandl2025separable",
        ],
        "grid": {
            "x": round_nested(x),
            "t": round_nested(t),
            "xLabel": "Spatial coordinate x",
            "tLabel": "Time t",
        },
        "models": models_meta,
        "samples": samples_json,
    }

    out_path = output_dir / "burgers_1d.json"
    size_bytes = write_json(out_path, dataset)
    elapsed = time.perf_counter() - t0
    print(
        f"[burgers_1d] done in {elapsed:.1f}s ({size_bytes / 1024:.1f} KB) | "
        f"Vanilla={models_meta[0]['meanRelL2']:.4f}, "
        f"PI-DeepONet={models_meta[1]['meanRelL2']:.4f}, "
        f"FNO1d={models_meta[2]['meanRelL2']:.4f}"
    )
    return {
        "manifest_entry": {
            "id": dataset["id"],
            "file": "burgers_1d.json",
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
    run_burgers_benchmark()
