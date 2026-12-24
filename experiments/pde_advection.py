"""Benchmark 2: 1D Linear Advection (u_t + c u_x = 0, c = 0.5, t = 0.5).

Demonstrates the linear Kolmogorov n-width barrier on localized steep moving fronts:
Vanilla DeepONet (fixed trunk basis, P = 16) suffers Gibbs-like ringing/smearing,
whereas Shift-DeepONet (Hadorn 2022, P = 16) predicts input-dependent affine coordinate
shifts/scales alpha(u)*y + beta(u) to track sharp fronts accurately.
"""

from __future__ import annotations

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
    MODEL_COLORS,
    OUTPUT_DIR,
    ShiftDeepONet,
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


def _steep_pulse(
    x: np.ndarray,
    center: np.ndarray,
    half_width: np.ndarray,
    steepness: np.ndarray,
    amplitude: np.ndarray,
) -> np.ndarray:
    """Analytical localized steep top-hat pulse on 1D grid x."""
    left = np.tanh((x[None, :] - (center[:, None] - half_width[:, None])) / steepness[:, None])
    right = np.tanh((x[None, :] - (center[:, None] + half_width[:, None])) / steepness[:, None])
    return 0.5 * amplitude[:, None] * (left - right)


def sample_advection_pulses(
    n_samples: int,
    n_grid: int = 64,
    c: float = 0.5,
    t_eval: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Generate initial localized pulses u_0(x) and exact shifted solutions u(x, t) = u_0(x - c*t)."""
    if rng is None:
        rng = np.random.default_rng(42)

    x = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    shift = c * t_eval  # 0.25

    centers = rng.uniform(0.09, 0.57, size=n_samples)
    half_widths = rng.uniform(0.038, 0.082, size=n_samples)
    steepness = rng.uniform(0.012, 0.020, size=n_samples)
    amplitudes = rng.uniform(0.75, 1.25, size=n_samples)

    u0 = _steep_pulse(x, centers, half_widths, steepness, amplitudes)
    # Exact analytical advection solution u(x, t) = u_0(x - c * t)
    ut = _steep_pulse(x - shift, centers, half_widths, steepness, amplitudes)
    meta = {
        "centers": centers,
        "half_widths": half_widths,
        "steepness": steepness,
        "amplitudes": amplitudes,
    }
    return x, u0, ut, meta


def _train_vanilla(
    u_train: torch.Tensor,
    y_train: torch.Tensor,
    x_grid: torch.Tensor,
    rank: int = 16,
    epochs: int = 700,
    lr: float = 4e-3,
    batch_size: int = 120,
) -> VanillaDeepONet:
    model = VanillaDeepONet(
        branch_in=u_train.shape[1],
        trunk_in=1,
        p=rank,
        branch_hidden=(64, 64),
        trunk_hidden=(64, 64),
        activation="tanh",
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = u_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(u_train[idx], x_grid)
            loss = F.mse_loss(pred, y_train[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_shift(
    u_train: torch.Tensor,
    y_train: torch.Tensor,
    x_grid: torch.Tensor,
    rank: int = 16,
    epochs: int = 850,
    lr: float = 3.5e-3,
    batch_size: int = 120,
) -> ShiftDeepONet:
    model = ShiftDeepONet(
        branch_in=u_train.shape[1],
        p=rank,
        n_warps=4,
        branch_hidden=(64, 64),
        trunk_hidden=(48, 48),
        activation="tanh",
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = u_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(u_train[idx], x_grid)
            loss = F.mse_loss(pred, y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def run_advection_benchmark(
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 1D Linear Advection benchmark and write advection_1d.json."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed + 100)

    n_grid = 64
    rank = 16
    n_train = 360
    n_test = 80
    c = 0.5
    t_eval = 0.5

    x, u0_all, ut_all, meta = sample_advection_pulses(
        n_samples=n_train + n_test,
        n_grid=n_grid,
        c=c,
        t_eval=t_eval,
        rng=rng,
    )
    u_train_np, y_train_np = u0_all[:n_train], ut_all[:n_train]
    u_test_np, y_test_np = u0_all[n_train:], ut_all[n_train:]
    test_centers = meta["centers"][n_train:]
    test_widths = meta["half_widths"][n_train:]

    u_train = torch.as_tensor(u_train_np, dtype=torch.float32)
    y_train = torch.as_tensor(y_train_np, dtype=torch.float32)
    u_test = torch.as_tensor(u_test_np, dtype=torch.float32)
    x_grid = torch.as_tensor(x[:, None], dtype=torch.float32)

    vanilla = _train_vanilla(u_train, y_train, x_grid, rank=rank)
    shift_net = _train_shift(u_train, y_train, x_grid, rank=rank)

    with torch.no_grad():
        van_b, van_tau, van_bias = vanilla.decompose(u_test, x_grid)
        van_b, van_tau, _ = order_modes_by_energy(van_b, van_tau)
        van_pred = van_b @ van_tau + van_bias

        sh_b, sh_tau, sh_bias = shift_net.decompose(u_test, x_grid)
        sh_b, sh_tau, _ = order_modes_by_energy(sh_b, sh_tau)
        sh_pred = np.einsum("bp,bpm->bm", sh_b, sh_tau) + sh_bias

    van_errs = [rel_l2(van_pred[i], y_test_np[i]) for i in range(n_test)]
    sh_errs = [rel_l2(sh_pred[i], y_test_np[i]) for i in range(n_test)]

    # Pick 5 diverse test samples spanning pulse positions from left to right
    center_order = np.argsort(test_centers)
    selected_indices = [
        int(center_order[int(q * (n_test - 1))]) for q in (0.10, 0.30, 0.50, 0.72, 0.90)
    ]

    samples_json: list[dict[str, Any]] = []
    for k_idx, test_idx in enumerate(selected_indices):
        gt = y_test_np[test_idx]
        x0 = test_centers[test_idx]
        hw = test_widths[test_idx]
        label = f"Sample {k_idx + 1} · Front x₀={x0:.2f} → {x0 + c * t_eval:.2f} (w={2 * hw:.2f})"

        van_p = van_pred[test_idx]
        sh_p = sh_pred[test_idx]

        predictions = {
            "vanilla_deeponet": {
                "pred": round_nested(van_p),
                "absError": round_nested(np.abs(van_p - gt)),
                "relL2": round_sig(rel_l2(van_p, gt)),
            },
            "shift_deeponet": {
                "pred": round_nested(sh_p),
                "absError": round_nested(np.abs(sh_p - gt)),
                "relL2": round_sig(rel_l2(sh_p, gt)),
            },
        }
        basis_decomp = {
            "vanilla_deeponet": compute_basis_decomposition(
                branch_coeffs=van_b[test_idx],
                trunk_modes=van_tau,
                bias=van_bias,
                ground_truth=gt,
                include_trunk_modes=True,
            ),
            "shift_deeponet": compute_basis_decomposition(
                branch_coeffs=sh_b[test_idx],
                trunk_modes=sh_tau[test_idx],
                bias=sh_bias,
                ground_truth=gt,
                include_trunk_modes=True,
            ),
        }

        samples_json.append(
            {
                "id": f"sample_{k_idx + 1}",
                "label": label,
                "inputLabel": "Initial Pulse u(x, 0)",
                "outputLabel": "Advected Solution u(x, 0.5)",
                "input": round_nested(u_test_np[test_idx]),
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
            "id": "shift_deeponet",
            "name": "Shift-DeepONet",
            "paperId": "hadorn2022shift",
            "meanRelL2": round_sig(float(np.mean(sh_errs))),
            "params": count_parameters(shift_net),
            "color": MODEL_COLORS["shift_deeponet"],
        },
    ]

    dataset: dict[str, Any] = {
        "id": "advection_1d",
        "dimension": "1d",
        "title": "1D Linear Advection (Kolmogorov n-Width)",
        "titleZh": "一維線性遷移波（Kolmogorov n-Width 瓶頸）",
        "equation": r"\frac{\partial u}{\partial t} + c \frac{\partial u}{\partial x} = 0,\quad c = 0.5,\quad t = 0.5",
        "description": (
            "Transports localized steep pulses u(x, 0) to u(x, 0.5) = u(x - 0.25, 0) on 64 grid "
            "points. Contrasts fixed-basis Vanilla DeepONet (Gibbs ringing from slow Kolmogorov "
            "n-width decay) against Shift-DeepONet with input-dependent coordinate warps at P = 16."
        ),
        "relatedPaperIds": [
            "lu2021deeponet",
            "hadorn2022shift",
            "seidman2022nomad",
            "wang2022improved",
        ],
        "grid": {
            "x": round_nested(x),
            "xLabel": "Spatial coordinate x",
        },
        "models": models_meta,
        "samples": samples_json,
        "sharedBasisModes": {
            "vanilla_deeponet": {
                "label": "Fixed MLP Trunk Modes (Vanilla DeepONet, P=16)",
                "modes": round_nested(van_tau),
            },
        },
    }

    out_path = output_dir / "advection_1d.json"
    size_bytes = write_json(out_path, dataset)
    elapsed = time.perf_counter() - t0
    print(
        f"[advection_1d] done in {elapsed:.1f}s ({size_bytes / 1024:.1f} KB) | "
        f"Vanilla={models_meta[0]['meanRelL2']:.4f}, "
        f"Shift={models_meta[1]['meanRelL2']:.4f}"
    )
    return {
        "manifest_entry": {
            "id": dataset["id"],
            "file": "advection_1d.json",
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
    run_advection_benchmark()
